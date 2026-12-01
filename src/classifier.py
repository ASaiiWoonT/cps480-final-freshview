"""Single-view condition classifier and its checkpoint preprocessing."""
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

from src.config import ROOT, load_config
from src.runtime import configure_cache, select_device

DEFAULT_CHECKPOINT = ROOT / "models/banana_condition.pt"


def class_names():
    labels = load_config("classes")["condition_classes"]
    return [labels[i] for i in range(len(labels))]


def image_tensor(image, settings):
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("Expected a PIL RGB image")
    size = settings["image_size"]
    if image.size != (size, size):
        image = ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=(128, 128, 128))
    return F.normalize(F.to_tensor(image), settings["mean"], settings["std"])


def build_model(pretrained, num_classes=None):
    configure_cache()
    import timm
    spec = load_config()["classifier"]
    return timm.create_model(spec["architecture"], pretrained=pretrained, num_classes=num_classes or len(class_names()))


class ConditionClassifier:
    """Load a checkpoint with its expected output vocabulary."""
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="auto", labels=None):
        self.device = select_device(device)
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.labels = class_names() if labels is None else list(labels)
        if (payload["format_version"] != 1 or payload["labels"] != self.labels
                or payload["architecture"] != load_config()["classifier"]["architecture"]):
            raise ValueError("Incompatible condition checkpoint")
        self.settings = payload["preprocessing"]
        self.manifest_sha256 = payload["manifest_sha256"]
        self.model = build_model(False, len(self.labels))
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image):
        tensor = image_tensor(image, self.settings).unsqueeze(0).to(self.device)
        probabilities = self.model(tensor).softmax(1)[0].cpu().tolist()
        return dict(zip(self.labels, probabilities, strict=True))


APPLE_ORANGE_CHECKPOINT = ROOT / "models/apple_orange_condition.pt"
APPLE_ORANGE_LABELS = [f"{fruit}/{condition}" for fruit in ("apple", "orange") for condition in class_names()]


MIXED_CHECKPOINT = ROOT / "models/mixed_produce_condition.pt"
MIXED_FOODS = ("apple", "banana", "bitter melon", "cucumber", "eggplant", "orange", "papaya", "pineapple", "tomato")
MIXED_LABELS = [f"{food}/{label}" for food in MIXED_FOODS for label in class_names()]


class ProduceClassifiers:
    def __init__(self, banana, apple_orange, mixed=None):
        self.banana = banana
        self.apple_orange = apple_orange
        self.mixed = mixed

    def assess_mixed(self, image, detection):
        """Score an ordinary photograph when the broader model confidently identifies the food."""
        from src.segmentation import foreground_crop

        if self.mixed is None or detection.get("source_panel"):
            return None
        review = detection["status"] == "candidate_for_review"
        segmented = detection["status"] == "segmented" or review
        if not segmented and not (detection["status"] == "no_produce_detected" and detection.get("allow_foreground")):
            return None
        joint = self.mixed.predict(image)
        conditions = self.banana.labels
        identity = {food: sum(joint[f"{food}/{label}"] for label in conditions) for food in MIXED_FOODS}
        food = max(identity, key=identity.get)
        if identity[food] < .85 or (segmented and not review and food == "apple"):
            return None
        if review:
            # A COCO-only class such as broccoli can resemble bitter melon. Require
            # agreement on both the original and masked inputs before revising its ID.
            cropped = self.mixed.predict(detection["segmented_image"])
            if sum(cropped[f"{food}/{label}"] for label in conditions) < .85:
                return None
        extra = {}
        if not segmented:
            try:
                mask, bounds, crop = foreground_crop(image)
            except ValueError as error:
                return {"status": "segmentation_failed", "error": str(error), "condition_probabilities": None}
            extra.update(mask=mask, crop_box=bounds, segmented_image=crop, segmentation_method="GrabCut")
        scores = {label: joint[f"{food}/{label}"] / identity[food] for label in conditions}
        return dict(extra, status="success", error=None, produce_type=food, detector_produce_type=detection["produce_type"],
                    identity_confidence=identity[food], condition_probabilities=scores)

    def assess(self, image, detection):
        """Use the original image for the banana baseline and the masked crop for round fruit."""
        if detection["produce_type"] == "banana":
            panel = detection.get("source_panel")
            source = image.crop(panel["box"]) if panel else image
            return {"condition_probabilities": self.banana.predict(source)}
        if detection["produce_type"] not in {"apple", "orange"}:
            return {"status": "unsupported_produce", "error": "This view did not match an available condition model.",
                    "condition_probabilities": None}
        joint = self.apple_orange.predict(detection["segmented_image"])
        conditions = self.banana.labels
        by_fruit = {fruit: {label: joint[f"{fruit}/{label}"] for label in conditions}
                    for fruit in ("apple", "orange")}
        identity = {fruit: sum(scores.values()) for fruit, scores in by_fruit.items()}
        fruit = max(identity, key=identity.get)
        if identity[fruit] < .70:
            return {"status": "uncertain_produce", "error": "Apple and orange scores are too close. Try another view.",
                    "condition_probabilities": None}
        return {"detector_produce_type": detection["produce_type"], "produce_type": fruit,
                "identity_confidence": identity[fruit],
                "condition_probabilities": {label: value / identity[fruit] for label, value in by_fruit[fruit].items()}}
