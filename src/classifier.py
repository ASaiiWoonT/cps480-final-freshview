"""Single-view banana condition classifier and its checkpoint preprocessing."""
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
        raise ValueError("Expected a PIL RGB banana image")
    size = settings["image_size"]
    if image.size != (size, size):
        image = ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=(128, 128, 128))
    return F.normalize(F.to_tensor(image), settings["mean"], settings["std"])


def build_model(pretrained):
    configure_cache()
    import timm
    spec = load_config()["classifier"]
    return timm.create_model(spec["architecture"], pretrained=pretrained, num_classes=len(class_names()))


class ConditionClassifier:
    """Load once and reuse for RGB images of a known banana."""
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="auto"):
        self.device = select_device(device)
        payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.labels = class_names()
        if (payload["format_version"] != 1 or payload["labels"] != self.labels
                or payload["architecture"] != load_config()["classifier"]["architecture"]):
            raise ValueError("Incompatible banana-condition checkpoint")
        self.settings = payload["preprocessing"]
        self.manifest_sha256 = payload["manifest_sha256"]
        self.model = build_model(False)
        self.model.load_state_dict(payload["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image):
        tensor = image_tensor(image, self.settings).unsqueeze(0).to(self.device)
        probabilities = self.model(tensor).softmax(1)[0].cpu().tolist()
        return dict(zip(self.labels, probabilities, strict=True))
