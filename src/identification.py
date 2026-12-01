"""Identify and isolate a single instance of the project's supported produce."""
from time import perf_counter

from PIL import Image

from src.config import ROOT, load_config
from src.runtime import configure_cache, select_device
from src.images import capture_panel
from src.segmentation import extract_crop


class ProduceDetector:
    def __init__(self, device="auto", *, refine_candidates=False):
        configure_cache()
        from ultralytics import YOLO

        settings = load_config()["identification"]
        classes = load_config("classes")
        self.refine_candidates = refine_candidates
        self.device = select_device(device)
        self.model = YOLO(str(ROOT / settings["model"]))
        self.confidence = settings["confidence_threshold"]
        self.candidates = set(classes["recognition_candidates"])
        self.supported = set(classes["supported_produce"])

    def analyze(self, image):
        start = perf_counter()
        output = dict(produce_type=None, detection_confidence=None, mask=None,
                      crop_box=None, segmented_image=None, condition_probabilities=None)

        def finish(status, error=None):
            return dict(output, status=status, error=error,
                        processing_time_ms=round((perf_counter() - start) * 1000, 1))

        if not isinstance(image, Image.Image) or image.mode != "RGB" or min(image.size) < 1:
            return finish("invalid_image", "Expected a nonempty PIL RGB image.")
        original_size = image.size
        try:
            image, panel = capture_panel(image)
        except ValueError as error:
            return finish("invalid_image", str(error))
        if panel:
            output["source_panel"] = panel
        result = self.model.predict(image, device=self.device, conf=self.confidence,
                                    imgsz=640, retina_masks=True, verbose=False)[0]
        candidates = []
        blocking_object = False
        for index, box in enumerate(result.boxes):
            name = result.names[int(box.cls.item())]
            if name in self.candidates:
                candidates.append((index, name, float(box.conf.item())))
            elif name in {"person", "cat", "dog", "bird", "horse", "car", "bus", "truck", "laptop", "tv", "book",
                          "cell phone", "keyboard", "mouse", "scissors", "toothbrush"} and float(box.conf.item()) >= .65:
                if hasattr(box, "xyxyn"):
                    left, top, right, bottom = box.xyxyn[0].tolist()
                    blocking_object |= (right-left)*(bottom-top) > .35
        if not candidates:
            output["allow_foreground"] = not blocking_object
            return finish("no_produce_detected", "No candidate produce detected.")
        if len(candidates) > 1:
            return finish("multiple_objects", "Photograph one produce item at a time.")
        index, name, confidence = candidates[0]
        output.update(produce_type=name, detection_confidence=confidence)
        unsupported = name not in self.supported
        if unsupported and not getattr(self, "refine_candidates", False):
            return finish("unsupported_produce", f"Condition assessment does not support {name}.")
        if result.masks is None or index >= len(result.masks.data):
            return finish("segmentation_failed", "Missing instance mask.")
        try:
            mask, bounds, crop = extract_crop(image, result.masks.data[index].cpu().numpy())
        except ValueError as error:
            return finish("segmentation_failed", str(error))
        if panel:
            offset = panel["box"][0]
            aligned = Image.new("L", original_size)
            aligned.paste(mask, (offset, 0))
            mask = aligned
            left, top, right, bottom = bounds
            bounds = (left + offset, top, right + offset, bottom)
        output.update(mask=mask, crop_box=bounds, segmented_image=crop)
        if unsupported:
            return finish("candidate_for_review", f"Condition assessment does not support {name}.")
        return finish("segmented")
