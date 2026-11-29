# FreshView single-photo interface

Load the two models once and reuse them across views. The [Day 5–6 guide](day5_day6.md) explains how to obtain the trained checkpoint. The upload reader accepts JPEG or PNG, applies EXIF orientation and returns a PIL RGB image.

```python
from src.classifier import ConditionClassifier
from src.identification import ProduceDetector
from src.images import read_image
from src.pipeline import analyze_image

detector = ProduceDetector(device="auto")
classifier = ConditionClassifier(device="auto")

def assess_upload(upload):
    image = read_image(upload)
    return analyze_image(image, detector=detector, classifier=classifier)
```

`device="cpu"` also works. The upload reader raises `ValueError` for a rejected upload. Handle model-loading errors at app startup, including a missing checkpoint. Callers can use `analyze_image(image)` without the models to get the preview state.

| Key | Value |
| --- | --- |
| `status` | `success` when the detector accepts a single banana and the classifier produces scores |
| `produce_type`, `detection_confidence` | Detected produce class and detector score when available |
| `mask`, `crop_box`, `segmented_image` | Full-input-size PIL L mask, PIL crop bounds, and masked RGB crop when extraction succeeds |
| `condition_probabilities` | On success, a dictionary keyed by `apparently_fresh` and `visible_spoilage`, in that order. Values sum to 1 within floating-point precision. |
| `processing_time_ms` | Elapsed time for a model-backed call |
| `error` | Explanation for an unsuccessful call, otherwise `None` |

For a valid view the classifier receives the original RGB photo after a single supported detection. The crop is available for display. For direct evaluation on an already identified banana, `classifier.predict(image)` returns the same two probability keys without running detection.

`no_produce_detected`, `unsupported_produce`, `multiple_objects` and `segmentation_failed` return a reason and `None` for condition probabilities. Invalid image input yields `invalid_image`. A valid input with missing model instances yields `not_ready`.

For 1–3 photos of the same item, keep each view's status with its result. Show any failed view to the user and request another photo as appropriate. Team Member 2 owns the policy for fusion and disagreement. The trained scores have not been calibrated as uncertainty thresholds.
