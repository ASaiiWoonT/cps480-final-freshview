# FreshView single-photo interface

Load the detector and the condition models once per session. The integrated branch includes the three trained condition checkpoints. The upload reader accepts JPEG or PNG, applies EXIF orientation and returns a PIL RGB image.

```python
from src.images import read_image
from src.pipeline import analyze_image, load_models

detector, classifier = load_models(device="auto")

def assess_upload(upload):
    image = read_image(upload)
    return analyze_image(image, detector=detector, classifier=classifier)
```

`device="cpu"` also works. The upload reader raises `ValueError` for a rejected upload. The loader raises `ModelLoadError` with a component-specific recovery message. The Streamlit app loads once per session, keeps previews available when a model is missing, and offers a retry. Callers can use `analyze_image(image)` without the models to get the preview state.

| Key | Value |
| --- | --- |
| `status` | `success` when one supported food has a usable mask and condition scores |
| `produce_type`, `detection_confidence` | Final food identity and YOLO confidence when available. A GrabCut result has no YOLO score. |
| `mask`, `crop_box`, `segmented_image` | Full-input-size PIL L mask, PIL crop bounds, and masked RGB crop when extraction succeeds |
| `condition_probabilities` | On success, a dictionary keyed by `apparently_fresh` and `visible_spoilage`, in that order. Values sum to 1 within floating-point precision. |
| `processing_time_ms` | Elapsed time for a model-backed call |
| `error` | Explanation for an unsuccessful call, otherwise `None` |

The shared model scores ordinary RGB photographs across nine foods. The apple/orange specialist scores a segmented crop, and the banana specialist uses the original view. Results can include `identity_confidence`, `detector_produce_type` and `segmentation_method`. For a recognized nine-exposure apple strip, `source_panel` records the chosen panel and its box in the original image. A strip counts as one uploaded view. Masks and crop boxes use the original upload coordinates. The frozen banana experiment is available through `load_models(banana_baseline=True)`.

`no_produce_detected`, `unsupported_produce`, `multiple_objects`, `uncertain_produce` and `segmentation_failed` return a reason and `None` for condition probabilities. Invalid image input yields `invalid_image`. A valid input with missing model instances yields `not_ready`.

For 1–3 photos of the same item, keep each view's status with its result. Show any failed view to the user and request another photo as appropriate. Team Member 2 owns the policy for fusion and disagreement. The trained scores have not been calibrated as uncertainty thresholds.
