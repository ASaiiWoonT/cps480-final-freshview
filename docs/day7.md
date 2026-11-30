# Day 7 model integration

FreshView now runs identification, mask extraction and condition classification from the Streamlit upload screen. Load the trained checkpoint once per session and reuse the same model instances across views. The [Python interface](interface_contract.md) also works outside Streamlit.

## Run an assessment

From the repository folder with the environment active, run `python -m streamlit run app/streamlit_app.py`. Upload one to three JPEG or PNG photos of the same banana and select **Assess visible condition**. Each photo keeps its upload position. On a successful detection the app shows the original, masked crop, condition scores, banana detection confidence and processing time. A declined photo shows a reason and a request for another view. Replacing, removing or reordering uploads clears previous results. **New assessment** clears the uploads as well.

The app can preview uploads when a checkpoint is missing. Restore the model file using the [checkpoint handoff](day5_day6.md#use-the-saved-model), then click **Retry model loading**. A corrupt or oversized upload must be replaced before assessment. If one valid photo fails during inference, the other valid views still get their own results.

## Verification on November 29

| Check | Result |
| --- | --- |
| Project test suite | 47 passed. Includes upload counts from zero through four, corrupt and oversized inputs, JPEG orientation, transparent PNG decoding, model startup and retry, mixed results, upload changes and reset. |
| Real-model validation on CPU and CUDA | Each device reproduced the Day 6 decisions on all 36 photos. Both returned 27 successful classifications, eight missed detections and one multiple-object result. |
| Three-view demonstrations on CPU and CUDA | Both devices accepted 38/57 photos. Twelve sessions had three accepted views, one had two, and six had zero. These are upload and detection checks on demo sessions. |
| Live Streamlit app in Chromium | Uploaded a fresh banana and two spoiled examples in one batch. Verified both condition labels, two crops, the missed-detection message, reset and corrupt-file rejection. |
| Environment | Python dependency and CPU/CUDA environment checks passed on the RTX 4060 Laptop GPU. |

The validation check compares against the frozen Day 6 record and checks mask alignment, crop dimensions, class order, probabilities, and failure responses. The 15 held-out Day 8 images stay reserved. Regression tests use generated images and model doubles. The following commands exercise the installed models on real photos. The smoke check needs the frozen checkpoint, YOLO weights, and downloaded Mendeley and TR-6 originals.

```bash
python -m pytest -q
python -m pip check
python scripts/check_day7.py --device cpu
python scripts/check_day7.py --device cuda
```

Run the last command on a CUDA machine. For a manual browser check, use `FreshBanana (49).jpg`, `RottenBanana (166).jpg` and `RottenBanana (168).jpg` from the original Mendeley folders. In that order, the expected results are apparently fresh, no detection and visible spoilage.

The live browser check exposed an optional HEIF decoder installation when a corrupt file reached the detector library's generic image opener. The upload reader now sends JPEG and PNG inputs directly to their Pillow decoders. The repeat browser run rejected the corrupt upload with the optional package absent. All 47 tests also passed in a temporary checkout combining the Day 7 changes with the teammate's branch.

## Team Member 2

Once the Day 7 commit is published, start from a clean working folder on your existing branch and run:

```bash
git fetch origin
git switch feature/multiview
git merge origin/feature/data-model
python -m pytest -q
```

Place the shared classifier at `models/banana_condition.pt` in your own clone. You can connect fusion and disagreement handling to the per-view results from `analyze_image`. Preserve each view's status so that partial and all-failed uploads remain visible. The current screen reports each photo independently.

The existing `feature/multiview` commit `4fdb8ff` adds a file-based background-removal experiment. In a separate CPU environment, its unmodified function produced transparent PNGs for the fresh example and the spoiled example missed by YOLO, using `rembg[cpu]==2.0.67`. The script's default apple input is absent from the repository. This experiment gives a foreground cutout only. The app uses the Day 6 detector to establish that a view contains one supported banana before scoring condition.
