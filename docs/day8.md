# Day 8 · Held-out single-view banana evaluation

FreshView returned a correct condition for **13 of 15 held-out photos (86.7%)**. The detector declined two visibly spoiled bananas. When supplied with a known banana, the frozen classifier matched all 15 source labels, for **100% accuracy and macro F1 of 1.00**. A rule using only the original pixel count also matched all 15 labels. With one capture session per class, this test gives limited evidence about performance on new bananas, cameras or backgrounds.

## Results

| Source condition | Photos | Classifier correct on original | App correct | App wrong | App declined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apparently fresh | 5 | 5 | 5 | 0 | 0 |
| Visible spoilage | 10 | 10 | 8 | 0 | 2 |
| Total | 15 | 15 | 13 | 0 | 2 |

The original-image confusion matrix is **[[5, 0], [0, 10]]**. Rows are the source labels and columns are the predictions, with apparently fresh first. Classifier recall was 5/5 for fresh and 10/10 for spoiled. Of the 10 spoiled photos, **zero received a fresh prediction**. The app returned eight spoiled predictions and two retake requests. Among the 13 photos with an app prediction, accuracy was 13/13 and macro F1 was 1.00. The end-to-end correct-return rate includes all 15 uploads.

## Failures and unsupported inputs

The two misses were `RottenBanana (115).jpg` and `RottenBanana (116).jpg` in the Mendeley original RottenBanana folder. Both show a dark, upright banana against a pale background. The second is more tightly framed. YOLO returned `no_produce_detected` for both, so the app withheld condition probabilities. In the same session, `RottenBanana (117).jpg` shows a banana side-on with dark patches, and the app returned visible spoilage. These observations do not establish the cause of either miss. There were zero unsupported-produce, multiple-object or mask-extraction failures in the 15-photo test. The dataset has no reference masks for measuring segmentation accuracy.

A separate functional check used Abhijit Tembhekar's *Red Apple*. The detector identified an apple and the app returned `unsupported_produce` with no condition scores. This photo is outside the benchmark denominator. The app test submitted it alongside a held-out fresh success and a spoiled detection miss, then verified reset. Automated tests also exercise multiple objects, missing or mismatched masks, and malformed or oversized uploads. [Apple source and license](https://commons.wikimedia.org/wiki/File:Red_Apple.jpg)

## Protocol and timing

The evaluation used the Day 6 classifier checkpoint, its stored normalization and gray padding to 224 × 224, and the Day 7 YOLO11 Nano detector at confidence 0.25. For each original, we ran both the classifier alone and the same detector-plus-classifier function used by Streamlit. The split was selected on Day 3, the classifier on Day 6 validation. Each test original matched its reviewed SHA-256 digest. The split checker confirmed separation by photo digest and capture group. The test photos also had zero path overlap with the Day 4 detector review panel or Day 6 validation outputs. The two test sessions may still contain repeated views of the same physical banana. [Split and curation](day3.md) · [Model selection](day5_day6.md)

The resolution check repeated the Day 6 procedure. A one-split decision tree fitted on the 129 training photos' original pixel counts learned a cutoff of 2,924,533 pixels. Its 15/15 test result shows how predictive capture conditions can be. The neural network received image pixels after preprocessing. This experiment cannot identify which visual features it used.

| Device on this laptop | Classifier median / 95th percentile | Full pipeline median / 95th percentile |
| --- | ---: | ---: |
| RTX 4060 Laptop GPU | 91.9 / 140.3 ms | 126.1 / 240.0 ms |
| CPU | 105.7 / 178.4 ms | 208.9 / 380.7 ms |

Both stages were warmed before measurement. Each value summarizes 15 single-photo calls on the indicated device. Classifier timing includes preprocessing, inference and retrieval of CPU probabilities. Pipeline timing covers detection, mask extraction when available, and classification on accepted views. The clocks exclude file I/O, JPEG decoding, model load and UI rendering. Timing depends on image size and machine load. CPU and GPU agreed on every condition decision and status. Their maximum absolute difference was 0.00000168 for condition probabilities and 0.00108 for detector confidence.

## Figures and handoff

- Frozen ConvNeXt V2 Atto predictions for 15 held-out original banana photos from two capture groups. Rows give source condition and columns give predicted condition. [Classifier confusion matrix (vector PDF)](../results/day8/classifier_confusion.pdf)
- Single-view FreshView outcomes on the same 15 photos. Two of ten visibly spoiled photos received a retake request after the detector failed to identify produce. [App outcomes by condition (vector PDF)](../results/day8/pipeline_outcomes.pdf)
- [Per-photo prediction CSV](../results/day8/predictions.csv). One row per test original. Class IDs follow the Day 6 order, with 0 for apparently fresh and 1 for visible spoilage. Join on `sha256` for the same photo. Preserve empty pipeline scores and the corresponding reason when a view is declined.
- [Machine-readable summary](../results/day8/summary.json). Includes denominators, confusion matrices, class-specific errors, timing and model fingerprints.

For Team Member 2, these are the **single-view banana baseline** results. A paired multiview comparison requires verified photos of the same physical items, a common label definition and the same evaluation population for each system. TR-6 demonstration sessions and the separate apple manifest each have a different population. Report those results separately if using them.

## Reproduce

From the repository root, activate the project environment. The Day 3 manifests are tracked. The Mendeley originals and the exact Day 6 checkpoint are required locally. The evaluation also needs the existing YOLO weights. [Dataset setup](day3.md) · [Checkpoint setup](day5_day6.md#use-the-saved-model)

```bash
python -m pytest -q
python -m pip check
OMP_NUM_THREADS=4 python scripts/evaluate_holdout.py --device cuda
OMP_NUM_THREADS=4 python scripts/evaluate_holdout.py --device cpu --output results/smoke/day8/cpu
```

The default output folder is `results/day8/`. On CPU-only machines, use the last command for an independent run. The evaluation reads the frozen checkpoint and scores the reviewed test split. It also reads training photo dimensions for the resolution comparison. Re-running the timing measurements can change their numerical values.

On November 30, 2026, all 50 tests passed on the data-model branch and in a trial merge with teammate commit `0f49dc2`. A second GPU run reproduced every per-photo score and status. The Day 7 regression check on CPU and GPU also reproduced the same 36 validation outcomes and the same acceptance counts on 57 TR-6 demo views.
