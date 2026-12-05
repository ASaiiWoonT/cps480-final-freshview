# FreshView release verification

Tested December 5, 2026, on Linux with Python 3.12.14. The reference GPU was an NVIDIA GeForce RTX 4060 Laptop GPU running PyTorch 2.14.1 with CUDA 12.6. The CPU installation used PyTorch 2.14.1+cpu in a new environment and passed the dependency check. The Windows instructions are supplied for teammates. This verification used Linux.

## Running the application

The 71 automated tests cover image decoding, file and pixel limits, mask and condition outputs, model-loading errors and retry, multiple uploads, fusion thresholds, dataset handling and release comparisons. The suite passed in the project environment and from an exported copy of the staged source in the new CPU environment. The command-line demo returned uncertain for three Kinnaur apple orientations and visible spoilage for the eggplant.

Chromium uploaded actual files into Streamlit and exercised the 16 browser cases below. Fifteen met their expected outcome. The orange example reproduced a model error. No browser JavaScript errors occurred.

| Cases | Browser observation |
| --- | --- |
| T01–T03 | A single Kinnaur apple used panel 4 of 9 and returned apparently fresh. The eggplant returned visible spoilage. Two banana photos returned apparently fresh. |
| T04–T06 | Three apple orientations returned uncertain. A declined banana view requested a replacement. An apple and eggplant produced individual crops and a message to use the same item. |
| T07, T08, T10 | Four photos disabled assessment. Reset cleared the previews, files and decision. A damaged JPEG produced a readable upload error. |
| T09 | A source-labeled spoiled orange was identified as an orange and called apparently fresh. |
| F01–F06 | Bitter melon, cucumber and papaya returned apparently fresh. Orange, pineapple and tomato returned visible spoilage on the selected examples. |

See the [three-view apple screenshot](../results/multiview/browser/kinnaur-uncertain.png) and the [cucumber screenshot](../results/multiview/browser/cucumber.png) captured during the CPU browser run.

## Reproduction results

| Check | Observed result |
| --- | --- |
| Nine-food benchmark | GPU returned 516 correct, 15 wrong, seven uncertain and 44 retakes on 582 photos. CPU returned 517 correct and 43 retakes. A fresh tomato accounted for the difference. [Per-photo GPU results](../results/mixed_produce/predictions.csv) · [CPU comparison](../results/mixed_produce/cpu_comparison.json) |
| Paired multiview study | All 57 prefixes were rerun on 19 ordered banana sessions. Three-view selective fusion yielded 13 correct, one wrong, two uncertain and three retakes. These are descriptive session counts. [Comparison](../results/multiview/system_comparison.csv) |
| Banana baseline | The classifier alone matched 15 of 15 source labels. The detector-plus-classifier returned 13 correct and two retakes. Image area alone also matched all 15 in this small split. [Baseline](../results/day8/summary.json) |
| Unsupported foods | On 16 fixed COCO128 broccoli and carrot crops, the GPU pipeline declined 15. One broccoli crop was labeled orange with visible spoilage. [Crop outcomes](../results/mixed_produce/out_of_scope.csv) |
| Training | Regenerated the three split manifests from raw data and compared their file hashes. All matched. Retrained the three classifiers in isolation and compared all 140 saved tensors in each against its released checkpoint. Every tensor matched. [Training source counts](../results/mixed_produce/training_sources.csv) |
| Data access and apple preparation | Checked the three configured online archive inventories and verified local source files against the download receipts. Downloaded the publisher's version 2 apple ZIP, verified its SHA-256, extracted it and reproduced all 3,231 manifest records across 359 capture-day identifiers. The original filename for one view uses a hyphen. [Apple manifest](../data/manifests/multiview_manifest.csv) |
| Optional cutout experiment | In its own environment, rembg 2.0.67 produced a 512 × 512 RGBA eggplant PNG containing both transparent and opaque pixels. |
| Paper and package | The five-page IEEE paper has 19 cited bibliography entries. The editable project builds from main.tex. The course archive contains the paper, editable ZIP, code, four inference weights, recorded walkthrough, 582 evaluation photos, 57 session photos and file checksums. |

All 15 wrong labels in the nine-food GPU benchmark were false-fresh outcomes, including seven of the 21 source-labeled spoiled oranges. The results describe visible appearance on these data. Independent multiview accuracy across the nine foods is still an open question. [Final paper](../paper/final_report.pdf) · [Reproduction commands](../START_HERE.md)
