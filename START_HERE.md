# FreshView experiments and submission

**Sai Woon Tip and Alan Torres · CPS 480 · Fall 2026**

Read the [final report](paper/final_report.pdf) for the methods, comparisons, limitations and contributions. The [technical briefing](paper/technical_briefing.pdf) is the earlier project overview. The [recorded walkthrough](demo/walkthrough.mp4) and the [example outputs](demo/outputs) accompany the runnable app. Install Python dependencies using the [README](README.md).

## Reproduce the reported results

The final course ZIP supplies all 582 held-out photos and the 57 ordered TR-6 photos. Extract it and open a terminal in its FreshView directory. The demo, tests and experiments below run offline after installing the dependencies. Git alone supplies the models, example photos, published outputs and manifests. The full image collections stay outside Git.

```bash
python -m pytest -q
python scripts/audit_training.py
python scripts/validate_manifest_splits.py
python scripts/evaluate_produce.py --device cpu --output results/smoke/nine-food
python scripts/evaluate_holdout.py --device cpu --output results/smoke/banana
python scripts/check_fusion_demo.py --device cpu --output results/smoke/sessions.csv
python scripts/evaluate_systems.py --input results/smoke/sessions.csv --output results/smoke/comparison.csv
python scripts/plot_results_by_view_count.py --input results/smoke/comparison.csv --output results/smoke/comparison.pdf
```

The [per-photo GPU predictions](results/mixed_produce/predictions.csv) contain 516 correct, 15 wrong, 7 uncertain and 44 retakes. The [CPU comparison](results/mixed_produce/cpu_comparison.json) records one additional correct tomato. The [TR-6 session rows](results/day10/demo_sessions.csv) and [matched comparison](results/multiview/system_comparison.csv) include every session for all policies. On 19 sessions the first-view policy issued 16 correct and three wrong labels. The three-view selective policy issued 13 correct and one wrong label, with two uncertain and three retakes.

For the separate 16-crop check on unsupported foods, download [the COCO128 archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip) and run `python scripts/check_open_set.py --archive "/path/to/coco128.zip" --device cuda`. The crop identities and [GPU outcomes](results/mixed_produce/out_of_scope.csv) are recorded for comparison.

## Reproduce training from Git

Use a separate working copy for training. These commands regenerate partitions, processed inputs, reports and checkpoints. Internet is required to acquire the training sources and the ImageNet backbone on a new machine. Training uses Sultana's fruits and AgriFreshNET. The TR-6 and Kinnaur sources are for demonstrations.

```bash
python scripts/download_dataset.py mendeley_banana
python scripts/download_dataset.py mendeley_apple_orange
python scripts/prepare_dataset.py
python scripts/prepare_apple_orange.py --device cuda
python scripts/prepare_agrifresh.py
python scripts/train.py --device cuda
python scripts/train_produce.py apple-orange --device cuda
python scripts/train_produce.py mixed --device cuda
python scripts/audit_training.py
```

CPU training is available with `--device cpu`. The released specialist crop manifest was prepared with CUDA. The training audit checks each model against its own recorded split and checkpoint. To reproduce all 19 TR-6 sessions from Git, use `python scripts/download_dataset.py tr6_banana`. When a publisher blocks range downloads, pass the original versioned ZIP as `--archive "/path/to/TR-6.zip"` on that same command. It verifies the publisher checksum before extracting. The final ZIP contains the demo-session inputs already.

For Alan's optional apple inventory, place the publisher's Ripeness Grading.zip beneath the dataset folder under `data/multiview-apples/raw/`, run `python setup_dataset.py`, then `python scripts/build_multiview_manifest.py`. The published apple manifest contains 3,231 views with capture-day proxies. Files 1, 4 and 7 of the example apple are already in [the demo](demo/examples/kinnaur). [Dataset and license information](NOTICES.md)

The optional background-removal experiment runs in a separate Python environment. Install `rembg[cpu]==2.0.67` there, then run `python src/preprocessing/background_removal.py demo/examples/spoiled_eggplant.jpg eggplant-cutout.png`. Its first run downloads the U²-Net weights. The app uses YOLO and GrabCut for extraction.

## Build the paper and packages

The [editable paper](paper/final_report.tex) uses IEEEtran and BibTeX. From the paper directory, run `tectonic final_report.tex`, or use pdfLaTeX, BibTeX and two more pdfLaTeX passes on the same document. The [paper sources](paper/sections) and [figures](paper/figures) travel with the bibliography. For Overleaf, import the generated FreshView_Overleaf.zip as a new project. Its entry file is main.tex.

From a Git checkout with the held-out images and TR-6 inputs prepared, run `python scripts/package_submission.py`. It writes the final course ZIP and the editable Overleaf ZIP under `submission/`. The course ZIP also includes the Overleaf ZIP under paper/, checksums and the images required to rerun the reported inference studies. Rebuild after staging any new release files so the package inventory includes them. [Verification record](docs/final_verification.md)
