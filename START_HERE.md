# FreshView group submission

**CPS480 · Sai Woon Tip and Alan Torres · December 1, 2026**

FreshView accepts one to three photos of the same item. It identifies the produce, shows its extracted image, and estimates visible spoilage. The app supports apple, banana, bitter melon, cucumber, eggplant, orange, papaya, pineapple, and tomato. Results vary by food and camera setup.

| Submission material | What it contains |
| --- | --- |
| [Provisional report](paper/provisional_report.pdf) | Methods, results for each food, limitations and named contributions |
| [Walkthrough](demo/walkthrough.mp4) | Examples from the running app |
| [Technical briefing](paper/technical_briefing.pdf) | Project scope, results and the multiview experiment |
| [Training audit](results/mixed_produce/training_sources.csv) | Training counts by checkpoint, dataset, food and condition |
| [Held-out results](results/mixed_produce/evaluation.json) | Correct decisions, errors, uncertainty and retakes per food |
| [Individual predictions](results/mixed_produce/predictions.csv) | An auditable row for each of 582 held-out photos |
| [Apple multiview example](demo/outputs/kinnaur.json) | Scores and exposure-panel coordinates for three orientations of one apple |
| [TR-6 multiview results](results/day10/demo_sessions.csv) | One-, two- and three-view results for 19 banana sessions |

## Results by food

The full app was evaluated on 582 photos from held-out acquisition dates or sessions. A correct result requires both the food identity and the visible-condition decision to match the source labels. This development benchmark was rerun after correcting a detector handoff.

| Food | Tested | Correct | Wrong | Uncertain | Retake |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple | 24 | 18 | 0 | 1 | 5 |
| Banana | 100 | 85 | 4 | 1 | 10 |
| Bitter melon | 66 | 61 | 3 | 1 | 1 |
| Cucumber | 54 | 50 | 0 | 0 | 4 |
| Eggplant | 45 | 44 | 0 | 0 | 1 |
| Orange | 47 | 33 | 7 | 2 | 5 |
| Papaya | 94 | 93 | 0 | 0 | 1 |
| Pineapple | 71 | 70 | 0 | 1 | 0 |
| Tomato | 81 | 62 | 1 | 1 | 17 |

CPU and GPU agreed on 581 of 582 photos. For one fresh tomato the GPU detector reported several objects and the CPU run returned a correct condition. The CPU total was 517 correct. Seven of 21 spoiled oranges received a fresh label on both devices. [CPU comparison](results/mixed_produce/cpu_comparison.json)

## Run the project

Extract the ZIP. Open a terminal in its FreshView folder. On Linux, the following commands create a CPU environment. On Windows use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. The [README](README.md) covers the NVIDIA installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo/run_demo.py --device cpu
python -m streamlit run app/streamlit_app.py
```

The default command runs three views of the same Kinnaur apple. For one view, run `python demo/run_demo.py --device cpu demo/examples/kinnaur/apple1_1.jpg`. This is the public image that returned `no_produce_detected` when treated as a single very wide photograph. Its nine exposure panels record one orientation. FreshView selects a natural-color panel before detection and records its position. The demo supplies three different orientations. The source assigns ripeness groups; this example checks the pipeline without assigning spoilage ground truth.

In Streamlit, upload one to three files, click **Assess visible condition**, and read the final decision below the per-photo scores. Use **New assessment** before changing items. The folders in `demo/samples/` contain three same-session banana sets. For a vegetable demo, upload `demo/examples/spoiled_eggplant.jpg`. The [saved outputs](demo/outputs) include that example and the apple exposure-strip test. Scores describe visible appearance. Food safety and remaining shelf life require other evidence.

## Reproduce the checks

The extracted ZIP includes all model weights and every test photo. After installing dependencies, these checks work offline. Allow several minutes for the full CPU evaluation.

```bash
python -m pytest -q
python scripts/audit_training.py
python scripts/validate_manifest_splits.py
python scripts/evaluate_produce.py --device cpu --output results/smoke/produce
python scripts/evaluate_holdout.py --device cpu --output results/smoke/banana_baseline
```

## Reproduce training

The mixed-food checkpoint uses RGB photos from Sultana et al. and AgriFreshNET. The apple/orange specialist uses masked crops from the Sultana training partition. The frozen Day 6 model is the banana specialist. Each has a separate validation-based selection record. The image backbone starts from ImageNet weights and the detector starts from COCO segmentation weights. TR-6 banana sessions and Gaikwad's apple strips are demonstration data. Attribution and version details appear in [NOTICES.md](NOTICES.md).

```bash
python scripts/download_dataset.py all
python scripts/prepare_dataset.py
python scripts/prepare_apple_orange.py --device cuda
python scripts/prepare_agrifresh.py
python scripts/train_produce.py apple-orange --device cuda
python scripts/train_produce.py mixed --device cuda
```

Training replaces the selected local checkpoint of the indicated model. Use a separate checkout when reproducing a training run. CPU training is available through `--device cpu`. The [banana baseline guide](docs/day5_day6.md) covers its original comparison. The [teammate guide](docs/team_member_2_onboarding.md) includes the Windows smoke test.
