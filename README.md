# FreshView

Multiview produce identification, segmentation, and visible-condition assessment for CPS480.

The prepared group submission contains an IEEE-format provisional report, a recorded browser demonstration, real example inputs, source code, trained weights and evaluation outputs. For setup, use the [submission guide](START_HERE.md). The combined screen uses the teammates’ fusion and disagreement logic after every submitted view has passed detection.

## Team Member 2: start here

Repository: [ASaiiWoonT/cps480-final-freshview](https://github.com/ASaiiWoonT/cps480-final-freshview).

Follow the [Team Member 2 onboarding guide](docs/team_member_2_onboarding.md) for access, cloning, Windows/macOS/Linux installation, verification, and your first contribution. A GPU is not required for app development. Use [CONTRIBUTING.md](CONTRIBUTING.md) for branches, updates and pull requests.

Clone the existing repository; do not create a second repository or run `git init`:

```bash
git clone https://github.com/ASaiiWoonT/cps480-final-freshview.git
cd cps480-final-freshview
```

## Day 2: datasets and inspection

Banana data has been acquired and inspected locally: 400 original Mendeley images and 323 classified TR-6 RGB images. Source files are excluded from Git. After installing dependencies and activating `.venv`, teammates can reproduce the same subsets:

```bash
python scripts/download_dataset.py all
python scripts/inspect_dataset.py
python scripts/inspect_multiview.py
python scripts/check_detection_samples.py --device auto
```

See [the Day 2 workflow](docs/day2_workflow.md), [findings and decisions](docs/day2_report.md), and [dataset sources/licenses](docs/dataset_sources.md). Day 3 used these findings to prepare a grouped split for Mendeley and separate multiview demonstrations for TR-6.

## Day 4 detection and segmentation

See the [Day 4 guide](docs/day4.md) for the one-photo command, teammate API, and reviewed crop examples by sample number.

## Application status

FreshView assesses visible condition for apples, bananas, bitter melons, cucumbers, eggplants, oranges, papayas, pineapples, and tomatoes. The broad classifier was fine-tuned on two labeled datasets. Its [training audit](results/mixed_produce/training_sources.csv) records each food, condition and source. The [submission guide](START_HERE.md) links the end-to-end results.

Upload 1–3 JPEG or PNG photos of the same supported item and click **Assess visible condition**. Each accepted view shows its crop, condition scores and processing time. A declined view shows a reason and a prompt for another photo. **New assessment** clears all views and results.

The integrated branch includes the trained condition checkpoints. Run the example with `python demo/run_demo.py --device cpu`. The [Day 7 guide](docs/day7.md) covers the integration tests and the handoff to the multiview branch.

The model predicts the labels `apparently_fresh` (0) and `visible_spoilage` (1). These describe visible appearance only. Food safety and shelf life are outside the project scope.

## Days 5–6 banana classifier

On the two validation capture sessions the classifier got 36/36 labels correct. The complete pipeline returned 27 predictions, all correct, and declined nine spoiled examples. Image resolution alone predicted 35/36 labels. Use the [training, evaluation and checkpoint guide](docs/day5_day6.md) to reproduce these checks or load the model on another computer.

## Day 8 held-out results

The frozen classifier matched all 15 held-out banana labels. The app returned 13 correct assessments and declined two visibly spoiled photos. Original image size alone also separated all 15 labels across the two capture sessions. The [Day 8 report](docs/day8.md) includes CPU/GPU timings, error examples, the prediction CSV, and two paper figures.

## Start on this laptop

Open a terminal and run:

```bash
cd "/home/sai-woon-tip/Documents/CPS480 Final Project FreshView"
source .venv/bin/activate
python -m streamlit run app/streamlit_app.py
```

Open http://localhost:8501. Stop with Ctrl+C. Activate the environment again in each new terminal. In VS Code, select `.venv/bin/python` using **Python: Select Interpreter**.

The project uses Python 3.12 in `.venv`; the system Python is unchanged. See `docs/day1_verification.md` for actual machine details and test results.

## Re-create the environment on another machine

Install Python 3.12 first. Run these commands from the project folder, substituting your Python 3.12 command if needed:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Select **one** PyTorch installation for your hardware:

```bash
# NVIDIA / Linux: the combination verified on this laptop
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126

# CPU-only alternative (Linux/Windows)
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the other dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
python scripts/check_environment.py
```

Windows activation: `.venv\Scripts\activate`. For macOS or other GPU platforms, use the [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/) for the matching `torch`/`torchvision` pair. A standalone CUDA toolkit is not needed for the prebuilt PyTorch wheels used here.

`requirements.txt` records direct dependencies. `requirements-lock.txt` records the full tested Linux/Python 3.12/CUDA 12.6 environment, including GPU-specific dependencies. To reproduce that same environment use `python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126`; do not use that machine-specific lock unchanged on CPU-only or macOS machines.

## Verify the setup

```bash
python -m pip check
python scripts/check_environment.py --require-cuda
python scripts/test_yolo.py --device cuda
python scripts/test_classifier.py --device cuda
python scripts/test_yolo.py --device cpu
python scripts/test_classifier.py --device cpu
python -m pytest -q
```

On a CPU-only machine omit `--require-cuda` and the CUDA commands. A fresh Git clone downloads YOLO on first use. Training and the pretrained backbone smoke test also need the public backbone weights. YOLO weights go into `models/`; Hugging Face and PyTorch caches default to `.cache/` inside this project. Existing cache environment overrides are respected. `--no-pretrained` runs an offline ConvNeXt architecture check, without verifying pretrained weights.

YOLO's default smoke input is a blank synthetic image: it verifies execution, not produce recognition or mask quality. To test a permitted real photo:

```bash
python scripts/test_yolo.py --image data/raw/test_produce.jpg
```

Inspect annotated output in `results/smoke/yolo*`. The confidence threshold of 0.25 is provisional. The submission ZIP includes attributed demonstration photos and the held-out test images.

## Layout and team handoff

| Path | Purpose |
| --- | --- |
| `app/` | Streamlit uploads, previews and per-view assessments |
| `src/` | Image handling, shared configuration, runtime helpers, pipeline interface and future module placeholders |
| `scripts/` | Environment checks, dataset preparation, training and validation |
| `configs/` | Class mapping and provisional experiment settings |
| `data/raw/`, `data/processed/` | Local datasets, excluded from Git |
| `data/manifests/` | Trackable dataset metadata and split records |
| `models/` | Three course-trained condition checkpoints and the locally downloaded YOLO detector |
| `results/` | Evaluation outputs; temporary smoke results excluded |
| `tests/` | Offline image handling, dataset, detector, classifier handoff and app startup checks |
| `docs/` | Interface agreement, dataset worksheet and verification record |
| `notebooks/`, `paper/` | Exploration and paper materials |

The app loads the detector and classifiers once per session with `src.pipeline.load_models` and calls `analyze_image` for each view. The [interface contract](docs/interface_contract.md) describes the return values. The combined workflow uses mean probabilities and provisional disagreement thresholds. See the submission guide for three reproducible outcomes.

## GitHub collaboration

The Day 1 setup is on the shared GitHub repository. Both teammates should clone it and create their own environment. Team Member 1 handles data and models; Team Member 2 handles multiview, uncertainty and the application. Coordinate changes to shared configuration and the [interface contract](docs/interface_contract.md).

Keep `main` usable and propose changes through feature branches and pull requests as described in [CONTRIBUTING.md](CONTRIBUTING.md). This is the team's proposed workflow; repository protection settings have not been configured by this setup.

Do not upload `.venv/`, `.cache/`, bulk datasets, additional model weights, credentials or temporary smoke results. Git applies `.gitignore` when selecting new files; GitHub's browser uploader does not apply your local ignore rules. Empty project folders are represented by `.gitkeep` files.

## Day 3 prepared data

Run `python scripts/prepare_dataset.py` after downloading the data. The [Day 3 guide](docs/day3.md) documents the reviewed split, the 19 multiview demo sets and their limitations.

## Model references

- [YOLO11 model documentation](https://docs.ultralytics.com/models/yolo11/)
- [ConvNeXt V2 Atto model card](https://huggingface.co/timm/convnextv2_atto.fcmae_ft_in1k)
- [PyTorch installation combinations](https://pytorch.org/get-started/previous-versions/)

Record and review upstream model and dataset license requirements before redistribution; no project license is selected by this starter.
