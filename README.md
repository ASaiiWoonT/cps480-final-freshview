# FreshView

FreshView assesses the visible condition of one fruit or vegetable from one to three photographs. It identifies the food, displays the extracted object for every accepted view and combines condition scores across views. The app supports apple, banana, bitter melon, cucumber, eggplant, orange, papaya, pineapple and tomato.

[Final paper (PDF)](paper/final_report.pdf) · [Walkthrough (MP4)](demo/walkthrough.mp4) · [User guide](docs/app_user_guide.md) · [Experiments and reproduction](START_HERE.md)

## Run locally

Use Python 3.12. The repository includes three trained classifiers, the YOLO segmentation weights and real example inputs. A CPU is sufficient. Run these commands from the repository root.

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows Command Prompt**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

Install PyTorch for CPU on Windows or Linux, then the shared dependencies. On an NVIDIA machine using the tested CUDA 12.6 build, replace the CPU index suffix `/cpu` with `/cu126`. The lock file records the tested Linux CUDA environment.

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python demo/run_demo.py --device cpu
python -m streamlit run app/streamlit_app.py
```

The command-line demo runs three orientations of one Kinnaur apple and returns **uncertain**. For a single vegetable, run `python demo/run_demo.py --device cpu demo/examples/spoiled_eggplant.jpg`. In the browser, choose the photos, select **Assess visible condition**, and inspect the final decision below the individual crops. The [banana samples](demo/samples) demonstrate agreement, uncertainty and a retake.

## Project layout

| Directory | Contents |
| --- | --- |
| [app](app) and [src](src) | Streamlit interface, image decoding, recognition, extraction, classification, fusion and uncertainty |
| [configs](configs) and [models](models) | Food vocabulary, decision thresholds and four inference weight files |
| [scripts](scripts) and [tests](tests) | Dataset preparation, training, benchmark and packaging commands, and regression tests |
| [data/manifests](data/manifests) | Source identifiers, checksums and grouped partitions |
| [results/mixed_produce](results/mixed_produce) and [results/multiview](results/multiview) | Nine-food benchmark, training audit and matched-session policy comparison |
| [demo](demo) and [paper](paper) | Runnable examples, recorded walkthrough, final report and editable LaTeX |
| [docs](docs) | User guide, shared interface, and dated development records |

Run `python -m pytest -q` from the root after installation. The [reproduction guide](START_HERE.md) explains the differences between the small Git checkout and the complete offline evaluation package. [Third-party credits](NOTICES.md) describe image sources, model terms and the included Ultralytics source. [Contributing](CONTRIBUTING.md) covers branch review.
