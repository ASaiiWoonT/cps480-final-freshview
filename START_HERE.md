# FreshView group submission

**CPS480 · Sai Woon Tip and Alan Torres · December 1, 2026**

FreshView assesses visible banana condition from one to three photos of the same item. Start with the report for methods and individual contributions. The 25-second recording shows the running app with the three bundled examples.

| Open | Contents |
| --- | --- |
| [Provisional report](paper/provisional_report.pdf) | Data, finalized single-view methods, group integration, initial results, limitations, references and contributions |
| [Recorded demonstration](demo/walkthrough.mp4) | Three actual browser runs: accepted views, conflicting views, and a retake |
| [Technical briefing](paper/technical_briefing.pdf) | Five presentation slides with the pipeline, held-out outcomes and group contributions |
| [Held-out results](results/day8/predictions.csv) | Predictions, probabilities, latency and detection status for every test original |
| [Figures and evaluation](docs/day8.md) | Confusion matrix and full-app outcomes, with denominators and protocol |
| [Multiview outputs](results/day10/demo_sessions.csv) | Ordered one-, two- and three-view prefixes from 19 TR-6 demo sessions |

## Run the code

Extract the ZIP before launching the app. In the extracted FreshView folder, create a Python 3.12 environment. The commands below use the CPU build verified on Linux. Windows users can create it with `py -3.12 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1`. For macOS or NVIDIA setups, use the platform instructions in the [project README](README.md#re-create-the-environment-on-another-machine).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python demo/run_demo.py --device cpu
python -m streamlit run app/streamlit_app.py
```

Once dependencies are installed, the supplied models, demos and held-out evaluation run locally. Open the address printed by Streamlit. Upload all three JPGs from one folder below in ascending filename order, select **Assess visible condition**, and scroll to **Combined assessment**. Select **New assessment** between sets.

| Folder under `demo/samples/` | Expected behavior | What to point out |
| --- | --- | --- |
| `accepted/` | Apparently fresh | Three accepted masks and a low mean spoilage score |
| `uncertain/` | Uncertain | The mean spoilage score is about 0.123, but the spread between views exceeds 0.30 |
| `retake/` | Request a replacement view | The third detection fails. Successful per-view results remain visible. |

The three JSON outputs and screenshots in [demo/outputs](demo/outputs) provide an offline reference. To supply your own inputs at the terminal, append one to three individual filenames to `python demo/run_demo.py --device cpu`. The example images come from capture sessions. Repeated sessions may show the same physical banana.

## Verify the results

```bash
python -m pytest -q
python scripts/validate_manifest_splits.py
python scripts/evaluate_holdout.py --device cpu --output results/smoke/reproduced
```

The original Day 8 files are preserved in `results/day8/`. The expected full-app result is 13 correct decisions and two declined spoiled photos out of 15. For the known-banana classifier, it is 15/15 and macro F1 of 1.00. Original pixel count also separated all 15 labels. The evaluation checks model, manifest and test-photo hashes. Replication uses the original-pixel dimensions in the published training inventory for the resolution comparison. Timing depends on hardware.

For full retraining or all 57 TR-6 views, follow the linked [dataset](docs/day3.md) and [training](docs/day5_day6.md) instructions. Then run `python scripts/check_fusion_demo.py`. The ZIP includes nine TR-6 demonstration photos and all 15 Mendeley test originals. The optional apple inventory and background-removal experiments are documented in the report. The runnable classifier supports bananas.

## Contributors and files

Sai Woon Tip developed the banana data and vision-model branch. Alan Torres developed the apple manifest, background-removal experiment, fusion and uncertainty branch. The combined app keeps per-view results and the group decision. The report details both members’ work. Editable LaTeX sources, the bibliography and both rendered PDFs are in `paper/`. Run Tectonic on either `.tex` source to rebuild it. Third-party credits, modifications and license references appear in [NOTICES.md](NOTICES.md).

The optional background-removal script can be tried in a separate environment with `rembg[cpu]==2.0.67`. Pass an input photo and an output PNG to `python src/preprocessing/background_removal.py`. First use downloads its separate model. The main app has no dependency on this experiment.
