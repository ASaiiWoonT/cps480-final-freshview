"""Run the same combined assessment as the app and print machine-readable output."""
import argparse
from contextlib import ExitStack, redirect_stdout
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app_pipeline import run_multiview_pipeline
from src.pipeline import ModelLoadError, load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="*", help="One to three photos of the same fruit or vegetable")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    images = args.images or sorted((Path(__file__).parent / "examples/kinnaur").glob("*.jpg"))
    if not 1 <= len(images) <= 3:
        parser.error("Supply one to three photo paths or use the samples in the submission ZIP.")
    # Third-party first-run notices belong on stderr; stdout is the JSON artifact.
    with redirect_stdout(sys.stderr), ExitStack() as stack:
        try:
            files = [stack.enter_context(path.open("rb")) for path in images]
        except OSError as error:
            parser.error(f"Cannot open photo {error.filename}: {error.strerror}")
        try:
            models = load_models(args.device)
        except ModelLoadError as error:
            parser.exit(1, f"{error}\n")
        result = run_multiview_pipeline(files, models=models)
    output = {k: v for k, v in result.items() if k != "per_view"}
    output["views"] = [
        {"filename": Path(v["filename"]).name, "status": v["status"], "probabilities": v["probs"],
         "produce_type": v.get("produce_type"), "source_panel": v.get("source_panel"), "error": v.get("error")} for v in result["per_view"]
    ]
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
