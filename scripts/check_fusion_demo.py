"""Exercise the three methods on the ordered TR-6 demo sessions (descriptive only)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.app_pipeline import combine_results
from src.config import ROOT
from src.dataset_inspection import write_csv
from src.images import read_image
from src.pipeline import analyze_image, load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/day10/demo_sessions.csv")
    args = parser.parse_args()
    detector, classifier = load_models(args.device)
    groups = defaultdict(list)
    with (ROOT / "data/manifests/day3_demo_views.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["session"]].append(row)
    records = []
    for session, group in groups.items():
        group.sort(key=lambda row: int(row["view_order"]))
        names, results = [], []
        for row in group:
            path = ROOT / row["image_path"]
            with path.open("rb") as stream:
                image = read_image(stream)
            results.append(analyze_image(image, detector=detector, classifier=classifier))
            names.append(path.name)
            combined = combine_results(names, results)
            record = dict(session=session, n_views=len(results), source_label=row["source_label"],
                          view_statuses="|".join(r["status"] for r in results),
                          status=combined["status"], mean_label="", uncertainty_decision="",
                          mean_spoilage="", disagreement="")
            if combined["status"] == "ok":
                record.update(mean_label=combined["fused"]["final_label"],
                              uncertainty_decision=combined["assessment"]["decision"],
                              mean_spoilage=combined["fused"]["fused"]["visible_spoilage"],
                              disagreement=combined["assessment"]["disagreement"])
            records.append(record)
    write_csv(args.output, list(records[0]), records)
    print(f"{len(groups)} sessions and {len(records)} prefix results written to {args.output}")


if __name__ == "__main__":
    main()
