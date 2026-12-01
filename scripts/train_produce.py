"""Train produce identity and condition on fixed training and validation partitions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from scripts import prepare_apple_orange, prepare_agrifresh
from scripts.train import ProduceImages
from src.classifier import APPLE_ORANGE_CHECKPOINT, APPLE_ORANGE_LABELS, MIXED_CHECKPOINT, MIXED_LABELS, build_model
from src.config import ROOT, load_config
from src.dataset_inspection import file_sha256, write_csv
from src.runtime import select_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("scope", choices=["apple-orange", "mixed"])
    args = parser.parse_args()
    device = select_device(args.device)
    if args.scope == "mixed":
        manifest, report = prepare_agrifresh.MANIFEST, ROOT / "results/mixed_produce"
        checkpoint, labels = MIXED_CHECKPOINT, MIXED_LABELS
    else:
        manifest, report = prepare_apple_orange.MANIFEST, prepare_apple_orange.REPORT
        checkpoint, labels = APPLE_ORANGE_CHECKPOINT, APPLE_ORANGE_LABELS
    n_classes = len(labels)
    cfg = load_config()
    spec = cfg["training"]
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    def examples(split):
        return [r for r in rows if r["split"] == split and r["processed_path"]]
    train, val = examples("train"), examples("validation")
    seed = cfg["seed"]
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(True, n_classes).to(device)
    model.requires_grad_(False)
    model.stages[-1].requires_grad_(True)
    model.head.requires_grad_(True)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=spec["learning_rate"])
    settings = dict(image_size=cfg["classifier"]["image_size"], mean=list(model.pretrained_cfg["mean"]),
                    std=list(model.pretrained_cfg["std"]))
    train_batches = DataLoader(ProduceImages(train, settings, True), batch_size=spec["batch_size"],
                               shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_batches = DataLoader(ProduceImages(val, settings), batch_size=spec["batch_size"])
    counts = Counter(int(r["class_id"]) for r in train)
    if len(counts) != n_classes or len({r["class_id"] for r in val}) != n_classes:
        raise ValueError("Every class needs training and validation examples")
    weight = torch.tensor([len(train)/(n_classes*counts[i]) for i in range(n_classes)], device=device)
    best = (-1., float("-inf"))
    history = []
    manifest_hash = file_sha256(manifest)
    candidate = checkpoint.with_suffix(".tmp")
    for epoch in range(1, spec["epochs"] + 1):
        model.eval()
        model.stages[-1].train()
        model.head.train()
        for inputs, targets in train_batches:
            opt.zero_grad(set_to_none=True)
            logits = model(inputs.to(device))
            torch.nn.functional.cross_entropy(logits, targets.to(device), weight=weight).backward()
            opt.step()
        model.eval()
        truth, pred, loss = [], [], 0.
        with torch.inference_mode():
            for inputs, targets in val_batches:
                logits = model(inputs.to(device))
                loss += torch.nn.functional.cross_entropy(logits, targets.to(device), reduction="sum").item()
                truth.extend(targets.tolist())
                pred.extend(logits.argmax(1).cpu().tolist())
        score = float(f1_score(truth, pred, labels=range(n_classes), average="macro", zero_division=0))
        record = dict(epoch=epoch, validation_macro_f1=score, validation_loss=loss/len(truth))
        history.append(record)
        print(record, flush=True)
        if (score, -record["validation_loss"]) > best:
            best = (score, -record["validation_loss"])
            selected = record
            torch.save(dict(format_version=1, architecture=cfg["classifier"]["architecture"],
                            labels=labels, preprocessing=settings, manifest_sha256=manifest_hash,
                            selected=selected, state_dict=model.state_dict()), candidate)
    candidate.replace(checkpoint)
    write_csv(report / "training_history.csv", list(history[0]), history)
    summary = dict(selected=selected, training_counts=counts, manifest_sha256=manifest_hash,
                   checkpoint_sha256=file_sha256(checkpoint), seed=seed)
    unit = "images" if args.scope == "mixed" else "crops"
    summary[f"train_{unit}"] = len(train)
    summary[f"validation_{unit}"] = len(val)
    (report / "training.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
