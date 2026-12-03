"""Compare frozen-backbone and last-stage fine-tuning on the Day 3 validation split."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.classifier import DEFAULT_CHECKPOINT, build_model, class_names, image_tensor
from src.config import ROOT, load_config
from src.dataset_inspection import file_sha256, write_csv
from src.runtime import select_device

MANIFEST = ROOT / "data/manifests/day3_splits.csv"
REPORT = ROOT / "results/day6"


def split_rows():
    with MANIFEST.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    groups = {}
    names = class_names()
    for row in rows:
        split, group = row["split"], row["capture_group"]
        if split not in {"train", "validation", "test"} or not group or row["decision"] != "include":
            raise ValueError(f"Invalid split assignment: {row['image_path']}")
        if row["sha256"] in seen or groups.setdefault(group, split) != split:
            raise ValueError(f"Duplicate photo or overlapping capture group: {row['image_path']}")
        label = row["condition_label"]
        if label not in names or names.index(label) != int(row["class_id"]):
            raise ValueError(f"Inconsistent condition label: {row['image_path']}")
        seen.add(row["sha256"])
    return rows


class ProduceImages(Dataset):
    def __init__(self, rows, settings, training=False):
        self.rows, self.settings, self.training = rows, settings, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["processed_path"]) as image:
            tensor = image_tensor(image, self.settings)
        if self.training and torch.rand(()).item() < 0.5:
            tensor = tensor.flip([-1])
        return tensor, int(row["class_id"])


@torch.inference_mode()
def validation(model, loader, device):
    model.eval()
    truth, preds, loss = [], [], 0.
    for x, y in loader:
        logits = model(x.to(device))
        loss += torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
        truth.extend(y.tolist())
        preds.extend(logits.argmax(1).cpu().tolist())
    score = f1_score(truth, preds, labels=[0, 1], average="macro", zero_division=0)
    return float(score), loss / len(truth), float(accuracy_score(truth, preds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()
    device = select_device(args.device)
    cfg = load_config()
    seed = cfg["seed"]
    spec = cfg["training"]
    rows = split_rows()
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    history, best, selected = [], (-1., float("-inf")), None
    REPORT.mkdir(parents=True, exist_ok=True)
    DEFAULT_CHECKPOINT.parent.mkdir(exist_ok=True)
    manifest_hash = file_sha256(MANIFEST)
    counts = Counter(int(r["class_id"]) for r in train)
    if set(counts) != {0, 1} or not val:
        raise ValueError("Training requires examples of both classes and a validation split")
    weights = torch.tensor([len(train) / (2 * counts[i]) for i in range(2)], device=device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with TemporaryDirectory(dir=DEFAULT_CHECKPOINT.parent) as temp_dir:
        candidate = Path(temp_dir) / "candidate.pt"
        for variant in ["head_only", "last_stage"]:
            random.seed(seed)
            torch.manual_seed(seed)
            model = build_model(cfg["classifier"]["pretrained"]).to(device)
            settings = dict(image_size=cfg["classifier"]["image_size"],
                            mean=list(model.pretrained_cfg["mean"]), std=list(model.pretrained_cfg["std"]))
            model.requires_grad_(False)
            model.head.requires_grad_(True)
            if variant == "last_stage":
                model.stages[-1].requires_grad_(True)
            optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                          lr=spec["learning_rate"], weight_decay=0.01)
            batches = DataLoader(ProduceImages(train, settings, True), batch_size=spec["batch_size"],
                                 shuffle=True, generator=torch.Generator().manual_seed(seed))
            validation_batches = DataLoader(ProduceImages(val, settings), batch_size=spec["batch_size"])
            for epoch in range(1, spec["epochs"] + 1):
                model.eval()
                model.head.train()
                if variant == "last_stage":
                    model.stages[-1].train()
                total_loss = 0.0
                correct = 0
                for x, y in batches:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x.to(device))
                    targets = y.to(device)
                    loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
                    loss.backward()
                    optimizer.step()
                    total_loss += len(y) * loss.item()
                    correct += int((logits.detach().argmax(1) == targets).sum().item())
                score, val_loss, val_accuracy = validation(model, validation_batches, device)
                record = dict(variant=variant, epoch=epoch, train_loss=total_loss / len(train),
                              train_accuracy=correct / len(train), validation_accuracy=val_accuracy,
                              validation_macro_f1=score, validation_loss=val_loss)
                history.append(record)
                print(variant, epoch, round(score, 4), round(val_loss, 4), flush=True)
                if (score, -val_loss) > best:
                    best, selected = (score, -val_loss), record
                    payload = dict(format_version=1, architecture=cfg["classifier"]["architecture"],
                                   labels=class_names(), preprocessing=settings, manifest_sha256=manifest_hash,
                                   selected=record, state_dict=model.state_dict())
                    torch.save(payload, candidate)
        candidate.replace(DEFAULT_CHECKPOINT)
    write_csv(REPORT / "training_history.csv", list(history[0]), history)
    summary = dict(selected=selected, seed=seed, device=device, train_images=len(train),
                   validation_images=len(val), manifest_sha256=manifest_hash,
                   checkpoint_sha256=file_sha256(DEFAULT_CHECKPOINT),
                   settings=spec)
    (REPORT / "training.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
