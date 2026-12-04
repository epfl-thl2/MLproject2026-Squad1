"""Trains an image classifier on data/dataset/index.csv (from build_dataset.py).

Input: one screenshot. Output: HARD_LEFT / LEFT / STRAIGHT / RIGHT / HARD_RIGHT.
Frames of the same race are strongly correlated, so validation always holds out
whole races (--val-races) or whole tracks (--val-tracks, the harder test).

py python/train.py                                    # resnet18, ImageNet weights, 20% of races held out
py python/train.py --val-tracks luigi_raceway         # how well does it do on a track it never saw?
py python/train.py --arch small --epochs 3            # quick CPU check
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["HARD_LEFT", "LEFT", "STRAIGHT", "RIGHT", "HARD_RIGHT"]
MIRROR = [4, 3, 2, 1, 0]   # class index after a horizontal flip
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_image(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize(size, Image.BILINEAR), np.float32) / 255


def to_tensor(a):
    a = (a - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


class Frames(Dataset):
    def __init__(self, df, size, train, flip):
        self.paths = df["image"].tolist()
        self.y = df["label"].map(CLASSES.index).to_numpy()
        self.size, self.train, self.flip = size, train, flip

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = load_image(self.paths[i], self.size)
        y = int(self.y[i])
        if self.train:
            # brightness/contrast jitter; mirroring the screen turns a left into a right
            a = np.clip((a - 0.5) * np.random.uniform(0.8, 1.2) + 0.5 + np.random.uniform(-0.1, 0.1), 0, 1)
            if self.flip and np.random.rand() < 0.5:
                a, y = a[:, ::-1], MIRROR[y]
        return to_tensor(a), y


def small_cnn(n):
    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), *block(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n))


def make_model(arch, pretrained, n=len(CLASSES)):
    if arch == "small":
        return small_cnn(n)
    import torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


def split(df, val_tracks, val_races, seed):
    if val_tracks:
        unknown = set(val_tracks) - set(df["track"])
        if unknown:
            raise SystemExit(f"tracks not in the dataset: {sorted(unknown)}")
        val = df["track"].isin(val_tracks)
    else:
        races = np.array(sorted(df["race"].unique()))
        if len(races) < 2:
            raise SystemExit("need at least 2 races to hold some out for validation")
        rng = np.random.default_rng(seed)
        k = max(1, int(round(val_races * len(races))))
        val = df["race"].isin(rng.choice(races, k, replace=False))
    return df[~val], df[val]


def report(y, pred, tracks=None):
    """Metrics for an ordered 5-class problem. A left/right swap is the costly mistake."""
    y, pred = np.asarray(y), np.asarray(pred)
    n = len(CLASSES)
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y, pred), 1)
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * recall / np.maximum(prec + recall, 1e-9)
    present = cm.sum(1) > 0
    side = np.sign(np.array([-2, -1, 0, 1, 2]))
    turns = side[y] != 0
    out = {
        "n": int(len(y)),
        "accuracy": float((y == pred).mean()),
        "balanced_accuracy": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "within_one_class": float((np.abs(y - pred) <= 1).mean()),
        # real turns announced in the wrong direction
        "wrong_direction": float((side[pred][turns] == -side[y][turns]).mean()) if turns.any() else 0.0,
        "majority_baseline": float(cm.sum(1).max() / max(len(y), 1)),
        "per_class_recall": dict(zip(CLASSES, map(float, recall))),
        "confusion": cm.tolist(),
    }
    if tracks is not None:
        t = np.asarray(tracks)
        out["per_track_accuracy"] = {k: float((y[t == k] == pred[t == k]).mean()) for k in sorted(set(t))}
    return out


def print_report(r, title):
    print(f"\n== {title}: {r['n']} images")
    print(f"accuracy {r['accuracy']:.1%}   balanced {r['balanced_accuracy']:.1%}   macro F1 {r['macro_f1']:.3f}   "
          f"within one class {r['within_one_class']:.1%}   wrong direction {r['wrong_direction']:.1%}   "
          f"(always predicting the most common class: {r['majority_baseline']:.1%})")
    w = max(map(len, CLASSES))
    print(" " * (w + 2) + "predicted ->  " + " ".join(f"{c[:6]:>7}" for c in CLASSES))
    for c, row in zip(CLASSES, r["confusion"]):
        print(f"{c:>{w}}  " + " " * 14 + " ".join(f"{v:7d}" for v in row))
    for k, v in r.get("per_track_accuracy", {}).items():
        print(f"  {k:<22} {v:.1%}")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
    return torch.cat(probs).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=ROOT / "data" / "dataset" / "index.csv")
    ap.add_argument("--out", type=Path, default=None, help="default: data/models/<arch>_<time>")
    ap.add_argument("--arch", choices=["resnet18", "small"], default="resnet18")
    ap.add_argument("--no-pretrained", action="store_true", help="resnet18 from scratch")
    ap.add_argument("--val-tracks", nargs="*", default=None, help="hold out these whole tracks")
    ap.add_argument("--val-races", type=float, default=0.2, help="share of races held out otherwise")
    ap.add_argument("--clean-only", action="store_true", help="train on quality == clean frames only")
    ap.add_argument("--drivers", nargs="*", default=None, help="e.g. ai bot (default: all)")
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--height", type=int, default=120)
    ap.add_argument("--no-flip", action="store_true", help="no mirrored copies (left <-> right)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    df = pd.read_csv(args.index, low_memory=False)
    df = df[df["label"].isin(CLASSES)]
    if args.clean_only and "quality" in df:
        df = df[df["quality"] == "clean"]
    if args.drivers:
        df = df[df["driver"].isin(args.drivers)]
    train_df, val_df = split(df, args.val_tracks, args.val_races, args.seed)
    if train_df.empty or val_df.empty:
        raise SystemExit("empty train or validation set, check the filters")
    print(f"train {len(train_df)} images / {train_df['race'].nunique()} races, "
          f"val {len(val_df)} images / {val_df['race'].nunique()} races ({', '.join(sorted(val_df['track'].unique()))})")

    size = (args.width, args.height)
    flip = not args.no_flip
    kw = dict(batch_size=args.batch, num_workers=args.workers, persistent_workers=args.workers > 0)
    train_dl = DataLoader(Frames(train_df, size, True, flip), shuffle=True, drop_last=len(train_df) > args.batch, **kw)
    val_dl = DataLoader(Frames(val_df, size, False, flip), shuffle=False, **kw)

    # STRAIGHT dominates; weight classes by 1/sqrt(frequency), symmetric when flipping is on
    counts = np.bincount(train_dl.dataset.y, minlength=len(CLASSES)).astype(float)
    if flip:
        counts = (counts + counts[MIRROR]) / 2
    weights = 1 / np.sqrt(np.maximum(counts, 1))
    weights = weights / weights[counts > 0].mean()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(args.arch, not args.no_pretrained).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                  label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * max(len(train_dl), 1))

    out = args.out or ROOT / "data" / "models" / f"{args.arch}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    config = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "classes": CLASSES, "class_weights": weights.tolist(), "device": device,
              "val_races_list": sorted(val_df["race"].unique())}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"device {device}, saving to {out}")

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            seen += len(y)
        pred = predict(model, val_dl, device).argmax(1)
        r = report(val_dl.dataset.y, pred)
        history.append({"epoch": ep, "train_loss": total / max(seen, 1),
                        **{k: r[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "wrong_direction")}})
        print(f"epoch {ep:2d}  loss {total / max(seen, 1):.3f}  val acc {r['accuracy']:.1%}  "
              f"balanced {r['balanced_accuracy']:.1%}  wrong dir {r['wrong_direction']:.1%}  ({time.time() - t0:.0f}s)")
        if r["balanced_accuracy"] > best:
            best = r["balanced_accuracy"]
            torch.save({"state_dict": model.state_dict(), "config": config, "epoch": ep}, out / "model.pt")

    ckpt = torch.load(out / "model.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    probs = predict(model, val_dl, device)
    r = report(val_dl.dataset.y, probs.argmax(1), val_df["track"])
    print_report(r, f"validation, best epoch {ckpt['epoch']}")
    (out / "metrics.json").write_text(json.dumps({"best_epoch": ckpt["epoch"], "val": r, "history": history}, indent=2))


if __name__ == "__main__":
    main()
