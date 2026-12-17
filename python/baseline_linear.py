"""Linear baseline: multinomial logistic regression on the two screens shrunk to 32x24.

Same data, splits, class weights and report as train_direction.py, so the numbers can be compared.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import direction_model as dm
from train_direction import ROOT, batches, held_out, load_data, report


def features(x):
    # (B, 6, 96, 128) in [0, 1] -> (B, 6 * 24 * 32)
    return F.avg_pool2d(x, 4).flatten(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--test", choices=["runs", "val", "tracks"], default="runs")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "baseline_linear.txt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)

    df, images = load_data(args.dataset)
    test = held_out(df, args.test)
    train_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
    print(f"{len(train_rows)} training images, {len(test_rows)} held out, on {device}")

    # standardise each pixel with the mean and std of a training sample
    sample = np.random.choice(train_rows, 20000, replace=False)
    x = torch.cat([features(x) for x, _, _ in batches(images, df, sample, 1024, device)])
    mean, std = x.mean(0), x.std(0) + 1e-3

    # a single linear layer, no augmentation and no mirror averaging
    model = nn.Linear(x.shape[1], len(dm.CLASSES)).to(device)
    counts = np.bincount(df["y"].to_numpy()[train_rows], minlength=len(dm.CLASSES))
    weight = torch.tensor(counts.sum() / counts, dtype=torch.float32) ** 0.5
    ce = nn.CrossEntropyLoss(weight=(weight / weight.mean()).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    for epoch in range(args.epochs):
        total, n = 0.0, 0
        for x, y, _ in batches(images, df, train_rows, 512, device, shuffle=True):
            loss = ce(model((features(x) - mean) / std), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        print(f"epoch {epoch + 1}/{args.epochs}  loss {total / n:.3f}", flush=True)

    with torch.no_grad():
        pred = torch.cat([model((features(x) - mean) / std).argmax(1).cpu()
                          for x, _, _ in batches(images, df, test_rows, 1024, device)]).numpy()
    text = report(df.iloc[test_rows], pred)
    print("\n" + text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)


if __name__ == "__main__":
    main()
