"""Trains the direction model on a dataset built by build_dataset.py.

--test runs    holds out every 5th cup run: how well it does on new races on known tracks
--test val     holds out other runs, to compare settings without touching the test runs
--test tracks  holds out 4 tracks and Mario: how well it does on tracks and characters it never saw
--test none    trains on everything: the model for the live assistant
"""
import argparse
import json
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import direction_model as dm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
HOLDOUT_TRACKS = ["sherbet_land", "kalimari_desert", "yoshi_valley", "banshee_boardwalk"]
HOLDOUT_CHARS = [0]  # Mario, the character with the fewest images


def build_cache(df):
    # every 2nd screenshot, shrunk to dm.SIZE, in one big array on disk
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "keys.csv").unlink(missing_ok=True)
    out = np.lib.format.open_memmap(CACHE / "images.npy", "w+", np.uint8, (len(df), dm.SIZE[1], dm.SIZE[0], 3))
    with ThreadPool(8) as pool:
        for k, img in enumerate(pool.imap(dm.load_image, df["image"], chunksize=64)):
            out[k] = img
            if k % 20000 == 0:
                print(f"caching images {k}/{len(df)}", flush=True)
    out.flush()
    del out
    df[["race", "idx"]].to_csv(CACHE / "keys.csv", index=False)


def load_data(dataset):
    """The dataset rows used for training, and the cached screens they point to."""
    cols = ["race", "track", "driver", "idx", "image", "label", "cue_angle", "quality", "p0_char"]
    df = pd.read_csv(dataset / "index.csv", usecols=cols)
    # screenshots are taken every 4 frames; keeping every 8th halves the data,
    # and neighbouring screens look almost the same anyway
    df = df[df["idx"] % dm.STEP == 0].reset_index(drop=True)
    keys = CACHE / "keys.csv"
    if not keys.exists() or df.merge(pd.read_csv(keys), on=["race", "idx"]).shape[0] < len(df):
        build_cache(df)
    # pos = where this screen is in the cache, prev = the screen 8 frames earlier
    # (the same screen again at the start of a race)
    cached = pd.MultiIndex.from_frame(pd.read_csv(keys))
    pos = cached.get_indexer(pd.MultiIndex.from_arrays([df["race"], df["idx"]]))
    prev = cached.get_indexer(pd.MultiIndex.from_arrays([df["race"], df["idx"] - dm.STEP]))
    df["pos"], df["prev"] = pos, np.where(prev < 0, pos, prev)
    df["y"] = df["label"].map(dm.CLASSES.index)
    df["angle"] = (df["cue_angle"] / 30).clip(-3, 3)  # side task target, scaled to about -3..3
    return df, np.load(CACHE / "images.npy", mmap_mode="r")


def held_out(df, test):
    """True for the rows of the test set.

    Whole cup runs are held out, never single frames: frames next to each other
    look almost the same, so a frame split would overstate the accuracy."""
    if test == "tracks":
        return df["track"].isin(HOLDOUT_TRACKS) | df["p0_char"].isin(HOLDOUT_CHARS)
    # race folder "<track>__<run>_r<n>" -> run name, e.g. "bot28642_mushroom_cc0_c2"
    run = df["race"].str.split("__").str[1].str.rsplit("_r", n=1).str[0]
    cups = {}
    for r in sorted(run.unique()):
        cups.setdefault(r.split("_")[1], []).append(r)
    # every 5th run of each cup: "runs" starts at the 1st, "val" at the 3rd, so they never overlap
    start = {"runs": 0, "val": 2}.get(test)
    if start is None:
        return pd.Series(False, index=df.index)
    return run.isin([r for runs in cups.values() for r in runs[start::5]])


def batches(images, df, rows, size, device, shuffle=False):
    """Yield (input, class, angle) batches for the given rows."""
    if shuffle:
        rows = np.random.permutation(rows)
    pos, prev = df["pos"].to_numpy(), df["prev"].to_numpy()
    y, angle = df["y"].to_numpy(), df["angle"].to_numpy(np.float32)
    for s in range(0, len(rows), size):
        r = np.sort(rows[s:s + size])  # sorted reads are faster from the file on disk
        now = torch.from_numpy(images[pos[r]]).to(device)
        before = torch.from_numpy(images[prev[r]]).to(device)
        yield dm.to_input(now, before), torch.from_numpy(y[r]).to(device), torch.from_numpy(angle[r]).to(device)


def augment(x, y, angle):
    # a mirrored screen is a mirrored track: swap left and right
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    y = torch.where(flip, len(dm.CLASSES) - 1 - y, y)
    angle = torch.where(flip, -angle, angle)
    # random brightness, 0.7 to 1.3 times
    x = x * torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    return x.clamp(0, 1), y, angle


@torch.no_grad()
def predict(model, images, df, rows, device):
    """Class probabilities for the given rows (mirror-averaged)."""
    model.eval()
    out = []
    for x, _, _ in batches(images, df, rows, 512, device):
        with torch.autocast(device, torch.bfloat16):
            out.append(model.probs(x).float().cpu())
    return torch.cat(out).numpy()


def report(test, pred):
    """Text report of the held-out results: overall, per class, per track, driver and character."""
    y = test["y"].to_numpy()
    names = np.array(dm.CLASSES)
    # classes are ordered left to right with STRAIGHT (2) in the middle
    wrong_side = np.sign(y - 2) * np.sign(pred - 2) < 0
    clean = (test["quality"] == "clean").to_numpy()
    lines = [
        f"held-out images: {len(y)}",
        f"accuracy {np.mean(pred == y):.1%}   (always STRAIGHT: {np.mean(y == 2):.1%})",
        f"balanced accuracy {np.mean([np.mean(pred[y == k] == k) for k in range(len(names))]):.1%}",
        f"at most one class off {np.mean(abs(pred - y) <= 1):.1%}",
        f"wrong side (left for a right turn or the reverse) {wrong_side.mean():.2%}",
        f"accuracy on clean frames {np.mean(pred[clean] == y[clean]):.1%}, "
        f"on flagged frames {np.mean(pred[~clean] == y[~clean]):.1%}",
        "",
        pd.crosstab(pd.Series(names[y], name="true"), pd.Series(names[pred], name="predicted"))
        .reindex(index=names, columns=names, fill_value=0).to_string(),
        "",
    ]
    hit = pd.Series(pred == y, index=test.index)
    for col in ["track", "driver", "p0_char"]:
        lines.append(hit.groupby(test[col]).agg(["mean", "size"]).rename(columns={"mean": "accuracy"})
                     .to_string(float_format="{:.1%}".format))
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--test", choices=["runs", "val", "tracks", "none"], default="runs")
    ap.add_argument("--arch", default="resnet18", help="any torchvision ResNet, e.g. resnet34")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--angle-weight", type=float, default=0.5, help="weight of the steering angle side task")
    ap.add_argument("--single", action="store_true", help="ablation: the current screen twice, no earlier screen")
    ap.add_argument("--scratch", action="store_true", help="ablation: no ImageNet weights")
    args = ap.parse_args()
    out = args.out or ROOT / "models" / ("direction.pt" if args.test == "none" else f"direction_test_{args.test}.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((args.dataset / "config.json").read_text())

    df, images = load_data(args.dataset)
    if args.single:
        df["prev"] = df["pos"]
    test = held_out(df, args.test)
    train_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
    print(f"{len(train_rows)} training images, {len(test_rows)} held out, on {device}")

    model = dm.DirectionNet(args.arch, pretrained=not args.scratch).to(device).to(memory_format=torch.channels_last)
    # STRAIGHT is far more common than HARD turns: weigh each class by 1/sqrt(its share)
    counts = np.bincount(df["y"].to_numpy()[train_rows], minlength=len(dm.CLASSES))
    weight = torch.tensor(counts.sum() / counts, dtype=torch.float32) ** 0.5
    ce = nn.CrossEntropyLoss(weight=(weight / weight.mean()).to(device), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * -(-len(train_rows) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)

    for epoch in range(args.epochs):
        model.train()
        start, total, n = time.time(), 0.0, 0
        for x, y, angle in batches(images, df, train_rows, args.batch, device, shuffle=True):
            x, y, angle = augment(x, y, angle)
            with torch.autocast(device, torch.bfloat16):
                outputs = model(x)
                # class loss + the steering angle as a side task (last output)
                loss = ce(outputs[:, :len(dm.CLASSES)], y) + args.angle_weight * F.smooth_l1_loss(outputs[:, -1], angle)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
        msg = f"epoch {epoch + 1}/{args.epochs}  loss {total / n:.3f}  {time.time() - start:.0f}s"
        if len(test_rows):
            pred = predict(model, images, df, test_rows, device).argmax(1)
            msg += f"  held-out accuracy {np.mean(pred == df['y'].to_numpy()[test_rows]):.1%}"
        print(msg, flush=True)
        dm.save(model, out, epochs=epoch + 1, test=args.test, horizon=config["horizon_s"])

    if len(test_rows):
        text = report(df.iloc[test_rows], pred)
        print("\n" + text)
        out.with_suffix(".txt").write_text(text)
    print(f"model saved to {out}")


if __name__ == "__main__":
    main()
