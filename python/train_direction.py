"""Trains the direction model on a dataset built by build_dataset.py.

--test runs    holds out every 5th cup run: how well it does on new races on known tracks
--test val     holds out other runs, to compare settings without touching the test runs;
               also fits the temperature of the class probabilities on them
--test tracks  holds out 4 tracks and Mario: how well it does on tracks and characters it never saw
--test none    trains on everything: the model for the live assistant

The cue settings (temperature, decision mode, cost) are tuned on the val model, with this script
and eval_cues.py --sweep, and copied to the other models with --decision-from.
"""
import argparse
import json
import random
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
HOLDOUT_CHARS = [0]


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
    cols = ["race", "track", "driver", "idx", "image", "label", "cue_angle", "quality", "p0_char"]
    df = pd.read_csv(dataset / "index.csv", usecols=cols)
    df = df[df["idx"] % dm.STEP == 0].reset_index(drop=True)
    keys = CACHE / "keys.csv"
    if not keys.exists() or df.merge(pd.read_csv(keys), on=["race", "idx"]).shape[0] < len(df):
        build_cache(df)
    cached = pd.MultiIndex.from_frame(pd.read_csv(keys))
    pos = cached.get_indexer(pd.MultiIndex.from_arrays([df["race"], df["idx"]]))
    prev = cached.get_indexer(pd.MultiIndex.from_arrays([df["race"], df["idx"] - dm.STEP]))
    df["pos"], df["prev"] = pos, np.where(prev < 0, pos, prev)
    df["y"] = df["label"].map(dm.CLASSES.index)
    df["angle"] = (df["cue_angle"] / dm.ANGLE_SCALE).clip(-3, 3)
    return df, np.load(CACHE / "images.npy", mmap_mode="r")


def held_out(df, test):
    if test == "tracks":
        return df["track"].isin(HOLDOUT_TRACKS) | df["p0_char"].isin(HOLDOUT_CHARS)
    run = df["race"].str.split("__").str[1].str.rsplit("_r", n=1).str[0]
    # races of the simulated blind player are split on their own, so adding them never moves
    # bot and AI races between training and test (those splits stay as they were)
    sim = df["driver"].eq("sim") if "driver" in df else pd.Series(False, index=df.index)
    groups = {}
    for r, s in sorted(set(zip(run, sim))):
        groups.setdefault((s, r.split("_")[1]), []).append(r)
    start = {"runs": 0, "val": 2}.get(test)
    if start is None:
        return pd.Series(False, index=df.index)
    return run.isin([r for runs in groups.values() for r in runs[start::5]])


def batches(images, df, rows, size, device, shuffle=False):
    if shuffle:
        rows = np.random.permutation(rows)
    pos, prev = df["pos"].to_numpy(), df["prev"].to_numpy()
    y, angle = df["y"].to_numpy(), df["angle"].to_numpy(np.float32)
    for s in range(0, len(rows), size):
        r = np.sort(rows[s:s + size])
        now = torch.from_numpy(images[pos[r]]).to(device)
        before = torch.from_numpy(images[prev[r]]).to(device)
        yield dm.to_input(now, before), torch.from_numpy(y[r]).to(device), torch.from_numpy(angle[r]).to(device)


def augment(x, y, angle):
    # a mirrored screen is a mirrored track: swap left and right
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    y = torch.where(flip, len(dm.CLASSES) - 1 - y, y)
    angle = torch.where(flip, -angle, angle)
    x = x * torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    return x.clamp(0, 1), y, angle


@torch.no_grad()
def predict(model, images, df, rows, device):
    # raw outputs for each screen and for its mirror; dm.combine turns them into probabilities and angles
    model.eval()
    a, b = [], []
    for x, _, _ in batches(images, df, rows, 512, device):
        with torch.autocast(device, torch.bfloat16):
            a.append(model(x).float().cpu())
            b.append(model(x.flip(3)).float().cpu())
    return torch.cat(a), torch.cat(b)


def fit_temperature(a, b, y):
    # the temperature that makes the held-out probabilities most honest (lowest log loss)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        p, _ = dm.combine(a, b, log_t.exp())
        loss = F.nll_loss(p.clamp_min(1e-8).log(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def calibration_error(p, y, bins=15):
    # expected calibration error: gap between confidence and accuracy, averaged over confidence bins
    conf, pred = p.max(1)
    hit = (pred == y).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean() * (conf[m].mean() - hit[m].mean()).abs()
    return float(total)


def report(test, pred, notes=()):
    y = test["y"].to_numpy()
    names = np.array(dm.CLASSES)
    wrong_side = np.sign(y - 2) * np.sign(pred - 2) < 0
    clean = (test["quality"] == "clean").to_numpy()
    lines = [
        f"held-out images: {len(y)}",
        *notes,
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
    ap.add_argument("--label-sigma", type=float, default=3.0,
                    help="soft labels: spread in degrees of each frame's angle over the classes "
                         "(0 = hard labels with label smoothing, as before)")
    ap.add_argument("--decision-from", type=Path,
                    help="copy the cue settings (temperature, mode, cost, thresholds) from this checkpoint, "
                         "normally the val model after eval_cues.py --save")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed; train 2-3 seeds (with --out) before trusting a small difference")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = args.out or ROOT / "models" / ("direction.pt" if args.test == "none" else f"direction_test_{args.test}.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((args.dataset / "config.json").read_text())
    edges = (config.get("straight_deg", dm.EDGES[0]), config.get("hard_deg", dm.EDGES[1]))

    decision = dict(dm.DEFAULT_DECISION, thresholds=list(edges))
    if args.decision_from:
        decision.update(torch.load(args.decision_from, map_location="cpu").get("decision", {}))
        print(f"cue settings from {args.decision_from}: {decision}")

    df, images = load_data(args.dataset)
    test = held_out(df, args.test)
    train_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
    print(f"{len(train_rows)} training images, {len(test_rows)} held out, on {device}")

    model = dm.DirectionNet(args.arch, pretrained=True).to(device).to(memory_format=torch.channels_last)
    k = len(dm.CLASSES)
    counts = np.bincount(df["y"].to_numpy()[train_rows], minlength=k)
    weight = torch.tensor(counts.sum() / counts, dtype=torch.float32) ** 0.5
    class_w = (weight / weight.mean()).to(device)
    ce = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * -(-len(train_rows) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)

    def save(epoch):
        dm.save(model, out, epochs=epoch, test=args.test, horizon=config["horizon_s"],
                label_sigma=args.label_sigma, seed=args.seed, decision=decision)

    for epoch in range(args.epochs):
        model.train()
        start, total, n = time.time(), 0.0, 0
        for x, y, angle in batches(images, df, train_rows, args.batch, device, shuffle=True):
            x, y, angle = augment(x, y, angle)
            with torch.autocast(device, torch.bfloat16):
                outputs = model(x)
            logits = outputs[:, :k].float()
            if args.label_sigma > 0:
                # soft ordinal labels: frames near a class limit are shared with the neighbouring class
                target = dm.soft_targets(angle * dm.ANGLE_SCALE, edges, args.label_sigma)
                w = target @ class_w
                cls_loss = (-(target * logits.log_softmax(1)).sum(1) * w).sum() / w.sum()
            else:
                cls_loss = ce(logits, y)
            loss = cls_loss + args.angle_weight * F.smooth_l1_loss(outputs[:, -1].float(), angle)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
        msg = f"epoch {epoch + 1}/{args.epochs}  loss {total / n:.3f}  {time.time() - start:.0f}s"
        if len(test_rows):
            a, b = predict(model, images, df, test_rows, device)
            pred = dm.combine(a, b)[0].argmax(1).numpy()
            msg += f"  held-out accuracy {np.mean(pred == df['y'].to_numpy()[test_rows]):.1%}"
        print(msg, flush=True)
        save(epoch + 1)

    if len(test_rows):
        y = torch.from_numpy(df["y"].to_numpy()[test_rows])
        notes = []
        if args.test == "val":
            before = calibration_error(dm.combine(a, b)[0], y)
            decision["T"] = fit_temperature(a, b, y)
            after = calibration_error(dm.combine(a, b, decision["T"])[0], y)
            notes.append(f"temperature {decision['T']:.2f}, fitted here: calibration error {before:.3f} -> {after:.3f}")
            save(args.epochs)
        else:
            err = calibration_error(dm.combine(a, b, decision["T"])[0], y)
            notes.append(f"temperature {decision['T']:.2f}: calibration error {err:.3f}")
        p, angle = dm.combine(a, b, decision["T"])
        pred = dm.decide(p.numpy(), angle.numpy(), decision)
        notes.append(f"cue decision: {decision['mode']}")
        text = report(df.iloc[test_rows], pred, notes)
        print("\n" + text)
        out.with_suffix(".txt").write_text(text)
    print(f"model saved to {out}")


if __name__ == "__main__":
    main()
