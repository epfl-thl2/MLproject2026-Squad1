"""Evaluates a trained model and writes its predictions next to it.

By default it uses the races that train.py held out for that model. Pass
--tracks / --races to test on something else (e.g. a freshly collected track).

py python/evaluate.py data/models/<run>
py python/evaluate.py data/models/<run> --tracks yoshi_valley --smooth 5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import CLASSES, Frames, make_model, predict, print_report, report


def load_model(model_dir, device):
    ckpt = torch.load(Path(model_dir) / "model.pt", map_location=device)
    cfg = ckpt["config"]
    model = make_model(cfg["arch"], pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


def smooth_probs(df, probs, k):
    """Average the probabilities over the last k screenshots of the same race (what a live assistant can do)."""
    if k <= 1:
        return probs
    out = np.empty_like(probs)
    order = df.reset_index(drop=True).sort_values(["race", "idx"]).index.to_numpy()
    races = df["race"].to_numpy()[order]
    p = pd.DataFrame(probs[order])
    p = p.groupby(races).transform(lambda s: s.rolling(k, min_periods=1).mean()).to_numpy()
    out[order] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--index", type=Path, default=None, help="default: the index the model was trained on")
    ap.add_argument("--tracks", nargs="*", default=None)
    ap.add_argument("--races", nargs="*", default=None)
    ap.add_argument("--all", action="store_true", help="every frame in the index (includes training races)")
    ap.add_argument("--smooth", type=int, default=1, help="also report with probabilities averaged over k frames")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.model_dir, device)
    df = pd.read_csv(args.index or cfg["index"], low_memory=False)
    df = df[df["label"].isin(CLASSES)]
    if args.tracks:
        df = df[df["track"].isin(args.tracks)]
    elif args.races:
        df = df[df["race"].isin(args.races)]
    elif not args.all:
        df = df[df["race"].isin(cfg["val_races_list"])]
    if df.empty:
        raise SystemExit("no frames selected")
    df = df.reset_index(drop=True)

    ds = Frames(df, (cfg["width"], cfg["height"]), train=False, flip=False)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
    probs = predict(model, dl, device)
    r = report(ds.y, probs.argmax(1), df["track"])
    print_report(r, "per frame")
    results = {"frames": r}
    if args.smooth > 1:
        rs = report(ds.y, smooth_probs(df, probs, args.smooth).argmax(1), df["track"])
        print_report(rs, f"averaged over {args.smooth} frames")
        results[f"smooth_{args.smooth}"] = rs

    pred = df[[c for c in ["race", "track", "driver", "idx", "frame", "image", "label", "cue_angle", "quality"]
               if c in df]].copy()
    pred["pred"] = [CLASSES[i] for i in probs.argmax(1)]
    for i, c in enumerate(CLASSES):
        pred[f"p_{c}"] = probs[:, i].round(4)
    pred.to_csv(args.model_dir / "predictions.csv", index=False)
    (args.model_dir / "eval.json").write_text(json.dumps(results, indent=2))
    print(f"\n-> {args.model_dir / 'predictions.csv'}")


if __name__ == "__main__":
    main()
