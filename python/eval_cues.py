"""Scores a model the way a player hears it, on the held-out AI races of its test split.

Every screenshot goes through the model and the speaking rule of assist.py. The spoken cues are
compared with the turns the kart really makes (from its path), so any label horizon is judged the
same way.
"""
import argparse
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import direction_model as dm
from assist import SIDE, Cues
from train_direction import held_out

ROOT = Path(__file__).resolve().parents[1]
FPS = 60


def turning(x, z, k=12):
    # heading change of the path in deg/s, + = right
    n = len(x)
    th = np.full(n, np.nan)
    th[k:n - k] = np.arctan2(z[2 * k:] - z[:n - 2 * k], x[2 * k:] - x[:n - 2 * k])
    rate = np.full(n, np.nan)
    d = th[2 * k:] - th[:n - 2 * k]
    rate[k:n - k] = np.degrees((d + np.pi) % (2 * np.pi) - np.pi) / (2 * k / FPS)
    return rate


@torch.no_grad()
def cue_probs(model, folder, images, device):
    """Model probabilities for every screenshot of a race, averaged over the last 3 screens like live."""
    with ThreadPool(8) as pool:
        imgs = np.stack(pool.map(lambda p: dm.load_image(folder / p), images))
    x = torch.from_numpy(imgs).to(device)
    back = dm.STEP // 4  # screenshots are 4 frames apart, so 2 screens back = 8 frames
    prev = np.r_[np.zeros(back, int), np.arange(len(x) - back)]
    out = []
    for s in range(0, len(x), 256):
        i = np.arange(s, min(s + 256, len(x)))
        with torch.autocast(device, torch.bfloat16):
            out.append(model.probs(dm.to_input(x[i], x[prev[i]])).float().cpu())
    p = torch.cat(out).numpy()
    return np.stack([p[max(0, k - 2):k + 1].mean(0) for k in range(len(p))])


def segments(t, side):
    # runs of the same turning side lasting at least 0.5 s
    out, start = [], 0
    for k in range(1, len(t) + 1):
        if k == len(t) or side[k] != side[start] or t[k] - t[k - 1] > 0.1:
            if side[start] != 0 and t[k - 1] - t[start] >= 0.5:
                out.append((t[start], t[k - 1], side[start], start))
            start = k
    return out


def score_race(model, folder, quality, device, stats):
    """Play one race through the model and the speaking rule, and add its counts to stats."""
    tel = pd.read_csv(folder / "telemetry.csv", usecols=["frame", "image", "p0_x", "p0_z"])
    rate = turning(tel["p0_x"].to_numpy(float), tel["p0_z"].to_numpy(float))
    shot = tel["image"].notna().to_numpy()
    tel, rate = tel[shot], rate[shot]
    t = tel["frame"].to_numpy() / FPS
    clean = tel["frame"].map(quality).eq("clean").to_numpy()

    cues, said = Cues(), []
    for when, p in zip(t, cue_probs(model, folder, tel["image"], device)):
        c = cues.update(dm.CLASSES[p.argmax()], when)
        if c:
            said.append((when, np.sign(SIDE[c])))

    # a real turn = the kart turns faster than 25 deg/s for at least 0.5 s, on clean frames
    side = np.where(clean & (np.abs(np.nan_to_num(rate)) > 25), np.sign(np.nan_to_num(rate)), 0)
    turns = segments(t, side)
    calm = clean & (np.abs(np.nan_to_num(rate, nan=99)) < 12)
    for a, b, s, k in turns:
        stats["turns"] += 1
        # announced = a cue for that side from 3 s before the turn until it ends
        stats["caught"] += any(sd == s and a - 3 <= w <= b for w, sd in said)
        # warning time is only measured for turns that come after a straight,
        # otherwise the cue may belong to the turn before
        before = (t >= a - 1.5) & (t < a - 0.2)
        if before.any() and calm[before].all():
            first = [w for w, sd in said if sd == s and a - 3 <= w <= a + 0.5]
            stats["leads"].append(a - first[0] if first else np.nan)
    # a cue is false if no turn to that side happens within the next 3 s
    for w, sd in said:
        stats["cues"] += 1
        coming = [s for a, b, s, _ in turns if b >= w and a <= w + 3]
        stats["false"] += sd not in coming
        stats["wrong"] += bool(coming) and coming[0] != sd
    stats["minutes"] += (t[-1] - t[0]) / 60


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--races", type=int, default=30, help="at most this many races")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dm.load(args.model, device)
    test = torch.load(args.model, map_location="cpu")["test"]

    index = pd.read_csv(args.dataset / "index.csv", usecols=["race", "track", "driver", "frame", "quality", "p0_char"])
    index = index[held_out(index, test) & (index["driver"] == "ai")]
    races = sorted(index["race"].unique())
    races = races[::max(1, len(races) // args.races)][:args.races]  # spread over the list

    stats = {"turns": 0, "caught": 0, "leads": [], "cues": 0, "false": 0, "wrong": 0, "minutes": 0.0}
    for race in races:
        q = index[index["race"] == race].set_index("frame")["quality"]
        score_race(model, ROOT / "data" / "processed" / race, q, device, stats)

    leads = np.array(stats["leads"])
    on_time = leads[~np.isnan(leads)]
    print(f"{len(races)} held-out AI races ({test} split), {stats['minutes']:.0f} min of racing")
    print(f"cues per minute               {stats['cues'] / stats['minutes']:.1f}")
    print(f"real turns announced          {stats['caught'] / stats['turns']:.1%} of {stats['turns']}")
    print(f"cue with no such turn in 3 s  {stats['false'] / stats['cues']:.1%}")
    print(f"next turn is the other side   {stats['wrong'] / stats['cues']:.1%}")
    print(f"turns after a straight ({len(leads)}): announced before they start {np.mean(on_time > 0) * len(on_time) / len(leads):.0%}, "
          f"median warning {np.median(on_time):.2f}s, at least 1 s ahead {np.mean(on_time >= 1) * len(on_time) / len(leads):.0%}")


if __name__ == "__main__":
    main()
