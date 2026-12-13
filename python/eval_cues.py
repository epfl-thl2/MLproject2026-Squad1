"""Scores a model the way a player hears it, on the held-out AI races of its test split.

Every screenshot goes through the model, the cue decision (direction_model.decide) and the speaking
rule of assist.py. The spoken cues are compared with the turns the kart really makes (from its
path), so any label horizon and any decision rule is judged the same way. Each number comes with
a 95% interval from resampling the races, and score = announced - k * wrong side ranks settings.

  eval_cues.py MODEL                               the cue settings stored in the checkpoint
  eval_cues.py MODEL --use "mode=cost wrong=6"     other settings: mode, wrong, straight, hard, blend,
                                                   sigma, T, hold, gap, again
  eval_cues.py MODEL --use "..." --save            ... and store them in the checkpoint (val models only)
  eval_cues.py MODEL --sweep                       a grid of settings, best score first, and MODEL_sweep.csv

The model outputs of each race are kept in data/cache/cues, so later runs and sweeps skip the model.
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
CACHE = ROOT / "data" / "cache" / "cues"
FPS = 60
SMOOTH = 3  # screenshots averaged, as in assist.py
COUNTS = ["turns", "caught", "cues", "false", "wrong", "minutes"]
WITH_INTERVAL = ["announced", "no turn in 3 s", "wrong side", "warned >= 1 s", "score"]


def turning(x, z, k=12):
    # heading change of the path in deg/s, + = right
    n = len(x)
    th = np.full(n, np.nan)
    th[k:n - k] = np.arctan2(z[2 * k:] - z[:n - 2 * k], x[2 * k:] - x[:n - 2 * k])
    rate = np.full(n, np.nan)
    d = th[2 * k:] - th[:n - 2 * k]
    rate[k:n - k] = np.degrees((d + np.pi) % (2 * np.pi) - np.pi) / (2 * k / FPS)
    return rate


def trailing_mean(x, n=SMOOTH):
    # mean over the last n rows, fewer at the start
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), 0)
    k = np.arange(1, len(x) + 1)
    lo = np.maximum(0, k - n)
    return (c[k] - c[lo]) / (k - lo).reshape((-1,) + (1,) * (x.ndim - 1))


@torch.no_grad()
def raw_outputs(model, folder, images, device):
    # model outputs for every screenshot of a race and for its mirror
    with ThreadPool(8) as pool:
        imgs = np.stack(pool.map(lambda p: dm.load_image(folder / p), images))
    x = torch.from_numpy(imgs).to(device)
    back = dm.STEP // 4
    prev = np.r_[np.zeros(back, int), np.arange(len(x) - back)]
    a, b = [], []
    for s in range(0, len(x), 256):
        i = np.arange(s, min(s + 256, len(x)))
        inp = dm.to_input(x[i], x[prev[i]])
        with torch.autocast(device, torch.bfloat16):
            a.append(model(inp).float().cpu())
            b.append(model(inp.flip(3)).float().cpu())
    return torch.cat(a).numpy(), torch.cat(b).numpy()


def load_race(model, fingerprint, race, quality, device, cache):
    file = cache / f"{race}.npz" if cache else None
    if file and file.exists():
        z = np.load(file)
        if float(z["fingerprint"]) == fingerprint:
            return {k: z[k] for k in ["t", "clean", "rate", "a", "b"]}
    folder = ROOT / "data" / "processed" / race
    tel = pd.read_csv(folder / "telemetry.csv", usecols=["frame", "image", "p0_x", "p0_z"])
    rate = turning(tel["p0_x"].to_numpy(float), tel["p0_z"].to_numpy(float))
    shot = tel["image"].notna().to_numpy()
    tel, rate = tel[shot], rate[shot]
    data = {"t": tel["frame"].to_numpy() / FPS,
            "clean": tel["frame"].map(quality).eq("clean").to_numpy(),
            "rate": rate}
    data["a"], data["b"] = raw_outputs(model, folder, tel["image"], device)
    if file:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, fingerprint=fingerprint, **data)
    return data


def segments(t, side):
    # runs of the same turning side lasting at least 0.5 s
    out, start = [], 0
    for k in range(1, len(t) + 1):
        if k == len(t) or side[k] != side[start] or t[k] - t[k - 1] > 0.1:
            if side[start] != 0 and t[k - 1] - t[start] >= 0.5:
                out.append((t[start], t[k - 1], side[start], start))
            start = k
    return out


def score_race(data, decision):
    # counts for one race: what was said, and which real turns it covered
    t, clean, rate = data["t"], data["clean"], data["rate"]
    p, angle = dm.combine(torch.from_numpy(data["a"]), torch.from_numpy(data["b"]), decision["T"])
    choice = dm.decide(trailing_mean(p.numpy()), trailing_mean(angle.numpy()), decision)

    cues, said = Cues(decision["hold"], decision["gap"], decision["again"]), []
    for when, c in zip(t, choice):
        c = cues.update(dm.CLASSES[c], when)
        if c:
            said.append((when, np.sign(SIDE[c])))

    side = np.where(clean & (np.abs(np.nan_to_num(rate)) > 25), np.sign(np.nan_to_num(rate)), 0)
    turns = segments(t, side)
    calm = clean & (np.abs(np.nan_to_num(rate, nan=99)) < 12)
    s = {"turns": len(turns), "caught": 0, "cues": len(said), "false": 0, "wrong": 0,
         "minutes": (t[-1] - t[0]) / 60, "leads": []}
    for a, b, side_, k in turns:
        s["caught"] += any(sd == side_ and a - 3 <= w <= b for w, sd in said)
        before = (t >= a - 1.5) & (t < a - 0.2)
        if before.any() and calm[before].all():
            first = [w for w, sd in said if sd == side_ and a - 3 <= w <= a + 0.5]
            s["leads"].append(a - first[0] if first else np.nan)
    for w, sd in said:
        coming = [side_ for a, b, side_, _ in turns if b >= w and a <= w + 3]
        s["false"] += sd not in coming
        s["wrong"] += bool(coming) and coming[0] != sd
    s["leads"] = np.array(s["leads"], float)
    return s


def summarize(stats, k):
    # metrics over a list of per-race counts
    tot = {c: sum(s[c] for s in stats) for c in COUNTS}
    leads = np.concatenate([s["leads"] for s in stats])
    on_time = leads[~np.isnan(leads)]
    n_leads, n_cues = max(len(leads), 1), max(tot["cues"], 1)
    out = {
        "minutes": tot["minutes"],
        "turns": tot["turns"],
        "after a straight": len(leads),
        "cues/min": tot["cues"] / max(tot["minutes"], 1e-9),
        "announced": tot["caught"] / max(tot["turns"], 1),
        "no turn in 3 s": tot["false"] / n_cues,
        "wrong side": tot["wrong"] / n_cues,
        "warned before": np.sum(on_time > 0) / n_leads,
        "median warning s": np.median(on_time) if len(on_time) else np.nan,
        "warned >= 1 s": np.sum(on_time >= 1) / n_leads,
    }
    out["score"] = out["announced"] - k * out["wrong side"]
    return out


def evaluate(races, decision, k, draws):
    # metrics, with 95% intervals from the same resamples of the races for every setting
    stats = [score_race(d, decision) for d in races]
    out = summarize(stats, k)
    boot = [summarize([stats[i] for i in d], k) for d in draws]
    for m in WITH_INTERVAL:
        v = np.array([b[m] for b in boot], float)
        out[m + " lo"], out[m + " hi"] = np.nanpercentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
    return out


def with_interval(r, m, pct=True):
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:+.3f}")
    if np.isnan(r[m + " lo"]):
        return f(r[m])
    return f"{f(r[m])} [{f(r[m + ' lo'])} .. {f(r[m + ' hi'])}]"


def parse_use(text, base):
    d = dict(base)
    for item in text.split():
        key, value = item.split("=", 1)
        if key == "mode":
            d["mode"] = value
        elif key == "wrong":
            d["cost"] = dm.cost_matrix(float(value))
        elif key == "straight":
            d["thresholds"] = [float(value), d["thresholds"][1]]
        elif key == "hard":
            d["thresholds"] = [d["thresholds"][0], float(value)]
        elif key in ("blend", "sigma", "T", "hold", "gap", "again"):
            d[key] = float(value)
        else:
            raise SystemExit(f"unknown setting {key!r} in --use")
    if d["mode"] not in ("argmax", "cost", "angle", "blend"):
        raise SystemExit(f"unknown mode {d['mode']!r} in --use")
    return d


def describe(d):
    straight, hard = d["thresholds"]
    wrong = d["cost"][1][3]  # cost of saying RIGHT for a LEFT turn
    rule = {"argmax": "argmax",
            "cost": f"cost wrong={wrong:g}",
            "angle": f"angle straight={straight:g} hard={hard:g}",
            "blend": f"blend {d['blend']:g} wrong={wrong:g}"}[d["mode"]]
    return f"{rule} hold={d['hold']:g}"


def grid(base):
    rules = ["mode=argmax"]
    rules += [f"mode=cost wrong={w}" for w in [2, 3, 5, 8, 12]]
    rules += [f"mode=angle straight={s} hard={h}" for s in [4, 6, 8] for h in [20, 25, 30, 35]]
    rules += [f"mode=blend blend={lam} wrong={w}" for lam in [0.25, 0.5, 0.75] for w in [3, 5, 8]]
    for rule in rules:
        for hold in [0.15, 0.3, 0.45]:
            yield parse_use(f"{rule} hold={hold}", base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--races", type=int, default=30, help="at most this many races")
    ap.add_argument("--no-cache", action="store_true", help="don't keep or reuse the model outputs")
    ap.add_argument("--use", help='cue settings to score instead of the stored ones, e.g. "mode=cost wrong=6"')
    ap.add_argument("--save", action="store_true", help="store the --use settings in the checkpoint (val models only)")
    ap.add_argument("--sweep", action="store_true", help="score a grid of cue settings")
    ap.add_argument("--k", type=float, default=5, help="score = announced - k * wrong side")
    ap.add_argument("--boot", type=int, default=500, help="resamples of the races for the 95%% intervals")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dm.load(args.model, device)
    ckpt = torch.load(args.model, map_location="cpu")
    test = ckpt["test"]
    decision = parse_use(args.use, model.decision) if args.use else model.decision
    if args.save and (not args.use or test != "val"):
        raise SystemExit("--save needs --use and a model trained with --test val: settings are tuned on val only")

    index = pd.read_csv(args.dataset / "index.csv", usecols=["race", "track", "driver", "frame", "quality", "p0_char"])
    index = index[held_out(index, test) & (index["driver"] == "ai")]
    names = sorted(index["race"].unique())
    if not names:
        raise SystemExit(f"no held-out AI races for this model ({test} split): "
                         "use one trained with --test runs, val or tracks")
    names = names[::max(1, len(names) // args.races)][:args.races]
    # the cache belongs to these weights: a retrained model gets new outputs, --save keeps them
    fingerprint = float(sum(p.double().sum() for p in model.parameters()))
    cache = None if args.no_cache else CACHE / args.model.stem
    races = []
    for race in names:
        q = index[index["race"] == race].set_index("frame")["quality"]
        races.append(load_race(model, fingerprint, race, q, device, cache))
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(races), len(races)) for _ in range(args.boot)]

    if args.sweep:
        rows = [{"decision": describe(d), **evaluate(races, d, args.k, draws)} for d in grid(decision)]
        table = pd.DataFrame(rows).set_index("decision").sort_values("score", ascending=False)
        path = args.model.with_name(args.model.stem + "_sweep.csv")
        table.to_csv(path)
        shown = pd.DataFrame({
            "cues/min": table["cues/min"].map("{:.1f}".format),
            "announced": [with_interval(r, "announced") for _, r in table.iterrows()],
            "wrong side": [with_interval(r, "wrong side") for _, r in table.iterrows()],
            "no turn in 3 s": [with_interval(r, "no turn in 3 s") for _, r in table.iterrows()],
            "median warning": table["median warning s"].map("{:.2f}s".format),
            "warned >= 1 s": table["warned >= 1 s"].map("{:.0%}".format),
            f"score (k={args.k:g})": [with_interval(r, "score", pct=False) for _, r in table.iterrows()],
        }, index=table.index)
        print(f"{len(races)} held-out AI races ({test} split), temperature {decision['T']:.2f}, "
              f"95% intervals from {args.boot} resamples of the races\n")
        print(shown.to_string())
        print(f"\nsaved to {path}")
        print("settings whose score intervals overlap are not clearly different: prefer the simpler one")
        return

    r = evaluate(races, decision, args.k, draws)
    print(f"{len(races)} held-out AI races ({test} split), {r['minutes']:.0f} min of racing, "
          f"95% intervals from {args.boot} resamples of the races")
    print(f"cue decision                  {describe(decision)}, temperature {decision['T']:.2f}")
    print(f"cues per minute               {r['cues/min']:.1f}")
    print(f"real turns announced          {with_interval(r, 'announced')} of {r['turns']}")
    print(f"cue with no such turn in 3 s  {with_interval(r, 'no turn in 3 s')}")
    print(f"next turn is the other side   {with_interval(r, 'wrong side')}")
    print(f"turns after a straight ({r['after a straight']}): announced before they start {r['warned before']:.0%}, "
          f"median warning {r['median warning s']:.2f}s, at least 1 s ahead {with_interval(r, 'warned >= 1 s')}")
    print(f"score (k={args.k:g})                   {with_interval(r, 'score', pct=False)}")
    if args.save:
        ckpt["decision"] = decision
        torch.save(ckpt, args.model)
        print(f"settings saved in {args.model}: copy them to other models with train_direction.py --decision-from")


if __name__ == "__main__":
    main()
