"""How well the simulated blind player drives with each assistant setting: the closed-loop test.

Reads the sim races in data/processed (scripts/bot_collect.ps1 -Driver sim -Tag <name>) and compares
the tags: races finished, finish time and place, and the share of racing time spent off the CPU
line, off the road, against walls, spinning or stuck. Intervals come from resampling the races.

Run every setting with the same -Seed (cc and character then follow from it) so each race has a
twin in the other settings: the same track, character and simulated player. Those twins are
compared directly.

  eval_sim.py                         every tag
  eval_sim.py --tags argmax cost      only these, the first one is the baseline
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import racing_line as rl
from quality import quality_flags, road_surfaces

ROOT = Path(__file__).resolve().parents[1]
FPS = 60
FLAGS = ["off_line", "off_road", "wall_hit", "spin", "reversing", "stopped", "stuck", "crash", "respawn"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def race_stats(folder, race_minutes):
    meta = read_json(folder / "meta.json")
    if meta.get("driver") != "sim" or not (folder / "telemetry.csv").exists():
        return None
    sim = read_json(folder / "sim.json")
    df = pd.read_csv(folder / "telemetry.csv", low_memory=False)
    df = df.dropna(subset=["p0_x", "p0_z"]).reset_index(drop=True)
    if len(df) < FPS * 3:
        return None

    # racing time: after the countdown (type bit 0x2000)
    go = (pd.to_numeric(df["p0_type"], errors="coerce").fillna(0).astype(int) & 0x2000) == 0
    frames = df["frame"].to_numpy()
    start = frames[go.to_numpy()][0] if go.any() else frames[0]
    seconds = (frames[-1] - start) / FPS
    # bot.lua stops a race when player 1 reaches lap 3, or gives up after race_minutes
    last = df.iloc[-1]
    finished = last["p0_lap"] >= 2 and (frames[-1] - frames[0]) < race_minutes * 60 * FPS - FPS
    place = 1 + sum(last.get(f"p{i}_lap", -1) >= 3 for i in rl.CPUS) if finished else np.nan

    row = {
        "race": folder.name,
        "tag": sim.get("tag") or "untagged",
        "mode": sim.get("mode", "?"),
        "model": Path(sim.get("model", "?")).name,
        "twin": "|".join(str(meta.get(k)) for k in ["track", "seed", "cc", "char", "race"]),
        "track": meta.get("track"),
        "finished": float(finished),
        "time s": seconds if finished else np.nan,
        "place": place,
    }
    line = rl.build_line(df)
    if line is None:
        print(f"  ! {folder.name}: no complete CPU lap, no racing line: only finish and place are counted")
        return row
    lat = rl.label_race(df, line)["line_lat"].to_numpy()
    q = pd.Series(quality_flags(df, lat, line["lat_p95"], road_surfaces(df)).to_numpy()[go.to_numpy()])
    share = q.value_counts(normalize=True)
    row["clean"] = share.get("clean", 0.0)
    for f in FLAGS:
        row[f] = share.get(f, 0.0)
    row["distance from line"] = float(np.nanmean(np.abs(lat[go.to_numpy()])) / line["lat_p95"])
    return row


def interval(values, draws, stat=np.nanmean):
    v = np.asarray(values, float)
    if len(v) == 0 or np.all(np.isnan(v)):
        return np.nan, np.nan, np.nan
    boot = [stat(v[d]) for d in draws(len(v))]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return stat(v), lo, hi


def fmt(m, lo, hi, pct):
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.2f}")
    return "-" if np.isnan(m) else f"{f(m)} [{f(lo)} .. {f(hi)}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--tags", nargs="+", help="tags to compare, the first one is the baseline (default: all)")
    ap.add_argument("--race-minutes", type=float, default=10, help="the -RaceMinutes the races were run with")
    ap.add_argument("--boot", type=int, default=1000, help="resamples of the races for the 95%% intervals")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "cache" / "sim_races.csv")
    args = ap.parse_args()

    rows = []
    for folder in sorted(p for p in args.processed.glob("*") if p.is_dir()):
        r = race_stats(folder, args.race_minutes)
        if r and (not args.tags or r["tag"] in args.tags):
            rows.append(r)
    if not rows:
        raise SystemExit(f"no sim races found in {args.processed}" + (f" with tags {args.tags}" if args.tags else ""))
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    tags = args.tags or sorted(df["tag"].unique())

    rng = np.random.default_rng(0)
    cache = {}

    def draws(n):
        if n not in cache:
            cache[n] = [rng.integers(0, n, n) for _ in range(args.boot)]
        return cache[n]

    shown = ["finished", "time s", "place", "clean", "off_line", "off_road", "wall_hit", "stuck", "distance from line"]
    table = {}
    for tag in tags:
        g = df[df["tag"] == tag]
        col = {"races": str(len(g)), "assistant": f"{g['model'].iloc[0]} / {g['mode'].iloc[0]}" if len(g) else "-"}
        for m in shown:
            if m in g:
                stat = np.nanmedian if m == "time s" else np.nanmean
                col[m] = fmt(*interval(g[m], draws, stat), pct=m not in ("time s", "place", "distance from line"))
        table[tag] = col
    print(f"simulated blind player, 95% intervals from {args.boot} resamples of the races")
    print("time s: median finish time of finished races; distance from line: mean, in units of the CPU spread\n")
    print(pd.DataFrame(table).to_string())

    # twins: the same race (track, seed, cc, char) driven with the baseline and with another setting
    def by_twin(tag):
        g = df[df["tag"] == tag].set_index("twin")
        return g[~g.index.duplicated()]

    base = by_twin(tags[0])
    for tag in tags[1:]:
        other = by_twin(tag)
        both = base.index.intersection(other.index)
        if len(both) == 0:
            print(f"\n{tag} vs {tags[0]}: no twin races (run both with the same -Seed)")
            continue
        print(f"\n{tag} vs {tags[0]} on {len(both)} twin races (difference, {tag} minus {tags[0]}):")
        for m, pct in [("finished", True), ("clean", True), ("off_line", True), ("wall_hit", True), ("time s", False)]:
            if m in base and m in other:
                d = other.loc[both, m].to_numpy(float) - base.loc[both, m].to_numpy(float)
                print(f"  {m:<10} {fmt(*interval(d, draws), pct=pct)}")
    print(f"\nper-race numbers saved to {args.out}")


if __name__ == "__main__":
    main()
