"""Copies a few recorded races into demo/ for the start page's "Watch recorded races" button.

  python python/make_demos.py

To keep the folder small, only the first 45 s of the second lap of each race are kept, saved at
JPEG quality 80. The races are game-AI races (data/processed) picked for variety of track,
character and voice among the ones where the assistant does well.
"""
import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
SCREENS = 45 * 15
CHARACTERS = ["Mario", "Luigi", "Yoshi", "Toad", "Donkey Kong", "Wario", "Peach", "Bowser"]   # game order
NAMES = {"toads_turnpike": "Toad's Turnpike", "bowsers_castle": "Bowser's Castle", "dk_jungle_parkway": "DK Jungle Parkway"}
RACES = [    # race folder in data/processed, voice
    ("luigi_raceway__ai110953_mushroom_cc2_c1_r1", "en"),
    ("koopa_troopa_beach__ai593776_mushroom_cc2_c4_r3", "sv"),
    ("kalimari_desert__ai950294_mushroom_cc2_c2_r5", "en"),
    ("moo_moo_farm__ai495360_mushroom_cc1_c5_r2", "sv"),
    ("royal_raceway__ai202118_star_cc0_c6_r3", "en"),
    ("rainbow_road__ai362265_special_cc2_c7_r5", "sv"),
]


def main():
    shutil.rmtree(DEMO, ignore_errors=True)
    for number, (race, lang) in enumerate(RACES, 1):
        source = ROOT / "data" / "processed" / race
        tel = pd.read_csv(source / "telemetry.csv", usecols=["frame", "image", "p0_lap", "p0_char"])
        tel = tel[tel.p0_lap == 1].dropna(subset=["image"]).head(SCREENS)
        track = json.loads((source / "meta.json").read_text())["track"]
        out = DEMO / f"{number}_{track}"
        (out / "frames").mkdir(parents=True)
        for image in tel.image:
            Image.open(source / image).save(out / image, quality=80)
        tel[["frame", "image"]].to_csv(out / "telemetry.csv", index=False)
        meta = {"track": NAMES.get(track, track.replace("_", " ").title()),
                "character": CHARACTERS[int(tel.p0_char.iloc[0])], "lang": lang, "from": race}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{out.name}: {meta['character']}, {lang}, {len(tel)} screens")


if __name__ == "__main__":
    main()
