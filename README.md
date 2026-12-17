# Audio steering cues for blind Mario Kart 64 players

CS-433 Machine Learning, Project 2 (ML for Science), EPFL, Fall 2026.
Team: Karl Younes, Karim Alameddine, Mansour Kanaan.

A blind player cannot see where the road goes. This project gives them a voice that says
**"left", "right", "hard left", "hard right"** about one second before a turn, and stays silent on straights.

- A CNN (ResNet-18) reads **only the game screen**: the current screenshot and the one 8 frames earlier.
- The training labels come **automatically from the game memory**: we rebuild the racing line of the
  7 computer-driven karts and compute the steering angle needed to follow it 2.5 s ahead.
  No frame was labelled by hand.
- The data (465k labelled screenshots, 165 races, all 16 tracks) was recorded by a self-driving bot
  and by the game's own AI driving our kart, in the BizHawk emulator. Every race can be re-created
  bit for bit from a 170 KB replay log.
- The assistant runs live on Windows, macOS and Linux through the RetroArch emulator
  (ONNX model on the CPU, ~12 ms per prediction).

To just **play with the assistant** (or watch recorded races without the game file), see [PLAY.md](PLAY.md).

## Two emulators: one to collect data, one to play

| | BizHawk 2.11.1 | RetroArch + Mupen64Plus-Next |
|---|---|---|
| Used for | **Data collection and training only**: the bot and the game AI drive, every race is recorded and can be replayed bit for bit | **Playing**: the player plays the game here and the assistant speaks |
| Systems | Windows only | Windows, macOS, Linux |
| Why | Lua scripts with full memory access, unthrottled speed, deterministic replay | Runs everywhere; Python reads the game memory and screenshots through its network commands |
| Code | `lua/`, `scripts/*.ps1` | `start.py`, `web/`, `python/retroarch.py`, `python/assist.py` |

The assistant first ran in BizHawk too (`scripts/assist.ps1`, still works on Windows). Because BizHawk has no macOS or
Linux version, we moved playing to RetroArch, while the model stays trained on BizHawk screenshots. We checked that
the model works on RetroArch screenshots (report, Section VI): 89.1% on a recorded Luigi Raceway race.

## Results (held-out races, `--test runs`: every 5th cup run, 51,249 images)

| Model | Accuracy | Balanced acc. | Wrong side | Report |
|---|---|---|---|---|
| Always STRAIGHT | 34.6% | 20.0% | – | |
| Logistic regression on 32×24 pixels of both screens | 51.3% | 48.9% | 11.49% | `models/ablations/linear_test_runs.txt` |
| ResNet-18 from scratch (no ImageNet weights) | 80.3% | 77.1% | 3.01% | `models/ablations/scratch_test_runs.txt` |
| ResNet-18, current screen only | 82.4% | 80.0% | 2.38% | `models/ablations/single_test_runs.txt` |
| **ResNet-18, two screens, ImageNet weights, angle side task (ours)** | **82.1%** | **79.3%** | **2.43%** | `models/direction_test_runs.txt` |

"Wrong side" = the model says left when the label is right, or the reverse: the most harmful error.
ImageNet weights help; the earlier screen (meant to show motion) does not (one run per setting, so a 0.3-point
difference is within noise).
On 4 tracks never seen in training (`--test tracks`) accuracy falls to 39.3% (always STRAIGHT: 31%), while the
held-out character Mario still scores 75–87% on known tracks (`models/ablations/resnet18_test_tracks.txt`):
the model learns the 16 tracks rather than reading any road.
The spoken cues (`python/eval_cues.py`) announce a turn a median of ~1 s before the kart starts turning.

## Repository layout

| Path | What |
|---|---|
| `lua/mk64.lua` | Memory map of Mario Kart 64 (USA): 8 player structs (position, speed, yaw, lap, effects…), course ID |
| `lua/bot.lua` | Self-driving bot: picks menus from power-on, drives Grand Prix cups, records data + replay log |
| `lua/recorder.lua` | Writes race folders (telemetry.csv, screenshots, meta.json) and the replay log |
| `lua/replay.lua` | Re-plays a recorded run bit for bit from its replay log and re-extracts the races |
| `lua/safe.lua` | Runs a script in `xpcall`, logs errors and closes the emulator (otherwise it hangs) |
| `lua/extract.lua`, `lua/overlay.lua`, `lua/assist.lua` | Human movie extraction (untested), live RAM readout, live screenshots for the BizHawk assistant |
| `scripts/*.ps1` | Windows launchers: `bot_collect.ps1` / `collect_dataset.ps1` (collection), `replay.ps1` (replay, `-Verify`), `assist.ps1`, `play.ps1`, `extract_all.ps1` |
| `data/runs/<run>/` | **Replay logs of all recorded runs** (inputs from power-on, cartridge save, race windows). The master copy of the data |
| `python/racing_line.py` | Racing line(s) from the CPU karts' laps, and the steering cue per frame |
| `python/quality.py` | Per-frame quality flag: clean, off_line, stopped, spin, off_road, wall_hit, reversing, respawn, crash, stuck |
| `python/build_dataset.py` | Race folders -> `data/dataset/index.csv` (one row per screenshot with label and metadata) |
| `python/direction_model.py` | The model (ResNet-18 with a 6-channel input, 5 classes + angle) and image loading |
| `python/train_direction.py` | Training and the held-out splits (`--test runs / val / tracks / none`), writes a report per model |
| `python/baseline_linear.py` | Logistic-regression baseline on the same splits |
| `python/eval_cues.py` | Scores the *spoken* cues against the turns the kart really makes (warning time, false cues) |
| `python/assist.py` | The voice assistant (cue rule `Cues`, live loop, playback of recorded races) |
| `python/export_onnx.py` | `models/direction.pt` -> `models/direction.onnx` |
| `python/retroarch.py`, `python/mk64.py`, `start.py`, `web/index.html` | Play on any PC: RetroArch network commands, memory map, start page |
| `python/make_voices.py`, `data/voices/` | The spoken cues (English and Swedish neural voices) |
| `python/plot_race.py`, `python/verify_replay.py`, `python/compress_frames.py`, `python/make_demos.py` | Race maps, replay check, PNG -> JPEG, recorded demo races in `demo/` |
| `models/` | `direction.pt` (trained on all data, used by the assistant), `direction.onnx`, `direction_test_runs.pt` + `.txt` (held-out evaluation), `ablations/*.txt` |

## Setup

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# NVIDIA GPU: install torch from the CUDA index, see requirements.txt
```

Tested with Python 3.14, Windows 11, an RTX 4070 laptop GPU (8 GB). The training needs ~10 GB of disk for the image cache.

**The game file.** The ROM `Mario Kart 64 (USA).z64` (SHA1 `579C48E211AE952530FFC8738709F078D5DD215E`) is copyrighted and
is not included. Put your own copy in the project folder.

**The emulator for data collection (Windows only).** BizHawk 2.11.1 (win-x64) from
https://github.com/TASEmulators/BizHawk/releases/tag/2.11.1, unpacked into `tools/BizHawk/`. It needs the .NET 4.8
and VC++ 2015-2022 x64 runtimes. In BizHawk set **Config → Preferred Cores → N64 → Mupen64Plus** and keep the default
N64 plugin settings (GLideN64). The replay logs only replay exactly with this core.

## Without the game file

The game ROM cannot be shared, so the screenshots cannot be either. Without it you can still:

- read every result: `models/*.txt` and `models/ablations/*.txt` are the reports the training scripts wrote;
- load and run the trained models: `models/direction.pt` (PyTorch) and `models/direction.onnx`;
- watch the assistant work: `py start.py` (see [PLAY.md](PLAY.md)) → **Watch recorded races** plays six recorded races
  from `demo/` with the spoken cues, using only the Python packages.

## Reproducing the results

The recorded screenshots (13.8 GB) are not in the repository: they are too big for GitHub and are images of a
copyrighted game. They are re-created exactly from the replay logs in `data/runs/` (the emulator is deterministic).
Tested: replaying a run gives telemetry identical to the original recording, and `build_dataset.py` then gives the
same labels and cue angles.

```powershell
# 1. Re-create all races from the replay logs (screenshots every 4th frame; ~2M frames, about 4 h on one emulator).
#    A quick test first: one race, ~80 s
.\scripts\replay.ps1 -Run bot28642_mushroom_cc0_c2 -Every 4 -Out data\processed
.\scripts\replay.ps1 -All -Every 4 -Out data\processed
#    or record new runs instead:  .\scripts\collect_dataset.ps1   (40 cup runs, ~2 h with 4 emulators)
#    (2 of the 44 logs hold no race and are skipped)
#    -Verify compares a replay with the recording in data\processed (we used it to check the replays are exact):
#    .\scripts\replay.ps1 -Run bot28642_mushroom_cc0_c2 -Every 4 -Verify

# 2. Labels: racing line of the CPU karts, cue 2.5 s ahead, quality flags -> data\dataset\index.csv
.\.venv\Scripts\python.exe python\build_dataset.py

# 3. Baselines, ablations and the model (each ~15 min on the GPU; the first run also builds the image cache)
.\.venv\Scripts\python.exe python\baseline_linear.py --test runs --out models\ablations\linear_test_runs.txt
.\.venv\Scripts\python.exe python\train_direction.py --test runs                      # our model, held-out runs
.\.venv\Scripts\python.exe python\train_direction.py --test runs --single --out models\ablations\single_test_runs.pt
.\.venv\Scripts\python.exe python\train_direction.py --test runs --scratch --out models\ablations\scratch_test_runs.pt
.\.venv\Scripts\python.exe python\train_direction.py --test tracks --out models\ablations\resnet18_test_tracks.pt
.\.venv\Scripts\python.exe python\train_direction.py --test val --angle-weight 0       # settings were compared on --test val
.\.venv\Scripts\python.exe python\train_direction.py --test val --arch resnet34

# 4. Spoken cues on the held-out races: cues per minute, turns announced, warning time
.\.venv\Scripts\python.exe python\eval_cues.py models\direction_test_runs.pt

# 5. Final model on all data, and the ONNX file the assistant uses
.\.venv\Scripts\python.exe python\train_direction.py --test none
.\.venv\Scripts\python.exe python\export_onnx.py
```

One early test race (`luigi_raceway__bot480617_mushroom_cc0_c0_r1`, 4,621 images, 1% of the data) was recorded before
the replay logger existed and cannot be re-created; a dataset rebuilt from `data/runs/` lacks it.

**Splits.** We never split by frame (neighbouring frames are near-duplicates). `runs`: every 5th cup run per cup
is held out (22% of the images). `val`: a different set of runs, used to choose settings. `tracks`: Sherbet Land,
Kalimari Desert, Yoshi Valley, Banshee Boardwalk and the character Mario are held out.

**Data format.** Each race folder has `telemetry.csv` (one row per frame at 60 Hz: inputs and position, speed,
yaw, lap, effects and surface of all 8 karts), `frames/*.jpg` (15 per second) and `meta.json`.
`index.csv` has one row per screenshot: `label`, `cue_angle` (degrees, + = right), `quality`, `driver`, `track`, ….

## External code, models and data

- [BizHawk](https://github.com/TASEmulators/BizHawk) 2.11.1 with the Mupen64Plus core and GLideN64 (data collection);
  [RetroArch](https://www.retroarch.com) with the Mupen64Plus-Next core (playing on any PC).
- Player struct offsets from the [n64decomp/mk64](https://github.com/n64decomp/mk64) decompilation (`common_structs.h`).
  The course ID address and the controller address were found by our own memory scans.
- [PyTorch](https://pytorch.org) and torchvision's ResNet-18 with ImageNet weights (He et al., 2016);
  [ONNX Runtime](https://onnxruntime.ai); numpy, pandas, Pillow, matplotlib, sounddevice, soundfile.
- Voices: Microsoft neural voices `en-US-JennyNeural` and `sv-SE-SofieNeural` via [edge-tts](https://github.com/rany2/edge-tts).

## Use of AI tools

We used Claude Code (Anthropic) as a coding assistant to write and debug scripts and code documentation. Details are in the appendix of the report.
