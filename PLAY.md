# Play Mario Kart 64 with the voice assistant

Works on Windows, macOS and Linux. You need Python 3.10 or newer and your own Mario Kart 64 (USA) `.z64` file
(the game is not included because it may not be shared).

## 1. Python

| System | Command |
|---|---|
| Windows (PowerShell) | `winget install Python.Python.3.12`, then open a new PowerShell window |
| macOS (Terminal) | `brew install python` (Homebrew: https://brew.sh) |
| Linux | Usually installed already. Check with `python3 --version` |

## 2. The project

```
git clone https://github.com/epfl-thl2/MLproject2026-Squad1.git
cd MLproject2026-Squad1
```
 Put the `.z64` (the mario kart game) file in this folder, next to `start.py`.

## 3. Start

| System | Command, in the project folder |
|---|---|
| Windows | `py start.py` |
| macOS, Linux | `python3 start.py` |

A page opens in the browser. It shows the install commands for your system (the emulator RetroArch, its
Nintendo 64 core and the Python packages), checks that everything is there, and starts the game.
Run `start.py` again after installing; from then on it is the only command you need.

Keys: arrows steer, A accelerate, S brake, D use item, W hop, Enter pause / start, Esc twice to quit.

No game file? Press **Watch recorded races** on the page. It needs only the Python packages: six recorded
races play in the page while the assistant runs on your computer and speaks its cues, in English and Swedish.
