"""Starts Mario Kart 64 in RetroArch with the voice assistant.

  python start.py              opens the start page in the browser (language, install help, checks, start)
  python start.py --lang sv    starts right away in Swedish, no page

Without the game file, the page can still play the recorded races in demo/ with the assistant.

The page is served by this script on this computer only (127.0.0.1). Close RetroArch to stop the game
and the assistant. RetroArch and its Mupen64Plus-Next core are looked for in tools/retroarch and in the
usual install places; --retroarch and --core point to them directly.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "data" / "live"
PAGE = ROOT / "web" / "index.html"
DEMO = ROOT / "demo"
SYSTEM = platform.system()
CORE = {"Windows": "mupen64plus_next_libretro.dll", "Darwin": "mupen64plus_next_libretro.dylib"}.get(
    SYSTEM, "mupen64plus_next_libretro.so")
FLATPAK = ["flatpak", "run", "org.libretro.RetroArch"]
WSL = "microsoft" in platform.release().lower()    # Linux running inside Windows
ROM_SHA1 = "579C48E211AE952530FFC8738709F078D5DD215E"
CUES = ("HARD_LEFT", "LEFT", "RIGHT", "HARD_RIGHT")

# put on top of the player's own RetroArch settings for this session only:
# without config_save_on_exit = false, RetroArch would write them into the player's config when it closes
SETTINGS = {
    "config_save_on_exit": "false",
    "network_cmd_enable": "true",
    "network_cmd_port": "55355",
    "auto_screenshot_filename": "false",
    "notification_show_screenshot": "false",
    "notification_show_screenshot_flash": "2",
    "video_gpu_screenshot": "true",
    "pause_nonactive": "false",
    "quit_press_twice": "true",
    "global_core_options": "true",
    "game_specific_options": "false",
    # speed keys off: Space, L and E are too easy to hit while racing
    "input_toggle_fast_forward": "nul",
    "input_hold_fast_forward": "nul",
    "input_hold_slowmotion": "nul",
}
# RetroArch's WASAPI driver cannot open some headsets (7.1 USB ones): the game then has no sound and
# runs twice as fast. XAudio2 lets Windows convert the sound for any device
if SYSTEM == "Windows":
    SETTINGS["audio_driver"] = "xaudio"
# keyboard like in BizHawk: arrows = stick, A = A, S = B, D = Z, Q / W = L / R, Enter = Start.
# The core reads the N64 A from RetroPad B, B from Y and Z from L2. Gamepads use the _btn / _axis
# settings, which stay as they are
KEYS = {
    "input_player1_b": "a",
    "input_player1_y": "s",
    "input_player1_l2": "d",
    "input_player1_a": "nul",
    "input_player1_x": "nul",
    "input_player1_r2": "nul",
    "input_player1_l": "q",
    "input_player1_r": "w",
    "input_player1_start": "enter",
    "input_player1_select": "nul",
    "input_player1_up": "up",
    "input_player1_down": "down",
    "input_player1_left": "left",
    "input_player1_right": "right",
    "input_player1_l_x_minus": "left",
    "input_player1_l_x_plus": "right",
    "input_player1_l_y_minus": "nul",
    "input_player1_l_y_plus": "nul",
    "input_player1_r_x_minus": "nul",
    "input_player1_r_x_plus": "nul",
    "input_player1_r_y_minus": "nul",
    "input_player1_r_y_plus": "nul",
}
# the core options come from our own file, so the player's core settings stay as they are.
# 320x240 is the resolution the model was trained on
CORE_SETTINGS = {"mupen64plus-43screensize": "320x240"}


def find_retroarch():
    """The command that starts RetroArch on this computer, as a list, or None."""
    home = Path.home()
    if SYSTEM == "Windows":
        places = [ROOT / "tools/retroarch/retroarch.exe", Path("C:/RetroArch-Win64/retroarch.exe"),
                  Path(os.environ.get("APPDATA", "")) / "RetroArch/retroarch.exe"]
    elif SYSTEM == "Darwin":
        places = [ROOT / "tools/retroarch/RetroArch.app/Contents/MacOS/RetroArch",
                  Path("/Applications/RetroArch.app/Contents/MacOS/RetroArch"),
                  home / "Applications/RetroArch.app/Contents/MacOS/RetroArch"]
    else:
        places = [ROOT / "tools/retroarch/retroarch"]
    for p in places:
        if p.is_file():
            return [str(p)]
    if shutil.which("retroarch"):
        return [shutil.which("retroarch")]
    if SYSTEM == "Linux" and shutil.which("flatpak"):
        if subprocess.run(["flatpak", "info", "org.libretro.RetroArch"], capture_output=True).returncode == 0:
            return FLATPAK
    return None


def find_core(retroarch):
    """The Mupen64Plus-Next core file, in the usual places of each system, or None."""
    home = Path.home()
    places = [ROOT / "tools/retroarch/cores"]
    if retroarch != FLATPAK:
        places.append(Path(retroarch[0]).parent / "cores")
    places += [home / "Library/Application Support/RetroArch/cores", home / ".config/retroarch/cores",
               home / ".var/app/org.libretro.RetroArch/config/retroarch/cores",
               Path("/usr/lib/x86_64-linux-gnu/libretro"), Path("/usr/lib/libretro"), Path("/usr/local/lib/libretro")]
    for folder in places:
        if (folder / CORE).is_file():
            return folder / CORE
    return None


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest().upper()


def find_rom():
    """The .z64 next to start.py, preferring the exact USA version."""
    roms = sorted(p for p in ROOT.iterdir() if p.suffix.lower() == ".z64")
    return next((r for r in roms if sha1(r) == ROM_SHA1), roms[0] if roms else None)


def project_python():
    """The Python of the project's .venv if there is one, else this one."""
    for p in (ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python"):
        if p.is_file():
            return str(p)
    return sys.executable


def locate(args):
    retroarch = [str(args.retroarch)] if args.retroarch else find_retroarch()
    core = args.core or (find_core(retroarch) if retroarch else None)
    return retroarch, core, args.rom or find_rom()


def check(args):
    """The check list on the page: one item per thing the game needs, ok / warn / missing."""
    retroarch, core, rom = locate(args)
    voices = all((ROOT / "data/voices" / lang / f"{cue}.wav").is_file() for lang in ("en", "sv") for cue in CUES)
    imports = subprocess.run([project_python(), "-c", "import numpy, pandas, PIL, onnxruntime, sounddevice, soundfile"],
                             capture_output=True, text=True)
    packages = imports.returncode == 0
    why = (imports.stderr.strip().splitlines() or [""])[-1]
    if packages:
        speaker = subprocess.run([project_python(), "-c", "import sounddevice; sounddevice.query_devices(kind='output')"],
                                 capture_output=True, text=True)
        no_sound = (speaker.stderr.strip().splitlines() or [""])[-1] if speaker.returncode else ""

    def item(name, state, text):
        return {"name": name, "state": state, "text": text}

    items = [
        item("RetroArch", "ok", " ".join(retroarch)) if retroarch else
        item("RetroArch", "missing", "Not installed. Use the install command above."),
        item("Nintendo 64 core", "ok", str(core)) if core else
        item("Nintendo 64 core", "missing", "Not found. Download it inside RetroArch (see above)."),
    ]
    if not rom or not rom.is_file():
        items.append(item("Game (ROM)", "missing", f"Put Mario Kart 64 (USA).z64 in {ROOT}"))
    elif sha1(rom) != ROM_SHA1:
        items.append(item("Game (ROM)", "warn", f"{rom.name} is not the USA version the assistant was made for."))
    else:
        items.append(item("Game (ROM)", "ok", rom.name))
    items += [
        item("Model", "ok", args.model.name) if args.model.is_file() else
        item("Model", "missing", f"No {args.model.name} in models/. Make it with: python python/export_onnx.py"),
        item("Voices", "ok", "English and Swedish") if voices else
        item("Voices", "missing", "Make them with: python python/make_voices.py (needs internet once)"),
        item("Python packages", "ok", project_python()) if packages else
        item("Python packages", "missing", f"Install them with the command above. ({why})"),
    ]
    if packages:
        hint = " Run the WSL sound step above." if WSL else ""
        items.append(item("Sound output", "missing", f"No speakers or headphones found.{hint} ({no_sound})") if no_sound
                     else item("Sound output", "ok", "found"))
    return items


def write_settings():
    """Write our RetroArch settings into data/live/ (they go on top of the player's own config)."""
    shots = LIVE / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    core_options = LIVE / "retroarch-core-options.cfg"
    core_options.write_text("".join(f'{k} = "{v}"\n' for k, v in CORE_SETTINGS.items()))
    settings = dict(SETTINGS, **KEYS, screenshot_directory=shots.as_posix(), core_options_path=core_options.as_posix())
    config = LIVE / "retroarch-assist.cfg"
    config.write_text("".join(f'{k} = "{v}"\n' for k, v in settings.items()))
    return config, shots, dict(settings, **CORE_SETTINGS)


def tell_retroarch(command, answer=True):
    """Send a network command; returns the answer, or "" if RetroArch is not there."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.settimeout(0.5)
        try:
            s.sendto(command.encode(), ("127.0.0.1", int(SETTINGS["network_cmd_port"])))
            return s.recv(4096).decode().strip() if answer else ""
        except OSError:
            return ""


def game_frames():
    # the game's own frame counter; the core keeps memory as little-endian 32-bit words
    reply = tell_retroarch("READ_CORE_MEMORY 800DC54C 4").split()
    if len(reply) != 6 or reply[2] == "-1":
        return None
    return int("".join(reversed(reply[2:])), 16)


def stuck(game, wait=20):
    """Waits until the game runs. True if it stays still for `wait` seconds: now and then
    RetroArch opens with a black screen and never starts the game."""
    last, changed = None, time.monotonic()
    while game.poll() is None:
        frames = game_frames()
        if frames is not None and frames > 60:
            return False
        if frames != last or "PAUSED" in tell_retroarch("GET_STATUS"):
            last, changed = frames, time.monotonic()
        elif time.monotonic() - changed > wait:
            return True
        time.sleep(0.5)
    return False


def close(game):
    for _ in range(2):    # quit_press_twice: RetroArch wants QUIT twice
        tell_retroarch("QUIT", answer=False)
        time.sleep(0.5)
    try:
        game.wait(5)
    except subprocess.TimeoutExpired:
        game.kill()
        game.wait()


def open_folder(folder):
    if SYSTEM == "Windows":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if SYSTEM == "Darwin" else "xdg-open", str(folder)])


class Game:
    """RetroArch and the voice assistant, started together and stopped together."""

    def __init__(self, args):
        self.args = args
        self.game = self.assistant = self.thread = self.problem = None
        self.lock = threading.Lock()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, lang):
        with self.lock:
            if self.running():
                return {"error": "The game is already running."}
            if lang not in ("en", "sv"):
                return {"error": "Choose a language first."}
            missing = [c["name"] for c in check(self.args) if c["state"] == "missing"]
            if missing:
                return {"error": "Missing: " + ", ".join(missing) + ". See the check list."}
            if tell_retroarch("GET_STATUS"):
                return {"error": "Another RetroArch is already open. Close it first."}
            retroarch, core, rom = locate(self.args)
            config, shots, _ = write_settings()
            command = retroarch + ["-L", str(core), str(rom), "--appendconfig", str(config)]
            self.game = subprocess.Popen(command)
            self.assistant = subprocess.Popen([project_python(), str(ROOT / "python" / "assist.py"), "--retroarch",
                                               str(shots), "--lang", lang, "--model", str(self.args.model)])
            self.problem = None
            self.thread = threading.Thread(target=self.watch, args=(command,), daemon=True)
            self.thread.start()
            return {"ok": True}

    def watch(self, command):
        # restarts RetroArch if it opens on a black screen, and stops the assistant when the game closes
        for attempt in range(3):
            if not stuck(self.game):
                break
            close(self.game)
            if attempt == 2:
                self.problem = ("RetroArch stayed on a black screen three times. Press Start game to try again, "
                                "or restart the computer if it keeps happening.")
                break
            print("RetroArch opened with a black screen, starting it again")
            self.game = subprocess.Popen(command)
        self.game.wait()
        self.assistant.terminate()

    def state(self):
        state = {"running": self.running()}
        if self.problem:
            state["error"] = self.problem
        elif state["running"] and self.assistant.poll() is not None:
            state["error"] = f"The voice assistant stopped (code {self.assistant.returncode}). See the terminal window."
        return state

    def stop(self):
        if self.assistant is not None and self.assistant.poll() is None:
            self.assistant.terminate()


class Demo:
    """Plays the recorded races in demo/ with the assistant, one after the other. No game file needed:
    the page shows the screenshots and the assistant speaks the cues, like during a real race."""

    def __init__(self, args):
        self.args = args
        self.race = self.thread = self.problem = None
        self.images, self.now = {}, (None, "-")
        self.stopped = self.skipped = False

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self):
        if self.running():
            return {"error": "The recorded races are already playing."}
        races = sorted(DEMO.glob("*/meta.json"))
        if not races:
            return {"error": "There are no recorded races in the demo folder."}
        self.stopped, self.problem, self.race = False, None, "Loading the assistant..."
        self.thread = threading.Thread(target=self.play, args=(races,), daemon=True)
        self.thread.start()
        return {"ok": True}

    def play(self, races):
        # the assistant runs in here, so the model and the voices load only once for all the races
        voices = {}
        try:
            sys.path.insert(0, str(ROOT / "python"))
            import assist
            model = assist.Model(self.args.model)
            voices = {lang: assist.Voice(ROOT / "data" / "voices" / lang) for lang in ("en", "sv")}
            for number, meta in enumerate(races, 1):
                if self.stopped:
                    break
                folder, race = meta.parent, json.loads(meta.read_text())
                with open(folder / "telemetry.csv", newline="") as f:
                    self.images = {row["frame"]: folder / row["image"] for row in csv.DictReader(f)}
                language = {"en": "English", "sv": "Swedish"}[race["lang"]]
                self.race = f"Race {number} of {len(races)}: {race['track']}, {race['character']}, {language} voice"
                self.skipped = False
                self.watch(assist, model, folder, voices[race["lang"]])
        except (Exception, SystemExit) as e:
            self.problem = f"The assistant could not play the races ({e}). See the check list."
        finally:
            for voice in voices.values():
                voice.stream.close()
            self.race, self.now = None, (None, "-")

    def watch(self, assist, model, folder, voice):
        cues, shown, shown_at = assist.Cues(), "-", 0.0
        for t, now in assist.predictions(assist.race_frames(folder, model), model):
            if self.skipped or self.stopped:
                return
            cue = cues.update(now, t)
            if cue:
                voice.say(cue)
                shown, shown_at = cue, t
            elif t - shown_at > 1:    # the page shows a cue for a second
                shown = "-"
            self.now = (str(round(t * 60)), shown)

    def frame(self):
        """The screenshot being played now (JPEG bytes) and the cue to show under it."""
        frame, cue = self.now
        try:
            return self.images[frame].read_bytes(), cue
        except (KeyError, OSError):
            return b"", cue

    def skip(self):
        self.skipped = True

    def stop(self):
        self.stopped = True


class Page(BaseHTTPRequestHandler):
    """The start page (web/index.html) and the small API its buttons call."""

    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            state = dict(self.server.game.state(), demo=self.server.demo.running(), system=SYSTEM, folder=str(ROOT))
            if self.server.demo.problem:
                state["error"] = self.server.demo.problem
            self.json(state)
        elif self.path == "/api/check":
            self.json({"checks": check(self.server.game.args)})
        elif self.path == "/api/demo/frame":
            demo = self.server.demo
            if not demo.running():
                return self.send_error(404)
            image, cue = demo.frame()
            self.reply(image, "image/jpeg", {"X-Race": demo.race or "", "X-Cue": cue})
        else:
            self.send_error(404)

    def do_POST(self):
        # the custom header keeps other websites open in the browser from starting things here
        if not self.local():
            return
        if self.headers.get("X-MK64") != "1":
            return self.send_error(403)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        game, demo = self.server.game, self.server.demo
        if self.path == "/api/settings":
            self.json({"settings": write_settings()[2]})
        elif self.path == "/api/start":
            self.json({"error": "Stop the recorded races first."} if demo.running() else game.start(body.get("lang")))
        elif self.path == "/api/demo":
            self.json({"error": "Close the game first."} if game.running() else demo.start())
        elif self.path == "/api/demo/next":
            demo.skip()
            self.json({"ok": True})
        elif self.path == "/api/demo/stop":
            demo.stop()
            self.json({"ok": True})
        elif self.path == "/api/open-folder":
            open_folder(ROOT)
            self.json({"ok": True})
        elif self.path == "/api/quit":
            if game.running():
                return self.json({"error": "Close the game first."})
            demo.stop()
            self.json({"ok": True})
            threading.Thread(target=self.server.shutdown).start()
        else:
            self.send_error(404)

    def local(self):
        """Only answer requests addressed to this computer (blocks DNS-rebinding tricks)."""
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self.send_error(403)
        return False

    def json(self, data):
        self.reply(json.dumps(data).encode(), "application/json")

    def reply(self, body, kind, headers=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass    # the page was reloaded or closed before the answer came

    def log_message(self, *args):
        pass


def serve(args):
    """Run the start page until Ctrl+C or the page's close button."""
    url = f"http://127.0.0.1:{args.port}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Page)
    except OSError:
        print(f"Already running? Opening {url}")
        webbrowser.open(url)
        return
    server.game, server.demo = Game(args), Demo(args)
    print(f"Start page: {url}  (Ctrl+C here to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.game.stop()
        server.demo.stop()
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=["en", "sv"])
    ap.add_argument("--retroarch", type=Path)
    ap.add_argument("--core", type=Path)
    ap.add_argument("--rom", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "direction.onnx")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    # the assistant's packages live in .venv: run this script with that Python too
    if project_python() != sys.executable and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        try:
            sys.exit(subprocess.call([project_python(), __file__] + sys.argv[1:]))
        except KeyboardInterrupt:
            sys.exit(0)

    if not args.lang:
        return serve(args)
    missing = [f"{c['name']}: {c['text']}" for c in check(args) if c["state"] == "missing"]
    if missing:
        sys.exit("\n".join(missing))
    game = Game(args)
    started = game.start(args.lang)
    if "error" in started:
        sys.exit(started["error"])
    try:
        while game.running():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        game.stop()
    if game.problem:
        sys.exit(game.problem)


if __name__ == "__main__":
    main()
