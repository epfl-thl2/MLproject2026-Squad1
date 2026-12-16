"""Starts Mario Kart 64 in RetroArch with the voice assistant.

  python start.py              opens the start page in the browser (language, install help, checks, start)
  python start.py --lang sv    starts right away in Swedish, no page

The page is served by this script on this computer only (127.0.0.1). Close RetroArch to stop the game
and the assistant. RetroArch and its Mupen64Plus-Next core are looked for in tools/retroarch and in the
usual install places; --retroarch and --core point to them directly.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "data" / "live"
PAGE = ROOT / "web" / "index.html"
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
    roms = sorted(ROOT.glob("*.z64"))
    return next((r for r in roms if sha1(r) == ROM_SHA1), roms[0] if roms else None)


def project_python():
    for p in (ROOT / ".venv/Scripts/python.exe", ROOT / ".venv/bin/python"):
        if p.is_file():
            return str(p)
    return sys.executable


def locate(args):
    retroarch = [str(args.retroarch)] if args.retroarch else find_retroarch()
    core = args.core or (find_core(retroarch) if retroarch else None)
    return retroarch, core, args.rom or find_rom()


def check(args):
    retroarch, core, rom = locate(args)
    voices = all((ROOT / "data/voices" / lang / f"{cue}.wav").is_file() for lang in ("en", "sv") for cue in CUES)
    imports = subprocess.run([project_python(), "-c", "import numpy, PIL, onnxruntime, sounddevice, soundfile"],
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
    shots = LIVE / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    core_options = LIVE / "retroarch-core-options.cfg"
    core_options.write_text("".join(f'{k} = "{v}"\n' for k, v in CORE_SETTINGS.items()))
    settings = dict(SETTINGS, **KEYS, screenshot_directory=shots.as_posix(), core_options_path=core_options.as_posix())
    config = LIVE / "retroarch-assist.cfg"
    config.write_text("".join(f'{k} = "{v}"\n' for k, v in settings.items()))
    return config, shots, dict(settings, **CORE_SETTINGS)


def launch(args, lang):
    retroarch, core, rom = locate(args)
    config, shots, _ = write_settings()
    game = subprocess.Popen(retroarch + ["-L", str(core), str(rom), "--appendconfig", str(config)])
    assistant = subprocess.Popen([project_python(), str(ROOT / "python" / "assist.py"), "--retroarch", str(shots),
                                  "--lang", lang, "--model", str(args.model)])
    return game, assistant


def open_folder(folder):
    if SYSTEM == "Windows":
        os.startfile(folder)
    else:
        subprocess.Popen(["open" if SYSTEM == "Darwin" else "xdg-open", str(folder)])


def speak_prompt():
    try:
        import numpy as np
        import sounddevice as sd
        import soundfile as sf
        parts = [sf.read(ROOT / "data/voices" / lang / "PROMPT.wav", dtype="float32") for lang in ("en", "sv")]
        rate = parts[0][1]
        pause = np.zeros((rate // 3, parts[0][0].shape[1]), dtype="float32")
        sd.play(np.concatenate([parts[0][0], pause, parts[1][0]]), rate)
    except Exception as e:
        print(f"(no spoken prompt: {e})")


class Game:
    def __init__(self, args):
        self.args = args
        self.game = self.assistant = None
        self.lock = threading.Lock()

    def running(self):
        return self.game is not None and self.game.poll() is None

    def start(self, lang):
        with self.lock:
            if self.running():
                return {"error": "The game is already running."}
            if lang not in ("en", "sv"):
                return {"error": "Choose a language first."}
            missing = [c["name"] for c in check(self.args) if c["state"] == "missing"]
            if missing:
                return {"error": "Missing: " + ", ".join(missing) + ". See the check list."}
            self.game, self.assistant = launch(self.args, lang)
            threading.Thread(target=self.watch, args=(self.game, self.assistant), daemon=True).start()
            return {"ok": True}

    def watch(self, game, assistant):
        game.wait()
        assistant.terminate()

    def state(self):
        state = {"running": self.running()}
        if state["running"] and self.assistant.poll() is not None:
            state["error"] = f"The voice assistant stopped (code {self.assistant.returncode}). See the terminal window."
        return state

    def stop(self):
        if self.assistant is not None and self.assistant.poll() is None:
            self.assistant.terminate()


class Page(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.local():
            return
        if self.path == "/":
            threading.Thread(target=speak_prompt, daemon=True).start()
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self.json(dict(self.server.game.state(), system=SYSTEM, folder=str(ROOT)))
        elif self.path == "/api/check":
            self.json({"checks": check(self.server.game.args)})
        else:
            self.send_error(404)

    def do_POST(self):
        # the custom header keeps other websites open in the browser from starting things here
        if not self.local():
            return
        if self.headers.get("X-MK64") != "1":
            return self.send_error(403)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        game = self.server.game
        if self.path == "/api/settings":
            self.json({"settings": write_settings()[2]})
        elif self.path == "/api/start":
            self.json(game.start(body.get("lang")))
        elif self.path == "/api/open-folder":
            open_folder(ROOT)
            self.json({"ok": True})
        elif self.path == "/api/quit":
            if game.running():
                return self.json({"error": "Close the game first."})
            self.json({"ok": True})
            threading.Thread(target=self.server.shutdown).start()
        else:
            self.send_error(404)

    def local(self):
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self.send_error(403)
        return False

    def json(self, data):
        self.reply(json.dumps(data).encode(), "application/json")

    def reply(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve(args):
    url = f"http://127.0.0.1:{args.port}/"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Page)
    except OSError:
        print(f"Already running? Opening {url}")
        webbrowser.open(url)
        return
    server.game = Game(args)
    print(f"Start page: {url}  (Ctrl+C here to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.game.stop()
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
    game, assistant = launch(args, args.lang)
    try:
        game.wait()
    except KeyboardInterrupt:
        pass
    finally:
        assistant.terminate()


if __name__ == "__main__":
    main()
