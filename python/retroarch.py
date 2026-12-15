"""Talks to a running RetroArch through its network commands (Settings > Network > Network Commands)."""
import io
import socket
import time

from PIL import Image


class RetroArch:
    def __init__(self, host="127.0.0.1", port=55355, timeout=0.5):
        self.address, self.timeout = (host, port), timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(timeout)

    def send(self, command):
        self.sock.sendto(command.encode(), self.address)

    def ask(self, command):
        self._drop_old_replies()
        self.send(command)
        return self.sock.recv(65536).decode().strip()

    def _drop_old_replies(self):
        self.sock.setblocking(False)
        try:
            while True:
                self.sock.recv(65536)
        except OSError:
            pass
        finally:
            self.sock.settimeout(self.timeout)

    def status(self):
        return self.ask("GET_STATUS").removeprefix("GET_STATUS").strip()

    def read(self, addr, n):
        # the N64 core keeps memory as little-endian 32-bit words: read whole words and flip each one
        start = addr & ~3
        size = (addr + n + 3 & ~3) - start
        reply = self.ask(f"READ_CORE_MEMORY {start:X} {size}").split()
        if len(reply) < 3 or reply[2] == "-1" or int(reply[1], 16) != start:
            raise OSError(f"RetroArch could not read {addr:X}: {' '.join(reply)}")
        raw = bytes.fromhex("".join(reply[2:]))
        words = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
        return words[addr - start:addr - start + n]

    def screenshot(self):
        self.send("SCREENSHOT")


class Screenshots:
    """Asks RetroArch for screenshots, at most `rate` per second and only one at a time
    (RetroArch needs ~0.2 s to save one; piling up requests makes the game stutter),
    and hands out each new screenshot once it is completely written."""

    def __init__(self, retroarch, folder, rate=15, give_up=0.5):
        self.ra, self.folder, self.every, self.give_up = retroarch, folder, 1 / rate, give_up
        self.folder.mkdir(parents=True, exist_ok=True)
        self.clear()

    def clear(self):
        for f in self.folder.glob("*.png"):
            remove(f)
        self.asked, self.next, self.last = None, 0.0, None

    def poll(self):
        now = time.monotonic()
        waiting = self.asked is not None and now - self.asked < self.give_up
        if not waiting and now >= self.next:
            self.ra.screenshot()
            self.asked = now
        img = self._newest()
        if img is not None:
            self.next = (self.asked or now) + self.every
            self.asked = None
        return img

    def _newest(self):
        try:
            files = sorted(self.folder.glob("*.png"), key=lambda f: f.stat().st_mtime_ns)
            if not files:
                return None
            stat = files[-1].stat()
            key = (files[-1].name, stat.st_mtime_ns, stat.st_size)
            if key == self.last:
                return None
            img = Image.open(io.BytesIO(files[-1].read_bytes()))
            img.load()
        except OSError:
            return None   # still being written, try again on the next poll
        self.last = key
        for old in files[:-1]:
            remove(old)
        return img.convert("RGB")


def remove(path):
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        pass
