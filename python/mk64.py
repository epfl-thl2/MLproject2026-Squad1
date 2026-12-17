"""Mario Kart 64 (USA) memory map, the Python twin of lua/mk64.lua."""
import struct

COURSE_ADDR = 0x800DC5A0  # which track is loaded (0-18)
PLAYER_BASE = 0x800F6990  # first of 8 player structs; p0 is us, p1..p7 the CPU karts
PLAYER_SIZE = 0xDD8
PLAYER_READ = 0x258       # enough bytes to reach the last field we use (character at 0x254)


def parse_player(b):
    """The fields we use from one player struct (the N64 is big-endian)."""
    u16 = lambda o: struct.unpack_from(">H", b, o)[0]
    s16 = lambda o: struct.unpack_from(">h", b, o)[0]
    f32 = lambda o: struct.unpack_from(">f", b, o)[0]
    return {
        "type": u16(0x000), "rank": s16(0x004), "lap": s16(0x008), "char": u16(0x254),
        "x": f32(0x014), "y": f32(0x018), "z": f32(0x01C),
        "vx": f32(0x034), "vy": f32(0x038), "vz": f32(0x03C),
        "yaw": s16(0x02E), "speed": f32(0x094), "effects": struct.unpack_from(">I", b, 0x0BC)[0],
        "pathpt": s16(0x220), "surface": u16(0x0F8),
    }


def read_player(memory, i):
    """Player i from anything with read(addr, n), e.g. retroarch.RetroArch."""
    return parse_player(memory.read(PLAYER_BASE + i * PLAYER_SIZE, PLAYER_READ))


def read_course(memory):
    return struct.unpack(">H", memory.read(COURSE_ADDR, 2))[0]


def racing(p):
    """True while this kart is in a race and driven by the player."""
    # 0x2000 = intro and countdown, 0x1000 = the game drives the kart (title-screen demo, after the finish)
    return p["type"] & 0xF000 == 0xC000 and p["lap"] < 3
