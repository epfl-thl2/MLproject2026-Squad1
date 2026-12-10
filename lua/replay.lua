-- Replays a bot run from data/runs/<run> and writes its races again.
-- Useful after adding new fields to mk64.lua. Run from replay.ps1.

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local mk = dofile(dir .. "mk64.lua")
local rec = dofile(dir .. "recorder.lua")

local RUN_DIR = assert(os.getenv("MK_REPLAY_RUN"), "MK_REPLAY_RUN is not set")
local OUT_ROOT = os.getenv("MK_OUT_ROOT") or (dir .. "../data/replayed")
local EVERY = tonumber(os.getenv("MK_FRAME_EVERY") or "0") or 0

local eh = assert(io.open(RUN_DIR .. "/eeprom.hex", "r"))
local hex = eh:read("l")
eh:close()
rec.write_eeprom_hex(hex)
local eeprom_ok = rec.eeprom_hex() == hex

local changes = rec.read_input_log(RUN_DIR .. "/inputs.csv")
local races = {}
local rf = assert(io.open(RUN_DIR .. "/races.csv", "r"))
rf:read("l")
for line in rf:lines() do
  local r, d, track, cid, s, e, rows = line:match("^(%d+),([^,]+),([^,]*),(%-?%d+),(%-?%d+),(%-?%d+),(%d+)")
  if r then
    races[#races + 1] = { race = tonumber(r), dir = d, track = track, course = tonumber(cid),
                          s = tonumber(s), e = tonumber(e), rows = tonumber(rows) }
  end
end
rf:close()
local last_frame = 0
for _, r in ipairs(races) do if r.e > last_frame then last_frame = r.e end end

emu.limitframerate(false)
pcall(client.SetSoundOn, false)

local RUN = RUN_DIR:match("([^/\\]+)[/\\]?$")
local report = io.open(OUT_ROOT .. "/" .. RUN .. "_replay_report.txt", "w")
report:write("eeprom restored: ", tostring(eeprom_ok), "\n")

local ci, pad, sx, sy = 0, {}, 0, 0
local ri, cur = 1, nil

while emu.framecount() <= last_frame do
  local frame = emu.framecount()
  while ci < #changes and changes[ci + 1].f <= frame do
    ci = ci + 1
    pad, sx, sy = changes[ci].pad, changes[ci].x, changes[ci].y
  end

  local r = races[ri]
  if r and frame >= r.s and frame <= r.e then
    local players = {}
    for i = 0, mk.NUM_PLAYERS - 1 do players[i] = mk.read_player(i) end
    local p = players[0]
    if not cur then
      local meta = string.format('{"track": "%s", "course_id": %d, "source": "bot-replay", ' ..
        '"driver": "%s", "race": %d, "frame_every": %d, "fps": 60, "replay_of": "%s"}',
        r.track, r.course, RUN:match("^sim%d") and "sim" or pad["AI"] and "ai" or "bot", r.race, EVERY, r.dir)
      cur = rec.open(OUT_ROOT .. "/" .. r.dir, meta, mk, EVERY)
    end
    if (p.type & 0xE000) == 0xC000 and p.lap < 3 then
      rec.row(cur, mk, mk.read_course(), { A = pad["A"], B = pad["B"], R = pad["R"], Z = pad["Z"],
        ["X Axis"] = sx, ["Y Axis"] = sy }, players)
    end
    if frame == r.e then
      report:write(string.format("race %d %s: rows %d (original %d) %s\n", r.race, r.dir, cur.idx, r.rows,
        cur.idx == r.rows and "OK" or "MISMATCH"))
      rec.close(cur); cur = nil; ri = ri + 1
    end
  end

  if pad["AI"] then mk.ai_drive() end
  local jp = {}
  for b, v in pairs(pad) do jp["P1 " .. b] = v end
  joypad.set(jp)
  joypad.setanalog({ ["P1 X Axis"] = sx, ["P1 Y Axis"] = sy })
  emu.frameadvance()
end

if cur then rec.close(cur) end
report:close()
client.exit()
