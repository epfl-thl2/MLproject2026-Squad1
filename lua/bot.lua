-- MK64 bot: goes through the menus, races a GP cup by following the CPU karts
-- and records every race. Settings come from env vars (see bot_collect.ps1).
-- Also writes a replay log to data/runs/<run>/ so replay.lua can redo the run.

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local mk = dofile(dir .. "mk64.lua")
local rec = dofile(dir .. "recorder.lua")

local function env(k, d)
  local v = os.getenv(k)
  if v == nil or v == "" then return d end
  return v
end
local CUP      = tonumber(env("MK_CUP", "0"))
local CC       = tonumber(env("MK_CC", "0"))
local CHAR     = tonumber(env("MK_CHAR", "0"))
local SEED     = tonumber(env("MK_SEED", "1"))
local RACES    = tonumber(env("MK_RACES", "4"))
local EVERY    = tonumber(env("MK_FRAME_EVERY", "2"))
local MAXF     = tonumber(env("MK_MAX_FRAMES", "240000"))
local RUN      = env("MK_RUN_ID", "bot" .. SEED)
local OUT_ROOT = env("MK_OUT_ROOT", dir .. "../data/processed")
local RUNS_ROOT = env("MK_RUNS_ROOT", dir .. "../data/runs")
local DEBUG    = env("MK_DEBUG", "0") == "1"
local DRIVER   = env("MK_DRIVER", "bot")

local COURSES = mk.COURSES
local CRASH, AIRBORNE = 0x0D000000, 0x8

math.randomseed(SEED)
local function rnd(a, b) return a + (b - a) * math.random() end

-- random driving style per run
local STYLE = {
  gain      = rnd(3.0, 5.5),    -- stick per degree of error
  look_base = rnd(25, 45),      -- lookahead when stopped
  look_k    = rnd(8, 14),       -- lookahead per unit of speed
  offset    = rnd(-8, 8),       -- side offset from the CPU line
  noise     = rnd(5, 25),
  item_gap  = math.floor(rnd(120, 360)),
}
local STEER_SIGN = tonumber(env("MK_STEER_SIGN", "1"))

-- simulated blind player (driver "sim"): steers only from the assistant's cues, late and imprecise.
-- "spoken" hears the spoken cues and steers for a while after each; "continuous" follows the cue
-- of every screenshot, like a steady left/right tone.
local SIM_DIR = env("MK_SIM_DIR", "")
local SIM = { listen = env("MK_LISTEN", "mix"), delay = 0, strength = 0, turn_time = 0 }
if DRIVER == "sim" then
  SIM.delay = math.floor(rnd(0.3, 0.7) * 60)
  SIM.strength = rnd(80, 127)
  SIM.turn_time = math.floor(rnd(0.5, 1.0) * 60)
  if SIM.listen == "mix" then SIM.listen = math.random() < 0.5 and "spoken" or "continuous" end
end
local CUE_STICK = { HARD_LEFT = -1, LEFT = -0.5, STRAIGHT = 0, RIGHT = 0.5, HARD_RIGHT = 1 }
local heard, sim_target, sim_until, sim_stick, sim_shot = {}, 0, 0, 0, 0

-- hands the screen to python/assist.py --sim and waits for its cue
local function ask_assistant(frame, char)
  sim_shot = sim_shot + 1
  local name = "screen" .. (sim_shot % 3) .. ".png"
  client.screenshot(SIM_DIR .. "/" .. name)
  local f = io.open(SIM_DIR .. "/latest.txt", "w")
  f:write(frame, " ", char, " ", name, "\n")
  f:close()
  local start = os.clock()
  while os.clock() - start < 20 do
    local h = io.open(SIM_DIR .. "/cue.txt", "r")
    if h then
      local fr, cue, spoken = (h:read("a") or ""):match("^(%d+) (%S+) (%S+)\n")
      h:close()
      if tonumber(fr) == frame then return cue, spoken end
    end
  end
  error("no answer from assist.py for frame " .. frame)
end

-- menu inputs: frame, button
local sched = {}
local function press(f, b, hold) sched[#sched + 1] = { f = f, b = b, h = hold or 4 } end
press(820, "Start")
press(1000, "A")                                  -- 1P
press(1080, "A")                                  -- Mario GP
for i = 1, CC do press(1100 + 25 * i, "DPad D") end
press(1180, "A")                                  -- cc
press(1260, "A")
local t = 1440
for i = 1, CHAR % 4 do press(t, "DPad R"); t = t + 30 end
if CHAR >= 4 then press(t, "DPad D"); t = t + 30 end
press(t + 20, "A")                                -- character
press(t + 100, "A")
t = t + 400
for i = 1, CUP do press(t, "DPad R"); t = t + 60 end
press(t + 40, "A")                                -- cup
press(t + 120, "A")
local NAV_END = t + 200

-- trails left by the CPU karts
local SPACING2 = 6 * 6
local JUMP2 = 120 * 120
local segs = {}
local active = {}

local function new_seg(i)
  local s = { xs = {}, zs = {}, n = 0, near = 1, kart = i }
  segs[#segs + 1] = s
  active[i] = s
  return s
end

local function reset_trails() segs = {}; active = {} end

local function add_point(i, x, z)
  local s = active[i] or new_seg(i)
  if s.n > 0 then
    local dx, dz = x - s.xs[s.n], z - s.zs[s.n]
    local d2 = dx * dx + dz * dz
    if d2 < SPACING2 then return end
    if d2 > JUMP2 then s = new_seg(i) end   -- respawn
  end
  s.n = s.n + 1
  s.xs[s.n] = x
  s.zs[s.n] = z
end

local function nearest(s, x, z, full)
  local lo, hi = 1, s.n
  if not full then lo = math.max(1, s.near - 30); hi = math.min(s.n, s.near + 80) end
  local best, bj = math.huge, lo
  for j = lo, hi do
    local dx, dz = s.xs[j] - x, s.zs[j] - z
    local d2 = dx * dx + dz * dz
    if d2 < best then best, bj = d2, j end
  end
  s.near = bj
  return bj, math.sqrt(best)
end

-- point L units ahead on the closest trail; any_dir also allows trails going the other way
local function find_target(x, z, hx, hz, L, full, maxd, any_dir)
  local bestd, tx, tz = maxd, nil, nil
  for _, s in ipairs(segs) do
    if s.n >= 3 then
      local j, d = nearest(s, x, z, full)
      if d < bestd and j < s.n then
        local ux, uz = s.xs[j + 1] - s.xs[j], s.zs[j + 1] - s.zs[j]
        if any_dir or ux * hx + uz * hz > 0 then
          local acc, k = 0, j
          while k < s.n and acc < L do
            local ax, az = s.xs[k + 1] - s.xs[k], s.zs[k + 1] - s.zs[k]
            acc = acc + math.sqrt(ax * ax + az * az)
            k = k + 1
          end
          if acc >= L then
            local kx, kz = s.xs[k] - s.xs[k - 1], s.zs[k] - s.zs[k - 1]
            local kl = math.sqrt(kx * kx + kz * kz)
            if kl > 0 then kx, kz = kx / kl, kz / kl end
            bestd = d
            tx = s.xs[k] - kz * STYLE.offset
            tz = s.zs[k] + kx * STYLE.offset
          end
        end
      end
    end
  end
  return tx, tz
end

local log, race_idx, race_frame = nil, 0, 0
local race_course, race_dirname = nil, nil
local dbg = nil
if DEBUG then dbg = io.open(OUT_ROOT .. "/" .. RUN .. "_debug.txt", "w") end

local RUN_DIR = RUNS_ROOT .. "/" .. RUN
rec.mkdir(RUN_DIR)
local inlog = assert(io.open(RUN_DIR .. "/inputs.csv", "w"))
inlog:write("frame,buttons,x,y\n")
local races_csv = assert(io.open(RUN_DIR .. "/races.csv", "w"))
races_csv:write("race,dir,track,course_id,start_frame,end_frame,rows\n")
local START_FRAME = emu.framecount()
local eh = io.open(RUN_DIR .. "/eeprom.hex", "w")
eh:write(rec.eeprom_hex(), "\n")
eh:close()

local function start_log(course)
  race_idx = race_idx + 1
  race_frame = 0
  race_course = course
  local track = COURSES[course] or ("course" .. course)
  race_dirname = string.format("%s__%s_r%d", track, RUN, race_idx)
  local meta = string.format('{"track": "%s", "course_id": %d, "source": "bot", "driver": "%s", "run": "%s", ' ..
    '"race": %d, "cup": %d, "cc": %d, "char": %d, "seed": %d, "frame_every": %d, "fps": 60, ' ..
    '"replay_log": "data/runs/%s"}', track, course, DRIVER, RUN, race_idx, CUP, CC, CHAR, SEED, EVERY, RUN)
  log = rec.open(OUT_ROOT .. "/" .. race_dirname, meta, mk, EVERY)
end

local function stop_log()
  if not log then return end
  races_csv:write(string.format("%d,%s,%s,%d,%d,%d,%d\n", race_idx, race_dirname,
    COURSES[race_course] or "", race_course, log.first or -1, log.last or -1, log.idx))
  races_csv:flush()
  inlog:flush()
  rec.close(log)
  log = nil
end

local function write_row(course, inputs, players)
  rec.row(log, mk, course, inputs, players)
  race_frame = race_frame + 1
end

emu.limitframerate(false)
pcall(client.SetSoundOn, false)

local hx, hz = 1, 0
local noise = 0
local reverse_left, moved, lost, grace, unsticks = 0, false, 0, 0, 0
local hist_x, hist_z = {}, {}
local RACE_MAX = 60 * 60 * tonumber(env("MK_RACE_MINUTES", "10"))
local racing = false
local finished_races = 0
local last_course, retries = nil, 0
local MAX_RETRIES = tonumber(env("MK_MAX_RETRIES", DRIVER == "ai" and "3" or "1"))
local post_race = 0
local last_sig = nil

for f = 0, MAXF do
  local pad, stick = {}, 0
  local players = {}
  for i = 0, mk.NUM_PLAYERS - 1 do players[i] = mk.read_player(i) end
  local p = players[0]
  local course = mk.read_course()

  if f < NAV_END then
    for _, s in ipairs(sched) do
      if f >= s.f and f < s.f + s.h then pad[s.b] = true end
    end
  else
    local now_racing = (p.type & 0xC000) == 0xC000 and COURSES[course] ~= nil and p.lap < 3
    if now_racing and not racing then
      reset_trails(); start_log(course)
      hx, hz, reverse_left, moved, lost, grace = 1, 0, 0, false, 0, 240
      hist_x, hist_z = {}, {}
      heard, sim_target, sim_until, sim_stick = {}, 0, 0, 0
    elseif racing and not now_racing then
      stop_log(); post_race = 0
      -- 5th-8th place gives "Retry", which replays the same track
      local place = 1
      for i = 1, mk.NUM_PLAYERS - 1 do
        if players[i].lap >= 3 then place = place + 1 end
      end
      if course ~= last_course then retries = 0; finished_races = finished_races + 1 end
      if place > 4 then retries = retries + 1 end
      last_course = course
      if finished_races >= RACES or retries > MAX_RETRIES then break end
    end
    racing = now_racing

    local go = racing and (p.type & 0x2000) == 0   -- 0x2000 = intro/countdown
    if go then
      for i = 1, mk.NUM_PLAYERS - 1 do
        local q = players[i]
        if q.x and q.z and (q.type & 0x8000) ~= 0 then add_point(i, q.x, q.z) end
      end
      local vx, vz = p.vx or 0, p.vz or 0
      local v = math.sqrt(vx * vx + vz * vz)
      if v > 0.5 then moved = true end
      local yr = p.yaw * math.pi / 32768
      hx, hz = -math.sin(yr), math.cos(yr)
      local L = STYLE.look_base + STYLE.look_k * v
      local full = f % 30 == 0
      local tx, tz = find_target(p.x, p.z, hx, hz, L, full, 60, false)
      if not tx then tx, tz = find_target(p.x, p.z, hx, hz, L, true, 400, true) end
      if tx then lost = 0 else lost = lost + 1 end

      noise = noise * 0.97 + rnd(-1, 1) * STYLE.noise * 0.25
      if tx then
        local dx, dz = tx - p.x, tz - p.z
        local ang = math.deg(math.atan(hx * dz - hz * dx, hx * dx + hz * dz))
        stick = STEER_SIGN * STYLE.gain * ang + noise
        pad["A"] = true
      elseif lost > 240 then
        pad["A"] = true
      end
      if DRIVER == "sim" then
        if emu.framecount() % 4 == 0 then
          local cue, spoken = ask_assistant(emu.framecount(), p.char)
          heard[#heard + 1] = { at = f + SIM.delay, cue = cue, spoken = spoken }
        end
        while heard[1] and heard[1].at <= f do
          local h = table.remove(heard, 1)
          if SIM.listen == "continuous" then
            sim_target = CUE_STICK[h.cue]
          elseif h.spoken ~= "-" then
            sim_target = CUE_STICK[h.spoken]
            sim_until = f + SIM.turn_time * (math.abs(sim_target) == 1 and 1.5 or 1)
          end
        end
        if SIM.listen == "spoken" and f > sim_until then sim_target = 0 end
        sim_stick = sim_stick + (sim_target * SIM.strength - sim_stick) * 0.2
        stick = sim_stick + noise
        pad["A"] = true
      end
      -- stuck check: less than 40 units in 1.5 s -> reverse for a bit
      local slot = race_frame % 90
      local ox, oz = hist_x[slot], hist_z[slot]
      hist_x[slot], hist_z[slot] = p.x, p.z
      if (p.effects & (CRASH | AIRBORNE)) ~= 0 then grace = 150 end
      if grace > 0 then grace = grace - 1 end
      if moved and ox and grace == 0 and reverse_left == 0 then
        local dx, dz = p.x - ox, p.z - oz
        if dx * dx + dz * dz < 40 * 40 then
          reverse_left = math.floor(rnd(40, 70)); grace = reverse_left + 150; unsticks = unsticks + 1
        end
      end
      if reverse_left > 0 then
        reverse_left = reverse_left - 1
        pad["A"] = nil; pad["B"] = true; stick = -stick
      end
      if race_frame > RACE_MAX then
        print("bot.lua: race took too long, giving up on this run")
        break
      end
      if race_frame % STYLE.item_gap == STYLE.item_gap - 1 then pad["Z"] = true end
      if DRIVER == "ai" then pad, stick = { AI = true }, 0 end
      stick = math.max(-127, math.min(127, math.floor(stick + 0.5)))
      write_row(course, { A = pad["A"], B = pad["B"], R = pad["R"], Z = pad["Z"],
                          ["X Axis"] = stick, ["Y Axis"] = 0 }, players)
    elseif not racing then
      -- results screens: tap A
      post_race = post_race + 1
      if post_race % 40 < 4 then pad["A"] = true end
    end
  end

  if pad["AI"] then mk.ai_drive() end
  local jp = {}
  for b, v in pairs(pad) do jp["P1 " .. b] = v end
  joypad.set(jp)
  joypad.setanalog({ ["P1 X Axis"] = stick, ["P1 Y Axis"] = 0 })
  local sig = rec.input_signature(pad, stick, 0)
  if sig ~= last_sig then
    inlog:write(emu.framecount(), ",", sig, "\n")
    last_sig = sig
  end

  if dbg and f % 30 == 0 then
    dbg:write(string.format("%d course=%d type=%04X lap=%d racing=%s pos=%.0f,%.0f v=%.2f,%.2f spd=%.2f yaw=%d segs=%d stick=%d A=%s unsticks=%d\n",
      f, course, p.type, p.lap, tostring(racing), p.x or 0, p.z or 0, p.vx or 0, p.vz or 0,
      p.speed or 0, p.yaw, #segs, stick, tostring(pad["A"]), unsticks))
    if f % 300 == 0 then client.screenshot(string.format("%s/%s_dbg_%06d.png", OUT_ROOT, RUN, f)) end
  end
  emu.frameadvance()
end

stop_log()
inlog:close()
races_csv:close()
local okv, ver = pcall(client.getversion)
local rj = io.open(RUN_DIR .. "/run.json", "w")
rj:write(string.format('{"run": "%s", "driver": "%s", "cup": %d, "cc": %d, "char": %d, "seed": %d, "races": %d, ' ..
  '"start_frame": %d, "end_frame": %d, "frame_every": %d, "bizhawk": "%s", "rom_sha1": "%s", ' ..
  '"style": {"gain": %.4f, "look_base": %.3f, "look_k": %.3f, "offset": %.3f, "noise": %.3f, "item_gap": %d}, ' ..
  '"sim": {"listen": "%s", "delay": %d, "strength": %.1f, "turn_time": %d}}\n',
  RUN, DRIVER, CUP, CC, CHAR, SEED, race_idx, START_FRAME, emu.framecount(), EVERY,
  okv and tostring(ver) or "?", tostring(gameinfo.getromhash()),
  STYLE.gain, STYLE.look_base, STYLE.look_k, STYLE.offset, STYLE.noise, STYLE.item_gap,
  SIM.listen, SIM.delay, SIM.strength, SIM.turn_time))
rj:close()
if dbg then dbg:close() end
client.exit()
