-- Plays back a .bk2 movie and writes telemetry (every frame) and screenshots
-- (every MK_FRAME_EVERY frames) to MK_OUT_DIR. Run from extract_all.ps1.

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local mk = dofile(dir .. "mk64.lua")

local out = os.getenv("MK_OUT_DIR")
assert(out and out ~= "", "MK_OUT_DIR is not set")
local every = tonumber(os.getenv("MK_FRAME_EVERY") or "2") or 2

for _ = 1, 10 do
  if movie.mode() == "PLAY" then break end
  emu.frameadvance()
end
if movie.mode() ~= "PLAY" then
  print("extract.lua: no movie is playing (mode=" .. tostring(movie.mode()) .. ")")
  client.exit()
  return
end

emu.limitframerate(false)
pcall(client.SetSoundOn, false)

local function sanitize(k) return (k:gsub("^P1 ", ""):gsub("[^%w]+", "_")) end

local function get_input(frame)
  local ok, t = pcall(movie.getinput, frame)
  if ok and t then return t end
  return joypad.get(1)
end

local f = assert(io.open(out .. "/telemetry.csv", "w"))
local in_keys = nil
local idx = 0

while movie.mode() == "PLAY" do
  local frame = emu.framecount()
  local inp = get_input(frame)

  if not in_keys then
    in_keys = {}
    for k, _ in pairs(inp) do
      if not k:match("^P[2-9] ") then in_keys[#in_keys + 1] = k end
    end
    table.sort(in_keys)
    local hdr = { "idx", "frame", "image" }
    for _, k in ipairs(in_keys) do hdr[#hdr + 1] = "in_" .. sanitize(k) end
    for i = 0, mk.NUM_PLAYERS - 1 do
      for _, fld in ipairs(mk.FIELDS) do hdr[#hdr + 1] = "p" .. i .. "_" .. fld end
    end
    f:write(table.concat(hdr, ","), "\n")
  end

  local img = ""
  if idx % every == 0 then
    img = string.format("frames/%06d.png", idx)
    client.screenshot(out .. "/" .. img)
  end

  local row = { tostring(idx), tostring(frame), img }
  for _, k in ipairs(in_keys) do row[#row + 1] = mk.fmt(inp[k]) end
  for i = 0, mk.NUM_PLAYERS - 1 do
    local p = mk.read_player(i)
    for _, fld in ipairs(mk.FIELDS) do row[#row + 1] = mk.fmt(p[fld]) end
  end
  f:write(table.concat(row, ","), "\n")

  idx = idx + 1
  emu.frameadvance()
end

f:close()
print(string.format("extract.lua: wrote %d frames to %s", idx, out))
client.exit()
