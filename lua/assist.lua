-- Saves the screen every 4 frames during a race, for python/assist.py.
-- latest.txt holds "<frame> <character> <file>" of the newest screenshot.

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local mk = dofile(dir .. "mk64.lua")
local out = os.getenv("MK_LIVE_DIR") or (dir .. "../data/live")
local n = 0

while true do
  local p = mk.read_player(0)
  -- 0x1000 = the game drives this kart (title-screen demo races, or after the finish)
  local racing = (p.type & 0xF000) == 0xC000 and p.lap < 3
  if racing and emu.framecount() % 4 == 0 then
    n = n + 1
    local name = "screen" .. (n % 3) .. ".png"
    client.screenshot(out .. "/" .. name)
    local f = io.open(out .. "/latest.tmp", "w")
    f:write(emu.framecount(), " ", p.char, " ", name, "\n")
    f:close()
    os.remove(out .. "/latest.txt")
    os.rename(out .. "/latest.tmp", out .. "/latest.txt")
  end
  emu.frameadvance()
end
