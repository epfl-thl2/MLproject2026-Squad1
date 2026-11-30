-- Shows player 1's RAM values on screen, to check the addresses in mk64.lua.

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local mk = dofile(dir .. "mk64.lua")

while true do
  local p = mk.read_player(0)
  local deg = (p.yaw % 65536) * 360 / 65536
  local lines = {
    string.format("type  0x%04X  char %d", p.type, p.char),
    string.format("rank  %d   lap %d   pathpt %d", p.rank, p.lap, p.pathpt),
    string.format("pos   %9.2f %9.2f %9.2f", p.x, p.y, p.z),
    string.format("vel   %9.3f %9.3f %9.3f", p.vx, p.vy, p.vz),
    string.format("yaw   %6.1f deg   speed %7.3f", deg, p.speed),
    string.format("effects 0x%08X", p.effects),
  }
  for i, s in ipairs(lines) do gui.text(4, 4 + (i - 1) * 14, s) end
  emu.frameadvance()
end
