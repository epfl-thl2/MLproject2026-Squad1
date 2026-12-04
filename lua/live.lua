-- Live co-driver, emulator side: you play, this saves a screenshot every
-- MK_LIVE_EVERY frames for python/live.py and shows its latest call on screen.
-- Run from live.ps1.

local DIR = assert(os.getenv("MK_LIVE_DIR"), "MK_LIVE_DIR is not set")
local EVERY = tonumber(os.getenv("MK_LIVE_EVERY") or "8") or 8   -- 8 frames = 7.5 per second

local shot, tmp = DIR .. "/frame.png", DIR .. "/frame_tmp.png"
local pred_file = DIR .. "/pred.txt"
local n, text = 0, ""

local COLORS = { HARD_LEFT = 0xFF3060FF, LEFT = 0xFF80C0FF, STRAIGHT = 0xFFC0C0C0,
                 RIGHT = 0xFFFFB040, HARD_RIGHT = 0xFFFF3030 }

while true do
  if emu.framecount() % EVERY == 0 then
    -- write then rename, so live.py never reads a half-written file
    client.screenshot(tmp)
    os.remove(shot)
    os.rename(tmp, shot)
    n = n + 1
  end
  if emu.framecount() % 6 == 0 then
    local f = io.open(pred_file, "r")
    if f then text = f:read("l") or ""; f:close() end
  end
  local label = text:match("^(%S+)")
  if label then
    gui.text(10, 40, text, COLORS[label] or 0xFFFFFFFF)
  end
  emu.frameadvance()
end
