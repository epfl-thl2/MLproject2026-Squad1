-- RAM addresses for Mario Kart 64 (USA).
-- Player struct is from the n64decomp/mk64 project (Player, size 0xDD8).

local M = {}

M.COURSE_ADDR = 0x0DC5A0   -- gCurrentCourseId
M.COURSES = { [0] = "mario_raceway", "choco_mountain", "bowsers_castle", "banshee_boardwalk",
  "yoshi_valley", "frappe_snowland", "koopa_troopa_beach", "royal_raceway", "luigi_raceway",
  "moo_moo_farm", "toads_turnpike", "kalimari_desert", "sherbet_land", "rainbow_road",
  "wario_stadium", "block_fort", "skyscraper", "double_deck", "dk_jungle_parkway", "big_donut" }
function M.read_course() return mainmemory.read_u16_be(M.COURSE_ADDR) end

M.PLAYER_BASE = 0x0F6990   -- gPlayerOne
M.PLAYER_SIZE = 0xDD8
M.NUM_PLAYERS = 8

-- column order in telemetry.csv
M.FIELDS = { "type", "rank", "lap", "char", "x", "y", "z",
             "vx", "vy", "vz", "yaw", "speed", "effects", "pathpt", "surface" }

local rd16  = mainmemory.read_u16_be
local rds16 = mainmemory.read_s16_be
local rd32  = mainmemory.read_u32_be
local function rdf(a) return mainmemory.readfloat(a, true) end

function M.read_player(i)
  local b = M.PLAYER_BASE + i * M.PLAYER_SIZE
  return {
    type    = rd16 (b + 0x000),  -- 0x8000 exists, 0x4000 human, 0x2000 intro/countdown
    rank    = rds16(b + 0x004),  -- doesn't match the HUD place
    lap     = rds16(b + 0x008),  -- -1 before the start line, 3 = finished
    x       = rdf  (b + 0x014),
    y       = rdf  (b + 0x018),
    z       = rdf  (b + 0x01C),
    yaw     = rds16(b + 0x02E),  -- 0x10000 = 360 deg
    vx      = rdf  (b + 0x034),
    vy      = rdf  (b + 0x038),
    vz      = rdf  (b + 0x03C),
    speed   = rdf  (b + 0x094),
    effects = rd32 (b + 0x0BC),
    surface = rd16 (b + 0x0F8),
    pathpt  = rds16(b + 0x220),
    char    = rd16 (b + 0x254),
  }
end

function M.ai_drive()
  mainmemory.write_u16_be(M.PLAYER_BASE, rd16(M.PLAYER_BASE) | 0x1000)
end

-- NaN/inf (garbage in menus) become empty cells
function M.fmt(v)
  if type(v) == "boolean" then return v and "1" or "0" end
  if type(v) ~= "number" then return tostring(v or "") end
  if v ~= v or v == math.huge or v == -math.huge then return "" end
  if math.type and math.type(v) == "integer" then return tostring(v) end
  if v == math.floor(v) and math.abs(v) < 1e15 then return string.format("%d", v) end
  return string.format("%.4f", v)
end

return M
