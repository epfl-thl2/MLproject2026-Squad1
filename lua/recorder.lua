-- Writes race folders (telemetry.csv, frames/, meta.json) and the input log.
-- Used by bot.lua and replay.lua.

local R = {}

R.IN_KEYS = { "A", "B", "R", "Z", "X Axis", "Y Axis" }

function R.mkdir(p)
  local win = p:gsub("/", "\\")
  os.execute('mkdir "' .. win .. '" 2>nul')
end

-- every = screenshot every N rows (0 = none)
function R.open(dir, meta, mk, every)
  R.mkdir(dir .. "/frames")
  local m = io.open(dir .. "/meta.json", "w")
  m:write(meta, "\n")
  m:close()
  local f = assert(io.open(dir .. "/telemetry.csv", "w"))
  local hdr = { "idx", "frame", "image", "course" }
  for _, k in ipairs(R.IN_KEYS) do hdr[#hdr + 1] = "in_" .. k:gsub(" ", "_") end
  for i = 0, mk.NUM_PLAYERS - 1 do
    for _, fld in ipairs(mk.FIELDS) do hdr[#hdr + 1] = "p" .. i .. "_" .. fld end
  end
  f:write(table.concat(hdr, ","), "\n")
  return { f = f, dir = dir, idx = 0, every = every or 0, first = nil, last = nil }
end

function R.row(rec, mk, course, inputs, players)
  local frame = emu.framecount()
  rec.first = rec.first or frame
  rec.last = frame
  local img = ""
  if rec.every > 0 and rec.idx % rec.every == 0 then
    img = string.format("frames/%06d.png", rec.idx)
    client.screenshot(rec.dir .. "/" .. img)
  end
  local row = { tostring(rec.idx), tostring(frame), img, tostring(course) }
  for _, k in ipairs(R.IN_KEYS) do row[#row + 1] = mk.fmt(inputs[k]) end
  for i = 0, mk.NUM_PLAYERS - 1 do
    for _, fld in ipairs(mk.FIELDS) do row[#row + 1] = mk.fmt(players[i][fld]) end
  end
  rec.f:write(table.concat(row, ","), "\n")
  rec.idx = rec.idx + 1
end

function R.close(rec)
  if rec and rec.f then rec.f:close(); rec.f = nil end
end

-- input log line: frame,buttons,x,y  (buttons joined with "|"), only written on change
function R.input_signature(pad, x, y)
  local names = {}
  for b, v in pairs(pad) do if v then names[#names + 1] = b end end
  table.sort(names)
  return table.concat(names, "|") .. "," .. tostring(x) .. "," .. tostring(y)
end

function R.read_input_log(path)
  local changes = {}
  local f = assert(io.open(path, "r"))
  f:read("l")
  for line in f:lines() do
    local fr, btn, x, y = line:match("^(%d+),([^,]*),(-?%d+),(-?%d+)")
    if fr then
      local pad = {}
      for b in btn:gmatch("[^|]+") do pad[b] = true end
      changes[#changes + 1] = { f = tonumber(fr), pad = pad, x = tonumber(x), y = tonumber(y) }
    end
  end
  f:close()
  return changes
end

-- save memory, so a replay starts from the same state
function R.eeprom_hex()
  local n = memory.getmemorydomainsize("EEPROM")
  local b = memory.readbyterange(0, n, "EEPROM")
  local t = {}
  for i = 0, n - 1 do t[#t + 1] = string.format("%02X", b[i] or 0) end
  return table.concat(t)
end

function R.write_eeprom_hex(hex)
  local i = 0
  for byte in hex:gmatch("%x%x") do
    memory.writebyte(i, tonumber(byte, 16), "EEPROM")
    i = i + 1
  end
end

return R
