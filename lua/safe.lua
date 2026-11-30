-- Runs MK_LUA_MAIN and closes the emulator on error (otherwise BizHawk stays open).

local dir = debug.getinfo(1, "S").source:match("^@?(.*[/\\])") or "./"
local main = os.getenv("MK_LUA_MAIN") or "bot.lua"
local errlog = os.getenv("MK_ERROR_LOG") or (dir .. "../lua_errors.txt")

local ok, err = xpcall(function() dofile(dir .. main) end, debug.traceback)
if not ok then
  local f = io.open(errlog, "a")
  if f then
    f:write(os.date("%Y-%m-%d %H:%M:%S"), "  ", main, "  frame ", tostring(emu.framecount()), "\n",
            tostring(err), "\n\n")
    f:close()
  end
  client.exit()
end
