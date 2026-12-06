# Runner / WSLg Launch Issue (Apogee Workbench)

**Date:** 2026-11-28  
**Status:** Unresolved / on hold  
**Scope:** Launching Apogee Workbench from Windows Desktop runner (`Runner_copernicus.bat`) via WSLg.

## Symptom

- User double-clicks `C:\Users\comp\Desktop\Runner_copernicus.bat`.
- A WSL/terminal tab/window appears with text described by user as **"WARN:COPY"** (exact text not captured in logs; user report only).
- **Apogee Workbench window does not appear.**
- The bat/log sometimes ends with `EXIT:15` or is interrupted (`^C` in log). Latest observed log:

```text
Launching Apogee Workbench...
Sat 11/28/2026 14:40:25.41
^C
```

## Expected

- Workbench opens as a WSLg window on the Windows desktop (`DISPLAY=:0`), showing the Apogee Workbench UI.

## Known-Good Facts

- Release binary exists and is executable: `~/projects/apogee-workbench/build/apps/workbench/workbench`.
- WSLg display is present: `DISPLAY=:0`, `/mnt/wslg/runtime-dir/wayland-0` exists.
- Manual/background launch from WSL shell on `DISPLAY=:0` has previously produced an `Apogee` X window found by `xdotool search --name Apogee` (transient check). This suggests the binary can run under WSLg, but the Desktop/bat launch path is unreliable.
- CTest: **24/24 pass** after recent 3D frame/layout fixes.
- Verified Xvfb captures exist: `/tmp/mcshots/view_earth.png` (1700x980, 78533B), `/tmp/mcshots/view_helio.png` (1700x980, 229108B), copied to `C:\Users\comp\AppData\Local\Temp\opencode\`.

## Relevant Files

- `C:\Users\comp\Desktop\Runner_copernicus.bat` - Windows launcher; logs to `C:\Users\comp\Desktop\workbench_launch.log`.
- `~/projects/apogee-workbench/run_workbench.sh` - WSL launch script invoked by bat.
- `~/projects/apogee-workbench/build/apps/workbench/workbench` - built binary.
- `apps/workbench/src/main.cpp` - GLFW/ImGui init, WSLg window-position clamp, capture env vars.

## Current Launcher State

**Desktop bat** (captures stdout/stderr + exit code):

```bat
@echo off
title Apogee Workbench
set LOG=%USERPROFILE%\Desktop\workbench_launch.log
echo Launching Apogee Workbench... > "%LOG%"
echo %DATE% %TIME% >> "%LOG%"

wsl -d Ubuntu-24.04 -- bash -lc "~/projects/apogee-workbench/run_workbench.sh" >> "%LOG%" 2>&1

echo EXIT:%ERRORLEVEL% >> "%LOG%"
echo.
echo --- see %LOG% for details ---
type "%LOG%"
pause
```

**WSL script** (`~/projects/apogee-workbench/run_workbench.sh`):

```bash
#!/usr/bin/env bash
pkill -x workbench 2>/dev/null || true
pkill -f "[X]vfb :99" 2>/dev/null || true
cd ~/projects/apogee-workbench || exit 1
export DISPLAY=:0
export WAYLAND_DISPLAY=wayland-0
export XDG_RUNTIME_DIR=/run/user/1000
export PULSE_SERVER=unix:/mnt/wslg/PulseServer
./build/apps/workbench/workbench
rc=$?
echo WORKBENCH_RC=$rc
exit $rc
```

## What Was Tried

| Attempt | Result |
|---|---|
| Original bat with `DISPLAY=:0` WSLg env | User reported not working / old behavior. |
| Added `chcp 65001`, stale-process cleanup, CRLF/ASCII bat | Still failed; log showed no app output. |
| Added exit-code logging | Observed `EXIT:15` (SIGTERM-like). |
| Added `pkill -f 'Xvfb :99'` cleanup | Suspected self-match killing bash (command line contained pattern); changed to `pkill -f "[X]vfb :99"`. |
| Moved launch into `~/projects/apogee-workbench/run_workbench.sh` | Latest run shows `^C` in log / no window; script was accidentally mangled once during editing and has been restored. |
| Direct WSLg manual launch | Binary started; xdotool could find Apogee window in at least one check; no captured stderr. Needs careful interactive verification. |

## Observed/Unconfirmed Clues

- **"WARN:COPY"**: reported by user as a WSL tab/window text. Not present in `workbench_launch.log`. Could be a WSLg/Weston warning, Windows Terminal tab label, or unrelated prompt; needs exact screenshot/text.
- **`EXIT:15`**: before `[X]vfb` fix, likely self-inflicted SIGTERM from `pkill -f` matching its own shell command line. After fix, latest log shows `^C` instead - cause unclear.
- **No stdout/stderr from workbench**: app may be crashing before GL init prints, or output not flushed/captured in the failing path.

## Next Debug Steps (when resumed)

1. **Capture the exact WARN:COPY artifact** - screenshot/photo/text of the window/tab title and contents.
2. **Run from an already-open Command Prompt** (not double-click) to see live console behavior:
   ```bat
   wsl -d Ubuntu-24.04 -- bash -lc "~/projects/apogee-workbench/run_workbench.sh"
   echo %ERRORLEVEL%
   ```
3. **Check WSLg logs after failed launch**:
   ```bash
   tail -n 120 /mnt/wslg/weston.log
   tail -n 120 /mnt/wslg/stderr.log
   ```
4. **Run workbench with stderr capture file inside WSL**:
   ```bash
   cd ~/projects/apogee-workbench
   export DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/run/user/1000 PULSE_SERVER=unix:/mnt/wslg/PulseServer
   ./build/apps/workbench/workbench > /tmp/wb.out 2> /tmp/wb.err
   echo $?
   tail -n 120 /tmp/wb.err
   ```
5. **Check if window exists but is offscreen/unmapped**:
   ```bash
   DISPLAY=:0 xdotool search --name Apogee
   DISPLAY=:0 xwininfo -root -tree | grep -i apogee
   ```
6. **Rule out GL/driver issue**: run `glxinfo -B` on `DISPLAY=:0`; confirm OpenGL 4.5 core context availability.
7. **Try plain WSLg launch without extra env**: `wsl -d Ubuntu-24.04 -- bash -lc "cd ~/projects/apogee-workbench && ./build/apps/workbench/workbench"` (WSLg normally sets DISPLAY/WAYLAND).
8. **If WSLg window is the issue, test X11-only/Weston-native differences** and inspect `apps/workbench/src/main.cpp` GLFW hints / WSLg clamp loop.

## Do Not Forget

- Do **not** run Git commands.
- Keep `C:\Users\comp\Desktop\Runner_copernicus.bat` compatible; it currently targets `~/projects/apogee-workbench/build/apps/workbench/workbench`.
- `apps/workbench/src/main.cpp` has WSLg window-position clamp and capture env vars (`APOGEE_CAPTURE_*`) used for Xvfb screenshot validation.
