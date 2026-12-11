@echo off
rem ---------------------------------------------------------------------------
rem  Nz-Videomni: add the pi-H3 speed-up (MiniMax H3 only), one version per run.
rem
rem  Run install-MiniMaxH3.bat FIRST. This launcher adds ONE pi-H3 version: its
rem  two weight files (4-step and 2-step) from Lakonik/pi-H3, placed in
rem  models\MiniMaxH3\VAE\pi-H3. It never touches any venv or any other model,
rem  so it cannot disturb a working install.
rem
rem  MiniMaxH3-pi-H3 below is a MENU NAME, not a descriptor id: before taking
rem  the install lock, scripts\install_model.ps1 asks which version to install
rem  (1 = v1.0, 2 = v1.5; Ctrl+C cancels) and continues with the real id
rem  (MiniMaxH3-pi-H3-v1.0 or MiniMaxH3-pi-H3-v1.5). Run it again to add the
rem  other version; the two versions live side by side.
rem
rem  This file is intentionally pure ASCII with CRLF line endings: cmd.exe reads
rem  it with the OEM code page, so any non-ASCII text here would be mojibake on a
rem  machine whose code page differs. All Japanese wording, the menu included,
rem  lives in scripts\install_model.ps1.
rem ---------------------------------------------------------------------------
setlocal
title Nz-Videomni Install MiniMax H3 pi-H3

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_model.ps1" -BaseModel MiniMaxH3-pi-H3

rem Capture the exit code BEFORE pause: %ERRORLEVEL% is not reliable afterwards.
set "RC=%ERRORLEVEL%"

echo.
pause
exit /b %RC%
