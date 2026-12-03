@echo off
rem NOTE: this file is ASCII on purpose (cmd.exe breaks on UTF-8 text in .bat files).
rem G1 interview: check everything before the start (reads only, robot does not move).
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
venv\Scripts\python tools\g1_preflight.py %*
echo.
pause
