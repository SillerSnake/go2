@echo off
rem NOTE: this file is ASCII on purpose (cmd.exe breaks on UTF-8 text in .bat files).
rem G1 interview: robot listens with its own mic, answers with Claude and speaks.
rem Built-in Unitree gestures (wave, hand on heart, hands up...):  g1_interview.bat --gestures
rem NEVER use --arm-gestures in front of people: on 2026-11-19 the robot shook violently with it.
rem Stop: Ctrl+C (sound stops and arms are released at once).
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
venv\Scripts\python examples\g1_podcast.py %*
echo.
pause
