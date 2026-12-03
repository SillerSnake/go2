@echo off
rem NOTE: this file is ASCII on purpose (cmd.exe breaks on UTF-8 text in .bat files).
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)
set PYTHONUTF8=1
venv\Scripts\python tools\check_connection.py %*
echo.
pause
