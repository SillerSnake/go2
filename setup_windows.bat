@echo off
rem NOTE: this file is ASCII on purpose (cmd.exe breaks on UTF-8 text in .bat files).
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
echo.
echo === Go2 Starter: setup (Windows) ===
echo.

set "PYEXE="
py -3.11 --version >nul 2>nul && set "PYEXE=py -3.11"
if not defined PYEXE (
    python --version 2>nul | findstr /b /c:"Python 3.11" >nul && set "PYEXE=python"
)
if not defined PYEXE (
    echo [ERROR] Python 3.11 ^(64-bit^) was not found.
    echo Download it: https://www.python.org/downloads/release/python-3119/
    echo During install tick "Add python.exe to PATH", then run this file again.
    pause
    exit /b 1
)

if not exist venv (
    echo Creating virtual environment...
    %PYEXE% -m venv venv || goto :fail
)

echo Installing libraries from the wheels folder ^(no internet needed^)...
venv\Scripts\python -m pip install --no-index --find-links wheels -r requirements.txt
if errorlevel 1 (
    echo Offline install failed, trying with internet...
    venv\Scripts\python -m pip install --find-links wheels -r requirements.txt || goto :fail
)

echo.
echo Checking that the communication library loads...
venv\Scripts\python tools\check_connection.py --install-only || goto :fail

echo.
echo === DONE ===
echo Next: 1^) give this PC the IP 192.168.123.222 ^(see README.md, step 4^),
echo       2^) connect the robot with the cable and run check_connection.bat
echo.
pause
exit /b 0

:fail
echo.
echo [ERROR] Setup did not finish. Copy the text above and show it to whoever helps you.
pause
exit /b 1
