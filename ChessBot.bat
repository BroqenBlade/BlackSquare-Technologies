@echo off
rem ChessBot launcher: double-click to start the game (calibration screen first).
rem Any arguments are passed on to main.py, e.g. a camera number: ChessBot.bat 1

rem Run from this file's folder, wherever it was started from.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The virtual environment .venv was not found in %CD%.
    echo Create it with:  python -m venv .venv
    echo and then:        .venv\Scripts\python -m pip install -r requirements.txt
    pause
    exit /b 1
)

".venv\Scripts\python.exe" main.py %*

rem Keep the window open if something went wrong, so the error can be read.
if errorlevel 1 (
    echo.
    echo ChessBot stopped with an error ^(see above^).
    pause
)
