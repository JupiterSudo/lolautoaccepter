@echo off
REM Double-click or run from cmd/PowerShell: activates a local venv, then runs lol_auto_accept.py
setlocal
REM Always run from the folder where this .bat lives (so image.png and venv paths resolve).
cd /d "%~dp0"

REM Prefer your named venv; fall back to standard "venv" folder.
set "VENV_DIR="
if exist "lolacceptorVenv\Scripts\activate.bat" set "VENV_DIR=lolacceptorVenv"
if not defined VENV_DIR if exist "venv\Scripts\activate.bat" set "VENV_DIR=venv"

if not defined VENV_DIR (
    echo No venv found. Expected one of:
    echo   "%~dp0lolacceptorVenv"
    echo   "%~dp0venv"
    echo Create either:  python -m venv lolacceptorVenv
    echo              or  python -m venv venv
    echo Then install:   ^<that folder^>\Scripts\activate.bat ^&^& pip install -r requirements.txt
    pause
    exit /b 1
)

REM activate.bat puts this venv's python/pip first on PATH for this session
call "%VENV_DIR%\Scripts\activate.bat"
python lol_auto_accept.py
exit /b %ERRORLEVEL%
