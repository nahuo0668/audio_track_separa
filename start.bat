@echo off
rem Double-click launcher for audio_track_separa (Windows).
setlocal
cd /d "%~dp0"

rem Prefer the project virtualenv (it carries the CUDA/CPU torch stack).
set "PYEXE=python"
if exist ".venv\Scripts\python.exe" set "PYEXE=.venv\Scripts\python.exe"

"%PYEXE%" -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.10+ and tick "Add to PATH".
  pause
  exit /b 1
)

"%PYEXE%" -c "import numpy" >nul 2>nul
if errorlevel 1 (
  echo [*] Installing core dependency numpy ...
  "%PYEXE%" -m pip install --quiet numpy
)

"%PYEXE%" run.py
pause
