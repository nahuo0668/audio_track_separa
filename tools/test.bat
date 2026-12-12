@echo off
rem Dev helper: run the test suite (Windows)
cd /d "%~dp0.."
python -m pytest -q tests %*
