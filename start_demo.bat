@echo off
REM DRISHTI demo: double-click to start. Opens the demo in your browser (offline).
cd /d "%~dp0"
set HF_HOME=D:\ANN\.hf-cache
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe demo\drishti_demo.py
pause
