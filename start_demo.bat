@echo off
REM DRISHTI demo: double-click to start. Opens the project website, then the live demo (both work offline).
cd /d "%~dp0"
set HF_HOME=D:\ANN\.hf-cache
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set GRADIO_ANALYTICS_ENABLED=False
set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1
start "" "%~dp0website\index.html"
echo Loading the models and warming up (about 1-2 minutes). The demo opens in your browser when ready.
echo Keep this window open during the demo. Close it to stop.
.venv\Scripts\python.exe demo\drishti_demo.py
pause
