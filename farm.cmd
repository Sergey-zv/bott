@echo off
setlocal
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% bot.py --control --allow-bootstrap
pause
