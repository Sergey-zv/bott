@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" (
    "%PY%" bot.py --menu --control --allow-bootstrap --policy --learn-live
) else (
    "%PY%" bot.py --bot "%~1" --control --allow-bootstrap --policy --learn-live
)
if not "%ERRORLEVEL%"=="0" pause
endlocal
