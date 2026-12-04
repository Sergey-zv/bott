@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Запись скриншотов цветов (F8 старт, F9 пауза, F10 стоп; без управления персонажем)...
"%PY%" record_frames.py --interval 1.0 --seconds 180 %*
pause
endlocal
