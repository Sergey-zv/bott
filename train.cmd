@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train_yolo.py %*
if errorlevel 1 goto end
".venv\Scripts\python.exe" evaluate.py
:end
pause
