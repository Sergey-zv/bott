@echo off
cd /d "%~dp0"
echo Training standalone exit-guard model (models\exit_guard.pt) -- turtles.pt stays untouched...
".venv\Scripts\python.exe" train_exit_guard.py --epochs 80 --imgsz 640 --batch 2 --name exit-guard-yolo11n
if errorlevel 1 goto end
echo Refreshing report.json fingerprint...
".venv\Scripts\python.exe" evaluate.py
:end
pause
