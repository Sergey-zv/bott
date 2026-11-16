@echo off
cd /d "%~dp0"
echo Generating lighting/weather/crop augmentations and training YOLO11n (day + dusk + night + sunset + fog)...
".venv\Scripts\python.exe" train_yolo.py --epochs 90 --imgsz 960 --batch 2 --name turtles-full-aug
if errorlevel 1 goto end
echo Evaluating updated model and refreshing report.json...
".venv\Scripts\python.exe" evaluate.py
:end
pause
