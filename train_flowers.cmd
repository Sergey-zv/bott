@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Обучение YOLO11n для Сборщика цветов (annotations_flowers.json -^> models\flowers.pt)...
"%PY%" train_flowers.py --epochs 90 --imgsz 960 --batch 2 --name flowers-full-aug %*
pause
endlocal
