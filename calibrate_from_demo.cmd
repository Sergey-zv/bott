@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=python"
:run
%PY% learn_from_demo.py %*
pause
