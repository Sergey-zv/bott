@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if defined PY goto run
for %%C in (py python python3) do (
  where %%C >nul 2>nul && if not defined PY set "PY=%%C"
)

:run
if not defined PY goto nopy
echo [i] Python: %PY%
%PY% check.py
pause
exit /b 0

:nopy
echo.
echo [!] Python not found.
echo     Create the virtual environment in this folder:
echo         python -m venv .venv
echo         .venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
pause
exit /b 1
