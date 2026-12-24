@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
 echo See README.md to set up the Python environment.
 pause
 exit /b 1
)
if not exist "model\weights\savant_chat\best.pt" (
 echo The general chat checkpoint has not been imported yet.
 pause
 exit /b 1
)
echo Open http://127.0.0.1:8770/#chat and click Load model.
".venv\Scripts\python.exe" -B -u app.py --port 8770 --chat %*
if errorlevel 1 pause
popd
