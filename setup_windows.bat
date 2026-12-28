@echo off
setlocal
cd /d "%~dp0"
echo GestureOS - first-time setup (Windows x64, Python 3.12)
where py >nul 2>&1 || (echo Install Python 3.12 x64 from python.org first. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe scripts\verify_install.py
if errorlevel 1 goto fail
echo Setup complete. Double-click run_windows.bat.
pause
exit /b 0
:fail
echo Setup failed. Copy the error above and send it to Jagriti.
pause
exit /b 1
