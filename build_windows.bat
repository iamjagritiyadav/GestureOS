@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (echo Run setup_windows.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install "pyinstaller>=6,<7"
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean --onedir --windowed --name GestureOS --add-data "assets;assets" --add-data "research/deployment_metrics.json;research" --collect-all mediapipe --collect-all ai_edge_litert run.py
if errorlevel 1 goto fail
echo Built dist\GestureOS\GestureOS.exe. Keep the entire folder together.
pause
exit /b 0
:fail
echo Build failed. Copy the error.
pause
exit /b 1
