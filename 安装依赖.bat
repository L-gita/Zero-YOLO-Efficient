@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Installing dependencies from requirements.txt ...
python -m pip install -r requirements.txt
if errorlevel 1 (echo [FAILED] pip install failed & pause & exit /b 1)
echo Done. Now run: python scripts\verify_install.py
pause
