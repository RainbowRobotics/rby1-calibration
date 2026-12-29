@echo off
:: Windows 10/11 build: installs whatever is missing, then builds the executable.
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ===================================================
echo   Camera Calibrator - Windows Standalone Build
echo ===================================================

echo [*] Checking and closing running instances...
taskkill /F /IM camera_calibrator*.exe 2>nul

call scripts\windows\setup_env.bat
if !errorlevel! neq 0 goto :failed

echo [*] Building with PyInstaller...
.venv\Scripts\python.exe -m pip install pyinstaller
if !errorlevel! neq 0 goto :failed
.venv\Scripts\python.exe -m PyInstaller --clean --noconfirm camera_calibrator.spec
if !errorlevel! neq 0 goto :failed

echo.
echo ===================================================
echo   Build Complete! (Windows)
echo   Output files located in: .\dist\
echo ===================================================
echo.
pause
exit /b 0

:failed
echo.
echo [ERROR] Build failed. See the messages above.
pause
exit /b 1
