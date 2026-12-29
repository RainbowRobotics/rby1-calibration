@echo off
:: Prepares .venv for build.bat and run_windows.bat: installs what is missing, keeps what already fits.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."

set "CHECK=import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
set "VENV_PY=.venv\Scripts\python.exe"

echo [1/4] Checking Python 3.12...
set "PY_CMD="
call :find_python
if not defined PY_CMD (
    where winget >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python 3.12 is not installed, and winget is not available to install it.
        echo [ERROR] Install the latest 3.12.x "Windows installer (64-bit)" and run this again:
        echo [ERROR] https://www.python.org/downloads/windows/
        exit /b 1
    )
    echo       Installing Python 3.12 with winget...
    winget install --id Python.Python.3.12 --exact --source winget
    call :find_python
)
if not defined PY_CMD (
    echo [ERROR] Python 3.12 is still not found after the installation. Open a new Command Prompt and run this again.
    exit /b 1
)
!PY_CMD! --version

echo [2/4] Checking .venv...
if exist ".venv" (
    "%VENV_PY%" -c "import pip; %CHECK%" >nul 2>&1
    if !errorlevel! neq 0 (
        for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "OLD=.venv_old_%%t"
        ren ".venv" "!OLD!"
        if exist ".venv" (
            echo [ERROR] The existing .venv does not work with Python 3.12 and could not be renamed. Close programs that use it.
            exit /b 1
        )
        echo       The existing .venv does not work with Python 3.12; kept as !OLD!.
    )
)
if not exist ".venv" (
    !PY_CMD! -m venv .venv
    if !errorlevel! neq 0 (
        echo [ERROR] Failed to create .venv.
        exit /b 1
    )
)

echo [3/4] Installing Python packages...
"%VENV_PY%" -m pip install --upgrade pip
if !errorlevel! neq 0 goto :pip_failed
"%VENV_PY%" -m pip install -r requirements.txt
if !errorlevel! neq 0 goto :pip_failed
"%VENV_PY%" -m pip install --no-deps -e .
if !errorlevel! neq 0 goto :pip_failed

echo [4/4] Checking pyrealsense2...
"%VENV_PY%" -c "import pyrealsense2 as rs; rs.context"
if !errorlevel! neq 0 (
    echo [ERROR] pyrealsense2 was installed but does not load.
    exit /b 1
)
echo       .venv is ready.
exit /b 0

:pip_failed
echo [ERROR] Installing the Python packages failed. See the messages above.
exit /b 1

:: A fresh winget install is not on this window's PATH yet, so its folders are tried directly.
:find_python
for %%p in ("py -3.12" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%ProgramFiles%\Python312\python.exe" "python") do (
    if not defined PY_CMD (
        if exist %%p (set PY_TRY=%%p) else (set "PY_TRY=%%~p")
        !PY_TRY! -c "%CHECK%" >nul 2>&1
        if !errorlevel! equ 0 set "PY_CMD=!PY_TRY!"
    )
)
exit /b 0
