#!/bin/bash
# Linux build (Ubuntu 22.04 / 24.04, Jetson / UPC): installs whatever is missing, then builds the executable.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "==================================================="
echo "   Camera Calibrator - Linux Standalone Build"
echo "==================================================="

bash scripts/linux/setup_env.sh

echo "[*] Building with PyInstaller..."
.venv/bin/python -m pip install pyinstaller
.venv/bin/python -m PyInstaller --clean --noconfirm camera_calibrator.spec

echo ""
echo "==================================================="
echo "   Build Successful! (Linux)"
echo "   Output binary: dist/camera_calibrator_$(uname -m)"
echo "==================================================="
