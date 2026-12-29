#!/bin/bash
# Prepares .venv for build.sh and run_linux.sh: installs what is missing, keeps what already fits.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

fail() { echo "[ERROR] $*"; exit 1; }

[ "$(uname -s)" = "Linux" ] || fail "This is for Linux. On Windows run build.bat."

SUDO="sudo"
[ "$(id -u)" -ne 0 ] || SUDO=""

find_python() {
    local candidate
    for candidate in /usr/bin/python3.12 python3.12 python3; do
        if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
            command -v "$candidate"
            return
        fi
    done
}

has_lib() { [[ "$(PATH="$PATH:/sbin:/usr/sbin" ldconfig -p)" == *"$1"* ]]; }

# Same folders and name pattern as realsense_udev_rule_missing() in core/camera_processing.py.
has_camera_rule() {
    [ -n "$(find /etc/udev/rules.d /run/udev/rules.d /usr/lib/udev/rules.d /lib/udev/rules.d \
        -name '*realsense*.rules' 2>/dev/null)" ]
}

echo "[1/5] Checking Python 3.12 and system libraries..."
PY="$(find_python)"
PACKAGES=()
[ -n "$PY" ] || PACKAGES+=(python3.12)
{ [ -n "$PY" ] && "$PY" -c 'import ensurepip, venv' 2>/dev/null; } || PACKAGES+=(python3.12-venv)
# PyInstaller bundles libpython and calls objdump; Ubuntu's python3.12 package brings neither.
{ [ -n "$PY" ] && [ "$PY" != /usr/bin/python3.12 ]; } || has_lib libpython3.12.so.1.0 || PACKAGES+=(libpython3.12)
# The executable's loading picture is drawn with Tk.
{ [ -n "$PY" ] && { [ "$PY" != /usr/bin/python3.12 ] || "$PY" -c 'import tkinter' 2>/dev/null; }; } || PACKAGES+=(python3.12-tk)
command -v objdump >/dev/null || PACKAGES+=(binutils)
has_lib libxcb-cursor.so.0 || PACKAGES+=(libxcb-cursor0)
has_lib libusb-1.0.so.0 || PACKAGES+=(libusb-1.0-0)
has_camera_rule || command -v curl >/dev/null || PACKAGES+=(curl)

if [ "${#PACKAGES[@]}" -gt 0 ]; then
    . /etc/os-release
    case "${ID:-} ${VERSION_ID:-}" in
        "ubuntu 22.04" | "ubuntu 24.04") ;;
        *) fail "Missing: ${PACKAGES[*]}. Automatic installation supports Ubuntu 22.04 / 24.04, this is ${PRETTY_NAME:-unknown}. Install them and run again." ;;
    esac
    echo "      Installing: ${PACKAGES[*]}"
    $SUDO apt-get update
    # Ubuntu 22.04 has no python3.12 of its own.
    if [[ " ${PACKAGES[*]} " == *python3.12* ]] && ! apt-cache show python3.12 >/dev/null 2>&1; then
        $SUDO apt-get install -y software-properties-common
        $SUDO add-apt-repository -y ppa:deadsnakes/ppa
        $SUDO apt-get update
    fi
    $SUDO apt-get install -y "${PACKAGES[@]}"
    PY="$(find_python)"
    [ -n "$PY" ] || fail "Python 3.12 is still not found after the installation."
fi
echo "      $("$PY" --version) ($PY)"

echo "[2/5] Checking .venv..."
if [ -e .venv ] && ! .venv/bin/python -c 'import pip, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>/dev/null; then
    OLD=".venv_old_$(date +%Y%m%d_%H%M%S)"
    mv .venv "$OLD"
    echo "      The existing .venv does not work with Python 3.12; kept as $OLD."
fi
[ -e .venv ] || "$PY" -m venv .venv

echo "[3/5] Installing Python packages..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .

echo "[4/5] Checking pyrealsense2..."
# requirements.txt leaves it out on aarch64. An empty folder also imports, so look for an attribute.
if ! RS_ERROR="$(.venv/bin/python -c 'import pyrealsense2 as rs; rs.context' 2>&1)"; then
    [ "$(uname -m)" = "aarch64" ] || fail "pyrealsense2 was installed but does not load: ${RS_ERROR##*$'\n'}"
    bash scripts/linux/build_pyrealsense_aarch64.sh
fi

echo "[5/5] Checking the RealSense udev rule..."
if has_camera_rule; then
    echo "      Already installed."
elif ! command -v udevadm >/dev/null; then
    echo "[WARN] No udev on this system (a container?): the rule is not installed. The PC with the camera needs it."
else
    # Downloaded to a temporary file first, so a broken download never counts as an installed rule.
    RULE="$(mktemp)"
    trap 'rm -f "$RULE"' EXIT
    curl -fsSL https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules -o "$RULE" \
        || fail "The RealSense udev rule could not be downloaded. Check the internet connection and run again."
    $SUDO install -m 644 "$RULE" /etc/udev/rules.d/99-realsense-libusb.rules
    $SUDO udevadm control --reload-rules
    $SUDO udevadm trigger
    echo "      Installed. If the camera is connected, unplug it and plug it in again."
fi
echo "      .venv is ready."
