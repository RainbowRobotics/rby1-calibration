# Camera Calibration Manual

For questions, please contact rby.support@rainbow-robotics.com.

## Overview
This is a camera calibration tool for the robot to calibrate joint offsets and camera extrinsics.
It measures the two arm markers with the head camera and estimates the home offsets of both arms (14 joints) and the head (2 joints), the camera mounting pose and the marker brackets, then writes the offsets to the robot.

### 1. Supported Systems
- **OS**: Windows 10/11 x64, Linux: Ubuntu 22.04 / 24.04 (x86_64), Jetson Orin (aarch64)
- **Python version**: 3.12
- **SDK compatibility**: rby1-sdk 0.10.x and later
- **Robot**: RB-Y1 v1.2, RB-Y1 v1.3, with or without the head camera
- **Camera**: Intel RealSense D405 (recommended), D435 (Resolution: 1280x720, 30 FPS)

### 2. Performance
- **Hand position accuracy at the symmetric check pose**: within about 1-3 mm

> [!NOTE]
> Performance can degrade depending on how much the head is misaligned, the lighting of the environment and the camera's lens distortion.

### 3. Required Equipment
- RB-Y1 robot and a PC with an Ethernet port (connected to the robot) and a **USB 3.0** port.
- Intel RealSense camera (D405 recommended) with a **USB 3.0 cable**, mounted on the head with the camera bracket.

> [!IMPORTANT]
> The camera cable must be USB 3.0.

#### 1. Marker Installation
- **RB-Y1 v1.2**: remove the attached grippers and connect the marker plates **directly to the tool flange**.
- **RB-Y1 v1.3**: keep the grippers on and mount the marker brackets **on the grippers**.

- **Markers**: AprilTag 36h11 plate markers, 80 mm
- **Left Arm**: AprilTag ID 7
- **Right Arm**: AprilTag ID 8

![Marker Stickers](img/marker_bracket.png) 
![Marker connect](img/marker_connect.png)   

> **Note** Gripper disassembly guide (v1.2): [High-Speed Gripper](manual/rby1_high_speed_gripper_manual.pdf).

*(Please ensure the correct marker is attached to the corresponding arm.)*

#### 2. Checkerboard for the Camera Intrinsics Calibration
If you need to calibrate the camera's intrinsic parameters (focal length, principal point, distortion), you must use a checkerboard (Charuco board) with the size the app expects:
- **ChArUco 8 × 5 squares, square 36 mm, marker 27 mm, dictionary DICT_5X5_100**
- Ready to print: [`calib.io_charuco_297x210_5x8_36_27_DICT_5X5.pdf`](calib.io_charuco_297x210_5x8_36_27_DICT_5X5.pdf) (A4). Print at **100 % scale** (no "fit to page"), and keep the sheet flat (e.g. glued to a rigid board). If a square does not measure 36 mm, enter its measured width and height in the wizard (slide 0-1) or the Camera tab.

![Charuco Board](img/CHARUCOBOARD.png)

> **Note**: You can generate a custom checkerboard pattern for printing directly from this [calibration pattern generator](https://calib.io/pages/camera-calibration-pattern-generator?srsltid=AfmBOoqAjYAa0_4pvqsXpCtY4M4xypED4J00ImvgLCFQlP_ifqoVbll_), with the size above.

#### 3. Simulator (optional)
> [!NOTE]
> To test in the RB-Y1 simulator, install Docker and the RB-Y1 simulator image:
> <https://hub.docker.com/r/rainbowroboticsofficial/rby1-sim>

---

## Environment Setup
Follow the steps for your OS once per PC, from the top. To use the standalone executable instead, see [Standalone Executable](#standalone-executable): the target PC then only needs the steps marked **(also for the executable)**.

### 1. Windows 10/11
> [!TIP]
> After getting the repository (step 4), `scripts\windows\setup_env.bat` does steps 1, 3 and 5 for you: it installs Python 3.12 with `winget` if it is missing and prepares `.venv`.

1. **Install Python 3.12**: the latest 3.12.x **Windows installer (64-bit)** from <https://www.python.org/downloads/windows/>. Keep "py launcher" checked.
2. **Open the Command Prompt**: press `Win + R`, type `cmd` and press Enter. All commands below are for the Command Prompt. If you are in PowerShell (the prompt starts with `PS`), type `cmd` first.
3. **Check Python**:
   ```bat
   py -3.12 --version
   ```
   It prints `Python 3.12.x`.
4. **Get the repository**:
   ```bat
   git clone https://github.com/RainbowRobotics/rby1-calibration.git
   cd rby1-calibration
   ```
5. **Create the virtual environment and install the packages**:
   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\activate.bat
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m pip install -e .
   ```
6. **Camera** (also for the executable): connect the RealSense to a **USB 3.0** port (blue port / SS mark) with a USB 3.0 cable.
7. **Robot network** (also for the executable): set the PC's Ethernet adapter to a fixed IP in the robot's subnet (e.g. `192.168.1.xxx` for a robot at `192.168.1.40`) and check `ping 192.168.1.40`.
8. **Launch**: double-click `run_windows.bat` in the repository folder, or in the Command Prompt:
   ```bat
   .venv\Scripts\activate.bat
   python main_ui.py
   ```

### 2. Linux (Ubuntu 22.04 / 24.04, Jetson Orin)
Run the commands in a terminal. Python 3.12 is installed next to the system Python; the system `python3` stays as it is, and the app uses 3.12 only inside its `.venv`.

> [!TIP]
> After getting the repository (step 4), `bash scripts/linux/setup_env.sh` does steps 1, 2, 3 and 5 for you, and on the UPC / Jetson also the `pyrealsense2` build below. It installs only what is missing and asks for the sudo password when it does.

1. **Install Python 3.12 and the Qt library** (`libxcb-cursor0` is also for the executable):
   ```bash
   sudo add-apt-repository -y ppa:deadsnakes/ppa
   sudo apt update
   sudo apt install -y python3.12 python3.12-venv libxcb-cursor0 libusb-1.0-0
   ```
2. **Check Python**:
   ```bash
   python3.12 --version
   ```
   It prints `Python 3.12.x`.
3. **RealSense USB permission** (also for the executable). Needed once on every Linux PC the camera is connected to; the executable cannot bring it along, because it is a system file that needs the sudo password:
   ```bash
   sudo apt install -y curl
   sudo curl -fL https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules \
        -o /etc/udev/rules.d/99-realsense-libusb.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
   If the camera was already connected, unplug it and plug it in again. If the camera does not connect and this rule is missing, the app shows these commands.
4. **Get the repository**:
   ```bash
   git clone https://github.com/RainbowRobotics/rby1-calibration.git
   cd rby1-calibration
   ```
5. **Create the virtual environment and install the packages**:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -m pip install -e .
   ```

> [!CAUTION]
> **Robot UPC / Jetson Orin (aarch64) only: run one more script after step 5** (not needed if you used `setup_env.sh`)**.** Without it the camera does not work on the UPC. Skip it on a normal PC (x86_64); the script stops there anyway.
> ```bash
> bash scripts/linux/build_pyrealsense_aarch64.sh
> ```
> PyPI's aarch64 `pyrealsense2` for Python 3.12 is built for JetPack 7, so `requirements.txt` leaves it out on aarch64 and this script builds it from the librealsense source (v2.59.1) into `.venv`. It asks for the sudo password (build packages, `librealsense2` in `/usr/local`, the udev rule of step 3), builds in `~/librealsense-2.59.1`, and ends by printing the connected cameras. The build takes a while; if it stops with an out-of-memory error, run it again with `JOBS=2 bash scripts/linux/build_pyrealsense_aarch64.sh`.

6. **Camera** (also for the executable): connect the RealSense to a **USB 3.0** port with a USB 3.0 cable.
7. **Robot network** (also for the executable): give the Ethernet port a fixed IP in the robot's subnet (e.g. `192.168.1.xxx`) and check `ping 192.168.1.40`.
8. **Launch** from the desktop session of the PC (the app is a GUI; also for the executable):
   ```bash
   bash scripts/linux/run_linux.sh
   ```

> [!NOTE]
> - `requirements.txt` gives minimum versions, so a new install takes the latest releases. Tested with this set (Windows, Python 3.12.10, RB-Y1 v1.2 robot, 2026-10): rby1-sdk 0.10.0, pyrealsense2 2.59.1, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, PySide6 6.12.0, opencv-contrib-python-headless 4.13.0.92, qpsolvers 4.11.0, osqp 1.1.1. If a later release breaks the app, install these versions.
> - On Jetson Orin (aarch64), pip picks an older PySide6 that fits its glibc (for example 6.7.2). That version has not been tested with the app.
---

## Running the Calibration
### 1. Launch
Launch the main UI as in the last step of your OS in [Environment Setup](#environment-setup): `run_windows.bat` (Windows) or `bash scripts/linux/run_linux.sh` (Linux), which activate `.venv` first, or `python main_ui.py` with the `.venv` active.
From the UI, you can connect to the robot, initialize the pose, and run Step 1 (joint offsets and marker brackets), Step 2 (head camera) and Step 3 (whole-system calibration) automatically.

To begin, click the **Start** button; the wizard guides you through the rest.
Illustrated guide (RB-Y1 Arms & Neck Calibration Guide, Rev. 11.24.2026): [English](manual/rby1_calibration_guide_en.pdf) / [Korean](manual/rby1_calibration_guide_ko.pdf). Where its screenshots differ from the app, follow the app.

![start](img/start.png)

> [!NOTE]
> All calibration results, intermediate captured data, error calculation logs, and graphical plots are automatically saved and available in the `result` folder.

### 2. Swapping the Camera / Unlisted RealSense Models
- The app reads the connected camera's model on startup and configures itself from it. Variants of one body share a single entry: a D435, D435i and D435f are all handled as **D435**.
- Bracket extrinsics come from that model's entry in [`config/camera_info.yaml`](config/camera_info.yaml), and the intrinsics from the unit's own file `config/camera_intrinsics/<serial>.yaml`. A unit without one runs on the camera's factory intrinsics until the intrinsics calibration is run and saved.
- `setting.yaml`'s `mount_to_cam` / `head_base_to_cam` are only reset when the model actually changes; a Step 2 / Step 3 result for the *same* model survives a restart. The `*_nominal` keys always track `camera_info.yaml`, because Step 2 and Step 3 use them as the CAD baseline.
- For a model that has no entry yet, the app starts with an error dialog and changes nothing: measure `head_base_to_cam` and `mount_to_cam` for its colour lens, add them to `config/camera_info.yaml`, then run the Step 1 intrinsics calibration and save it. Do **not** add a placeholder entry of zeros — it would be applied as if it had been measured.

---

## Standalone Executable

If you want to run the calibration tool as a standalone portable application on other PCs without installing Python or setting up source environments:

### 1. Automated One-Click Build Scripts

#### Windows Build
In the repository folder, double-click `build.bat` or run:
```bat
build.bat
```
It installs Python 3.12 with `winget` if it is missing, prepares `.venv` with all dependencies (`rby1-sdk`, `pyrealsense2`, `PySide6`, etc.), and generates `dist\camera_calibrator_AMD64.exe`. Without `winget` it stops and prints the Python download address.

#### Linux Build (Ubuntu / Jetson)
In the repository folder (Ubuntu 22.04 / 24.04, x86_64 or aarch64), run:
```bash
bash build.sh
```
It installs what is missing (Python 3.12, system libraries, the RealSense udev rule; it asks for the sudo password), prepares `.venv`, and outputs `dist/camera_calibrator_x86_64` (or `camera_calibrator_aarch64` on Jetson). **Build on Ubuntu 22.04** (see the glibc note below). On the UPC / Jetson the first run also builds `pyrealsense2` from source, which takes a while; if it runs out of memory, use `JOBS=2 bash build.sh`.

On both systems an existing `.venv` that is not Python 3.12 is kept as `.venv_old_<date>` and a new one is made.

### 2. Manual Compilation Command
If building manually using PyInstaller (not in `requirements.txt`; the build scripts install it):
```bash
pip install pyinstaller
pyinstaller camera_calibrator.spec
```

### 3. Output & Portability
- The compiled standalone executable is generated at `dist/camera_calibrator_<arch>` (e.g., `camera_calibrator_x86_64` on PC, `camera_calibrator_aarch64` on Jetson Orin).
- A loading picture is shown while the executable unpacks itself (it needs `tkinter` on the build PC; `setup_env.sh` installs it). If the app cannot start, a window shows the reason. For a settings file from an older version, rename the file named there and start again; a new one is created.
- **Zero-Dependency Portable Behavior**: This executable packages all dependencies (including PySide6, OpenCV, Matplotlib, OSQP solver, and the Robot SDK). 
- If you move the executable to any other clean directory and run it, it will automatically detect the absence of configurations, create a local `config/` directory next to itself, and copy the default settings templates (`setting.yaml`, `ready_poses.yaml`, ...) to that folder on startup. Any calibration result plots/logs will also be saved locally next to the executable in a `result/` folder.

### 4. Target PC Requirements
The executable bundles Python and all packages, but the target PC still needs the steps of [Environment Setup](#environment-setup) marked **(also for the executable)**:
* **Linux**: `libxcb-cursor0`, the RealSense udev rule (also when the build PC already has it), a desktop session.
* **All**: the camera on USB 3.0 and the Ethernet port in the robot's subnet.

Build constraints that setup cannot remove:
* **glibc**: a Linux binary runs only on the Ubuntu version it was built on or newer (Ubuntu 22.04 = glibc 2.35), so build it on 22.04.
* **Architecture**: PyInstaller does not cross-compile. Build the Jetson (aarch64) binary on the Jetson itself with the same steps; the output is named `dist/camera_calibrator_aarch64`.
