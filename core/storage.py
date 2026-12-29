"""Filesystem access grouped by purpose; importing this module creates no files."""
import builtins
import json
import os
import shutil
import tempfile
import sys
import time
from datetime import datetime
from pathlib import Path
from threading import RLock
from contextlib import contextmanager

import numpy as np
import yaml


class FileStorage:
    lock = RLock()

    @staticmethod
    def open(path, mode="r", *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and any(c in mode for c in "wax"):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        return builtins.open(path, mode, *args, **kwargs)

    @staticmethod
    def read_text(path, **kwargs):
        return Path(path).read_text(**kwargs)

    @staticmethod
    @contextmanager
    def atomic_writer(path, mode="w", **options):
        """Publish only after a successful write; retain the old file on failure."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileStorage.lock:
            fd, temporary = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
            try:
                with os.fdopen(fd, mode, **options) as stream:
                    yield stream
                    stream.flush()
                    os.fsync(stream.fileno())
                # Windows refuses to replace a file another program holds open (preview pane,
                # an editor, antivirus, the indexer). Those locks are usually brief, so retry
                # before giving up -- a silent failure here looked like the file "rolling back".
                for attempt in range(6):
                    try:
                        os.replace(temporary, path)
                        break
                    except PermissionError:
                        if attempt == 5:
                            raise PermissionError(
                                f"Could not save {path}: another program is holding the file open. "
                                "Close it (including an Explorer preview pane) and try again.")
                        time.sleep(0.15)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    @staticmethod
    def write_text(path, text, encoding="utf-8"):
        with FileStorage.atomic_writer(path, encoding=encoding) as stream:
            stream.write(text)

    @staticmethod
    def copy(source, destination):
        Path(destination).parent.mkdir(parents=True, exist_ok=True)
        return shutil.copy2(source, destination)

    @staticmethod
    def ensure_dir(path, **kwargs):
        return os.makedirs(path, **kwargs)

    @staticmethod
    def remove(path):
        return os.remove(path)


class ConfigStorage:
    @staticmethod
    def load(path):
        with FileStorage.open(path, encoding="utf-8") as stream:
            return yaml.safe_load(stream) or {}

    @staticmethod
    def save(path, data):
        FileStorage.write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))

    @staticmethod
    def update(path, update):
        with FileStorage.lock:
            data = ConfigStorage.load(path)
            update(data)
            ConfigStorage.save(path, data)
        return data

    @staticmethod
    def update_values(path, changes):
        """Set nested keys in a YAML config, keeping everything else as it was.

        `changes` maps a key path to a value: {("camera", "mount_to_cam"): [...]}.

        Parsing the file into a dict and writing it back is safer than patching lines: the
        result is always valid YAML, values keep full precision (the line patcher rounded
        positions to 5 and angles to 2 decimals), and it works for any key shape or depth.
        setting.yaml carries no comments, so nothing is lost by not preserving them.
        """
        path = Path(path)
        with FileStorage.lock:
            text = FileStorage.read_text(path, encoding="utf-8") if path.exists() else ""
            data = yaml.safe_load(text) or {}
            if not isinstance(data, dict):
                raise ValueError(f"{path} is not a YAML mapping; refusing to overwrite it")
            duplicates = ConfigStorage._duplicate_keys(text)
            for keys, value in changes.items():
                keys = (keys,) if isinstance(keys, str) else tuple(keys)
                node = data
                for key in keys[:-1]:
                    child = node.get(key)
                    if not isinstance(child, dict):
                        child = {}
                        node[key] = child
                    node = child
                node[keys[-1]] = value
            FileStorage.write_text(path, ConfigStorage.dump(data))
        return duplicates

    @staticmethod
    def _duplicate_keys(text):
        """Keys written twice at the same indent; a round-trip keeps only the last one."""
        seen, repeated = {}, []
        for raw in text.splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped or stripped.startswith("-"):
                continue
            indent = len(raw) - len(raw.lstrip())
            key = stripped.split(":", 1)[0].strip()
            for known_indent in [i for i in seen if i > indent]:
                seen.pop(known_indent, None)
            bucket = seen.setdefault(indent, set())
            if key in bucket:
                repeated.append(key)
            bucket.add(key)
        return repeated

    @staticmethod
    def dump(data):
        """YAML text that matches how these config files already look: insertion order kept,
        short lists on one line."""
        class _Dumper(yaml.SafeDumper):
            pass
        _Dumper.add_representer(list, lambda d, v: d.represent_sequence(
            "tag:yaml.org,2002:seq", v, flow_style=True))
        return yaml.dump(data, Dumper=_Dumper, default_flow_style=False,
                         sort_keys=False, allow_unicode=True, width=4096)

class OldVersionError(ValueError):
    """A file written by an older app version. Old formats are refused, not read (user, 2026-12-09)."""


def _refuse_old(path, reasons):
    if reasons:
        raise OldVersionError(f"{path}: file version is too old ({'; '.join(reasons)}). "
                              "Bring it to the current format; old formats are no longer read.")


def check_setting_version(config, path="setting.yaml"):
    camera, marker = config.get("camera") or {}, config.get("marker") or {}
    reasons = []
    if any(str(key).startswith("Tf_to_marker") for key in camera):
        reasons.append("marker brackets under 'camera:', now under 'marker:'")
    if "Tf_to_marker" in marker:
        reasons.append("single 'Tf_to_marker', now Tf_to_marker_left / _right")
    if "step2" in config and "step3" not in config:
        reasons.append("section 'step2:', now 'step3:' (stages renumbered 2026-12-04)")
    _refuse_old(path, reasons)


def check_ready_poses_version(config, path="ready_poses.yaml"):
    old = sorted(str(version) for version, block in config.items()
                 if isinstance(block, dict) and "step2_wrist_diversity" in block)
    if old:
        _refuse_old(path, [f"'step2_wrist_diversity' under {', '.join(old)}, now 'step3_wrist_diversity'"])


class ResultStorage:
    @staticmethod
    def load(path):
        with FileStorage.open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        if isinstance(data, dict) and "head_step1_5_offset_deg" in data:
            _refuse_old(path, ["'head_step1_5_offset_deg', now 'head_step2_offset_deg' (stages renumbered 2026-12-04)"])
        return data

    @staticmethod
    def save(path, data):
        FileStorage.write_text(path, json.dumps(data, indent=4, ensure_ascii=False))


class DatasetStorage:
    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    @staticmethod
    def save(path, **arrays):
        with FileStorage.atomic_writer(path, mode="wb") as stream:
            np.savez_compressed(stream, **arrays)

    @staticmethod
    def load_calibration(path):
        data = DatasetStorage.load(path)
        if "q_arm" not in data:
            _refuse_old(path, ["joint angles stored as 'q', now 'q_arm'"])
        return data["q_arm"], data.get("q_head"), data["marker"]

    @staticmethod
    def save_calibration(path, q_arm, T_meas, q_head=None):
        arrays = {"q_arm": q_arm, "marker": T_meas}
        if q_head is not None:
            arrays["q_head"] = q_head
        DatasetStorage.save(path, **arrays)


class StoragePaths:
    root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]

    @staticmethod
    def resolve(path):
        path = Path(path).expanduser()
        return path if path.is_absolute() else StoragePaths.root / path

    @staticmethod
    def asset(path):
        base = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else StoragePaths.root
        return str(base / path)

    @staticmethod
    def initialize_defaults():
        """Explicit startup operation; path lookup/import never writes to disk."""
        if not getattr(sys, "frozen", False):
            return
        # ui/ holds the editable UI texts and theme (moved from config/ui_config on 2026-12-02).
        for folder in ("config", "ui"):
            for source in (Path(sys._MEIPASS) / folder).rglob("*"):
                if source.is_file():
                    destination = StoragePaths.root / folder / source.relative_to(Path(sys._MEIPASS) / folder)
                    if not destination.exists():
                        FileStorage.copy(source, destination)


CONFIG_PATHS = {key: str(StoragePaths.root / path) for key, path in {
    "setting_yaml": "config/setting.yaml", "camera_info": "config/camera_info.yaml",
    "ready_poses_yaml": "config/ready_poses.yaml", "camera_intrinsics_dir": "config/camera_intrinsics",
    "simulation_yaml": "config/simulation.yaml", "ui_config_dir": "ui",
    "i18n_yaml": "ui/i18n.yaml", "ui_dropdowns_yaml": "ui/ui_dropdowns.yaml",
    "dark_theme_qss": "ui/dark_theme.qss", "theme_yaml": "ui/theme.yaml", "result_dir": "result/result_step3",
    "plot_dir": "result/result_img", "txt_dir": "result/result_txt", "log_dir": "result/result_log",
}.items()}


class SessionLog:
    """Everything the GUI log shows, kept on disk: result/result_log/gui_log_<date>.txt.

    The GUI log was the only place some facts appeared (per-arm bracket fits, exposure changes,
    why a sequence stopped) and it was gone when the window closed. Lines are appended with the
    time; the folder is separate from result_txt, whose .txt files a new sweep clears."""

    @staticmethod
    def path(now=None):
        now = now or datetime.now()
        return os.path.join(CONFIG_PATHS["log_dir"], f"gui_log_{now:%Y%m%d}.txt")

    @staticmethod
    def append(message, now=None):
        now = now or datetime.now()
        with FileStorage.lock, FileStorage.open(SessionLog.path(now), "a", encoding="utf-8") as stream:
            stream.write(f"[{now:%H:%M:%S}] {message}\n")


def camera_intrinsics_serial_path(serial):
    """Path of one camera unit's own intrinsics: config/camera_intrinsics/<serial>.yaml.

    2026-09-30: two units of the same model differ enough that a new camera should get its own
    calibration. Since 2026-12-01 it is the only intrinsics file. Camera serials are allowed in
    config (user decision); robot serials and robot constants are not.
    """
    if not serial:
        return None
    safe = "".join(ch for ch in str(serial) if ch.isalnum() or ch in "-_")
    if not safe:
        return None
    return os.path.join(CONFIG_PATHS["camera_intrinsics_dir"], f"{safe}.yaml")


def save_camera_intrinsics(data, family=None, serial=None):
    """Write a calibration to the unit's own file, config/camera_intrinsics/<serial>.yaml (always
    overwritten, so a recalibration is not undone at the next start). Returns the path written."""
    serial_path = camera_intrinsics_serial_path(serial)
    if not serial_path:
        raise ValueError("The camera's serial number is unknown, so there is no file to save its intrinsics to.")
    data = dict(data)
    if family:
        data["device_name"] = family
    data["serial_number"] = str(serial)
    os.makedirs(os.path.dirname(serial_path), exist_ok=True)
    ConfigStorage.save(serial_path, data)
    return serial_path


class ArtifactStorage:
    @staticmethod
    def save_image(path, image, *args):
        import cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return cv2.imwrite(str(path), image, *args)

    @staticmethod
    def save_figure(path, **kwargs):
        from matplotlib import pyplot
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        return pyplot.savefig(path, **kwargs)
