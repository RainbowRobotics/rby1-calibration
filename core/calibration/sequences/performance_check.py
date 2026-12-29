"""Step 1 performance check (Advanced tab, user 2026-12-02): ready poses and sweeps per arm and joint.

Only for looking at the numbers: no offset, bracket or camera value is applied, and the joint
offsets the sweeps stage on the calibrators are put back afterwards.
"""
from copy import deepcopy

from .marker import run_marker

CHECK_ARMS = ("right", "left")
CHECK_JOINTS = ("J5", "J3", "J6", "marker")     # run order (user)
CHECK_ROWS = ("ready", "sweep")
STORE_KEY = {"J5": "joint5", "J3": "joint3", "J6": "joint6"}


def joint_mode(joint, is_v13):
    return {"J5": "wrist_pitch_v13" if is_v13 else "wrist_pitch",
            "J3": "elbow",
            "J6": "wrist_roll_v13" if is_v13 else "wrist_yaw2"}[joint]


def check_plan(arms, cells):
    """[(arm, joint, row)] in run order. cells = {(row, joint)}; a sweep needs its ready pose, since it starts
    from wherever the arm is."""
    unknown = [c for c in cells if c[0] not in CHECK_ROWS or c[1] not in CHECK_JOINTS]
    if unknown or any(a not in CHECK_ARMS for a in arms):
        raise ValueError(f"Unknown performance check selection: arms={list(arms)}, cells={sorted(unknown)}")
    missing = [j for j in CHECK_JOINTS if ("sweep", j) in cells and ("ready", j) not in cells]
    if missing:
        raise ValueError(f"A sweep needs its ready pose: {', '.join(missing)}")
    return [(arm, joint, row) for arm in CHECK_ARMS if arm in arms
            for joint in CHECK_JOINTS for row in CHECK_ROWS if (row, joint) in cells]


def _restore(current, saved):
    # In place: the UI and the calibrators share these dicts.
    for key, value in saved.items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            _restore(current[key], value)
        else:
            current[key] = value


def run_performance_check(core, context, arms=(), cells=(), save_debug=False):
    plan = check_plan(arms, set(map(tuple, cells)))
    if not plan:
        raise ValueError("Nothing selected for the performance check")
    is_v13 = core.marker_calibrator.is_v13()
    saved = [(c.joint_offsets, deepcopy(c.joint_offsets)) for c in core.calibrators]
    saved_store = deepcopy(core.joint_offsets_store)
    results = []
    try:
        for arm, joint, row in plan:
            context.check_cancelled()
            mode = "marker" if joint == "marker" else joint_mode(joint, is_v13)
            calibrator = core.marker_calibrator if joint == "marker" else core.joint_calibrator
            core.log_msg(f"\n[Check] {arm} {joint} {row} ({mode})")
            if row == "ready":
                if not calibrator.perform_move_to_ready_pose(arm, mode, log_callback=core.log_msg):
                    context.check_cancelled()
                    raise RuntimeError(f"Ready pose failed: {arm} {joint}")
                results.append({"arm": arm, "joint": joint, "row": row})
            elif joint == "marker":
                value = run_marker(core, context, arm_side=arm, save_debug=save_debug, accept=False)
                results.append({"arm": arm, "joint": joint, "row": row, "result": value})
            else:
                value = core.joint_calibrator.perform_joint_calibration(
                    arm, mode, log_callback=core.log_msg, status_callback=core.emit_detection,
                    current_offset_deg=saved_store[arm][STORE_KEY[joint]], save_debug=save_debug)
                context.check_cancelled()
                if not isinstance(value, dict):
                    raise RuntimeError(f"Sweep failed: {arm} {joint}")
                if not value.get("converged", False):
                    core.log_msg(f"[WARN] {arm} {joint} sweep did not converge; the estimate is shown as measured.")
                results.append({"arm": arm, "joint": joint, "row": row, "result": value})
            context.checkpoint("check", results[-1])
    finally:
        for current, before in saved:
            _restore(current, before)
        _restore(core.joint_offsets_store, saved_store)
    context.complete("check", results)
    return results
