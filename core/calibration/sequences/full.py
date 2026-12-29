"""Full execution reuses the exact same public step implementations."""


def run_full(core, context, step1=None, step2=None, step3=None):
    step3 = dict(step3 or {})
    for name, options in (("step1", step1), ("step2", step2), ("step3", step3)):
        context.check_cancelled()
        child = core._execute(name, dict(options or {}))
        if child.success:
            if name == "step3":
                _settle_step1_j6(core, context, child)
            context.complete(name, child)
            head_done = (not child.completed.get("head_camera", {}).get("skipped", False)
                         and dict(step2 or {}).get("prepare", True))
            if name == "step2" and head_done:
                # Step 2 finished at the same ready pose Step 3 starts from, and only the head
                # moved after that. Skip Step 3's joint ready pose so the arms stop travelling
                # back to it and straight out again.
                collection = dict(step3.get("collection", {}))
                collection["skip_joint_pose"] = True
                step3["collection"] = collection
        else:
            context.checkpoint(name, child)
            context.result.finish(child.status, child.error)
            return


def _settle_step1_j6(core, context, step3):
    """Step 1's J6-only cautions go back to green once Step 3 has solved J6 again; their log lines stay."""
    from .run_warnings import settled_by_step3
    step1 = context.result.completed.get("step1")
    items = getattr(step1, "completed", {}).get("warnings") if step1 is not None else None
    if not items:
        return
    kept, settled = settled_by_step3(items, step3.completed)
    if not settled:
        return
    if kept:
        step1.completed["warnings"] = kept
    else:
        step1.completed.pop("warnings", None)
    core.log_msg("[INFO] Step 1 J6 cautions settled by Step 3 (it solved J6 again): "
                 + "; ".join(f"{i['key']} {i['params']}" for i in settled))
    children = [context.result.completed.get("step2"), step3, step1]
    core.run_warned = any(getattr(c, "completed", {}).get("warnings") for c in children if c is not None)
