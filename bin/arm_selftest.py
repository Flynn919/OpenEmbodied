import math, time, sys
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel, NeroFW

CH = __import__("os").environ.get("NERO_CAN", "can0")
def log(*a):
    print(*a); sys.stdout.flush()

cfg = create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V120,
                            interface="socketcan", channel=CH)
arm = AgxArmFactory.create_arm(cfg)
arm.connect()
log("[0] connected, firmware:", getattr(arm.get_firmware(), 'msg', '?'))

def wait_joints(n=3, timeout=5.0):
    """wait n consecutive valid, stable frames"""
    last, stable, t0 = None, 0, time.time()
    while time.time() - t0 < timeout:
        ja = arm.get_joint_angles()
        if ja is not None:
            v = list(ja.msg)
            if last is not None and max(abs(a-b) for a, b in zip(v, last)) < 1e-6:
                stable += 1
                if stable >= n:
                    return v
            else:
                stable = 0
            last = v
        time.sleep(0.01)
    return last

def wait_status(pred, timeout=8.0):
    t0 = time.time()
    st = None
    while time.time() - t0 < timeout:
        st = arm.get_arm_status()
        if st is not None and pred(st.msg):
            return st.msg
        time.sleep(0.02)
    return st.msg if st is not None else None

def wait_enabled(timeout=8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            lst = arm.get_joints_enable_status_list()
        except Exception:
            lst = None
        if lst is not None:
            vals = getattr(lst, 'msg', lst)
            if all(vals):
                return vals
        time.sleep(0.05)
    return None

baseline = wait_joints()
if baseline is None:
    log("!! no joint feedback, abort"); arm.disconnect(); sys.exit(2)
baseline = [round(x, 6) for x in baseline]
log("[1] baseline:", [round(x, 4) for x in baseline])

abort = False
try:
    # --- step1: normal / CAN control mode
    log("[2] set_normal_mode() ...")
    arm.set_normal_mode()
    st = wait_status(lambda m: 'CAN' in str(getattr(m, 'ctrl_mode', '')))
    log("    ctrl_mode ->", getattr(st, 'ctrl_mode', '?'), "| arm_status:", getattr(st, 'arm_status', '?'))

    # --- step2: enable
    log("[3] enable(all) ...")
    arm.enable(255, timeout=5)
    en = wait_enabled()
    log("    joints enabled ->", en)

    st = arm.get_arm_status()
    if st is not None:
        log("    arm_status:", st.msg.arm_status, "| motion:", st.msg.motion_status, "| is_ok:", arm.is_ok())

    # --- step3: zero displacement hold
    log("[4] zero-displacement: move_j(baseline) ...")
    arm.set_speed_percent(20)
    arm.move_j(baseline)
    t0 = time.time(); dev = None
    while time.time() - t0 < 12:
        v = wait_joints(2)
        if v:
            dev = max(abs(a-b) for a, b in zip(v, baseline))
            if dev < 0.01:
                break
        time.sleep(0.2)
    v = wait_joints(2)
    log("    max deviation from baseline: %.4f rad (%.2f deg)" % (dev if dev else -1, math.degrees(dev) if dev else -1))
    log("    current:", [round(x, 4) for x in v])

    # --- step4: small motion on J1 +/- 2 deg
    d = math.radians(2.0)
    tgt = list(v); tgt[0] = tgt[0] + d
    log("[5] small motion J1 +2deg -> target:", [round(x, 4) for x in tgt])
    arm.move_j([round(x, 6) for x in tgt])
    t0 = time.time(); reached = False
    while time.time() - t0 < 15:
        v2 = wait_joints(2)
        if v2 and abs(v2[0] - tgt[0]) < 0.01:
            reached = True; break
        time.sleep(0.1)
    v2 = wait_joints(2)
    log("    reached=%s  J1 now: %.4f rad (%.2f deg), expected %.4f (%.2f deg)"
        % (reached, v2[0], math.degrees(v2[0]), tgt[0], math.degrees(tgt[0])))
    log("    delta J1 = %+.3f deg" % math.degrees(v2[0] - v[0]))

    log("[6] return to baseline ...")
    arm.move_j([round(x, 6) for x in v])
    t0 = time.time()
    while time.time() - t0 < 15:
        v3 = wait_joints(2)
        if v3 and max(abs(a-b) for a, b in zip(v3, v)) < 0.01:
            break
        time.sleep(0.1)
    v3 = wait_joints(2)
    log("    back-to-start max deviation: %.4f rad" % max(abs(a-b) for a, b in zip(v3, v)))

except Exception as e:
    abort = True
    log("!! EXCEPTION:", repr(e))
finally:
    log("[7] disable(all) ...")
    try:
        arm.disable(255, timeout=5)
        time.sleep(1.0)
        try:
            log("    enabled list after disable:", arm.get_joints_enable_status_list().msg)
        except Exception as e:
            log("    (enable list unavailable: %r)" % (e,))
    except Exception as e:
        log("!! disable failed:", repr(e))
    try:
        arm.disconnect()
    except Exception:
        pass
    log("DONE abort=%s" % abort)
