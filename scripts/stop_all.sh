#!/usr/bin/env bash
# NERO 具身数采/训练/推理平台 —— 一键停止脚本
python3 - <<'PY'
import os, signal, subprocess
me = {os.getpid(), os.getppid()}
pats = (
    "direct_joint_teleop.py",
    "collect_app.py",
    "depth_publisher.py",
    "hand_ros.py",
    "uma_ros_node",
    "agx_arm_ctrl",
    "recording_control_node",
    "ros2 launch uma_bringup",
)
for pat in pats:
    r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        pid = int(line.strip())
        if pid not in me:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
print("[stop_all] 已停止所有 NERO 后台节点")
PY
if [ -z "${SSH_CONNECTION:-}" ] && [ -z "${NERO_QUIET_POPUP:-}" ] && command -v zenity >/dev/null 2>&1; then
  DISPLAY="${DISPLAY:-:0}" zenity --info --title="NERO 平台已停止" --width=300 --text="已停止所有 NERO 后台节点" 2>/dev/null &
fi
