#!/usr/bin/env python3
"""示教器关节角 -> NERO 关节角 + 末端执行器(Revo2灵巧手 / AGX夹爪) 直接映射节点
- J1, J2, J4: 跟随示教器底座/肩/肘 3 个关节（增量锚定）
- J3: 锁死在起始角度
- 摇杆模式（单击外侧键 key2 切换）:
  - 默认模式: 摇杆上下 -> J7 (倒数第1关节), 摇杆左右 -> J6 (倒数第2关节)
  - J5 模式:  摇杆左右 -> J5 (倒数第3关节)
- 扳机 (trigger_press_percentage 0~100):
  - effector=revo2_ws:    线性控制 Revo2 灵巧手抓握 (0%张开 -> 100%抓握)
  - effector=agx_gripper: 线性控制左臂夹爪开合 (0%张开 0.10m -> 100%闭合 0.00m)

用法:
  python3 /home/asus/nero/bin/direct_joint_teleop.py --side right --effector revo2_ws --joy-swap --auto-enable
  python3 /home/asus/nero/bin/direct_joint_teleop.py --side left  --effector agx_gripper --joy-swap --auto-enable
"""
import argparse
import asyncio
import json
import math
import threading

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty
from std_srvs.srv import Trigger
from uma_msgs.msg import HandleState

try:
    import websockets
except ImportError:
    websockets = None

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
LOWER = [-2.70526, -1.74, -2.75, -1.01, -2.75, -0.73, -1.5707963]
UPPER = [2.70526, 1.74, 2.75, 2.14, 2.75, 0.95, 1.5707963]


def wrap_pi(d: float) -> float:
    return (d + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class DirectJointTeleop(Node):
    def __init__(
        self,
        side: str,
        effector: str,
        signs,
        scales,
        joy_signs,
        joy_speed: float,
        joy_deadzone: int,
        joy_swap: bool,
        arm_ip: str,
        hand_open,
        hand_grasp,
        hand_speed: int,
        gripper_open: float,
        gripper_close: float,
        gripper_force: float,
        trigger_deadzone: int,
        auto_enable: bool,
        lock_j4: bool = False,
    ):
        super().__init__(f"direct_joint_teleop_{side}")
        self.side = side
        self.effector = effector
        self.signs = signs
        self.scales = scales
        self.joy_signs = joy_signs  # [J7_ud_sign, J6_lr_sign, J5_lr_sign]
        self.joy_speed = joy_speed
        self.joy_deadzone = joy_deadzone
        self.joy_swap = joy_swap
        self.arm_ip = arm_ip
        self.hand_open = list(hand_open)
        self.hand_grasp = list(hand_grasp)
        self.hand_speed = int(hand_speed)
        self.gripper_open = float(gripper_open)
        self.gripper_close = float(gripper_close)
        self.gripper_force = float(gripper_force)
        self.trigger_deadzone = int(trigger_deadzone)
        self.enabled = auto_enable
        self.lock_j4 = lock_j4

        self.u_raw_hist = [[], [], []]
        self.u_good = [None, None, None]
        self.u_outlier_streak = [0, 0, 0]
        self.u_outlier_ref = [0.0, 0.0, 0.0]
        self.u_filtered = None
        self.u_start = None

        self.arm_cur = None
        self.arm_start = None
        self.last_cmd = None
        self.last_key1_cnt = None
        self.last_key2_cnt = None

        self.joy_ud = 0.0
        self.joy_lr = 0.0
        self.j5_mode = False
        self.j5_offset = 0.0
        self.j6_offset = 0.0
        self.j7_offset = 0.0
        self.rate_hz = 200.0
        self.home_pose = [0.0, 0.35, 0.0, 1.40, 0.0, -0.15, 0.0]
        self.homing = False
        self.homing_start_q = None
        self.homing_t0 = 0.0
        self.homing_dur = 5.0

        self._hand_lock = threading.Lock()
        self._hand_target = list(self.hand_open)
        self._hand_stop = threading.Event()
        self._trig_hist = []
        if self.effector == "revo2_ws":
            if websockets is not None and self.arm_ip:
                self._hand_thread = threading.Thread(target=self._hand_ws_loop, daemon=True)
                self._hand_thread.start()
            else:
                self.get_logger().warning("websockets 不可用或未配置 arm_ip，灵巧手控制未启用")

        self._gripper_target = self.gripper_open
        self._last_gripper_sent = None
        self._gripper_pub = None
        if self.effector == "agx_gripper":
            self._gripper_pub = self.create_publisher(JointState, f"/control/joint_states_{side}", 10)
            self.create_timer(1.0 / 30.0, self._publish_gripper)

        uma_ns = "uma_r" if side == "right" else "uma_l"
        self.pub = self.create_publisher(JointState, f"/control/move_js_{side}", 10)
        self.create_subscription(JointState, f"/{uma_ns}/joint", self.on_uma_joint, 50)
        self.create_subscription(
            JointState, f"/feedback/joint_states_{side}", self.on_arm_fb, 50
        )
        self.create_subscription(
            HandleState, f"/{uma_ns}/handle_state", self.on_handle_state, 50
        )
        self.create_subscription(Empty, "/teleop/home_reset", self.on_home_reset, 10)
        self.create_subscription(Empty, f"/teleop/toggle_{side}", self.on_toggle_msg, 10)
        self.pub_rec_toggle = self.create_publisher(Empty, "/recording/toggle", 10)
        self._last_rec_btn_ts = 0.0
        self.pub_teleop_enable = self.create_publisher(Bool, f"/{side}_teleop_enable", 10)
        self.create_service(Trigger, f"/{side}_teleop_trigger", self.on_teleop_trigger)
        self.create_timer(0.05, lambda: self.pub_teleop_enable.publish(Bool(data=bool(self.enabled))))
        self.create_timer(1.0 / self.rate_hz, self.tick)

        self.get_logger().info(
            f"直接映射已启动 side={side} uma=/{uma_ns} effector={effector} "
            f"enabled={self.enabled} joy_swap={joy_swap}"
        )

    def _hand_ws_loop(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._hand_ws_main())
        finally:
            loop.close()

    async def _hand_ws_main(self):
        url = f"ws://{self.arm_ip}:9090/ws"
        last_sent = None
        while not self._hand_stop.is_set():
            try:
                async with websockets.connect(url, open_timeout=5, ping_interval=None) as ws:
                    self.get_logger().info(f"灵巧手 WebSocket 已连接: {url}")

                    async def _drain():
                        try:
                            async for _ in ws:
                                if self._hand_stop.is_set():
                                    break
                        except Exception:
                            pass

                    drain_task = asyncio.create_task(_drain())
                    try:
                        while not self._hand_stop.is_set() and not drain_task.done():
                            with self._hand_lock:
                                tgt = list(self._hand_target)
                            if last_sent is None or any(abs(tgt[i] - last_sent[i]) >= 25 for i in range(6)):
                                cmd = {
                                    "uri": "/move/tactileHand",
                                    "data": {
                                        "controlMode": "positionSpeed",
                                        "positions": tgt,
                                        "speeds": [self.hand_speed] * 6,
                                    },
                                }
                                await ws.send(json.dumps(cmd))
                                self.get_logger().info(f"[hand_cmd] {tgt}")
                                last_sent = tgt
                            await asyncio.sleep(0.06)
                    finally:
                        drain_task.cancel()
            except Exception as e:
                self.get_logger().warning(f"灵巧手 WS 断开，1.5s 后重连: {e}")
                await asyncio.sleep(1.5)

    def _publish_gripper(self):
        if self._gripper_pub is None:
            return
        tgt = self._gripper_target
        if self._last_gripper_sent is None or abs(tgt - self._last_gripper_sent) >= 0.002:
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = ["gripper"]
            msg.position = [float(tgt)]
            msg.effort = [float(self.gripper_force)]
            self._gripper_pub.publish(msg)
            self._last_gripper_sent = tgt

    def on_uma_joint(self, msg: JointState):
        if len(msg.position) < 4:
            return
        raw = [float(msg.position[1]), float(msg.position[2]), float(msg.position[3])]
        # 无状态 9 帧环形中值滤波：绝不锁死、无积分漂移，可同时滤除连续 4 帧以内的编码器毛刺
        filtered = []
        for i in range(3):
            h = self.u_raw_hist[i]
            h.append(raw[i])
            if len(h) > 9:
                h.pop(0)
            ref = self.u_filtered[i] if self.u_filtered is not None else h[0]
            vals = [ref + wrap_pi(x - ref) for x in h]
            med = sorted(vals)[len(vals) // 2]
            filtered.append(med % (2.0 * math.pi))
        self.u_filtered = filtered

    def on_arm_fb(self, msg: JointState):
        if len(msg.position) >= 7:
            self.arm_cur = [float(x) for x in msg.position[:7]]

    def _norm_stick(self, val: int) -> float:
        if abs(val) <= self.joy_deadzone:
            return 0.0
        sign = 1.0 if val > 0 else -1.0
        mag = (abs(val) - self.joy_deadzone) / max(1.0, 100.0 - self.joy_deadzone)
        return clamp(sign * mag, -1.0, 1.0)

    def on_handle_state(self, msg: HandleState):
        jx = int(msg.joystick_x)
        jy = int(msg.joystick_y)
        if self.joy_swap:
            jx, jy = jy, jx
        self.joy_ud = self._norm_stick(jx)
        self.joy_lr = self._norm_stick(jy)

        # 扳机连续映射末端执行器（3帧中值防抖，防止单帧跳0导致手爪突然张开）
        raw_trig = int(msg.trigger_press_percentage)
        self._trig_hist.append(raw_trig)
        if len(self._trig_hist) > 5:
            self._trig_hist.pop(0)
        trig = sorted(self._trig_hist)[len(self._trig_hist) // 2]
        if trig <= self.trigger_deadzone:
            ratio = 0.0
        else:
            ratio = clamp((trig - self.trigger_deadzone) / max(1.0, 100.0 - self.trigger_deadzone), 0.0, 1.0)

        if self.effector == "revo2_ws":
            pos = [
                int(round(self.hand_open[i] + ratio * (self.hand_grasp[i] - self.hand_open[i])))
                for i in range(6)
            ]
            with self._hand_lock:
                self._hand_target = pos
        elif self.effector == "agx_gripper":
            self._gripper_target = self.gripper_open + ratio * (self.gripper_close - self.gripper_open)

        # 左右示教器物理镜像：右手内侧键=key1 / 外侧键=key2；左手内侧键=key2 / 外侧键=key1
        # 内侧键双击由 uma_ros_node 自动调用 /{side}_teleop_trigger 服务触发，这里不再重复监听内侧键以免冲突
        outside_cnt = msg.key2_receive_count if self.side == "right" else msg.key1_receive_count
        outside_type = msg.key2_click_type if self.side == "right" else msg.key1_click_type

        # 外侧键任意按压（单击/双击/稍长按）一律触发开始/停止并保存录制（0.5s 防抖）
        if self.last_key2_cnt is None:
            self.last_key2_cnt = outside_cnt
        elif outside_cnt != self.last_key2_cnt:
            self.last_key2_cnt = outside_cnt
            import time as _t
            now_t = _t.monotonic()
            if now_t - self._last_rec_btn_ts >= 0.5:
                self._last_rec_btn_ts = now_t
                self.pub_rec_toggle.publish(Empty())
                self.get_logger().info(f"[{self.side}] 外侧键 (type={outside_type}) -> 触发 /recording/toggle")

    def on_toggle_msg(self, _msg: Empty):
        self._do_toggle()

    def _do_toggle(self):
        self.enabled = not self.enabled
        self.u_start = None
        self.arm_start = None
        self.j5_offset = 0.0
        self.j6_offset = 0.0
        self.j7_offset = 0.0
        self.pub_teleop_enable.publish(Bool(data=bool(self.enabled)))
        state_str = "开启" if self.enabled else "暂停"
        self.get_logger().info(f"[{self.side}] /{self.side}_teleop_trigger -> 直接映射 {state_str}")
        return state_str

    def on_teleop_trigger(self, _req, resp):
        state_str = self._do_toggle()
        resp.success = True
        resp.message = f"遥操已{state_str}"
        return resp

    def _reload_home_pose(self):
        try:
            import pathlib
            hp = pathlib.Path("/home/asus/nero/models/home_pose.json")
            if hp.exists():
                d = json.loads(hp.read_text(encoding="utf-8"))
                arr = d.get(self.side)
                if isinstance(arr, list) and len(arr) == 7:
                    self.home_pose = [clamp(float(arr[i]), LOWER[i], UPPER[i]) for i in range(7)]
        except Exception:
            pass

    def on_home_reset(self, _msg: Empty):
        self._reload_home_pose()
        if self.arm_cur is None:
            return
        import time
        err = max(abs(self.arm_cur[i] - self.home_pose[i]) for i in range(7))
        if err < 0.08:
            self.homing = False
            self.enabled = False
            self.u_start = None
            self.arm_start = None
            self.j5_offset = 0.0
            self.j6_offset = 0.0
            self.j7_offset = 0.0
            self.get_logger().info(f"[{self.side}] 已在 Home 位附近 (err={err:.3f})，保持静止并暂停遥操")
            return
        self.homing = True
        self.homing_start_q = list(self.arm_cur)
        self.homing_t0 = time.monotonic()
        if self.effector == "revo2_ws":
            with self._hand_lock:
                self._hand_target = list(self.hand_open)
        elif self.effector == "agx_gripper":
            self._gripper_target = self.gripper_open
        self.get_logger().info(f"[{self.side}] 收到一键复位指令，5秒平滑回到 Home 位")

    def tick(self):
        if self.homing and self.arm_cur is not None:
            import time
            elapsed = time.monotonic() - self.homing_t0
            alpha = min(1.0, elapsed / self.homing_dur)
            q_cmd = [
                self.homing_start_q[i] + alpha * (self.home_pose[i] - self.homing_start_q[i])
                for i in range(7)
            ]
            self.last_cmd = list(q_cmd)
            out = JointState()
            out.header.stamp = self.get_clock().now().to_msg()
            out.name = JOINT_NAMES
            out.position = q_cmd
            self.pub.publish(out)
            err = max(abs(self.arm_cur[i] - self.home_pose[i]) for i in range(7))
            if (alpha >= 1.0 and err < 0.05) or elapsed >= 8.0:
                self.homing = False
                self.enabled = False
                self.u_start = None
                self.arm_start = None
                self.j5_offset = 0.0
                self.j6_offset = 0.0
                self.j7_offset = 0.0
                self.get_logger().info(f"[{self.side}] 复位完成 (err={err:.3f})，已暂停遥操（双击内侧键可恢复）")
            return

        if not self.enabled or self.u_filtered is None or self.arm_cur is None:
            return

        if self.u_start is None or self.arm_start is None:
            self.u_start = list(self.u_filtered)
            self.arm_start = list(self.arm_cur)
            self.last_cmd = list(self.arm_cur)
            self.j5_offset = 0.0
            self.j6_offset = 0.0
            self.j7_offset = 0.0
            deg_str = [round(math.degrees(x), 1) for x in self.arm_start]
            self.get_logger().info(f"锚定起始位: arm_deg={deg_str}")
            return

        dt = 1.0 / self.rate_hz
        if self.j5_mode:
            j5_next = clamp(
                self.arm_start[4] + self.j5_offset + self.joy_signs[2] * self.joy_lr * self.joy_speed * dt,
                LOWER[4],
                UPPER[4],
            )
            self.j5_offset = j5_next - self.arm_start[4]
            j6_next = self.arm_start[5] + self.j6_offset
            j7_next = self.arm_start[6] + self.j7_offset
        else:
            j5_next = self.arm_start[4] + self.j5_offset
            j6_next = clamp(
                self.arm_start[5] + self.j6_offset + self.joy_signs[1] * self.joy_lr * self.joy_speed * dt,
                LOWER[5],
                UPPER[5],
            )
            self.j6_offset = j6_next - self.arm_start[5]

            j7_next = clamp(
                self.arm_start[6] + self.j7_offset + self.joy_signs[0] * self.joy_ud * self.joy_speed * dt,
                LOWER[6],
                UPPER[6],
            )
            self.j7_offset = j7_next - self.arm_start[6]

        du = [wrap_pi(self.u_filtered[i] - self.u_start[i]) for i in range(3)]
        target = list(self.arm_start)  # J3 锁死在 arm_start
        target[0] = self.arm_start[0] + self.signs[0] * self.scales[0] * du[0]
        target[1] = self.arm_start[1] + self.signs[1] * self.scales[1] * du[1]
        if not self.lock_j4:
            target[3] = self.arm_start[3] + self.signs[2] * self.scales[2] * du[2]
        target[4] = j5_next
        target[5] = j6_next
        target[6] = j7_next

        max_step = 0.05
        for i in range(7):
            target[i] = clamp(target[i], LOWER[i], UPPER[i])
            diff = target[i] - self.last_cmd[i]
            if abs(diff) > max_step:
                target[i] = self.last_cmd[i] + math.copysign(max_step, diff)
        self.last_cmd = target

        out = JointState()
        out.header.stamp = self.get_clock().now().to_msg()
        out.name = JOINT_NAMES
        out.position = target
        self.pub.publish(out)

    def destroy_node(self):
        self._hand_stop.set()
        super().destroy_node()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="right", choices=["left", "right"])
    ap.add_argument("--effector", default="", choices=["", "none", "revo2_ws", "agx_gripper"])
    ap.add_argument("--signs", default="-1.0,-1.0,1.0", help="J1,J2,J4 映射符号")
    ap.add_argument("--scales", default="1.0,1.0,1.0", help="J1,J2,J4 缩放倍率")
    ap.add_argument("--joy-signs", default="1.0,1.0,1.0", help="摇杆[上下->J7, 左右->J6, 外侧键切换后左右->J5]符号")
    ap.add_argument("--joy-speed", type=float, default=1.0, help="摇杆满偏角速度 rad/s")
    ap.add_argument("--joy-deadzone", type=int, default=8, help="摇杆死区(0~100)")
    ap.add_argument("--joy-swap", action="store_true", help="互换摇杆 X/Y 轴")
    ap.add_argument("--arm-ip", default="10.90.0.150", help="机械臂 WebSocket IP")
    ap.add_argument("--hand-open", default="0,1,0,0,0,0", help="松开扳机时的灵巧手 6 通道位置")
    ap.add_argument("--hand-grasp", default="650,750,850,850,850,850", help="按到底时的灵巧手抓握位置")
    ap.add_argument("--hand-speed", type=int, default=800, help="灵巧手运动速度(1~1000)")
    ap.add_argument("--gripper-open", type=float, default=0.10, help="松开扳机时的夹爪宽度(m)")
    ap.add_argument("--gripper-close", type=float, default=0.00, help="按到底时的夹爪宽度(m)")
    ap.add_argument("--gripper-force", type=float, default=3.0, help="夹爪夹持力")
    ap.add_argument("--trigger-deadzone", type=int, default=5, help="扳机死区(0~100)")
    ap.add_argument("--auto-enable", action="store_true")
    ap.add_argument("--lock-j4", action="store_true", help="锁死 J4（屏蔽示教器 J3 硬件故障毛刺）")
    args = ap.parse_args()

    effector = args.effector or ("revo2_ws" if args.side == "right" else "agx_gripper")
    signs = [float(x) for x in args.signs.split(",")]
    scales = [float(x) for x in args.scales.split(",")]
    joy_signs = [float(x) for x in args.joy_signs.split(",")]
    hand_open = [int(x) for x in args.hand_open.split(",")]
    hand_grasp = [int(x) for x in args.hand_grasp.split(",")]
    rclpy.init()
    node = DirectJointTeleop(
        args.side,
        effector,
        signs,
        scales,
        joy_signs,
        args.joy_speed,
        args.joy_deadzone,
        args.joy_swap,
        args.arm_ip,
        hand_open,
        hand_grasp,
        args.hand_speed,
        args.gripper_open,
        args.gripper_close,
        args.gripper_force,
        args.trigger_deadzone,
        args.auto_enable,
        args.lock_j4,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
