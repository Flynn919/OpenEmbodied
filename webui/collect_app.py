#!/usr/bin/env python3
"""NERO 具身智能数据采集管理系统（复刻 MAXHUB Robotics 采集管理台风格）

功能:
  - 多路 UVC RGB + Orbbec 深度 (/ob_depth/cam_*) 同步采集与伪彩实时预览
  - 支持每路相机 180° 倒装旋转纠偏（默认开启）
  - 30Hz 同步录制双臂(14) + 左夹爪(1) + Revo2灵巧手(6) + 触觉(20) + RGB + Depth -> HDF5 + MP4
  - 数据集管理、质检打标(合格/废片)、波形查看、一键导出 LeRobot
"""
import glob
import math
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
try:
    import home_pose_renderer as _hp_mod
except Exception:
    _hp_mod = None
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import h5py
import numpy as np
import rclpy
from flask import Flask, Response, jsonify, render_template, request, send_file
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image as RosImage
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty, Float32MultiArray
from std_srvs.srv import SetBool
from std_srvs.srv import Trigger
from uma_msgs.msg import HandleState

PORT = int(os.environ.get("NERO_COLLECT_PORT", "8091"))
FPS = float(os.environ.get("NERO_COLLECT_FPS", "30.0"))
DATA_DIR = Path("/home/asus/nero/data/episodes")
LEROBOT_DIR = Path("/home/asus/nero/data/lerobot")
DATA_DIR.mkdir(parents=True, exist_ok=True)
LEROBOT_DIR.mkdir(parents=True, exist_ok=True)

QOS_BEST = QoSProfile(
    depth=20,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
)


def discover_cameras():
    env_cams = os.environ.get("NERO_CAMERAS", "").strip()
    cams = {}
    if env_cams:
        for item in env_cams.split(","):
            if ":" in item:
                name, dev = item.split(":", 1)
                cams[name.strip()] = dev.strip()
        return cams
    seen_devs = set()
    for sys_v in sorted(
        glob.glob("/sys/class/video4linux/video*"),
        key=lambda p: int(os.path.basename(p).replace("video", "")),
    ):
        vname = os.path.basename(sys_v)
        dev_real = os.path.realpath(os.path.join(sys_v, "device"))
        if dev_real in seen_devs:
            continue
        seen_devs.add(dev_real)
        cname = f"cam_{len(cams)}"
        cams[cname] = f"/dev/{vname}"
    return cams


class CameraWorker:
    def __init__(self, name: str, dev: str, rotate_180: bool = True):
        self.name = name
        self.dev = dev
        self.rotate_180 = rotate_180
        self.lock = threading.Lock()
        self.frame_bgr = None
        self.frame_jpg = None
        self.last_ts = 0.0
        self.fps = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        idx = int(self.dev.replace("/dev/video", "")) if self.dev.startswith("/dev/video") else self.dev
        while not self._stop.is_set():
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 15)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cnt = 0
            fail_cnt = 0
            t0 = time.monotonic()
            while not self._stop.is_set():
                ok, frame = cap.read()
                if ok and frame is not None:
                    fail_cnt = 0
                    if self.rotate_180:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                    ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    now = time.monotonic()
                    with self.lock:
                        self.frame_bgr = frame
                        if ok_jpg:
                            self.frame_jpg = buf.tobytes()
                        self.last_ts = now
                    cnt += 1
                    if now - t0 >= 1.0:
                        self.fps = round(cnt / (now - t0), 1)
                        cnt = 0
                        t0 = now
                else:
                    fail_cnt += 1
                    if fail_cnt >= 20:
                        break
                    time.sleep(0.05)
            cap.release()
            time.sleep(1.0)

    def get_frame(self):
        with self.lock:
            return None if self.frame_bgr is None else self.frame_bgr.copy(), self.last_ts

    def get_jpeg(self):
        with self.lock:
            return self.frame_jpg

    def stop(self):
        self._stop.set()


class CollectorState(Node):
    def __init__(self, cameras: dict):
        super().__init__("nero_webui_collector")
        self.lock = threading.Lock()
        self.cameras = cameras

        # 深度图缓存 (uint16 毫米 + 伪彩 jpg)
        self.depth_raw = {}
        self.depth_jpg = {}
        self.depth_ts = {}

        # 本体状态
        self.left_q = [0.0] * 7
        self.left_gripper = 0.10
        self.left_ts = 0.0
        self.right_q = [0.0] * 7
        self.right_gripper = 0.10
        self.right_gripper_ts = 0.0
        self.right_ts = 0.0
        self.right_hand = [0.0] * 6
        self.right_hand_ts = 0.0
        self.right_tactile = [0.0] * 20
        self.right_tactile_ts = 0.0
        self._eff_cfg_file = Path("/home/asus/nero/models/right_effector.json")
        self.right_effector = "revo2_ws"
        if self._eff_cfg_file.exists():
            try:
                v = _json.loads(self._eff_cfg_file.read_text(encoding="utf-8")).get("right_effector")
                if v in ("revo2_ws", "agx_gripper"):
                    self.right_effector = v
            except Exception:
                pass
        self.teleop_right = False
        self.teleop_left = False

        # 控制指令
        self.left_cmd = [0.0] * 7
        self.left_gripper_cmd = 0.10
        self.right_cmd = [0.0] * 7
        self.right_gripper_cmd = 0.10
        self.right_hand_cmd = [0.0] * 6

        # 录制状态
        self.status = "IDLE"
        self.task_name = "pick_place"
        self.scene = "tabletop"
        self.instruction = "grasp the object and place it on the tray"
        self.operator = "asus"
        self.rec_start_time = 0.0
        self._last_rec_toggle_ts = 0.0
        self.buffer = []
        self.last_msg = "就绪"

        self.create_subscription(JointState, "/feedback/joint_states_left", self._on_left_fb, QOS_BEST)
        self.create_subscription(JointState, "/feedback/joint_states_right", self._on_right_fb, QOS_BEST)
        self.create_subscription(JointState, "/hand/joint_states", self._on_hand_fb, QOS_BEST)
        self.create_subscription(Float32MultiArray, "/hand/tactile", self._on_tactile, QOS_BEST)

        self.create_subscription(JointState, "/control/move_js_left", self._on_left_cmd, QOS_BEST)
        self.create_subscription(JointState, "/control/joint_states_left", self._on_left_gripper_cmd, QOS_BEST)
        self.create_subscription(JointState, "/control/move_js_right", self._on_right_cmd, QOS_BEST)
        self.create_subscription(JointState, "/control/joint_states_right", self._on_right_gripper_cmd, QOS_BEST)
        self.create_subscription(HandleState, "/uma_r/handle_state", self._on_right_handle, QOS_BEST)
        self.create_subscription(Empty, "/recording/toggle", self._on_recording_toggle, 10)
        self.create_subscription(Bool, "/right_teleop_enable", lambda m: setattr(self, "teleop_right", bool(m.data)), 10)
        self.create_subscription(Bool, "/left_teleop_enable", lambda m: setattr(self, "teleop_left", bool(m.data)), 10)
        self.pub_home_reset = self.create_publisher(Empty, "/teleop/home_reset", 10)
        self.pub_move_left = self.create_publisher(JointState, "/control/move_js_left", 10)
        self.pub_move_right = self.create_publisher(JointState, "/control/move_js_right", 10)
        self.pub_gripper_left = self.create_publisher(JointState, "/control/joint_states_left", 10)
        self.pub_gripper_right = self.create_publisher(JointState, "/control/joint_states_right", 10)
        self.pub_toggle_r = self.create_publisher(Empty, "/teleop/toggle_right", 10)
        self.pub_toggle_l = self.create_publisher(Empty, "/teleop/toggle_left", 10)
        self.cli_enable_left = self.create_client(SetBool, "/enable_agx_arm_left")
        self.cli_enable_right = self.create_client(SetBool, "/enable_agx_arm_right")
        self.cli_drag_left = self.create_client(SetBool, "/drag_mode_left")
        self.cli_drag_right = self.create_client(SetBool, "/drag_mode_right")
        self._home_thread = None

        # 按 USB 硬件序列号 (SN) 精确绑定每路相机的 RGB 与深度话题，避免多摄枚举顺序错位
        def _get_v4l2_sn(dev_path: str) -> str:
            try:
                out = subprocess.check_output(["v4l2-ctl", f"--device={dev_path}", "--all"], text=True, stderr=subprocess.DEVNULL, timeout=2.0)
                for line in out.splitlines():
                    if "Serial" in line and ":" in line:
                        return line.split(":", 1)[1].strip()
            except Exception:
                pass
            return ""

        cam_keys = list(cameras.keys())
        for cname in cam_keys:
            sn = _get_v4l2_sn(cameras[cname].dev)
            topic = f"/ob_depth/sn_{sn}" if sn else f"/ob_depth/{cname}"
            print(f"[depth_bind] {cname} ({cameras[cname].dev}, sn={sn}) -> {topic}", flush=True)
            self.create_subscription(
                RosImage,
                topic,
                lambda m, name=cname: self._on_depth(name, m),
                QOS_BEST,
            )

        self.create_timer(1.0 / FPS, self._sample_tick)

    def _on_depth(self, cname: str, msg: RosImage):
        try:
            arr = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.width).copy()
            # 纯 NumPy 伪彩映射 (0 ~ 2000mm)，避免 OpenCV 4.11 ABI 兼容性问题
            norm = np.clip(arr.astype(np.float32) / 2000.0, 0.0, 1.0)
            r = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
            g = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
            b = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
            rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
            rgb[arr == 0] = (15, 23, 42)
            import io
            from PIL import Image as PilImage
            buf = io.BytesIO()
            PilImage.fromarray(rgb).save(buf, format="JPEG", quality=75)
            jpg_bytes = buf.getvalue()
            with self.lock:
                self.depth_raw[cname] = arr
                self.depth_jpg[cname] = jpg_bytes
                self.depth_ts[cname] = time.monotonic()
        except Exception:
            pass

    def get_depth_jpeg(self, cname: str):
        with self.lock:
            return self.depth_jpg.get(cname)

    def _on_left_fb(self, msg: JointState):
        with self.lock:
            if len(msg.position) >= 7:
                self.left_q = [float(x) for x in msg.position[:7]]
            if len(msg.position) >= 10:
                self.left_gripper = float(msg.position[9])
            self.left_ts = time.monotonic()

    def _on_right_fb(self, msg: JointState):
        with self.lock:
            if len(msg.position) >= 7:
                self.right_q = [float(x) for x in msg.position[:7]]
            if len(msg.position) >= 10:
                self.right_gripper = float(msg.position[9])
                self.right_gripper_ts = time.monotonic()
            self.right_ts = time.monotonic()

    def _on_hand_fb(self, msg: JointState):
        with self.lock:
            if len(msg.position) >= 6:
                self.right_hand = [float(x) for x in msg.position[:6]]
            self.right_hand_ts = time.monotonic()

    def _on_tactile(self, msg: Float32MultiArray):
        with self.lock:
            if len(msg.data) >= 20:
                self.right_tactile = [float(x) for x in msg.data[:20]]
                self.right_tactile_ts = time.monotonic()

    def _on_left_cmd(self, msg: JointState):
        with self.lock:
            if len(msg.position) >= 7:
                self.left_cmd = [float(x) for x in msg.position[:7]]

    def _on_right_gripper_cmd(self, msg: JointState):
        with self.lock:
            if "gripper" in msg.name:
                idx = msg.name.index("gripper")
                if idx < len(msg.position):
                    self.right_gripper_cmd = float(msg.position[idx])

    def _on_left_gripper_cmd(self, msg: JointState):
        with self.lock:
            if "gripper" in msg.name:
                idx = msg.name.index("gripper")
                if idx < len(msg.position):
                    self.left_gripper_cmd = float(msg.position[idx])

    def _on_right_cmd(self, msg: JointState):
        with self.lock:
            if len(msg.position) >= 7:
                self.right_cmd = [float(x) for x in msg.position[:7]]

    def _on_right_handle(self, msg: HandleState):
        trig = int(msg.trigger_press_percentage)
        ratio = 0.0 if trig <= 5 else max(0.0, min(1.0, (trig - 5) / 95.0))
        open_p = [0, 1, 0, 0, 0, 0]
        grasp_p = [650, 750, 850, 850, 850, 850]
        cmd = [float(round(open_p[i] + ratio * (grasp_p[i] - open_p[i]))) for i in range(6)]
        with self.lock:
            self.right_hand_cmd = cmd

    def _on_recording_toggle(self, _msg: Empty):
        now_t = time.monotonic()
        if now_t - self._last_rec_toggle_ts < 0.8:
            return
        self._last_rec_toggle_ts = now_t
        if self.status == "IDLE":
            self.start_recording(self.task_name, self.scene, self.instruction, self.operator)
        elif self.status == "RECORDING":
            self.stop_recording(save=True)

    def _sample_tick(self):
        with self.lock:
            if self.status != "RECORDING":
                return
            qpos = self.left_q + [self.left_gripper] + self.right_q + self.right_hand
            action = self.left_cmd + [self.left_gripper_cmd] + self.right_cmd + self.right_hand_cmd
            tactile = list(self.right_tactile)
            depths = {k: v.copy() for k, v in self.depth_raw.items()}
            t_rel = time.monotonic() - self.rec_start_time
        imgs = {}
        for cname, cam in self.cameras.items():
            frame, _ = cam.get_frame()
            if frame is not None:
                imgs[cname] = frame
        with self.lock:
            if self.status == "RECORDING":
                self.buffer.append({
                    "t": t_rel,
                    "qpos": qpos,
                    "action": action,
                    "tactile": tactile,
                    "images": imgs,
                    "depths": depths,
                })

    def start_recording(self, task_name: str, scene: str, instruction: str, operator: str):
        with self.lock:
            if self.status != "IDLE":
                return False, f"当前状态为 {self.status}"
            self.task_name = (task_name or "default_task").strip().replace(" ", "_")
            self.scene = (scene or "tabletop").strip()
            self.instruction = (instruction or "").strip()
            self.operator = (operator or "asus").strip()
            self.buffer = []
            self.rec_start_time = time.monotonic()
            self.status = "RECORDING"
            self.last_msg = f"正在录制: {self.task_name}"
            return True, self.last_msg

    def stop_recording(self, save: bool = True):
        with self.lock:
            if self.status != "RECORDING":
                return False, "当前未在录制"
            buf = self.buffer
            self.buffer = []
            if not save or len(buf) < 5:
                self.status = "IDLE"
                self.last_msg = "已丢弃当前录制" if not save else "帧数过少，已丢弃"
                return True, self.last_msg
            self.status = "SAVING"
            task_name = self.task_name
            scene = self.scene
            instruction = self.instruction
            operator = self.operator
            self.last_msg = f"正在后台保存 {len(buf)} 帧..."

        threading.Thread(
            target=self._save_episode,
            args=(buf, task_name, scene, instruction, operator),
            daemon=True,
        ).start()
        return True, f"正在后台保存 {len(buf)} 帧"

    def _save_episode(self, buf, task_name, scene, instruction, operator):
        try:
            task_dir = DATA_DIR / task_name
            task_dir.mkdir(parents=True, exist_ok=True)
            idx = 0
            while (task_dir / f"episode_{idx:04d}.hdf5").exists():
                idx += 1
            h5_path = task_dir / f"episode_{idx:04d}.hdf5"

            n = len(buf)
            qpos = np.array([x["qpos"] for x in buf], dtype=np.float32)
            action = np.array([x["action"] for x in buf], dtype=np.float32)
            tactile = np.array([x["tactile"] for x in buf], dtype=np.float32)
            ts = np.array([x["t"] for x in buf], dtype=np.float64)

            with h5py.File(h5_path, "w") as f:
                obs = f.create_group("observations")
                obs.create_dataset("qpos", data=qpos)
                obs.create_dataset("tactile", data=tactile)
                img_grp = obs.create_group("images")
                dep_grp = obs.create_group("depth")

                for cname in self.cameras.keys():
                    frames = [x["images"].get(cname) for x in buf]
                    valid_f = next((fr for fr in frames if fr is not None), None)
                    if valid_f is not None:
                        h, w, c = valid_f.shape
                        arr = np.zeros((n, h, w, c), dtype=np.uint8)
                        last_f = valid_f
                        for i, fr in enumerate(frames):
                            if fr is not None:
                                last_f = fr
                            arr[i] = last_f
                        img_grp.create_dataset(cname, data=arr, chunks=(1, h, w, c), compression="gzip", compression_opts=1)

                        # 用 PIL 生成轻量 WebP 动图预览（避免 OpenCV 4.11 VideoWriter ABI 报错，且浏览器原生可直接播放）
                        try:
                            from PIL import Image as PilImage
                            webp_path = task_dir / f"episode_{idx:04d}_{cname}.webp"
                            step = max(1, int(round(FPS / 10.0)))
                            pil_frames = [
                                PilImage.fromarray(arr[k][..., ::-1]).resize((320, 240))
                                for k in range(0, n, step)
                            ]
                            if pil_frames:
                                pil_frames[0].save(
                                    str(webp_path),
                                    save_all=True,
                                    append_images=pil_frames[1:],
                                    duration=100,
                                    loop=0,
                                )
                        except Exception:
                            pass

                    dframes = [x["depths"].get(cname) for x in buf]
                    valid_d = next((df for df in dframes if df is not None), None)
                    if valid_d is not None:
                        dh, dw = valid_d.shape
                        darr = np.zeros((n, dh, dw), dtype=np.uint16)
                        last_d = valid_d
                        for i, df in enumerate(dframes):
                            if df is not None:
                                last_d = df
                            darr[i] = last_d
                        dep_grp.create_dataset(cname, data=darr, chunks=(1, dh, dw), compression="gzip", compression_opts=1)

                f.create_dataset("action", data=action)
                f.create_dataset("timestamp", data=ts)
                f.attrs["task_name"] = task_name
                f.attrs["scene"] = scene
                f.attrs["instruction"] = instruction
                f.attrs["operator"] = operator
                f.attrs["fps"] = FPS
                f.attrs["num_frames"] = n
                f.attrs["created_at"] = datetime.now().isoformat(timespec="seconds")
                f.attrs["valid"] = True

            with self.lock:
                self.status = "IDLE"
                self.last_msg = f"已保存 {task_name}/episode_{idx:04d}.hdf5 ({n} 帧)"
        except Exception as e:
            with self.lock:
                self.status = "IDLE"
                self.last_msg = f"保存失败: {e}"

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            cams_info = {
                name: {
                    "online": (now - cam.last_ts) < 1.0,
                    "depth_online": (now - self.depth_ts.get(name, 0.0)) < 1.5,
                    "fps": cam.fps,
                    "dev": cam.dev,
                    "rotate_180": cam.rotate_180,
                }
                for name, cam in self.cameras.items()
            }
            return {
                "status": self.status,
                "task_name": self.task_name,
                "scene": self.scene,
                "instruction": self.instruction,
                "operator": self.operator,
                "frames": len(self.buffer),
                "duration": round(now - self.rec_start_time, 1) if self.status == "RECORDING" else 0.0,
                "last_msg": self.last_msg,
                "right_effector": self.right_effector,
                "health": {
                    "left_arm": (now - self.left_ts) < 1.0,
                    "right_arm": (now - self.right_ts) < 1.0,
                    "right_hand": (now - self.right_hand_ts) < 2.0,
                    "right_tactile": (now - self.right_tactile_ts) < 2.0,
                    "right_gripper": (now - self.right_gripper_ts) < 2.0,
                    "cameras": cams_info,
                },
                "teleop": {
                    "right": self.teleop_right,
                    "left": self.teleop_left,
                },
                "state": {
                    "left_deg": [round(math.degrees(x), 1) for x in self.left_q],
                    "left_gripper_mm": round(self.left_gripper * 1000.0, 1),
                    "right_deg": [round(math.degrees(x), 1) for x in self.right_q],
                    "right_gripper_mm": round(self.right_gripper * 1000.0, 1),
                    "right_hand": [int(round(x)) for x in self.right_hand],
                    "tactile_forces": [round(self.right_tactile[i * 4], 2) for i in range(5)],
                    "tactile_detail": [
                        {
                            "finger": fn,
                            "normal": round(self.right_tactile[i * 4], 2),
                            "tangential": round(self.right_tactile[i * 4 + 1], 2),
                            "angle": round(self.right_tactile[i * 4 + 2], 1),
                            "dist_mm": round(self.right_tactile[i * 4 + 3], 1),
                        }
                        for i, fn in enumerate(["拇指", "食指", "中指", "无名指", "小指"])
                    ],
                },
            }


app = Flask(__name__, template_folder="/home/asus/nero/webui/templates")
app.config["TEMPLATES_AUTO_RELOAD"] = True
cameras_cfg = discover_cameras()
cam_workers = {name: CameraWorker(name, dev, rotate_180=True) for name, dev in cameras_cfg.items()}
rclpy.init()
collector = CollectorState(cam_workers)
threading.Thread(target=lambda: rclpy.spin(collector), daemon=True).start()


@app.route("/")
def index():
    resp = Response(render_template("collect.html", cameras=list(cam_workers.keys())), mimetype="text/html")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/status")
def api_status():
    return jsonify(collector.snapshot())


@app.route("/api/camera/rotate", methods=["POST"])
def api_cam_rotate():
    data = request.get_json(silent=True) or {}
    cname = data.get("camera", "")
    cam = cam_workers.get(cname)
    if not cam:
        return jsonify({"ok": False, "msg": "相机不存在"}), 404
    cam.rotate_180 = bool(data.get("rotate_180", not cam.rotate_180))
    return jsonify({"ok": True, "camera": cname, "rotate_180": cam.rotate_180})


HOME_POSE_FILE = Path("/home/asus/nero/models/home_pose.json")
DEFAULT_HOME_POSE = [0.0, 0.35, 0.0, 1.40, 0.0, -0.15, 0.0]
HOME_LOWER = [-2.70526, -1.74, -2.75, -1.01, -2.75, -0.73, -1.5707963]
HOME_UPPER = [2.70526, 1.74, 2.75, 2.14, 2.75, 0.95, 1.5707963]


def _clamp_pose(vals):
    if not isinstance(vals, (list, tuple)) or len(vals) != 7:
        return list(DEFAULT_HOME_POSE)
    out = []
    for i, v in enumerate(vals):
        try:
            fv = float(v)
        except Exception:
            fv = DEFAULT_HOME_POSE[i]
        out.append(max(HOME_LOWER[i], min(HOME_UPPER[i], fv)))
    return out


def load_home_pose():
    if HOME_POSE_FILE.exists():
        try:
            d = _json.loads(HOME_POSE_FILE.read_text(encoding="utf-8"))
            return _clamp_pose(d.get("left")), _clamp_pose(d.get("right"))
        except Exception:
            pass
    return list(DEFAULT_HOME_POSE), list(DEFAULT_HOME_POSE)


def save_home_pose(left_q, right_q):
    l_clamped = _clamp_pose(left_q)
    r_clamped = _clamp_pose(right_q)
    HOME_POSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    HOME_POSE_FILE.write_text(
        _json.dumps({"left": l_clamped, "right": r_clamped}, indent=2),
        encoding="utf-8",
    )
    return l_clamped, r_clamped


def reset_home_direct():
    home_l, home_r = load_home_pose()
    collector.pub_home_reset.publish(Empty())

    def _worker():
        # 1) 复位左臂夹爪张开 (0.10m) & 右臂 Revo2 灵巧手张开 ([0,0,0,0,0,0])
        try:
            mg = JointState()
            mg.header.stamp = collector.get_clock().now().to_msg()
            mg.name = ["gripper"]
            mg.position = [0.10]
            mg.effort = [3.0]
            collector.pub_gripper_left.publish(mg)
            collector.pub_gripper_right.publish(mg)
        except Exception:
            pass

        # 0) 复位前先自动重新使能双臂（防止急停/掉电/超时保护后处于 arm_status=6 忽略指令）
        try:
            req = SetBool.Request()
            req.data = True
            if collector.cli_enable_left.service_is_ready():
                collector.cli_enable_left.call_async(req)
            if collector.cli_enable_right.service_is_ready():
                collector.cli_enable_right.call_async(req)
            time.sleep(0.35)
        except Exception:
            pass

        with collector.lock:
            l0 = list(collector.left_q)
            r0 = list(collector.right_q)
            has_l = collector.left_ts > 0
            has_r = collector.right_ts > 0
        steps = 90
        names = [f"joint{i}" for i in range(1, 8)]
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            now = collector.get_clock().now().to_msg()
            if has_l:
                ml = JointState()
                ml.header.stamp = now
                ml.name = names
                ml.position = [l0[i] + a * (home_l[i] - l0[i]) for i in range(7)]
                collector.pub_move_left.publish(ml)
            if has_r:
                mr = JointState()
                mr.header.stamp = now
                mr.name = names
                mr.position = [r0[i] + a * (home_r[i] - r0[i]) for i in range(7)]
                collector.pub_move_right.publish(mr)
            time.sleep(1.0 / 30.0)

        if collector.right_effector == "revo2_ws":
            def _open_revo2():
                try:
                    import asyncio, websockets
                    async def _send():
                        async with websockets.connect("ws://10.90.0.150:9090/ws", open_timeout=2, ping_interval=None) as ws:
                            await ws.send(_json.dumps({
                                "uri": "/move/tactileHand",
                                "data": {"controlMode": "positionSpeed", "positions": [0, 0, 0, 0, 0, 0], "speeds": [600] * 6},
                            }))
                            await asyncio.sleep(0.15)
                    asyncio.run(_send())
                except Exception:
                    pass
            threading.Thread(target=_open_revo2, daemon=True).start()

    threading.Thread(target=_worker, daemon=True).start()


_effector_lock = threading.Lock()


def switch_right_effector(mode: str):
    """动态切换右臂末端执行器（revo2_ws 灵巧手 <-> agx_gripper 平行夹爪）"""
    if mode not in ("revo2_ws", "agx_gripper"):
        return False, "无效的末端类型"
    ros_env = "source /home/asus/nero/env.sh; source /home/asus/nero/src/arm/uma/install/setup.bash"
    with _effector_lock:
        try:
            # 1) 保存配置
            cfg_p = collector._eff_cfg_file
            cfg_p.parent.mkdir(parents=True, exist_ok=True)
            cfg_p.write_text(_json.dumps({"right_effector": mode}, ensure_ascii=False), encoding="utf-8")

            # 2) 管理 hand_ros.py 桥接
            if mode == "revo2_ws":
                chk = subprocess.run(["pgrep", "-f", "hand_ros.py"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                if chk.returncode != 0:
                    subprocess.Popen(
                        ["bash", "-lc", f"{ros_env} && nohup python3 /home/asus/nero/bin/hand_ros.py --arm 10.90.0.150 > /tmp/hand_ros.log 2>&1 &"],
                        start_new_session=True,
                    )
            else:
                subprocess.run(["pkill", "-f", "hand_ros.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # 3) 重启右臂 direct_joint_teleop.py 以切换扳机控制对象
            subprocess.run(["pkill", "-f", "direct_joint_teleop.py --side right"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.35)
            teleop_cmd = (
                f"{ros_env} && nohup python3 /home/asus/nero/bin/direct_joint_teleop.py "
                f"--side right --effector {mode} --signs=-1.0,-1.0,1.0 --scales=1.0,1.0,1.0 --joy-signs=-1.0,1.0,1.0 --joy-swap "
                f"> /home/asus/nero/logs/direct_right.log 2>&1 &"
            )
            subprocess.Popen(["bash", "-lc", teleop_cmd], start_new_session=True)

            with collector.lock:
                collector.right_effector = mode
                collector.teleop_right = False
                label = "Revo2 灵巧手（含触觉）" if mode == "revo2_ws" else "AGX 平行夹爪"
                collector.last_msg = f"右臂末端已切换为：{label}"
            return True, f"已切换右臂末端为 {label}"
        except Exception as e:
            return False, f"切换失败: {e}"


@app.route("/api/effector/right", methods=["POST"])
def api_effector_right():
    d = request.get_json(silent=True) or {}
    mode = (d.get("effector") or "").strip()
    ok, msg = switch_right_effector(mode)
    return jsonify({"ok": ok, "effector": collector.right_effector, "msg": msg}), (200 if ok else 400)


@app.route("/api/reset_home", methods=["POST"])
def api_reset_home():
    reset_home_direct()
    with collector.lock:
        collector.last_msg = "已发送双臂一键复位指令 (3秒平滑回 Home)"
    return jsonify({"ok": True, "msg": "已发送双臂一键复位指令"})


@app.route("/api/arm/drag", methods=["POST"])
def api_arm_drag():
    data = request.get_json(silent=True) or {}
    side = str(data.get("side", "right"))
    enable = bool(data.get("enable", True))
    if side not in ("left", "right"):
        return jsonify({"ok": False, "msg": "side 必须为 left 或 right"}), 400

    # 进入零力拖动前先确保该侧遥操已暂停
    if enable:
        is_on = collector.teleop_right if side == "right" else collector.teleop_left
        if is_on:
            pub = collector.pub_toggle_r if side == "right" else collector.pub_toggle_l
            pub.publish(Empty())
            time.sleep(0.12)

    cli = collector.cli_drag_right if side == "right" else collector.cli_drag_left
    if not cli.service_is_ready():
        return jsonify({"ok": False, "msg": f"{side} 臂驱动未就绪（/drag_mode_{side} 不可用）"}), 503

    req = SetBool.Request()
    req.data = enable
    fut = cli.call_async(req)
    t0 = time.monotonic()
    while not fut.done() and time.monotonic() - t0 < 3.5:
        time.sleep(0.03)
    if fut.done():
        try:
            res = fut.result()
            ok = bool(res.success)
            msg = res.message
        except Exception as e:
            ok, msg = False, str(e)
    else:
        ok, msg = True, "指令已发送（等待机械臂响应）"

    cn = "右臂" if side == "right" else "左臂"
    desc = f"{cn}已进入零力拖动模式（带重力补偿）" if enable else f"{cn}已退出拖动并重新锁定位姿"
    with collector.lock:
        collector.last_msg = desc if ok else f"{cn}零力拖动切换失败: {msg}"
    return jsonify({"ok": ok, "side": side, "drag": enable, "msg": desc if ok else msg})


@app.route("/api/arm/enable", methods=["POST"])
def api_arm_enable():
    data = request.get_json(silent=True) or {}
    side = str(data.get("side", "right"))
    enable = bool(data.get("enable", True))
    sides = ["left", "right"] if side == "both" else ([side] if side in ("left", "right") else [])
    if not sides:
        return jsonify({"ok": False, "msg": "无效的 side 参数"}), 400

    # 卸力前确保对应侧遥操已暂停，防止冲突
    if not enable:
        for s in sides:
            is_on = collector.teleop_right if s == "right" else collector.teleop_left
            if is_on:
                pub = collector.pub_toggle_r if s == "right" else collector.pub_toggle_l
                pub.publish(Empty())
        time.sleep(0.12)

    req = SetBool.Request()
    req.data = enable
    results = []
    for s in sides:
        cli = collector.cli_enable_right if s == "right" else collector.cli_enable_left
        if not cli.service_is_ready():
            results.append(f"{s}:服务未就绪")
            continue
        cli.call_async(req)
        results.append(f"{s}:{'已上使能' if enable else '已卸力'}")

    action_txt = "上使能（锁定当前位姿）" if enable else "卸力（可手动掰动）"
    with collector.lock:
        collector.last_msg = f"机械臂 {side} {action_txt}"
    return jsonify({"ok": True, "side": side, "enable": enable, "msg": f"{action_txt}: " + ", ".join(results)})


@app.route("/api/home_pose", methods=["GET"])
def api_get_home_pose():
    hl, hr = load_home_pose()
    with collector.lock:
        cur_l = list(collector.left_q)
        cur_r = list(collector.right_q)
        has_l = collector.left_ts > 0
        has_r = collector.right_ts > 0
        eff = collector.right_effector
    return jsonify({
        "ok": True,
        "left": hl,
        "right": hr,
        "default": list(DEFAULT_HOME_POSE),
        "lower": list(HOME_LOWER),
        "upper": list(HOME_UPPER),
        "current_left": cur_l if has_l else hl,
        "current_right": cur_r if has_r else hr,
        "has_left_fb": has_l,
        "has_right_fb": has_r,
        "right_effector": eff,
    })


@app.route("/api/home_pose", methods=["POST"])
def api_save_home_pose():
    data = request.get_json(silent=True) or {}
    cur_l, cur_r = load_home_pose()
    hl, hr = save_home_pose(data.get("left", cur_l), data.get("right", cur_r))
    apply_now = bool(data.get("apply_now", False))
    if apply_now:
        reset_home_direct()
        return jsonify({"ok": True, "left": hl, "right": hr, "msg": "已保存初始位姿并开始双臂平滑复位"})
    return jsonify({"ok": True, "left": hl, "right": hr, "msg": "初始位姿已保存，下次一键复位自动生效"})


@app.route("/api/home_pose/preview", methods=["POST"])
def api_home_pose_preview():
    data = request.get_json(silent=True) or {}
    hl, hr = load_home_pose()
    lq = _clamp_pose(data.get("left", hl))
    rq = _clamp_pose(data.get("right", hr))
    az = float(data.get("azimuth", 135.0))
    el = float(data.get("elevation", -24.0))
    dist = float(data.get("distance", 1.48))
    lookat = data.get("lookat", [0.0, 0.02, 0.30])
    active_side = str(data.get("active_side", "right"))
    eff = str(data.get("right_effector", collector.right_effector))
    try:
        from home_pose_renderer import get_renderer
        jpg = get_renderer().render_jpeg(
            lq, rq, right_effector=eff,
            azimuth=az, elevation=el, distance=dist,
            lookat=lookat, active_side=active_side,
        )
        return Response(jpg, mimetype="image/jpeg")
    except Exception as e:
        return jsonify({"ok": False, "msg": f"3D 渲染失败: {e}"}), 500


@app.route("/api/teleop/toggle", methods=["POST"])
def api_teleop_toggle():
    d = request.get_json(silent=True) or {}
    side = d.get("side", "right")
    pub = collector.pub_toggle_r if side == "right" else collector.pub_toggle_l
    pub.publish(Empty())
    with collector.lock:
        collector.last_msg = f"已发送 [{side}] 遥操切换指令"
    return jsonify({"ok": True, "msg": "已发送遥操切换指令"})


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(silent=True) or {}
    ok, msg = collector.start_recording(
        data.get("task_name", collector.task_name),
        data.get("scene", collector.scene),
        data.get("instruction", collector.instruction),
        data.get("operator", collector.operator),
    )
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    data = request.get_json(silent=True) or {}
    ok, msg = collector.stop_recording(save=bool(data.get("save", True)))
    return jsonify({"ok": ok, "msg": msg})


@app.route("/api/episodes")
def api_episodes():
    items = []
    total_frames = 0
    valid_count = 0
    total_bytes = 0
    for h5 in sorted(DATA_DIR.glob("*/*.hdf5"), key=lambda p: p.stat().st_mtime, reverse=True):
        task = h5.parent.name
        ep = h5.stem
        sz = h5.stat().st_size
        total_bytes += sz
        try:
            with h5py.File(h5, "r") as f:
                n = int(f.attrs.get("num_frames", len(f["timestamp"])))
                inst = str(f.attrs.get("instruction", ""))
                scene = str(f.attrs.get("scene", "tabletop"))
                created = str(f.attrs.get("created_at", ""))
                valid = bool(f.attrs.get("valid", True))
                has_depth = "depth" in f["observations"] and len(f["observations/depth"].keys()) > 0
        except Exception:
            n, inst, scene, created, valid, has_depth = 0, "", "", "", True, False
        total_frames += n
        if valid:
            valid_count += 1
        mp4s = sorted([p.name for p in h5.parent.glob(f"{ep}_*.webp")] + [p.name for p in h5.parent.glob(f"{ep}_*.mp4")])
        items.append({
            "task": task,
            "episode": ep,
            "file": f"{task}/{h5.name}",
            "frames": n,
            "duration": round(n / FPS, 1),
            "scene": scene,
            "instruction": inst,
            "created_at": created,
            "valid": valid,
            "has_depth": has_depth,
            "size_mb": round(sz / (1024 * 1024), 2),
            "videos": mp4s,
        })

    # 按任务分组聚合
    tasks_dict = {}
    for ep in items:
        t = ep["task"]
        if t not in tasks_dict:
            tasks_dict[t] = {
                "task": t,
                "count": 0,
                "valid_count": 0,
                "total_frames": 0,
                "total_mb": 0.0,
                "episodes": [],
            }
        g = tasks_dict[t]
        g["count"] += 1
        if ep["valid"]:
            g["valid_count"] += 1
        g["total_frames"] += ep["frames"]
        g["total_mb"] = round(g["total_mb"] + ep["size_mb"], 2)
        g["episodes"].append(ep)
    tasks_list = []
    for g in tasks_dict.values():
        g["total_duration"] = round(g["total_frames"] / FPS, 1)
        tasks_list.append(g)

    return jsonify({
        "stats": {
            "total_tasks": len(tasks_list),
            "total_episodes": len(items),
            "valid_episodes": valid_count,
            "total_frames": total_frames,
            "total_duration_min": round(total_frames / FPS / 60.0, 1),
            "total_gb": round(total_bytes / (1024 ** 3), 2),
        },
        "tasks": tasks_list,
        "episodes": items[:100],
    })


@app.route("/api/episode/validate", methods=["POST"])
def api_validate():
    data = request.get_json(silent=True) or {}
    rel = data.get("file", "")
    target = (DATA_DIR / rel).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())) or not target.exists():
        return jsonify({"ok": False, "msg": "文件不存在"}), 404
    valid = bool(data.get("valid", True))
    with h5py.File(target, "r+") as f:
        f.attrs["valid"] = valid
    return jsonify({"ok": True, "valid": valid})


@app.route("/api/episode/detail")
def api_detail():
    rel = request.args.get("file", "")
    target = (DATA_DIR / rel).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())) or not target.exists():
        return jsonify({"ok": False, "msg": "文件不存在"}), 404
    with h5py.File(target, "r") as f:
        qpos = np.asarray(f["observations/qpos"], dtype=np.float32)
        action = np.asarray(f["action"], dtype=np.float32)
        tactile = np.asarray(f["observations/tactile"], dtype=np.float32) if "observations/tactile" in f else np.zeros((len(qpos), 20), dtype=np.float32)
        cams = sorted(list(f["observations/images"].keys())) if "observations/images" in f else []
        fps = float(f.attrs.get("fps", FPS))
        n = len(qpos)
        step = max(1, n // 120)
        return jsonify({
            "ok": True,
            "num_frames": n,
            "fps": fps,
            "cameras": cams,
            "step": step,
            "left_j4": [round(float(x), 3) for x in qpos[::step, 3]],
            "right_j4": [round(float(x), 3) for x in qpos[::step, 11]],
            "act_right_j4": [round(float(x), 3) for x in action[::step, 11]],
            "hand_thumb": [round(float(x), 1) for x in qpos[::step, 15]],
            "hand_index": [round(float(x), 1) for x in qpos[::step, 17]],
            "act_hand_index": [round(float(x), 1) for x in action[::step, 17]],
            # 全帧轻量化数据（用于拖动进度条时实时显示当前帧的灵巧手与触觉）
            "hand_all": [[int(round(v)) for v in row[15:21]] for row in qpos],
            "act_hand_all": [[int(round(v)) for v in row[15:21]] for row in action],
            "gripper_all": [round(float(row[7]) * 1000.0, 1) for row in qpos],
            "tactile_all": [[round(float(row[k * 4]), 1) for k in range(5)] for row in tactile],
        })


@app.route("/api/episode/frame")
def api_frame():
    rel = request.args.get("file", "")
    cam = request.args.get("cam", "cam_0")
    idx = int(request.args.get("idx", 0))
    target = (DATA_DIR / rel).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())) or not target.exists():
        return "Not found", 404
    with h5py.File(target, "r") as f:
        if "observations/images" not in f or cam not in f["observations/images"]:
            return "Camera not found", 404
        ds = f["observations/images"][cam]
        idx = max(0, min(len(ds) - 1, idx))
        bgr = ds[idx]
        import io
        from PIL import Image as PilImage
        rgb = bgr[..., ::-1]
        buf = io.BytesIO()
        PilImage.fromarray(rgb).save(buf, format="JPEG", quality=78)
        return Response(buf.getvalue(), mimetype="image/jpeg")


@app.route("/api/episode/delete", methods=["POST"])
def api_delete():
    data = request.get_json(silent=True) or {}
    rel = data.get("file", "")
    target = (DATA_DIR / rel).resolve()
    if not str(target).startswith(str(DATA_DIR.resolve())) or not target.exists():
        return jsonify({"ok": False, "msg": "文件不存在"}), 404
    stem = target.stem
    parent = target.parent
    target.unlink()
    for mp4 in parent.glob(f"{stem}_*.mp4"):
        mp4.unlink()
    return jsonify({"ok": True, "msg": f"已删除 {rel}"})


@app.route("/api/export_lerobot", methods=["POST"])
def api_export_lerobot():
    data = request.get_json(silent=True) or {}
    task_name = data.get("task_name", "")
    cmd = ["python3", "/home/asus/nero/bin/hdf5_to_lerobot.py"]
    if task_name:
        cmd += ["--task", task_name]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        return jsonify({"ok": res.returncode == 0, "msg": res.stdout or res.stderr})
    except Exception as e:
        return jsonify({"ok": False, "msg": str(e)})


# ================= 训练与推理统一管理接口 =================
import json as _json
import signal as _signal

CKPT_ROOT = Path("/home/asus/nero/models/checkpoints")
CKPT_ROOT.mkdir(parents=True, exist_ok=True)
INFER_STATUS_FILE = Path("/home/asus/nero/models/infer_status.json")
INFER_LOG_FILE = Path("/home/asus/nero/models/infer.log")
EVAL_LOG_FILE = Path("/home/asus/nero/models/eval_log.jsonl")
ML_PYTHON = "/home/asus/nero/ml_venv/bin/python"
VLA_PYTHON = "/home/asus/nero/vla/venv/bin/python"

_ml_lock = threading.Lock()
_train_proc = None
_train_run = ""
_infer_proc = None


def _gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=2.0,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {"name": parts[0], "mem_used": int(parts[1]), "mem_total": int(parts[2]), "util": int(parts[3]), "temp": int(parts[4])}
    except Exception:
        return {"name": "RTX 4090", "mem_used": 0, "mem_total": 24564, "util": 0, "temp": 0}


@app.route("/api/snapshot/<cam_name>")
def api_snapshot(cam_name):
    cam = cam_workers.get(cam_name)
    if not cam:
        return "Camera not found", 404
    jpg = cam.get_jpeg()
    if jpg is None:
        return "No frame", 503
    return Response(jpg, mimetype="image/jpeg")


@app.route("/api/all_frames")
def api_all_frames():
    import base64
    rgb, depth = {}, {}
    for cname, cam in cam_workers.items():
        jpg = cam.get_jpeg()
        if jpg is not None:
            rgb[cname] = base64.b64encode(jpg).decode("ascii")
        djpg = collector.get_depth_jpeg(cname)
        if djpg is not None:
            depth[cname] = base64.b64encode(djpg).decode("ascii")
    return jsonify({"rgb": rgb, "depth": depth})


@app.route("/api/train/list")
def api_train_list():
    global _train_proc, _train_run
    with _ml_lock:
        running = _train_proc is not None and _train_proc.poll() is None
        cur_run = _train_run if running else ""

    runs = []
    for d in sorted(CKPT_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        cfg = {}
        met = {}
        try:
            if (d / "config.json").exists():
                cfg = _json.loads((d / "config.json").read_text(encoding="utf-8"))
            if (d / "metrics.json").exists():
                met = _json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        has_w = (d / "checkpoint_best.pt").exists() or (d / "checkpoint_last.pt").exists() or (d / "pi05_ckpt").exists() or (d / "openvla_lora").exists()
        runs.append({
            "run_name": d.name,
            "algo": cfg.get("algo", met.get("algo", "act")),
            "task": cfg.get("task", met.get("task", "-")),
            "status": "RUNNING" if (running and cur_run == d.name) else met.get("status", "UNKNOWN"),
            "step": met.get("step", 0),
            "total_steps": met.get("total_steps", cfg.get("steps", 0)),
            "loss": met.get("loss", None),
            "has_weights": has_w,
            "mtime": datetime.fromtimestamp(d.stat().st_mtime).strftime("%m-%d %H:%M"),
        })

    active_metrics = {}
    log_tail = ""
    target_run = cur_run or (runs[0]["run_name"] if runs else "")
    if target_run:
        rd = CKPT_ROOT / target_run
        if (rd / "metrics.json").exists():
            try:
                active_metrics = _json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
            except Exception:
                pass
        if (rd / "train.log").exists():
            try:
                lines = (rd / "train.log").read_text(encoding="utf-8", errors="ignore").splitlines()
                log_tail = "\n".join(lines[-300:])
            except Exception:
                pass

    return jsonify({"ok": True, "running": running, "active_run": cur_run, "runs": runs, "metrics": active_metrics, "log_tail": log_tail, "gpu": _gpu_info()})


@app.route("/api/train/start", methods=["POST"])
def api_train_start():
    global _train_proc, _train_run
    d = request.get_json(silent=True) or {}
    algo = d.get("algo", "act")
    task = (d.get("task") or "").strip()
    if not task:
        return jsonify({"ok": False, "msg": "请选择训练任务数据集"}), 400
    run_name = (d.get("run_name") or f"{task}_{algo}_{datetime.now().strftime('%m%d_%H%M%S')}").strip()
    cameras = d.get("cameras", "cam_0,cam_1")
    steps = int(d.get("steps", 500))
    batch_size = int(d.get("batch_size", 8))
    chunk_size = int(d.get("chunk_size", 30))
    lr = float(d.get("lr", 1e-4))
    base_model = (d.get("base_model") or "").strip()

    with _ml_lock:
        if _train_proc is not None and _train_proc.poll() is None:
            return jsonify({"ok": False, "msg": f"已有训练任务运行中: {_train_run}"}), 409
        if _infer_proc is not None and _infer_proc.poll() is None:
            return jsonify({"ok": False, "msg": "请先停止在线推理再启动训练"}), 409

        run_dir = CKPT_ROOT / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        py_bin = VLA_PYTHON if algo == "openvla" else ML_PYTHON
        cmd = [
            py_bin, "/home/asus/nero/bin/train_policy.py",
            "--algo", algo, "--task", task, "--run-name", run_name,
            "--cameras", cameras, "--steps", str(steps),
            "--batch-size", str(batch_size), "--chunk-size", str(chunk_size), "--lr", str(lr),
        ]
        if base_model:
            cmd += ["--base-model", base_model]
        log_fp = open(run_dir / "train.log", "w", encoding="utf-8")
        _train_proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, start_new_session=True)
        _train_run = run_name

    return jsonify({"ok": True, "msg": f"已启动 {algo.upper()} 训练: {run_name}", "run_name": run_name})


@app.route("/api/train/stop", methods=["POST"])
def api_train_stop():
    global _train_proc
    with _ml_lock:
        if _train_proc is None or _train_proc.poll() is not None:
            return jsonify({"ok": True, "msg": "当前无运行中的训练"})
        try:
            os.killpg(os.getpgid(_train_proc.pid), _signal.SIGTERM)
        except Exception:
            _train_proc.terminate()
    return jsonify({"ok": True, "msg": "已发送停止训练信号，正在保存权重..."})


@app.route("/api/infer/status")
def api_infer_status():
    global _infer_proc
    with _ml_lock:
        alive = _infer_proc is not None and _infer_proc.poll() is None
    st = {"running": False, "status": "IDLE"}
    if INFER_STATUS_FILE.exists():
        try:
            st = _json.loads(INFER_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not alive and st.get("status") not in ("FAILED", "IDLE"):
        st["running"] = False
        st["status"] = "IDLE"
    log_tail = ""
    if INFER_LOG_FILE.exists():
        try:
            log_tail = "\n".join(INFER_LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-200:])
        except Exception:
            pass
    evals = []
    if EVAL_LOG_FILE.exists():
        try:
            for line in EVAL_LOG_FILE.read_text(encoding="utf-8").splitlines()[-15:]:
                if line.strip():
                    evals.append(_json.loads(line))
        except Exception:
            pass
    return jsonify({"ok": True, "alive": alive, "infer": st, "log_tail": log_tail, "evals": list(reversed(evals)), "gpu": _gpu_info()})


@app.route("/api/infer/start", methods=["POST"])
def api_infer_start():
    global _infer_proc
    d = request.get_json(silent=True) or {}
    run_name = (d.get("run_name") or "").strip()
    mode = d.get("mode", "dry_run")
    hz = float(d.get("hz", 30.0))
    exec_horizon = int(d.get("exec_horizon", 10))
    max_step_rad = float(d.get("max_step_rad", 0.05))
    instruction = (d.get("instruction") or "").strip()

    run_dir = CKPT_ROOT / run_name
    if not run_name or not (run_dir / "config.json").exists():
        return jsonify({"ok": False, "msg": "请选择有效的模型权重"}), 400
    cfg = _json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    algo = cfg.get("algo", "act")

    with _ml_lock:
        if _train_proc is not None and _train_proc.poll() is None:
            return jsonify({"ok": False, "msg": "训练正在进行中，请先停止训练"}), 409
        if _infer_proc is not None and _infer_proc.poll() is None:
            return jsonify({"ok": False, "msg": "推理已在运行中，请先停止"}), 409

        py_bin = VLA_PYTHON if algo == "openvla" else ML_PYTHON
        env = os.environ.copy()
        if algo == "openvla":
            ros_pp = "/opt/ros/humble/local/lib/python3.10/dist-packages:/opt/ros/humble/lib/python3.10/site-packages"
            env["PYTHONPATH"] = ros_pp + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            py_bin, "/home/asus/nero/bin/infer_policy.py",
            "--run-name", run_name, "--mode", mode,
            "--hz", str(hz), "--exec-horizon", str(exec_horizon),
            "--max-step-rad", str(max_step_rad),
        ]
        if instruction:
            cmd += ["--instruction", instruction]
        log_fp = open(INFER_LOG_FILE, "w", encoding="utf-8")
        _infer_proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    return jsonify({"ok": True, "msg": f"已启动 {algo.upper()} ({mode})"})


@app.route("/api/infer/stop", methods=["POST"])
def api_infer_stop():
    global _infer_proc
    with _ml_lock:
        if _infer_proc is None or _infer_proc.poll() is not None:
            return jsonify({"ok": True, "msg": "当前无运行中的推理"})
        try:
            os.killpg(os.getpgid(_infer_proc.pid), _signal.SIGTERM)
        except Exception:
            _infer_proc.terminate()
    return jsonify({"ok": True, "msg": "已急停/停止推理"})


@app.route("/api/infer/eval", methods=["POST"])
def api_infer_eval():
    d = request.get_json(silent=True) or {}
    rec = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": d.get("run_name", "-"),
        "mode": d.get("mode", "rollout"),
        "result": d.get("result", "success"),
        "note": d.get("note", ""),
    }
    with open(EVAL_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(_json.dumps(rec, ensure_ascii=False) + "\n")
    return jsonify({"ok": True})


@app.route("/video_feed/<cam_name>")
def video_feed(cam_name):
    cam = cam_workers.get(cam_name)
    if not cam:
        return "Camera not found", 404

    def gen():
        while True:
            jpg = cam.get_jpeg()
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1.0 / 25.0)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/depth_feed/<cam_name>")
def depth_feed(cam_name):
    def gen():
        while True:
            jpg = collector.get_depth_jpeg(cam_name)
            if jpg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1.0 / 20.0)

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/media/<task>/<filename>")
def media(task, filename):
    path = (DATA_DIR / task / filename).resolve()
    if not str(path).startswith(str(DATA_DIR.resolve())) or not path.exists():
        return "Not found", 404
    return send_file(path)



SIM_STATUS_FILE = Path("/home/asus/nero/models/sim_status.json")
SIM_LOG_FILE = Path("/home/asus/nero/logs/sim_rollout.log")
SIM_FRAME_FILE = Path("/tmp/sim_frame.jpg")
_sim_proc = None




@app.route("/api/train/checkpoint/log")
def api_ckpt_log():
    run_name = (request.args.get("run_name") or "").strip()
    if not run_name or "/" in run_name or "\\" in run_name or run_name in (".", ".."):
        return jsonify({"ok": False, "msg": "非法权重名称"}), 400
    target = (CKPT_ROOT / run_name).resolve()
    if target.parent != CKPT_ROOT.resolve() or not target.exists():
        return jsonify({"ok": False, "msg": "权重目录不存在"}), 404
    log_file = target / "train.log"
    cfg_file = target / "config.json"
    log_txt = log_file.read_text(encoding="utf-8", errors="ignore") if log_file.exists() else "该权重目录下暂无 train.log"
    cfg_txt = cfg_file.read_text(encoding="utf-8", errors="ignore") if cfg_file.exists() else ""
    return jsonify({"ok": True, "run_name": run_name, "log": log_txt[-30000:], "config": cfg_txt})


@app.route("/api/train/checkpoint/delete", methods=["POST"])
def api_ckpt_delete():
    d = request.get_json(silent=True) or {}
    run_name = (d.get("run_name") or "").strip()
    if not run_name or "/" in run_name or "\\" in run_name or run_name in (".", ".."):
        return jsonify({"ok": False, "msg": "非法权重名称"}), 400
    target = (CKPT_ROOT / run_name).resolve()
    if target.parent != CKPT_ROOT.resolve() or not target.exists():
        return jsonify({"ok": False, "msg": "权重目录不存在"}), 404
    with _ml_lock:
        if _train_proc is not None and _train_proc.poll() is None:
            return jsonify({"ok": False, "msg": "训练进行中，暂不允许删除权重"}), 409
    import shutil
    shutil.rmtree(target)
    return jsonify({"ok": True, "msg": f"已删除权重 {run_name}"})


@app.route("/api/sim/status")
def api_sim_status():
    global _sim_proc
    with _ml_lock:
        alive = _sim_proc is not None and _sim_proc.poll() is None
    st = {"running": False, "status": "IDLE", "step": 0, "max_steps": 150, "history": []}
    if SIM_STATUS_FILE.exists():
        try:
            st = _json.loads(SIM_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not alive and st.get("running"):
        st["running"] = False
        if st.get("status") in ("LOADING", "RUNNING"):
            st["status"] = "STOPPED"
    log_tail = ""
    if SIM_LOG_FILE.exists():
        try:
            log_tail = "\n".join(SIM_LOG_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[-120:])
        except Exception:
            pass
    return jsonify({
        "ok": True,
        "alive": alive,
        "has_frame": SIM_FRAME_FILE.exists(),
        "sim": st,
        "log_tail": log_tail,
    })


@app.route("/api/sim/frame")
def api_sim_frame():
    if not SIM_FRAME_FILE.exists():
        return "", 204
    resp = Response(SIM_FRAME_FILE.read_bytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/sim/start", methods=["POST"])
def api_sim_start():
    global _sim_proc
    d = request.get_json(silent=True) or {}
    run_name = (d.get("run_name") or "").strip()
    mode = d.get("mode", "policy_sim")
    side = d.get("side", "right")
    right_effector = d.get("right_effector", "revo2")
    steps = int(d.get("steps", 150))
    horizon = int(d.get("horizon", 10))
    max_step_rad = float(d.get("max_step_rad", 0.06))
    randomize = 1 if d.get("randomize", True) else 0
    seed = int(d.get("seed", 42))
    instruction = (d.get("instruction") or "").strip()

    run_dir = CKPT_ROOT / run_name
    if not run_name or not (run_dir / "config.json").exists():
        return jsonify({"ok": False, "msg": "请选择有效的模型权重"}), 400
    cfg = _json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    algo = cfg.get("algo", "act")

    with _ml_lock:
        if _sim_proc is not None and _sim_proc.poll() is None:
            return jsonify({"ok": False, "msg": "仿真推演已在运行中，请先停止"}), 409
        SIM_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        py_bin = VLA_PYTHON if algo == "openvla" else ML_PYTHON
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        cmd = [
            py_bin, "/home/asus/nero/bin/sim_rollout.py",
            "--run_name", run_name, "--mode", mode, "--side", side, "--right_effector", right_effector,
            "--steps", str(steps), "--horizon", str(horizon),
            "--max_step_rad", str(max_step_rad), "--randomize", str(randomize),
            "--seed", str(seed),
        ]
        if instruction:
            cmd += ["--instruction", instruction]
        log_fp = open(SIM_LOG_FILE, "w", encoding="utf-8")
        _sim_proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    return jsonify({"ok": True, "msg": f"已启动 MuJoCo 仿真推演 ({algo.upper()} / {mode})"})


@app.route("/api/sim/stop", methods=["POST"])
def api_sim_stop():
    global _sim_proc
    with _ml_lock:
        if _sim_proc is None or _sim_proc.poll() is not None:
            return jsonify({"ok": True, "msg": "当前无运行中的仿真推演"})
        try:
            os.killpg(os.getpgid(_sim_proc.pid), _signal.SIGTERM)
        except Exception:
            _sim_proc.terminate()
    return jsonify({"ok": True, "msg": "已停止仿真推演"})


if __name__ == "__main__":
    print(f"NERO Robotics 数采管理系统已启动: http://0.0.0.0:{PORT} | 相机: {list(cam_workers.keys())}", flush=True)
    app.run(host="0.0.0.0", port=PORT, threaded=True)
