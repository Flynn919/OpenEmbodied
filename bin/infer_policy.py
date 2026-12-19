#!/usr/bin/env python3
"""NERO 统一策略推理与真机闭环节点: 支持 ACT / π0.5 / OpenVLA

从 http://127.0.0.1:8091/api/snapshot/<cam> 获取实时纠偏图像（避免与数采冲突占用 V4L2），
通过 ROS2 订阅双臂+夹爪+灵巧手反馈，支持:
  - dry_run: 影子试跑（只推理并上报预测动作，不下发真机）
  - rollout: 真机 30Hz 闭环控制（带单步角速度限幅与急停保护）
"""
import argparse
import json
import math
import os
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

# 复用 train_policy.py 中的网络定义
sys.path.insert(0, "/home/asus/nero/bin")
from train_policy import ACTPolicyNet  # noqa: E402

CKPT_ROOT = Path("/home/asus/nero/models/checkpoints")
INFER_STATUS_FILE = Path("/home/asus/nero/models/infer_status.json")
COLLECT_URL = os.environ.get("NERO_COLLECT_URL", "http://127.0.0.1:8091")

STOP_EVENT = threading.Event()


def _sig_handler(signum, frame):
    STOP_EVENT.set()


signal.signal(signal.SIGTERM, _sig_handler)
signal.signal(signal.SIGINT, _sig_handler)


def write_infer_status(payload: dict):
    tmp = INFER_STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(INFER_STATUS_FILE)


def fetch_cam_rgb(cam_name: str, img_size: int = 224):
    url = f"{COLLECT_URL}/api/snapshot/{cam_name}"
    with urllib.request.urlopen(url, timeout=0.5) as resp:
        data = resp.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return rgb


class PolicyRunnerNode(Node):
    def __init__(self, args):
        super().__init__("nero_policy_runner")
        self.args = args
        self.run_dir = CKPT_ROOT / args.run_name
        self.cfg = json.loads((self.run_dir / "config.json").read_text(encoding="utf-8"))
        self.stats = json.loads((self.run_dir / "stats.json").read_text(encoding="utf-8"))
        self.algo = self.cfg["algo"]
        self.cameras = self.stats.get("cameras", ["cam_0"])
        self.chunk_size = int(self.stats.get("chunk_size", 30))
        self.img_size = int(self.stats.get("img_size", 224))
        self.state_dim = int(self.stats["state_dim"])
        self.action_dim = int(self.stats["action_dim"])

        self.state_mean = np.array(self.stats["state_mean"], dtype=np.float32)
        self.state_std = np.array(self.stats["state_std"], dtype=np.float32)
        self.action_mean = np.array(self.stats["action_mean"], dtype=np.float32)
        self.action_std = np.array(self.stats["action_std"], dtype=np.float32)

        self.lock = threading.Lock()
        self.left_j = np.zeros(7, dtype=np.float32)
        self.right_j = np.zeros(7, dtype=np.float32)
        self.left_grip = 0.0
        self.right_hand = np.zeros(6, dtype=np.float32)
        self.has_left = False
        self.has_right = False

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(JointState, "/feedback/joint_states_left", self._on_left, qos)
        self.create_subscription(JointState, "/feedback/joint_states_right", self._on_right, qos)
        self.create_subscription(JointState, "/feedback/gripper_status_left", self._on_grip, qos)
        self.create_subscription(JointState, "/hand/joint_states", self._on_hand, qos)

        self.pub_left = self.create_publisher(JointState, "/control/move_js_left", 10)
        self.pub_right = self.create_publisher(JointState, "/control/move_js_right", 10)
        self.pub_grip = self.create_publisher(JointState, "/control/joint_states_left", 10)
        self.pub_hand = self.create_publisher(JointState, "/hand/cmd", 10)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INFER] 正在加载模型 {args.run_name} ({self.algo}) mode={args.mode} ...", flush=True)
        self._load_model()
        print(f"[INFER] 模型加载完成，开始 {args.hz}Hz 推理循环 | cameras={self.cameras} | horizon={args.exec_horizon} | clamp={args.max_step_rad}rad | device={self.device}", flush=True)

        self.action_chunk = None
        self.chunk_idx = 0
        self.step_count = 0
        self.last_cmd_left = None
        self.last_cmd_right = None

    def _on_left(self, msg: JointState):
        if len(msg.position) >= 7:
            with self.lock:
                self.left_j = np.array(msg.position[:7], dtype=np.float32)
                self.has_left = True

    def _on_right(self, msg: JointState):
        if len(msg.position) >= 7:
            with self.lock:
                self.right_j = np.array(msg.position[:7], dtype=np.float32)
                self.has_right = True

    def _on_grip(self, msg: JointState):
        if len(msg.position) >= 1:
            with self.lock:
                self.left_grip = float(msg.position[0])

    def _on_hand(self, msg: JointState):
        if len(msg.position) >= 6:
            with self.lock:
                self.right_hand = np.array(msg.position[:6], dtype=np.float32)

    def _load_model(self):
        write_infer_status({"running": True, "status": "LOADING", "run_name": self.args.run_name, "algo": self.algo, "mode": self.args.mode})
        if self.algo == "act":
            ckpt = self.run_dir / "checkpoint_best.pt"
            if not ckpt.exists():
                ckpt = self.run_dir / "checkpoint_last.pt"
            self.model = ACTPolicyNet(len(self.cameras), self.state_dim, self.action_dim, self.chunk_size).to(self.device)
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
            self.model.eval()
        elif self.algo == "pi05":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy
            self.model = PI05Policy.from_pretrained(str(self.run_dir / "pi05_ckpt"))
            self.model.to(self.device, dtype=torch.bfloat16)
            self.model.eval()
            self.pi_img_keys = list(self.model.config.image_features.keys())
            self.pi_tok_len = int(getattr(self.model.config, "tokenizer_max_length", 48))
            self.pi_tokenizer = None
            try:
                from transformers import AutoTokenizer
                self.pi_tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
            except Exception:
                self.pi_tokenizer = None
            print(f"[INFER] π0.5 已加载: img_keys={self.pi_img_keys[:len(self.cameras)]} | tok={'PaliGemma' if self.pi_tokenizer else 'fallback'}", flush=True)
        elif self.algo == "openvla":
            from peft import PeftModel
            from transformers import AutoModelForVision2Seq, AutoProcessor
            base_path = self.cfg.get("base_model") or "/home/asus/nero/models/openvla-7b"
            self.processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
            base = AutoModelForVision2Seq.from_pretrained(base_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(self.device)
            lora_dir = self.run_dir / "openvla_lora"
            self.model = PeftModel.from_pretrained(base, str(lora_dir)) if lora_dir.exists() else base
            self.model.eval()

    def build_qpos(self):
        with self.lock:
            q = np.concatenate([
                self.left_j,
                np.array([self.left_grip], dtype=np.float32),
                self.right_j,
                self.right_hand,
            ])
        if len(q) != self.state_dim:
            out = np.zeros(self.state_dim, dtype=np.float32)
            m = min(len(q), self.state_dim)
            out[:m] = q[:m]
            return out
        return q

    @torch.no_grad()
    def predict_chunk(self, qpos: np.ndarray, rgbs: list[np.ndarray]):
        t0 = time.monotonic()
        if self.algo == "act":
            imgs_t = []
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            for rgb in rgbs:
                arr = (rgb.astype(np.float32) / 255.0 - mean) / std
                imgs_t.append(np.transpose(arr, (2, 0, 1)))
            img_tensor = torch.from_numpy(np.stack(imgs_t, axis=0)).unsqueeze(0).to(self.device)
            q_norm = (qpos - self.state_mean) / self.state_std
            st_tensor = torch.from_numpy(q_norm.astype(np.float32)).unsqueeze(0).to(self.device)
            pred_norm, _ = self.model(img_tensor, st_tensor, actions=None)
            chunk = pred_norm.squeeze(0).cpu().numpy() * self.action_std + self.action_mean
        elif self.algo == "pi05":
            q_norm = (qpos - self.state_mean) / np.maximum(self.state_std, 1e-6)
            inst = self.args.instruction or self.cfg.get("task", "manipulate")
            if getattr(self, "pi_tokenizer", None) is not None:
                enc = self.pi_tokenizer([inst], padding="max_length", truncation=True, max_length=self.pi_tok_len, return_tensors="pt")
                lang_ids = enc["input_ids"].to(self.device)
                lang_mask = enc["attention_mask"].bool().to(self.device)
            else:
                lang_ids = torch.zeros((1, self.pi_tok_len), dtype=torch.long, device=self.device)
                lang_mask = torch.zeros((1, self.pi_tok_len), dtype=torch.bool, device=self.device)
                bs = (str(inst) or "manipulate").encode("utf-8")[:self.pi_tok_len - 1]
                lang_ids[0, 0] = 2
                for ti, ch in enumerate(bs):
                    lang_ids[0, ti + 1] = 100 + int(ch)
                lang_mask[0, :len(bs) + 1] = True
            obs = {
                "observation.state": torch.from_numpy(q_norm.astype(np.float32)).unsqueeze(0).to(self.device, dtype=torch.bfloat16),
                "observation.language.tokens": lang_ids,
                "observation.language.attention_mask": lang_mask,
            }
            img_keys = getattr(self, "pi_img_keys", [f"observation.images.{c}" for c in self.cameras])
            for idx_c in range(min(len(rgbs), len(img_keys))):
                arr = np.transpose(rgbs[idx_c].astype(np.float32) / 255.0, (2, 0, 1))
                obs[img_keys[idx_c]] = torch.from_numpy(arr).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                if hasattr(self.model, "predict_action_chunk"):
                    act_t = self.model.predict_action_chunk(obs)
                else:
                    act_t = self.model.select_action(obs)
            act = act_t.squeeze(0).float().cpu().numpy()
            if act.ndim == 1:
                act = act[None, :]
            act = act[:, :self.action_dim]
            chunk = act * self.action_std + self.action_mean
        else:  # openvla
            from PIL import Image
            pil_img = Image.fromarray(rgbs[0])
            inst = (self.args.instruction or self.cfg.get("task", "pick up the object")).lower()
            prompt = f"In: What action should the robot take to {inst}?\nOut:"
            inputs = self.processor(prompt, pil_img).to(self.device, dtype=torch.bfloat16)
            act7 = self.model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
            full = qpos.copy()
            if len(full) >= 15:
                full[8:15] = np.array(act7[:7], dtype=np.float32) * (self.action_std[8:15] * 2.5) + self.action_mean[8:15]
            chunk = full[None, :]

        latency_ms = (time.monotonic() - t0) * 1000.0
        return chunk, latency_ms

    def clamp_step(self, target: np.ndarray, prev: np.ndarray, max_delta: float) -> np.ndarray:
        if prev is None:
            return target
        diff = np.clip(target - prev, -max_delta, max_delta)
        return prev + diff

    def publish_action(self, act: np.ndarray):
        max_step = float(self.args.max_step_rad)
        with self.lock:
            cur_l = self.left_j.copy()
            cur_r = self.right_j.copy()
        if self.last_cmd_left is None:
            self.last_cmd_left = cur_l
        if self.last_cmd_right is None:
            self.last_cmd_right = cur_r

        tgt_l = self.clamp_step(act[:7], self.last_cmd_left, max_step)
        tgt_r = self.clamp_step(act[8:15], self.last_cmd_right, max_step) if len(act) >= 15 else cur_r
        self.last_cmd_left = tgt_l
        self.last_cmd_right = tgt_r

        now = self.get_clock().now().to_msg()
        ml = JointState()
        ml.header.stamp = now
        ml.name = [f"joint{i}" for i in range(1, 8)]
        ml.position = [float(x) for x in tgt_l]
        self.pub_left.publish(ml)

        mr = JointState()
        mr.header.stamp = now
        mr.name = [f"joint{i}" for i in range(1, 8)]
        mr.position = [float(x) for x in tgt_r]
        self.pub_right.publish(mr)

        if len(act) >= 8:
            mg = JointState()
            mg.header.stamp = now
            mg.name = ["gripper"]
            mg.position = [float(np.clip(act[7], 0.0, 0.1))]
            self.pub_grip.publish(mg)

        if len(act) >= 21:
            mh = JointState()
            mh.header.stamp = now
            mh.name = ["thumb", "thumb_yaw", "index", "middle", "ring", "pinky"]
            mh.position = [float(np.clip(x, 0.0, 1000.0)) for x in act[15:21]]
            self.pub_hand.publish(mh)

    def run_loop(self):
        period = 1.0 / max(1.0, float(self.args.hz))
        exec_horizon = max(1, min(self.chunk_size, int(self.args.exec_horizon)))
        latency_ms = 0.0

        while rclpy.ok() and not STOP_EVENT.is_set():
            t0 = time.monotonic()
            rclpy.spin_once(self, timeout_sec=0.002)
            qpos = self.build_qpos()

            if self.action_chunk is None or self.chunk_idx >= exec_horizon or self.chunk_idx >= len(self.action_chunk):
                rgbs = []
                for c in self.cameras:
                    img = fetch_cam_rgb(c, self.img_size)
                    if img is None:
                        img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
                    rgbs.append(img)
                self.action_chunk, latency_ms = self.predict_chunk(qpos, rgbs)
                self.chunk_idx = 0

            act = self.action_chunk[self.chunk_idx]
            self.chunk_idx += 1
            self.step_count += 1

            if self.args.mode == "rollout":
                self.publish_action(act)

            if self.step_count == 1 or self.step_count % 15 == 0:
                ts_str = time.strftime("%H:%M:%S")
                lj4 = math.degrees(float(act[3])) if len(act) > 3 else 0.0
                rj4 = math.degrees(float(act[11])) if len(act) > 11 else 0.0
                gmm = float(act[7]) * 1000.0 if len(act) > 7 else 0.0
                gpu_mb = int(torch.cuda.memory_allocated() / 1e6) if torch.cuda.is_available() else 0
                print(
                    f"[INFER {ts_str}] step={self.step_count} | mode={self.args.mode.upper()} | "
                    f"latency={latency_ms:.1f}ms | L_J4={lj4:+.1f}° R_J4={rj4:+.1f}° | grip={gmm:.1f}mm | gpu={gpu_mb}MB",
                    flush=True,
                )

            if self.step_count % 3 == 0:
                write_infer_status({
                    "running": True,
                    "status": "ROLLOUT" if self.args.mode == "rollout" else "DRY_RUN",
                    "run_name": self.args.run_name,
                    "algo": self.algo,
                    "mode": self.args.mode,
                    "step_count": self.step_count,
                    "latency_ms": round(latency_ms, 1),
                    "hz": self.args.hz,
                    "pred_left_deg": [round(math.degrees(float(x)), 1) for x in act[:7]],
                    "pred_right_deg": [round(math.degrees(float(x)), 1) for x in act[8:15]] if len(act) >= 15 else [],
                    "cur_left_deg": [round(math.degrees(float(x)), 1) for x in qpos[:7]],
                    "cur_right_deg": [round(math.degrees(float(x)), 1) for x in qpos[8:15]] if len(qpos) >= 15 else [],
                    "pred_gripper_mm": round(float(act[7]) * 1000.0, 1) if len(act) >= 8 else 0.0,
                    "pred_hand": [int(round(float(x))) for x in act[15:21]] if len(act) >= 21 else [],
                    "ts": time.time(),
                })

            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)

        print(f"[INFER {time.strftime('%H:%M:%S')}] 推理已停止，共执行 {self.step_count} 步 (最近延迟 {latency_ms:.1f}ms)", flush=True)
        write_infer_status({"running": False, "status": "IDLE", "run_name": self.args.run_name, "algo": self.algo, "mode": self.args.mode, "step_count": self.step_count})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=["dry_run", "rollout"], default="dry_run")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--exec-horizon", type=int, default=10)
    ap.add_argument("--max-step-rad", type=float, default=0.05)
    ap.add_argument("--instruction", default="")
    args = ap.parse_args()

    rclpy.init()
    node = PolicyRunnerNode(args)
    try:
        node.run_loop()
    except Exception as e:
        import traceback
        print(f"[INFER {time.strftime('%H:%M:%S')}] 推理异常终止: {e}", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        write_infer_status({"running": False, "status": "FAILED", "error": str(e), "run_name": args.run_name})
        raise
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
