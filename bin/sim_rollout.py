#!/usr/bin/env python3
"""通用具身策略 MuJoCo 双臂 + Revo2 灵巧手 + 腕部相机 3D 仿真推演引擎
支持加载训练好的 ACT / π0.5 / OpenVLA 模型权重，在 MuJoCo 3D 双臂物理工作站中进行闭环策略推演：
  - 左臂：7-DOF 机械臂 + 平行夹爪 + 腕部 RGB-D 相机
  - 右臂：7-DOF 机械臂 + Revo2 五指灵巧手（11 关节）+ 腕部 RGB-D 相机
实时输出双视角渲染画面 (/tmp/sim_frame.jpg) 与结构化遥测 (/home/asus/nero/models/sim_status.json)。
"""
import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from PIL import Image, ImageDraw
import mujoco
import numpy as np
import torch

sys.path.insert(0, "/home/asus/nero/bin")
from train_policy import ACTPolicyNet  # noqa: E402

CKPT_ROOT = Path("/home/asus/nero/models/checkpoints")
DATA_DIR = Path("/home/asus/nero/data/episodes")
SIM_STATUS_FILE = Path("/home/asus/nero/models/sim_status.json")
SIM_FRAME_FILE = Path("/tmp/sim_frame.jpg")
NERO_ARM_XML = "/home/asus/nero/src/arm/agx_arm_sim/mujoco/agilex_arm/agilex_nero/nero_arm.xml"
REVO2_URDF = "/home/asus/nero/src/hand/revo2_mjcf/revo2_right.urdf"

STOP_FLAG = False


def _on_sig(signum, frame):
    global STOP_FLAG
    STOP_FLAG = True


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)


def write_status(payload: dict):
    tmp = SIM_STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(SIM_STATUS_FILE)


def save_frame_jpeg(pil_img: Image.Image):
    tmp = Path("/tmp/sim_frame.tmp.jpg")
    pil_img.save(tmp, format="JPEG", quality=85)
    tmp.replace(SIM_FRAME_FILE)


def _add_wrist_cam(body, prefix: str):
    """在机械臂 link7 腕部正上方安装紧凑型双目 RGB-D 相机（link7 局部系: +X前向, -Y上方, Z=-0.0235中心线）"""
    cb = body.add_body(name=f"{prefix}wrist_cam_body", pos=[0.046, -0.044, -0.0235], euler=[0.0, 0.0, 0.25])
    # 紧贴法兰的黑色支架
    cb.add_geom(name=f"{prefix}cam_bracket", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[-0.006, 0.018, 0], size=[0.012, 0.016, 0.015],
                rgba=[0.18, 0.22, 0.28, 1.0], contype=0, conaffinity=0)
    # 横置双目相机机身（沿 Z 轴展开，镜头朝 +X 前方）
    cb.add_geom(name=f"{prefix}cam_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0, 0, 0], size=[0.013, 0.012, 0.038],
                rgba=[0.10, 0.13, 0.18, 1.0], contype=0, conaffinity=0)
    cb.add_geom(name=f"{prefix}cam_visor", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[0.013, 0, 0], size=[0.002, 0.008, 0.033],
                rgba=[0.04, 0.06, 0.10, 1.0], contype=0, conaffinity=0)
    for lz, col in [(-0.017, [0.06, 0.72, 0.85, 1.0]), (0.017, [0.22, 0.52, 0.96, 1.0])]:
        cb.add_geom(name=f"{prefix}cam_lens_{'l' if lz < 0 else 'r'}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[0.015, 0, lz], euler=[0, math.pi / 2, 0], size=[0.005, 0.002, 0],
                    rgba=col, contype=0, conaffinity=0)


def build_dual_workstation_model(right_effector: str = "revo2") -> mujoco.MjModel:
    """用 MuJoCo MjSpec 组装双 7-DOF 机械臂 + 左平行夹爪 + 右 Revo2 灵巧手 + 双腕部相机工作站"""
    scene_xml = """
    <mujoco model="openembodied_dual_workstation">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <statistic center="0.28 0 0.24" extent="0.95"/>
      <visual>
        <headlight diffuse="0.36 0.36 0.38" ambient="0.20 0.20 0.22" specular="0.12 0.12 0.12"/>
        <rgba haze="0.08 0.11 0.16 1"/>
        <global offwidth="640" offheight="480" azimuth="135" elevation="-24"/>
        <quality shadowsize="2048"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.18 0.24 0.35" rgb2="0.07 0.10 0.16" width="512" height="512"/>
        <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.17 0.21 0.28" rgb2="0.13 0.16 0.22"
          markrgb="0.30 0.37 0.48" width="300" height="300"/>
        <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="6 6" reflectance="0.08"/>
        <material name="mat_table" rgba="0.24 0.29 0.37 1" specular="0.12" shininess="0.25"/>
        <material name="mat_border" rgba="0.08 0.56 0.70 0.85" specular="0.2" shininess="0.3"/>
        <material name="mat_cube" rgba="0.92 0.18 0.18 1" specular="0.35" shininess="0.5"/>
        <material name="mat_tray" rgba="0.15 0.46 0.92 0.96" specular="0.22" shininess="0.35"/>
      </asset>
      <worldbody>
        <light pos="0.65 -0.45 1.55" dir="-0.35 0.25 -1" directional="true" castshadow="true" diffuse="0.68 0.68 0.66" specular="0.25 0.25 0.25"/>
        <light pos="-0.45 0.65 1.35" dir="0.30 -0.35 -1" directional="true" castshadow="false" diffuse="0.28 0.32 0.38" specular="0.05 0.05 0.05"/>
        <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
        <geom name="work_mat_border" type="box" pos="0.34 0.0 0.001" size="0.32 0.46 0.001" material="mat_border" contype="0" conaffinity="0"/>
        <geom name="work_mat" type="box" pos="0.34 0.0 0.0025" size="0.31 0.45 0.0015" material="mat_table" contype="0" conaffinity="0"/>
        <body name="target_tray" pos="0.38 -0.14 0.008">
          <geom name="tray_base" type="box" size="0.065 0.065 0.005" material="mat_tray"/>
          <geom name="tray_wall1" type="box" pos="0.062 0 0.012" size="0.004 0.065 0.010" material="mat_tray"/>
          <geom name="tray_wall2" type="box" pos="-0.062 0 0.012" size="0.004 0.065 0.010" material="mat_tray"/>
          <geom name="tray_wall3" type="box" pos="0 0.062 0.012" size="0.065 0.004 0.010" material="mat_tray"/>
          <geom name="tray_wall4" type="box" pos="0 -0.062 0.012" size="0.065 0.004 0.010" material="mat_tray"/>
        </body>
        <body name="obj_cube" pos="0.38 0.14 0.026">
          <freejoint name="obj_free"/>
          <geom name="cube_geom" type="box" size="0.022 0.022 0.022" mass="0.06" material="mat_cube" friction="1.2 0.01 0.001"/>
        </body>
        <frame name="left_mount" pos="0.0 0.28 0.0" euler="0 0 3.1415926"/>
        <frame name="right_mount" pos="0.0 -0.28 0.0" euler="0 0 3.1415926"/>
        <camera name="cam_front" pos="1.08 -0.58 0.72" xyaxes="0.48 0.88 0 -0.42 0.23 0.88" fovy="46"/>
        <camera name="cam_top" pos="0.32 0.0 1.18" xyaxes="0 -1 0 1 0 0" fovy="48"/>
      </worldbody>
    </mujoco>
    """
    spec = mujoco.MjSpec.from_string(scene_xml)

    # 1) 左臂：7-DOF + 平行夹爪 + 腕部相机
    left_spec = mujoco.MjSpec.from_file(NERO_ARM_XML)
    for k in list(left_spec.keys):
        left_spec.delete(k)
    _add_wrist_cam(left_spec.body("link7"), "left_")
    spec.attach(left_spec, prefix="left_", frame=spec.frame("left_mount"))

    # 2) 右臂：7-DOF + 可选 Revo2 五指灵巧手 或 平行夹爪 + 腕部相机
    right_spec = mujoco.MjSpec.from_file(NERO_ARM_XML)
    for k in list(right_spec.keys):
        right_spec.delete(k)
    r_link7 = right_spec.body("link7")
    _add_wrist_cam(r_link7, "right_")

    if right_effector == "revo2":
        for eq in list(right_spec.equalities):
            right_spec.delete(eq)
        for act in list(right_spec.actuators):
            if act.name == "gripper":
                right_spec.delete(act)
        for ex in list(right_spec.excludes):
            if "gripper" in ex.bodyname1 or "gripper" in ex.bodyname2:
                right_spec.delete(ex)
        for bname in ("gripper_link1", "gripper_link2"):
            b = right_spec.body(bname)
            if b is not None:
                right_spec.delete(b)
        for g in list(r_link7.geoms):
            if getattr(g, "meshname", "") == "gripper_base":
                right_spec.delete(g)
        r_link7.add_geom(name="revo2_flange", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                         pos=[0.044, 0.0, -0.0235], euler=[0, math.pi / 2, 0],
                         size=[0.024, 0.014, 0], rgba=[0.16, 0.20, 0.26, 1.0], contype=0, conaffinity=0)
        hand_frame = r_link7.add_frame(name="revo2_mount", pos=[0.056, 0.0, -0.0235], euler=[-math.pi / 2, math.pi / 2, math.pi])
        hand_spec = mujoco.MjSpec.from_file(REVO2_URDF)
        for j in hand_spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                hand_spec.add_actuator(
                    name=f"act_{j.name}", target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    gainprm=[12] + [0] * 9, biasprm=[0, -12, -0.8] + [0] * 7,
                    biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                    ctrllimited=True, ctrlrange=list(j.range),
                )
        right_spec.attach(hand_spec, prefix="revo2_", frame=hand_frame)

    spec.attach(right_spec, prefix="right_", frame=spec.frame("right_mount"))

    return spec.compile()


class PolicyLoader:
    def __init__(self, run_name: str, instruction: str = ""):
        self.run_dir = CKPT_ROOT / run_name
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
        self.instruction = instruction or self.cfg.get("task", "pick up the object")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        else:
            from peft import PeftModel
            from transformers import AutoModelForVision2Seq, AutoProcessor
            base_path = self.cfg.get("base_model") or "/home/asus/nero/models/openvla-7b"
            self.processor = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
            base = AutoModelForVision2Seq.from_pretrained(base_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(self.device)
            lora_dir = self.run_dir / "openvla_lora"
            self.model = PeftModel.from_pretrained(base, str(lora_dir)) if lora_dir.exists() else base
            self.model.eval()

    @torch.no_grad()
    def predict(self, qpos: np.ndarray, rgbs: list) -> tuple:
        t0 = time.monotonic()
        need = len(self.cameras)
        use_rgbs = [np.asarray(Image.fromarray(rgbs[i % len(rgbs)]).resize((self.img_size, self.img_size), Image.BILINEAR), dtype=np.uint8) for i in range(need)]
        if self.algo == "act":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            imgs_t = [np.transpose((r.astype(np.float32) / 255.0 - mean) / std, (2, 0, 1)) for r in use_rgbs]
            img_tensor = torch.from_numpy(np.stack(imgs_t, axis=0)).unsqueeze(0).to(self.device)
            q_norm = (qpos - self.state_mean) / np.maximum(self.state_std, 1e-6)
            st_tensor = torch.from_numpy(q_norm.astype(np.float32)).unsqueeze(0).to(self.device)
            pred_norm, _ = self.model(img_tensor, st_tensor, actions=None)
            chunk = pred_norm.squeeze(0).cpu().numpy() * self.action_std + self.action_mean
        elif self.algo == "pi05":
            q_norm = (qpos - self.state_mean) / np.maximum(self.state_std, 1e-6)
            if getattr(self, "pi_tokenizer", None) is not None:
                enc = self.pi_tokenizer([self.instruction], padding="max_length", truncation=True, max_length=self.pi_tok_len, return_tensors="pt")
                lang_ids = enc["input_ids"].to(self.device)
                lang_mask = enc["attention_mask"].bool().to(self.device)
            else:
                lang_ids = torch.zeros((1, self.pi_tok_len), dtype=torch.long, device=self.device)
                lang_mask = torch.zeros((1, self.pi_tok_len), dtype=torch.bool, device=self.device)
                bs = (str(self.instruction) or "manipulate").encode("utf-8")[:self.pi_tok_len - 1]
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
            for idx_c in range(min(len(use_rgbs), len(img_keys))):
                obs[img_keys[idx_c]] = torch.from_numpy(
                    np.transpose(use_rgbs[idx_c].astype(np.float32) / 255.0, (2, 0, 1))
                ).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
                act_t = self.model.predict_action_chunk(obs) if hasattr(self.model, "predict_action_chunk") else self.model.select_action(obs)
            act = act_t.squeeze(0).float().cpu().numpy()
            if act.ndim == 1:
                act = act[None, :]
            act = act[:, :self.action_dim]
            chunk = act * self.action_std + self.action_mean
        else:
            pil_img = Image.fromarray(use_rgbs[0])
            prompt = f"In: What action should the robot take to {self.instruction.lower()}?\nOut:"
            inputs = self.processor(prompt, pil_img).to(self.device, dtype=torch.bfloat16)
            act7 = self.model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
            full = qpos.copy()
            if len(full) >= 15:
                full[8:15] = np.array(act7[:7], dtype=np.float32) * (self.action_std[8:15] * 2.5) + self.action_mean[8:15]
            chunk = full[None, :]
        return chunk, (time.monotonic() - t0) * 1000.0


def load_episode_for_replay(task_name: str):
    tdir = DATA_DIR / task_name
    if not tdir.exists():
        return None
    h5s = sorted(tdir.glob("episode_*.hdf5"))
    if not h5s:
        return None
    import h5py
    with h5py.File(h5s[-1], "r") as f:
        qpos = f["observations/qpos"][:]
        action = f["action"][:]
    return {"file": h5s[-1].name, "qpos": qpos, "action": action}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--mode", default="policy_sim", choices=["policy_sim", "dataset_eval"])
    ap.add_argument("--side", default="right", choices=["right", "left", "both"])
    ap.add_argument("--right_effector", default="revo2", choices=["revo2", "gripper"])
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--max_step_rad", type=float, default=0.06)
    ap.add_argument("--randomize", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--instruction", default="")
    args = ap.parse_args()

    write_status({
        "running": True, "status": "LOADING", "run_name": args.run_name,
        "mode": args.mode, "side": args.side, "step": 0, "max_steps": args.steps,
        "msg": f"正在加载模型 {args.run_name} 与双臂 MuJoCo 工作站..."
    })
    print(f"[SIM] 加载模型 {args.run_name} | mode={args.mode} side={args.side} steps={args.steps}", flush=True)

    policy = PolicyLoader(args.run_name, args.instruction)
    model = build_dual_workstation_model(right_effector=args.right_effector)
    data = mujoco.MjData(model)

    # 索引左臂、右臂、左夹爪与右 Revo2 灵巧手关节/执行器
    l_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{i}") for i in range(1, 8)]
    l_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"left_joint{i}") for i in range(1, 8)]
    l_grip_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_gripper_joint1")
    l_grip_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_gripper")

    r_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_joint{i}") for i in range(1, 8)]
    r_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"right_joint{i}") for i in range(1, 8)]
    r_grip_aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_gripper")

    # Revo2 11 关节 -> 对应策略 6 通道 [thumb_flex(0), thumb_aux(1), index(2), middle(3), ring(4), little(5)]
    revo_map = [
        ("right_revo2_act_right_thumb_metacarpal_joint", 1),
        ("right_revo2_act_right_thumb_proximal_joint",   0),
        ("right_revo2_act_right_thumb_distal_joint",     0),
        ("right_revo2_act_right_index_proximal_joint",   2),
        ("right_revo2_act_right_index_distal_joint",     2),
        ("right_revo2_act_right_middle_proximal_joint",  3),
        ("right_revo2_act_right_middle_distal_joint",    3),
        ("right_revo2_act_right_ring_proximal_joint",    4),
        ("right_revo2_act_right_ring_distal_joint",      4),
        ("right_revo2_act_right_pinky_proximal_joint",   5),
        ("right_revo2_act_right_pinky_distal_joint",     5),
    ]
    revo_aids = [(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n), ch) for n, ch in revo_map]

    home7 = np.array([0.0, 0.35, 0.0, 1.40, 0.0, -0.15, 0.0], dtype=np.float64)
    for jids, aids in ((l_jids, l_aids), (r_jids, r_aids)):
        for i in range(7):
            data.qpos[model.jnt_qposadr[jids[i]]] = home7[i]
            data.ctrl[aids[i]] = home7[i]
    if l_grip_aid >= 0:
        data.ctrl[l_grip_aid] = 0.04

    # 物体初始位置 + 可选随机扰动
    rng = np.random.default_rng(args.seed)
    cube_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj_cube")
    tray_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_tray")
    if cube_jnt >= 0:
        adr = model.jnt_qposadr[cube_jnt]
        dx = float(rng.uniform(-0.04, 0.04)) if args.randomize else 0.0
        dy = float(rng.uniform(-0.04, 0.04)) if args.randomize else 0.0
        data.qpos[adr:adr + 3] = [0.38 + dx, 0.14 + dy, 0.026]
        data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]

    mujoco.mj_forward(model, data)
    tray_pos = data.xpos[tray_body_id].copy() if tray_body_id >= 0 else np.array([0.38, -0.14, 0.008])

    replay = load_episode_for_replay(policy.cfg.get("task", "")) if args.mode == "dataset_eval" else None
    if replay:
        print(f"[SIM] 轨迹对比模式加载演示: {replay['file']} ({len(replay['qpos'])} 帧)", flush=True)

    renderer = mujoco.Renderer(model, height=300, width=400)
    last_cmd_l = home7.copy()
    last_cmd_r = home7.copy()
    last_hand6 = np.zeros(6, dtype=np.float32)
    chunk = None
    chunk_idx = 0
    lat_ms = 0.0
    history = []
    mae_list = []

    print(f"[SIM] 双臂 + Revo2 灵巧手 + 腕部相机工作站已就绪 (device={policy.device}, algo={policy.algo})", flush=True)

    for step in range(1, args.steps + 1):
        if STOP_FLAG:
            break
        t_step = time.monotonic()

        renderer.update_scene(data, camera="cam_front")
        rgb_front = renderer.render().copy()
        renderer.update_scene(data, camera="cam_top")
        rgb_top = renderer.render().copy()

        cur_l = np.array([data.qpos[model.jnt_qposadr[j]] for j in l_jids], dtype=np.float32)
        cur_r = np.array([data.qpos[model.jnt_qposadr[j]] for j in r_jids], dtype=np.float32)
        cur_lg = float(data.qpos[model.jnt_qposadr[l_grip_jid]]) if l_grip_jid >= 0 else 0.04

        gt_arm7 = None
        if replay is not None:
            idx_ep = min(step - 1, len(replay["qpos"]) - 1)
            q_in = replay["qpos"][idx_ep].astype(np.float32)
            gt_act = replay["action"][idx_ep].astype(np.float32)
            gt_arm7 = gt_act[:7] if args.side == "left" else (gt_act[8:15] if len(gt_act) >= 15 else gt_act[:7])
        else:
            q_in = np.zeros(policy.state_dim, dtype=np.float32)
            q_in[:7] = cur_l
            if policy.state_dim > 7:
                q_in[7] = cur_lg
            if policy.state_dim >= 15:
                q_in[8:15] = cur_r
            if policy.state_dim >= 21:
                q_in[15:21] = last_hand6

        if chunk is None or chunk_idx >= min(args.horizon, len(chunk)):
            chunk, lat_ms = policy.predict(q_in, [rgb_front, rgb_top])
            chunk_idx = 0

        act = chunk[chunk_idx]
        chunk_idx += 1

        # 同时驱动左臂 (act[:7] + act[7]) 与右臂 (act[8:15] + act[15:21] Revo2 五指)
        tgt_l = act[:7].astype(np.float64)
        tgt_lg = float(np.clip(act[7], 0.0, 0.10)) if len(act) > 7 else 0.04
        tgt_r = act[8:15].astype(np.float64) if len(act) >= 15 else home7.copy()
        tgt_h6 = np.clip(act[15:21], 0.0, 1000.0).astype(np.float32) if len(act) >= 21 else np.zeros(6, dtype=np.float32)
        last_hand6 = tgt_h6

        # 单步限幅 + 关节限位保护
        cmd_l = last_cmd_l + np.clip(tgt_l - last_cmd_l, -args.max_step_rad, args.max_step_rad)
        cmd_r = last_cmd_r + np.clip(tgt_r - last_cmd_r, -args.max_step_rad, args.max_step_rad)
        for i in range(7):
            lo, hi = model.jnt_range[l_jids[i]]
            if hi > lo:
                cmd_l[i] = float(np.clip(cmd_l[i], lo, hi))
            lo2, hi2 = model.jnt_range[r_jids[i]]
            if hi2 > lo2:
                cmd_r[i] = float(np.clip(cmd_r[i], lo2, hi2))
        last_cmd_l = cmd_l.copy()
        last_cmd_r = cmd_r.copy()

        for i in range(7):
            data.ctrl[l_aids[i]] = cmd_l[i]
            data.ctrl[r_aids[i]] = cmd_r[i]
        if l_grip_aid >= 0:
            g_lo, g_hi = model.actuator_ctrlrange[l_grip_aid]
            data.ctrl[l_grip_aid] = float(np.clip(tgt_lg, g_lo, g_hi))
        if r_grip_aid >= 0:
            rg_lo, rg_hi = model.actuator_ctrlrange[r_grip_aid]
            # 夹爪模式下由手指闭合均值或左爪开度映射右夹爪
            rg_norm = 1.0 - float(np.mean(tgt_h6)) / 1000.0 if np.max(tgt_h6) > 1.0 else tgt_lg / 0.10
            data.ctrl[r_grip_aid] = float(np.clip(rg_lo + rg_norm * (rg_hi - rg_lo), rg_lo, rg_hi))
        for aid, ch in revo_aids:
            if aid >= 0:
                lo, hi = model.actuator_ctrlrange[aid]
                norm = float(tgt_h6[ch]) / 1000.0
                data.ctrl[aid] = lo + norm * (hi - lo)

        for _ in range(12):
            mujoco.mj_step(model, data)

        obj_pos = data.xpos[cube_body_id].copy() if cube_body_id >= 0 else np.zeros(3)
        dist_tray_cm = float(np.linalg.norm(obj_pos[:2] - tray_pos[:2]) * 100.0)
        in_tray = bool(dist_tray_cm < 6.5 and obj_pos[2] < 0.08)

        show_cmd = cmd_l if args.side == "left" else cmd_r
        show_act = cur_l if args.side == "left" else cur_r
        if gt_arm7 is not None:
            mae_list.append(float(np.mean(np.abs(np.degrees(show_cmd - gt_arm7)))))

        combo_np = np.concatenate([rgb_front, rgb_top], axis=1)
        pil_combo = Image.fromarray(combo_np)
        draw = ImageDraw.Draw(pil_combo)
        draw.rectangle([8, 6, 265, 26], fill=(15, 23, 42))
        eff_tag = "Revo2" if args.right_effector == "revo2" else "Dual-Gripper"
        draw.text((14, 10), f"Dual-Arm ({eff_tag}) | Step {step}/{args.steps}", fill=(240, 253, 250))
        w1 = rgb_front.shape[1]
        draw.rectangle([w1 + 8, 6, w1 + 250, 26], fill=(15, 23, 42))
        draw.text((w1 + 14, 10), f"Top View | Dist->Tray: {dist_tray_cm:.1f} cm", fill=(240, 253, 250))
        save_frame_jpeg(pil_combo)

        actual_deg = [round(math.degrees(float(x)), 1) for x in show_act]
        pred_deg = [round(math.degrees(float(x)), 1) for x in show_cmd]
        history.append({
            "step": step,
            "j2_pred": pred_deg[1], "j2_act": actual_deg[1],
            "j4_pred": pred_deg[3], "j4_act": actual_deg[3],
            "gt_j4": round(math.degrees(float(gt_arm7[3])), 1) if gt_arm7 is not None else None,
        })
        if len(history) > 120:
            history = history[-120:]

        write_status({
            "running": True,
            "status": "RUNNING",
            "run_name": args.run_name,
            "algo": policy.algo,
            "mode": args.mode,
            "side": args.side,
            "step": step,
            "max_steps": args.steps,
            "latency_ms": round(lat_ms, 1),
            "qpos_deg": actual_deg,
            "cmd_deg": pred_deg,
            "gripper_mm": round(tgt_lg * 1000.0, 1),
            "hand6": [int(round(x)) for x in tgt_h6],
            "obj_pos": [round(float(x), 3) for x in obj_pos],
            "dist_tray_cm": round(dist_tray_cm, 1),
            "success": in_tray,
            "mae_deg": round(float(np.mean(mae_list)), 2) if mae_list else None,
            "history": history,
            "msg": f"双臂推演中 ({step}/{args.steps}) · 推理 {lat_ms:.1f} ms"
        })

        elapsed = time.monotonic() - t_step
        if elapsed < 0.045:
            time.sleep(0.045 - elapsed)

    renderer.close()
    final_st = "STOPPED" if STOP_FLAG else ("SUCCESS" if (history and in_tray) else "DONE")
    write_status({
        "running": False,
        "status": final_st,
        "run_name": args.run_name,
        "algo": policy.algo,
        "mode": args.mode,
        "side": args.side,
        "step": step if history else 0,
        "max_steps": args.steps,
        "latency_ms": round(lat_ms, 1),
        "qpos_deg": actual_deg if history else [],
        "cmd_deg": pred_deg if history else [],
        "gripper_mm": round(tgt_lg * 1000.0, 1) if history else 0.0,
        "obj_pos": [round(float(x), 3) for x in obj_pos] if history else [0, 0, 0],
        "dist_tray_cm": round(dist_tray_cm, 1) if history else 0.0,
        "success": in_tray if history else False,
        "mae_deg": round(float(np.mean(mae_list)), 2) if mae_list else None,
        "history": history,
        "msg": f"双臂推演完成 ({final_st})"
    })
    print(f"[SIM] 双臂推演结束: {final_st} | steps={step if history else 0} | avg_lat={lat_ms:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
