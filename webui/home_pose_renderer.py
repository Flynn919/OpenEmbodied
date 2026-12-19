#!/usr/bin/env python3
"""Dedicated-thread MuJoCo 3D dual-arm preview renderer for Home Pose Calibration."""
import io
import os
import queue
import sys
import threading

os.environ.setdefault("MUJOCO_GL", "egl")

if "/home/asus/nero/bin" not in sys.path:
    sys.path.insert(0, "/home/asus/nero/bin")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from sim_rollout import build_dual_workstation_model

DEFAULT_HOME = [0.0, 0.35, 0.0, 1.40, 0.0, -0.15, 0.0]
LOWER = [-2.70526, -1.74, -2.75, -1.01, -2.75, -0.73, -1.5707963]
UPPER = [2.70526, 1.74, 2.75, 2.14, 2.75, 0.95, 1.5707963]


class HomePoseRenderer:
    def __init__(self, width: int = 640, height: int = 400):
        self.width = width
        self.height = height
        self._cache = {}
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _get_ctx(self, right_effector: str):
        eff = "gripper" if right_effector in ("gripper", "agx_gripper") else "revo2"
        if eff not in self._cache:
            model = build_dual_workstation_model(eff)
            data = mujoco.MjData(model)
            renderer = mujoco.Renderer(model, height=self.height, width=self.width)
            l_idx, r_idx = [], []
            for j in range(1, 8):
                jid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"left_joint{j}")
                jid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"right_joint{j}")
                l_idx.append(int(model.jnt_qposadr[jid_l]) if jid_l >= 0 else -1)
                r_idx.append(int(model.jnt_qposadr[jid_r]) if jid_r >= 0 else -1)
            open_q = []
            for jname, val in [
                ("left_joint8", 0.045), ("left_joint9", -0.045),
                ("right_joint8", 0.045), ("right_joint9", -0.045),
            ]:
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                if jid >= 0:
                    open_q.append((int(model.jnt_qposadr[jid]), val))
            self._cache[eff] = (model, data, renderer, l_idx, r_idx, open_q)
        return self._cache[eff]

    def _render_impl(self, kwargs) -> bytes:
        left_q = kwargs["left_q"]
        right_q = kwargs["right_q"]
        right_effector = kwargs.get("right_effector", "revo2")
        azimuth = float(kwargs.get("azimuth", 135.0))
        elevation = float(kwargs.get("elevation", -24.0))
        distance = float(kwargs.get("distance", 1.48))
        lookat = kwargs.get("lookat", (0.0, 0.02, 0.30))
        active_side = kwargs.get("active_side", "right")

        model, data, renderer, l_idx, r_idx, open_q = self._get_ctx(right_effector)
        mujoco.mj_resetData(model, data)
        for i in range(7):
            if l_idx[i] >= 0:
                data.qpos[l_idx[i]] = float(np.clip(left_q[i], LOWER[i], UPPER[i]))
            if r_idx[i] >= 0:
                data.qpos[r_idx[i]] = float(np.clip(right_q[i], LOWER[i], UPPER[i]))
        for adr, val in open_q:
            data.qpos[adr] = val
        mujoco.mj_forward(model, data)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth = azimuth
        cam.elevation = float(np.clip(elevation, -88.0, 10.0))
        cam.distance = float(np.clip(distance, 0.45, 2.8))
        cam.lookat[:] = [float(lookat[0]), float(lookat[1]), float(lookat[2])]

        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()

        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)
        eff_tag = "Revo2 Hand" if right_effector not in ("gripper", "agx_gripper") else "Gripper"
        badge = f"Dual NERO 3D | Active: {active_side.upper()} | Right: {eff_tag} | Az:{azimuth:.0f} El:{elevation:.0f}"
        draw.rectangle([(8, 8), (int(8 + len(badge) * 6.5 + 14), 28)], fill=(12, 22, 42))
        draw.text((14, 12), badge, fill=(186, 230, 253))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _loop(self):
        while True:
            kwargs, res_q = self._q.get()
            try:
                res_q.put((True, self._render_impl(kwargs)))
            except Exception as e:
                res_q.put((False, e))

    def render_jpeg(
        self,
        left_q,
        right_q,
        right_effector: str = "revo2",
        azimuth: float = 135.0,
        elevation: float = -24.0,
        distance: float = 1.48,
        lookat=(0.0, 0.02, 0.30),
        active_side: str = "right",
    ) -> bytes:
        res_q = queue.Queue(maxsize=1)
        self._q.put(({
            "left_q": left_q,
            "right_q": right_q,
            "right_effector": right_effector,
            "azimuth": azimuth,
            "elevation": elevation,
            "distance": distance,
            "lookat": lookat,
            "active_side": active_side,
        }, res_q))
        ok, val = res_q.get(timeout=15.0)
        if not ok:
            raise val
        return val


_singleton = None
_singleton_lock = threading.Lock()


def get_renderer() -> HomePoseRenderer:
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = HomePoseRenderer()
        return _singleton
