#!/usr/bin/env python3
"""将 /home/asus/nero/data/episodes/<task>/*.hdf5 转换为 LeRobot v2.1 标准目录结构

输出目录: /home/asus/nero/data/lerobot/<task>/
  ├── meta/info.json
  ├── meta/tasks.jsonl
  ├── meta/episodes.jsonl
  ├── data/chunk-000/episode_000000.parquet (若已安装 pyarrow/pandas) 或 .npz
  └── videos/chunk-000/observation.images.<cam>/episode_000000.mp4
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PARQUET = True
except ImportError:
    HAS_PARQUET = False

DATA_DIR = Path("/home/asus/nero/data/episodes")
OUT_ROOT = Path("/home/asus/nero/data/lerobot")


def convert_task(task_name: str):
    src_dir = DATA_DIR / task_name
    h5_files = sorted(src_dir.glob("episode_*.hdf5"))
    if not h5_files:
        print(f"[跳过] {src_dir} 下没有 episode_*.hdf5")
        return

    out_dir = OUT_ROOT / task_name
    meta_dir = out_dir / "meta"
    data_dir = out_dir / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    tasks_map = {}
    episodes_meta = []
    total_frames = 0
    fps = 30
    cam_shapes = {}

    for ep_idx, h5_path in enumerate(h5_files):
        with h5py.File(h5_path, "r") as f:
            if not bool(f.attrs.get("valid", True)):
                continue
            fps = int(round(float(f.attrs.get("fps", 30))))
            inst = str(f.attrs.get("instruction", task_name))
            if inst not in tasks_map:
                tasks_map[inst] = len(tasks_map)
            task_idx = tasks_map[inst]

            qpos = np.asarray(f["observations/qpos"], dtype=np.float32)
            action = np.asarray(f["action"], dtype=np.float32)
            ts = np.asarray(f["timestamp"], dtype=np.float32)
            n = len(ts)

            # 导出视频
            if "observations/images" in f:
                for cname in f["observations/images"].keys():
                    imgs = f["observations/images"][cname]
                    _, h, w, c = imgs.shape
                    cam_shapes[cname] = (h, w, c)
                    vid_dir = out_dir / "videos" / "chunk-000" / f"observation.images.{cname}"
                    vid_dir.mkdir(parents=True, exist_ok=True)
                    vid_path = vid_dir / f"episode_{ep_idx:06d}.mp4"
                    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    for fr in imgs:
                        vw.write(fr)
                    vw.release()

            # 导出状态/动作表
            if HAS_PARQUET:
                table = pa.table({
                    "observation.state": [row.tolist() for row in qpos],
                    "action": [row.tolist() for row in action],
                    "timestamp": ts.tolist(),
                    "episode_index": [ep_idx] * n,
                    "frame_index": list(range(n)),
                    "index": list(range(total_frames, total_frames + n)),
                    "task_index": [task_idx] * n,
                })
                pq.write_table(table, data_dir / f"episode_{ep_idx:06d}.parquet")
            else:
                np.savez_compressed(
                    data_dir / f"episode_{ep_idx:06d}.npz",
                    observation_state=qpos,
                    action=action,
                    timestamp=ts,
                    episode_index=np.full(n, ep_idx, dtype=np.int64),
                    frame_index=np.arange(n, dtype=np.int64),
                    index=np.arange(total_frames, total_frames + n, dtype=np.int64),
                    task_index=np.full(n, task_idx, dtype=np.int64),
                )

            episodes_meta.append({
                "episode_index": ep_idx,
                "tasks": [inst],
                "length": n,
            })
            total_frames += n

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for inst, idx in tasks_map.items():
            f.write(json.dumps({"task_index": idx, "task": inst}, ensure_ascii=False) + "\n")

    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for em in episodes_meta:
            f.write(json.dumps(em, ensure_ascii=False) + "\n")

    features = {
        "observation.state": {"dtype": "float32", "shape": [21]},
        "action": {"dtype": "float32", "shape": [21]},
        "timestamp": {"dtype": "float32", "shape": [1]},
    }
    for cname, (h, w, c) in cam_shapes.items():
        features[f"observation.images.{cname}"] = {"dtype": "video", "shape": [h, w, c]}

    info = {
        "codebase_version": "v2.1",
        "robot_type": "nero_dual_arm_revo2_gripper",
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": len(tasks_map),
        "fps": fps,
        "format": "parquet" if HAS_PARQUET else "npz",
        "features": features,
    }
    with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    fmt = "Parquet+MP4" if HAS_PARQUET else "NPZ+MP4 (未装 pyarrow)"
    print(f"转换完成 [{task_name}]: {len(episodes_meta)} 条, 共 {total_frames} 帧 -> {out_dir} ({fmt})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="", help="指定任务名，留空则转换所有任务")
    args = ap.parse_args()
    if args.task:
        convert_task(args.task)
    else:
        for d in sorted(DATA_DIR.iterdir()):
            if d.is_dir():
                convert_task(d.name)


if __name__ == "__main__":
    main()
