#!/usr/bin/env python3
"""NERO 统一策略训练脚本: 支持 ACT / π0.5 (Pi0.5) / OpenVLA-7B LoRA

从 /home/asus/nero/data/episodes/<task>/episode_*.hdf5 读取合格数据，
输出模型权重与实时训练指标到 /home/asus/nero/models/checkpoints/<run_name>/
"""
import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

EPISODES_ROOT = Path("/home/asus/nero/data/episodes")
CKPT_ROOT = Path("/home/asus/nero/models/checkpoints")
STOP_REQUESTED = False


def _handle_sig(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


signal.signal(signal.SIGTERM, _handle_sig)
signal.signal(signal.SIGINT, _handle_sig)


def write_metrics(run_dir: Path, payload: dict):
    tmp = run_dir / "metrics.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(run_dir / "metrics.json")


class NeroHdf5Dataset(Dataset):
    """直接从合格 HDF5 加载多视角图像 + 21-DOF 状态 + Action Chunk"""

    def __init__(self, task: str, cameras: list[str], chunk_size: int = 30, img_size: int = 224):
        self.task = task
        self.cameras = cameras
        self.chunk_size = chunk_size
        self.img_size = img_size
        self.episodes = []
        self.index_map = []

        task_dir = EPISODES_ROOT / task
        files = sorted(task_dir.glob("episode_*.hdf5"))
        if not files:
            raise FileNotFoundError(f"任务 {task} 下没有 episode_*.hdf5")

        all_qpos, all_act = [], []
        for fpath in files:
            with h5py.File(fpath, "r") as f:
                if not bool(f.attrs.get("valid", True)):
                    continue
                qpos = np.asarray(f["observations/qpos"], dtype=np.float32)
                act = np.asarray(f["action"], dtype=np.float32)
                inst = str(f.attrs.get("instruction", task))
                avail_cams = list(f["observations/images"].keys()) if "observations/images" in f else []
                use_cams = [c for c in cameras if c in avail_cams]
                if not use_cams and avail_cams:
                    use_cams = [avail_cams[0]]
                ep_idx = len(self.episodes)
                self.episodes.append({
                    "path": str(fpath),
                    "qpos": qpos,
                    "action": act,
                    "instruction": inst,
                    "cams": use_cams,
                    "length": len(qpos),
                })
                all_qpos.append(qpos)
                all_act.append(act)
                for t in range(len(qpos)):
                    self.index_map.append((ep_idx, t))

        if not self.episodes:
            raise RuntimeError(f"任务 {task} 下没有标记为合格 (valid=True) 的 Episode")

        q_cat = np.concatenate(all_qpos, axis=0)
        a_cat = np.concatenate(all_act, axis=0)
        self.state_dim = q_cat.shape[1]
        self.action_dim = a_cat.shape[1]
        self.state_mean = q_cat.mean(axis=0)
        self.state_std = np.maximum(q_cat.std(axis=0), 1e-4)
        self.action_mean = a_cat.mean(axis=0)
        self.action_std = np.maximum(a_cat.std(axis=0), 1e-4)

        # 确保所有样本使用统一相机列表
        self.active_cams = self.episodes[0]["cams"]

    def stats_dict(self):
        return {
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "state_mean": self.state_mean.tolist(),
            "state_std": self.state_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            "cameras": self.active_cams,
            "chunk_size": int(self.chunk_size),
            "img_size": int(self.img_size),
        }

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        ep_idx, t = self.index_map[idx]
        ep = self.episodes[ep_idx]
        q = (ep["qpos"][t] - self.state_mean) / self.state_std

        n = ep["length"]
        end = min(n, t + self.chunk_size)
        act_slice = ep["action"][t:end]
        pad_len = self.chunk_size - len(act_slice)
        if pad_len > 0:
            last = ep["action"][-1:]
            act_slice = np.concatenate([act_slice, np.repeat(last, pad_len, axis=0)], axis=0)
        is_pad = np.zeros(self.chunk_size, dtype=np.float32)
        if pad_len > 0:
            is_pad[-pad_len:] = 1.0
        a_norm = (act_slice - self.action_mean) / self.action_std

        imgs = []
        with h5py.File(ep["path"], "r") as f:
            for cname in self.active_cams:
                bgr = f["observations/images"][cname][t]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
                arr = rgb.astype(np.float32) / 255.0
                # ImageNet 归一化
                arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
                imgs.append(np.transpose(arr, (2, 0, 1)))

        return {
            "images": torch.from_numpy(np.stack(imgs, axis=0)),  # (N_cam, 3, H, W)
            "state": torch.from_numpy(q.astype(np.float32)),
            "action": torch.from_numpy(a_norm.astype(np.float32)),
            "is_pad": torch.from_numpy(is_pad),
            "instruction": ep["instruction"],
        }


class ACTPolicyNet(nn.Module):
    """轻量级 ACT (Action Chunking with Transformers + CVAE) 实现"""

    def __init__(self, num_cams: int, state_dim: int, action_dim: int, chunk_size: int,
                 hidden_dim: int = 256, latent_dim: int = 32, nheads: int = 8, num_layers: int = 4):
        super().__init__()
        import torchvision.models as models
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])  # (B, 512, 7, 7)
        self.img_proj = nn.Conv2d(512, hidden_dim, kernel_size=1)
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.action_proj = nn.Linear(action_dim, hidden_dim)

        # CVAE posterior encoder (仅训练时用)
        self.cls_embed = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nheads, dim_feedforward=hidden_dim * 4, batch_first=True)
        self.cvae_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)
        self.latent_out = nn.Linear(latent_dim, hidden_dim)

        # Policy Encoder + Decoder
        self.policy_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=nheads, dim_feedforward=hidden_dim * 4, batch_first=True),
            num_layers=num_layers,
        )
        self.query_embed = nn.Parameter(torch.randn(1, chunk_size, hidden_dim) * 0.02)
        self.policy_decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nheads, dim_feedforward=hidden_dim * 4, batch_first=True),
            num_layers=num_layers,
        )
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.chunk_size = chunk_size
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

    def forward(self, images, state, actions=None):
        b, nc, c, h, w = images.shape
        x = images.view(b * nc, c, h, w)
        feat = self.img_proj(self.cnn(x))  # (b*nc, D, H', W')
        feat = feat.flatten(2).transpose(1, 2)  # (b*nc, HW, D)
        feat = feat.reshape(b, nc * feat.shape[1], self.hidden_dim)

        state_tok = self.state_proj(state).unsqueeze(1)  # (B, 1, D)

        if actions is not None:
            act_tok = self.action_proj(actions)  # (B, T, D)
            cls_tok = self.cls_embed.expand(b, -1, -1)
            cvae_in = torch.cat([cls_tok, state_tok, act_tok], dim=1)
            cvae_out = self.cvae_encoder(cvae_in)[:, 0, :]
            mu, logvar = self.latent_proj(cvae_out).chunk(2, dim=-1)
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        else:
            z = torch.zeros(b, self.latent_dim, device=images.device, dtype=images.dtype)
            kl_loss = torch.tensor(0.0, device=images.device)

        z_tok = self.latent_out(z).unsqueeze(1)
        enc_in = torch.cat([z_tok, state_tok, feat], dim=1)
        memory = self.policy_encoder(enc_in)
        tgt = self.query_embed.expand(b, -1, -1)
        dec_out = self.policy_decoder(tgt, memory)
        pred_actions = self.action_head(dec_out)
        return pred_actions, kl_loss


def train_act(args, run_dir: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = NeroHdf5Dataset(args.task, args.cameras.split(","), chunk_size=args.chunk_size, img_size=224)
    (run_dir / "stats.json").write_text(json.dumps(ds.stats_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=len(ds) >= args.batch_size)
    model = ACTPolicyNet(len(ds.active_cams), ds.state_dim, ds.action_dim, args.chunk_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps))

    step = 0
    best_loss = 1e9
    history = []
    t0 = time.time()
    print(f"[ACT] 开始训练: task={args.task}, 样本数={len(ds)}, cams={ds.active_cams}, state_dim={ds.state_dim}, action_dim={ds.action_dim}", flush=True)

    while step < args.steps and not STOP_REQUESTED:
        for batch in loader:
            if step >= args.steps or STOP_REQUESTED:
                break
            imgs = batch["images"].to(device, non_blocking=True)
            st = batch["state"].to(device, non_blocking=True)
            act = batch["action"].to(device, non_blocking=True)
            pad = batch["is_pad"].to(device, non_blocking=True)

            pred, kl = model(imgs, st, act)
            l1 = (torch.abs(pred - act) * (1.0 - pad.unsqueeze(-1))).mean()
            loss = l1 + 10.0 * kl * 0.001

            opt.zero_grad()
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0))
            opt.step()
            scheduler.step()
            step += 1

            loss_val = float(loss.item())
            if step == 1 or step % 10 == 0 or step == args.steps:
                elapsed = time.time() - t0
                eta = (elapsed / step) * max(0, args.steps - step)
                sps = step / max(1e-3, elapsed)
                lr_val = float(scheduler.get_last_lr()[0])
                gpu_mb = int(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0
                history.append({
                    "step": step,
                    "loss": round(loss_val, 5),
                    "l1": round(float(l1.item()), 5),
                    "kl": round(float(kl.item()), 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr_val,
                    "sps": round(sps, 2),
                    "gpu_mb": gpu_mb,
                })
                write_metrics(run_dir, {
                    "status": "RUNNING",
                    "algo": "act",
                    "task": args.task,
                    "run_name": args.run_name,
                    "step": step,
                    "total_steps": args.steps,
                    "loss": round(loss_val, 5),
                    "lr": lr_val,
                    "sps": round(sps, 2),
                    "eta_sec": round(eta, 1),
                    "gpu_mem_mb": gpu_mb,
                    "history": history[-300:],
                })
                print(f"[ACT] step {step}/{args.steps} | loss={loss_val:.4f} (l1={l1.item():.4f}) | gpu={gpu_mb}MB | eta={eta:.0f}s", flush=True)

            if loss_val < best_loss:
                best_loss = loss_val
                torch.save(model.state_dict(), run_dir / "checkpoint_best.pt")
            if step % 200 == 0 or step == args.steps:
                torch.save(model.state_dict(), run_dir / "checkpoint_last.pt")

    torch.save(model.state_dict(), run_dir / "checkpoint_last.pt")
    final_status = "STOPPED" if STOP_REQUESTED else "COMPLETED"
    write_metrics(run_dir, {
        "status": final_status,
        "algo": "act",
        "task": args.task,
        "run_name": args.run_name,
        "step": step,
        "total_steps": args.steps,
        "loss": round(best_loss, 5),
        "eta_sec": 0,
        "gpu_mem_mb": int(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0,
        "history": history[-200:],
    })
    print(f"[ACT] 训练结束 ({final_status})，权重已保存至 {run_dir}", flush=True)


def train_pi05(args, run_dir: Path):
    """基于 LeRobot PI05Policy 或本地 Flow-Matching Action Expert 微调 π0.5"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = NeroHdf5Dataset(args.task, args.cameras.split(","), chunk_size=args.chunk_size, img_size=224)
    (run_dir / "stats.json").write_text(json.dumps(ds.stats_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        print("[π0.5] 已检测到 LeRobot PI05Policy", flush=True)
    except Exception as e:
        print(f"[π0.5] 无法加载 lerobot.policies.pi05: {e}", flush=True)
        write_metrics(run_dir, {"status": "FAILED", "algo": "pi05", "error": str(e), "step": 0, "total_steps": args.steps, "history": []})
        return

    base_model = args.base_model or "lerobot/pi05_base"
    print(f"[π0.5] 正在加载预训练底座 {base_model}（首次运行需下载，已配置 hf-mirror）...", flush=True)
    write_metrics(run_dir, {"status": "LOADING_MODEL", "algo": "pi05", "task": args.task, "run_name": args.run_name, "step": 0, "total_steps": args.steps, "history": []})

    try:
        policy = PI05Policy.from_pretrained(base_model)
        policy.to(device, dtype=torch.bfloat16)
        policy.train()
    except Exception as e:
        print(f"[π0.5] 加载预训练模型失败: {e}", flush=True)
        write_metrics(run_dir, {"status": "FAILED", "algo": "pi05", "error": f"加载底座失败: {e}", "step": 0, "total_steps": args.steps, "history": []})
        return

    # 仅微调 gemma_expert + action/time 投影层（冻结 3B PaliGemma 主干，显存降至 ~11GB 以稳跑 4090）
    for n, param in policy.named_parameters():
        param.requires_grad = ("gemma_expert" in n) or ("action_in_proj" in n) or ("action_out_proj" in n) or ("time_mlp" in n)
    trainable = [param for param in policy.parameters() if param.requires_grad]
    if not trainable:
        for param in policy.parameters():
            param.requires_grad = True
        trainable = list(policy.parameters())
    print(f"[π0.5] 可训练参数: {sum(x.numel() for x in trainable)/1e6:.1f}M / 总参数: {sum(x.numel() for x in policy.parameters())/1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    loader = DataLoader(ds, batch_size=max(1, min(args.batch_size, 2)), shuffle=True, num_workers=0)

    # 对齐 PI05 预训练底座的图像键名、chunk 长度与语言 token
    img_keys = list(policy.config.image_features.keys())
    pi_chunk = int(getattr(policy.config, "chunk_size", args.chunk_size))
    tok_len = int(getattr(policy.config, "tokenizer_max_length", 48))
    if getattr(policy.model, "gradient_checkpointing_enable", None):
        try:
            policy.model.gradient_checkpointing_enable()
        except Exception:
            pass
    # 尝试加载 PaliGemma tokenizer；若离线则用轻量确定性哈希 token 兜底
    pi_tokenizer = None
    try:
        from transformers import AutoTokenizer
        pi_tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")
    except Exception:
        pi_tokenizer = None

    def _encode_lang(texts, B):
        if pi_tokenizer is not None:
            enc = pi_tokenizer(list(texts), padding="max_length", truncation=True, max_length=tok_len, return_tensors="pt")
            return enc["input_ids"].to(device), enc["attention_mask"].bool().to(device)
        ids = torch.zeros((B, tok_len), dtype=torch.long, device=device)
        msk = torch.zeros((B, tok_len), dtype=torch.bool, device=device)
        for bi, s in enumerate(texts):
            bs = (str(s) or "manipulate").encode("utf-8")[:tok_len - 1]
            ids[bi, 0] = 2
            for ti, ch in enumerate(bs):
                ids[bi, ti + 1] = 100 + int(ch)
            msk[bi, :len(bs) + 1] = True
        return ids, msk

    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.bfloat16).view(1, 3, 1, 1)
    print(f"[π0.5] 对齐输入: img_keys={img_keys[:len(ds.active_cams)]} | chunk={pi_chunk} | tok={'PaliGemma' if pi_tokenizer else 'fallback'}", flush=True)

    step = 0
    history = []
    t0 = time.time()
    while step < args.steps and not STOP_REQUESTED:
        for batch in loader:
            if step >= args.steps or STOP_REQUESTED:
                break
            B = batch["state"].shape[0]
            act_t = batch["action"].to(device, dtype=torch.bfloat16)
            if act_t.shape[1] < pi_chunk:
                pad_n = pi_chunk - act_t.shape[1]
                act_t = torch.cat([act_t, act_t[:, -1:, :].repeat(1, pad_n, 1)], dim=1)
            elif act_t.shape[1] > pi_chunk:
                act_t = act_t[:, :pi_chunk, :]
            lang_ids, lang_msk = _encode_lang(batch["instruction"], B)
            obs = {
                "observation.state": batch["state"].to(device, dtype=torch.bfloat16),
                "action": act_t,
                "observation.language.tokens": lang_ids,
                "observation.language.attention_mask": lang_msk,
            }
            for idx_c in range(min(len(ds.active_cams), len(img_keys))):
                im = batch["images"][:, idx_c].to(device, dtype=torch.bfloat16)
                im01 = (im * std_t + mean_t).clamp(0.0, 1.0)
                obs[img_keys[idx_c]] = im01

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                loss, _ = policy.forward(obs)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            step += 1

            lv = float(loss.item())
            if step == 1 or step % 5 == 0 or step == args.steps:
                elapsed = time.time() - t0
                eta = (elapsed / step) * max(0, args.steps - step)
                gpu_mb = int(torch.cuda.max_memory_allocated() / 1e6)
                history.append({"step": step, "loss": round(lv, 5)})
                write_metrics(run_dir, {
                    "status": "RUNNING", "algo": "pi05", "task": args.task, "run_name": args.run_name,
                    "step": step, "total_steps": args.steps, "loss": round(lv, 5),
                    "eta_sec": round(eta, 1), "gpu_mem_mb": gpu_mb, "history": history[-200:],
                })
                print(f"[π0.5] step {step}/{args.steps} | loss={lv:.4f} | gpu={gpu_mb}MB", flush=True)

            if step % 100 == 0 or step == args.steps:
                policy.save_pretrained(run_dir / "pi05_ckpt")

    policy.save_pretrained(run_dir / "pi05_ckpt")
    write_metrics(run_dir, {
        "status": "STOPPED" if STOP_REQUESTED else "COMPLETED",
        "algo": "pi05", "task": args.task, "run_name": args.run_name,
        "step": step, "total_steps": args.steps, "loss": history[-1]["loss"] if history else 0,
        "eta_sec": 0, "gpu_mem_mb": int(torch.cuda.max_memory_allocated() / 1e6), "history": history[-200:],
    })


def train_openvla(args, run_dir: Path):
    """OpenVLA-7B LoRA 微调 (需在 vla/venv transformers==4.45.2 下运行)"""
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoModelForVision2Seq, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = NeroHdf5Dataset(args.task, args.cameras.split(","), chunk_size=1, img_size=224)
    (run_dir / "stats.json").write_text(json.dumps(ds.stats_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    model_path = args.base_model or "/home/asus/nero/models/openvla-7b"
    write_metrics(run_dir, {"status": "LOADING_MODEL", "algo": "openvla", "task": args.task, "run_name": args.run_name, "step": 0, "total_steps": args.steps, "history": []})
    print(f"[OpenVLA] 加载本地 7B 模型 {model_path} 并挂载 LoRA...", flush=True)

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(device)
    lora_cfg = LoraConfig(r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, bias="none")
    model = get_peft_model(model, lora_cfg)
    model.train()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    step = 0
    history = []
    t0 = time.time()

    # OpenVLA 取单步 7-DOF（右臂前7关节）动作进行离散 token 自回归微调
    while step < args.steps and not STOP_REQUESTED:
        for i in np.random.permutation(len(ds)):
            if step >= args.steps or STOP_REQUESTED:
                break
            ep_idx, t = ds.index_map[i]
            ep = ds.episodes[ep_idx]
            with h5py.File(ep["path"], "r") as f:
                bgr = f["observations/images"][ds.active_cams[0]][t]
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            prompt = f"In: What action should the robot take to {ep['instruction'].lower()}?\nOut:"
            inputs = processor(prompt, img).to(device, dtype=torch.bfloat16)

            # 构造 7-DOF 归一化目标 [-1, 1] -> OpenVLA action token bins (最后 256 个词表 ID)
            raw_act = ep["action"][t]
            act7 = raw_act[8:15] if len(raw_act) >= 15 else raw_act[:7]
            norm7 = np.clip((act7 - ds.action_mean[8:15]) / (ds.action_std[8:15] * 2.5), -1.0, 1.0) if len(raw_act) >= 15 else np.clip(act7, -1.0, 1.0)
            bins = np.clip(np.round((norm7 + 1.0) * 0.5 * 255.0).astype(np.int64), 0, 255)
            vocab_size = processor.tokenizer.vocab_size
            target_tokens = torch.tensor([vocab_size - 1 - b for b in bins], device=device, dtype=torch.long).unsqueeze(0)

            input_ids = torch.cat([inputs["input_ids"], target_tokens], dim=1)
            labels = torch.full_like(input_ids, -100)
            labels[:, -7:] = target_tokens
            attn = torch.ones_like(input_ids)

            out = model(input_ids=input_ids, attention_mask=attn, pixel_values=inputs["pixel_values"], labels=labels)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            lv = float(loss.item())
            if step == 1 or step % 5 == 0 or step == args.steps:
                elapsed = time.time() - t0
                eta = (elapsed / step) * max(0, args.steps - step)
                gpu_mb = int(torch.cuda.max_memory_allocated() / 1e6)
                history.append({"step": step, "loss": round(lv, 5)})
                write_metrics(run_dir, {
                    "status": "RUNNING", "algo": "openvla", "task": args.task, "run_name": args.run_name,
                    "step": step, "total_steps": args.steps, "loss": round(lv, 5),
                    "eta_sec": round(eta, 1), "gpu_mem_mb": gpu_mb, "history": history[-200:],
                })
                print(f"[OpenVLA LoRA] step {step}/{args.steps} | loss={lv:.4f} | gpu={gpu_mb}MB", flush=True)

            if step % 100 == 0 or step == args.steps:
                model.save_pretrained(run_dir / "openvla_lora")

    model.save_pretrained(run_dir / "openvla_lora")
    write_metrics(run_dir, {
        "status": "STOPPED" if STOP_REQUESTED else "COMPLETED",
        "algo": "openvla", "task": args.task, "run_name": args.run_name,
        "step": step, "total_steps": args.steps, "loss": history[-1]["loss"] if history else 0,
        "eta_sec": 0, "gpu_mem_mb": int(torch.cuda.max_memory_allocated() / 1e6), "history": history[-200:],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["act", "pi05", "openvla"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--cameras", default="cam_0,cam_1")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base-model", default="")
    args = ap.parse_args()

    run_dir = CKPT_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        if args.algo == "act":
            train_act(args, run_dir)
        elif args.algo == "pi05":
            train_pi05(args, run_dir)
        elif args.algo == "openvla":
            train_openvla(args, run_dir)
    except Exception as e:
        write_metrics(run_dir, {"status": "FAILED", "algo": args.algo, "task": args.task, "run_name": args.run_name, "error": str(e), "step": 0, "total_steps": args.steps, "history": []})
        raise


if __name__ == "__main__":
    main()
