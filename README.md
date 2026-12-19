<div align="center">

<img src="assets/hero_banner.jpg" alt="OpenEmbodied Banner" width="100%" style="border-radius: 12px;" />

# OpenEmbodied · 具身智能数推一体平台

**面向双臂灵巧操作的端到端具身智能数据采集 · 治理 · 策略训练 · 真机推理 · MuJoCo 仿真 · 设备标定一体化 Web 控制台**

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg)](LICENSE)
[![ROS2 Humble](https://img.shields.io/badge/ROS2-Humble-22314E.svg?logo=ros)](https://docs.ros.org/en/humble/)
[![MuJoCo 3.17](https://img.shields.io/badge/MuJoCo-3.17-10b981.svg)](https://mujoco.org/)
[![LeRobot](https://img.shields.io/badge/LeRobot-ACT%20%7C%20Diffusion%20%7C%20%CF%800.5-6366f1.svg)](https://github.com/huggingface/lerobot)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python)](https://www.python.org/)

[在线项目介绍页 (GitHub Pages)](https://Flynn919.github.io/OpenEmbodied/) · [快速开始](#-快速开始) · [系统架构](#-系统架构) · [六大核心模块](#-六大核心模块) · [硬件拓扑](#-硬件与总线拓扑)

</div>

---

## ✨ 项目简介

**OpenEmbodied** 是一套轻量、开放、全链路打通的**具身智能数据采集与策略推演一体化平台**，专为双 7-DOF 机械臂（NERO）+ 多视角 RGB-D 视觉 + 异构末端执行器（**平行夹爪 / Revo2 五指触觉灵巧手**）打造。

无需繁琐的终端命令切换，通过浏览器即可一站式完成：
- **30 Hz 多模态同步采集**：3 路 RGB + 3 路伪彩深度 + 双 7-DOF 关节 + 夹爪 / Revo2 6 通道关节与 5 指电容触觉实时同步落盘（HDF5）。
- **数据集质检与 LeRobot v2.1 导出**：逐条回放、自动质检打标（合格 / 不合格）、一键转换为标准 LeRobot v2.1 格式。
- **多策略边缘 GPU 训练与监控**：支持 **ACT / Diffusion / OpenVLA / π0.5 (`PI05Policy`)**，实时 Loss / EMA / Grad Norm / VRAM 曲线与弹窗放大检视。
- **在线真机闭环推理 & MuJoCo 双臂 3D 仿真推演**：支持真机安全限幅闭环执行，同时内置基于 `mujoco.MjSpec` 动态装配的双 7-DOF 机械臂 + Revo2 灵巧手 / 夹爪 3D 数字孪生仿真环境。
- **可视化初始位姿 3D 标定 & 零力拖动示教**：内嵌 **~4 ms/帧** MuJoCo EGL 3D 交互视窗，支持 7 轴滑条微调、左右镜像联动，并直连 NERO 底层 CAN **零力拖动（带重力补偿）**，拖好即锁、一键保存为全局 Home 位姿。

---

## 📸 平台界面预览

| 01 采集工作台 · 6路视觉 + Revo2 五指触觉可视化 | 05/06 MuJoCo 双臂 3D 仿真 & 初始位姿标定 |
| :---: | :---: |
| <img src="assets/ui_collect_tactile.png" alt="采集工作台与五指触觉" width="100%"/> | <img src="assets/mujoco_dual_arm_3d.jpg" alt="MuJoCo双臂3D模型" width="100%"/> |

---

## 🏗 系统架构

```mermaid
flowchart TB
    subgraph L4["应用层 · Web 控制台 (Flask + HTML5 · :8091)"]
        T1["01 采集工作台"]
        T2["02 数据质检与导出"]
        T3["03 策略训练监控"]
        T4["04 在线真机推理"]
        T5["05 MuJoCo 仿真推演"]
        T6["06 设备标定与零力拖动"]
    end

    subgraph L3["边缘计算与算法层 (Python 3.10 · CUDA · MuJoCo 3.17)"]
        REC["30Hz 多模态同步录制 (HDF5 → LeRobot v2.1)"]
        TRAIN["策略训练引擎 (ACT / Diffusion / OpenVLA / π0.5)"]
        INF["真机闭环推理 (单步安全限幅)"]
        SIM["MuJoCo MjSpec 双臂 3D 渲染与推演 (~4ms/帧)"]
    end

    subgraph L2["通信与中间件层 (ROS2 Humble DDS + SocketCAN + WebSocket)"]
        ROS["ROS2 Topics & Services (/feedback/*, /control/*, /drag_mode_*)"]
        CAN["4 路 1Mbps SocketCAN (udev 硬件序列号固定绑定)"]
        WS["Revo2 灵巧手 WebSocket (:9090/ws) + 触觉推流"]
    end

    subgraph L1["物理感知与执行层"]
        ARM["双 7-DOF NERO 机械臂 (can0 / can1)"]
        UMA["双主手示教器 (can2 / can3 · 200Hz 映射)"]
        EFF["异构末端 (左平行夹爪 · 右 Revo2 灵巧手/夹爪热切换)"]
        CAM["3× Orbbec RGB-D 深度相机 (SN 绑定 + 180° 倒装纠偏)"]
    end

    L4 <--> L3
    L3 <--> L2
    L2 <--> L1
```

---

## 🧩 六大核心模块

| 编号 | 模块名称 | 核心能力 |
| :---: | :--- | :--- |
| **01** | **采集工作台** | 3× RGB + 3× Depth 实时预览与 180° 倒装纠偏；双臂遥操开关；示教器外侧键一键启停录制；右臂末端（平行夹爪 / Revo2 灵巧手）热切换；Revo2 五指电容触觉热力图、法向/切向力与接近觉实时可视化。 |
| **02** | **数据质检与导出** | HDF5 轨迹列表浏览、多视角帧回放、独立合格/不合格质检打标、坏轨迹删除、一键导出标准 **LeRobot v2.1** 数据集。 |
| **03** | **策略训练监控** | 支持 ACT / Diffusion / OpenVLA / π0.5 (`lerobot/pi05_base`)；实时绘制 Total Loss、EMA、Action L1/KL、Grad Norm、LR、VRAM 曲线；支持弹窗高清大图十字准线检视与完整日志/权重管理。 |
| **04** | **在线真机推理** | 加载已训练权重执行真机闭环 Rollout；支持控制频率、重规划步数（Horizon）、单步限幅（rad/step）安全保护；实时绘制预测 vs 实际关节曲线并记录真机评估历史。 |
| **05** | **MuJoCo 仿真推演** | 基于 `mujoco.MjSpec` 动态构建双 7-DOF 机械臂工作站（支持右臂 Revo2 灵巧手 / 平行夹爪切换 + 腕部双目相机 + 红物块/蓝托盘场景），离线验证策略模型安全性与成功率。 |
| **06** | **设备标定与零力拖动** | 实时监控双臂、CAN 总线与深度相机健康度；内置 **MuJoCo 3D 交互模型 + J1–J7 滑条**标定初始位姿；支持 NERO V1.12+ 底层 **零力拖动（带重力补偿）**，手动拖好后锁定并一键持久化到 `home_pose.json`。 |

---

## 🔌 硬件与总线拓扑

| 逻辑接口 | 绑定设备 | 协议 / 速率 | 说明 |
| :--- | :--- | :--- | :--- |
| `can0` | 右臂 NERO 7-DOF | SocketCAN · 1 Mbps | 通过 `99-nero-can.rules` 按 USB 序列号固定绑定 |
| `can1` | 左臂 NERO 7-DOF | SocketCAN · 1 Mbps | 避免重启后 `can0~can3` 编号漂移或左右反位 |
| `can2` | 右手主手示教器 | SocketCAN · 1 Mbps | 200 Hz 增量锚定映射 + 摇杆控腕 + 外侧键启停录制 |
| `can3` | 左手主手示教器 | SocketCAN · 1 Mbps | 200 Hz 增量锚定映射 + 扳机线性控左夹爪 |
| `10.90.0.150:9090` | 右臂 Revo2 灵巧手 | WebSocket + HTTP | 6 通道手指位置速度控制 + 5 指电容触觉推流 |
| `cam_0 ~ cam_2` | 3× RGB-D 深度相机 | USB 3.0 · V4L2 + ROS2 | 按 V4L2 硬件 SN 精确绑定 RGB 与 Depth 话题 |

---

## 📁 目录结构

```text
OpenEmbodied/
├── webui/
│   ├── collect_app.py              # Flask + ROS2 控制台主服务（6大模块 API 与多模态采集）
│   ├── home_pose_renderer.py       # 专用 EGL 线程 MuJoCo 双臂 3D 实时渲染器 (~4ms/帧)
│   └── templates/
│       └── collect.html            # OpenEmbodied 6 标签页 Web 前端界面
├── bin/
│   ├── direct_joint_teleop.py      # 双臂 200Hz 关节直接映射遥操 + 灵巧手/夹爪控制 + Home 复位
│   ├── train_policy.py             # ACT / Diffusion / OpenVLA / π0.5 策略训练脚本
│   ├── infer_policy.py             # 真机闭环安全推理控制脚本
│   ├── sim_rollout.py              # MuJoCo MjSpec 双臂 3D 仿真推演引擎
│   ├── hdf5_to_lerobot.py          # HDF5 -> LeRobot v2.1 数据集转换工具
│   ├── depth_publisher.py          # 多路 Orbbec RGB-D 深度流 ROS2 发布节点
│   ├── hand_ros.py                 # Revo2 灵巧手与五指触觉 ROS2 桥接节点
│   ├── arm_selftest.py             # 机械臂 CAN 通信自检脚本
│   └── cam_capture3.py             # 三路相机抓拍测试工具
├── ros2_patches/
│   └── agx_arm_ctrl_single_node.py # 增强版 NERO ROS2 驱动（新增 /drag_mode_* 零力拖动与 V1.12 适配）
├── scripts/
│   ├── start_all.sh                # 全系统一键启动脚本（CAN / ROS2 / 相机 / 遥操 / WebUI）
│   ├── stop_all.sh                 # 一键安全停止脚本
│   └── env.sh                      # 环境变量配置
├── config/
│   ├── 99-nero-can.rules.example   # Linux udev 4 路 CAN 序列号固化绑定模板
│   └── home_pose.example.json      # 双臂初始位姿配置文件示例
├── docs/
│   └── index.html                  # GitHub Pages 项目展示官网（开箱即用）
├── assets/                         # 封面图与平台实拍截图
├── requirements.txt                # Python 依赖列表
├── LICENSE                         # MIT 开源协议
└── README.md
```

---

## 🚀 快速开始

### 1. 环境准备
- **操作系统**：Ubuntu 22.04 LTS + ROS2 Humble
- **Python 环境**：Python 3.10+，推荐分离 Web 控制台环境（`console` venv）与 GPU 训练/推理环境（`ml_venv`，含 PyTorch CUDA + LeRobot + MuJoCo 3.17）

```bash
# 克隆仓库
git clone https://github.com/Flynn919/OpenEmbodied.git
cd OpenEmbodied

# 安装核心 Python 依赖
pip install -r requirements.txt
```

### 2. 配置 CAN 总线固定绑定（推荐）
根据实际 USB-CAN 转换器的序列号修改 `config/99-nero-can.rules.example` 并安装到系统：
```bash
sudo cp config/99-nero-can.rules.example /etc/udev/rules.d/99-nero-can.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### 3. 启动全系统与 Web 控制台
```bash
# 一键拉起 CAN、双臂驱动、示教器映射、深度流与 WebUI
bash scripts/start_all.sh
```
启动后在浏览器访问：
```text
http://<主机IP>:8091/
```

---

## 🌐 启用 GitHub Pages 介绍页

本仓库已在 `docs/index.html` 内置完整的项目展示主页。上传到 GitHub 后：
1. 进入仓库 **Settings → Pages**
2. **Source** 选择 `Deploy from a branch`，Branch 选择 `main` 分支的 `/docs` 目录
3. 点击 **Save**，数分钟后即可通过 `https://Flynn919.github.io/OpenEmbodied/` 访问炫酷的在线项目主页！

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎 Star、Fork 与二次开发。
