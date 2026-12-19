#!/usr/bin/env bash
# NERO 机械臂 + Orbbec 相机平台 —— 统一环境入口
# 用法：source ~/nero/env.sh
# 建议写入 ~/.bashrc，开终端即生效

export NERO_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NERO_WS="$NERO_HOME/src/arm/ros2_ws"
export NERO_ORBBEC="$NERO_HOME/src/camera/orbbec"

# --- ROS2 Humble ---
if [ -f /opt/ros/humble/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
fi

# --- ROS2 驱动工作空间 ---
if [ -f "$NERO_WS/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "$NERO_WS/install/setup.bash"
else
    echo "[nero] 工作空间未编译，执行: cd $NERO_WS && colcon build" >&2
fi

# --- Orbbec Python SDK ---
# 注意：Dabai DC1 没有 USB 序列号描述符，v2 SDK 枚举不到，必须用 v1
if [ -d "$NERO_ORBBEC/pysdk_v1/install/lib" ]; then
    export PYTHONPATH="$NERO_ORBBEC/pysdk_v1/install/lib:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$NERO_ORBBEC/pysdk_v1/install/lib:${LD_LIBRARY_PATH:-}"
fi

# --- 工程脚本 ---
export PATH="$NERO_HOME/bin:$PATH"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-88}"

echo "[nero] NERO_HOME=$NERO_HOME  ROS_DISTRO=${ROS_DISTRO:-none}"

export NERO_CAN="${NERO_CAN:-can0}"

# --- 双臂拓扑（本机两个 gs_usb 适配器，各接一条臂）---
export NERO_CAN_A="${NERO_CAN_A:-can0}"
export NERO_CAN_B="${NERO_CAN_B:-can1}"
export NERO_NS_A="${NERO_NS_A:-left}"
export NERO_NS_B="${NERO_NS_B:-right}"

# --- 六轴通用示教器（UMA_Control + UMA_SDK）---
export NERO_UMA="$NERO_HOME/src/arm/uma"
export UMA_SCRIPTS="$NERO_UMA/src/UMA_Control/uma_bringup/scripts"
export CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
export CONDA_ENV="${CONDA_ENV:-uma}"
export ROSDISTRO_INDEX_URL="${ROSDISTRO_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/rosdistro/index-v4.yaml}"

# 示教器快捷命令（按需加载，不干扰原有 ros2_ws 与系统 Python）
alias uma-find-can='bash "$UMA_SCRIPTS/find_all_can_port.sh"'
alias uma-can-config='bash "$UMA_SCRIPTS/can_config.sh"'
alias uma-start-dual-nero='bash "$UMA_SCRIPTS/start_dual_nero_cpp.sh"'
alias uma-start-single-nero='bash "$UMA_SCRIPTS/start_single_nero_cpp.sh"'
uma-env() {
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
    source /opt/ros/humble/setup.bash
    source "$NERO_UMA/install/setup.bash"
    echo "[nero/uma] Activated conda=$CONDA_ENV + workspace=$NERO_UMA"
}
