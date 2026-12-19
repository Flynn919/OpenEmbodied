#!/usr/bin/env bash
# NERO 具身数采/训练/推理平台 —— 一键启动脚本
# 用法: bash ~/start_nero.sh
set -u

# 若从桌面 "Run as a program" 无终端启动，自动弹出终端窗口展示进度
if [ ! -t 1 ] && [ -z "${NERO_IN_TERM:-}" ] && [ -z "${SSH_CONNECTION:-}" ] && command -v gnome-terminal >/dev/null 2>&1; then
  export DISPLAY="${DISPLAY:-:0}"
  exec env NERO_IN_TERM=1 gnome-terminal --title="OpenEmbodied 平台启动" -- bash -c "'$0'; echo; read -p '按回车键关闭窗口...'"
fi

SUDO_PASS="Yousa@290"
NERO_HOME="/home/asus/nero"

echo "[1/6] 清理旧进程..."
NERO_QUIET_POPUP=1 bash "$NERO_HOME/stop_all.sh"
sleep 1

echo "[2/6] 按硬件序列号绑定并拉起 CAN 接口 (can0~can3, 1Mbps)..."
echo "$SUDO_PASS" | sudo -S bash -c '
declare -A MAP=(
  ["002D00224848571920303438"]="can0"
  ["003000385547571120343930"]="can1"
  ["004900434C48570820373330"]="can2"
  ["0049002F4C48570820373330"]="can3"
)
idx=0
for iface in $(ls /sys/class/net/ | grep "^can"); do
  ip link set "$iface" down 2>/dev/null || true
  ip link set "$iface" name "cantmp$idx" 2>/dev/null || true
  idx=$((idx+1))
done
for iface in $(ls /sys/class/net/ | grep "^cantmp"); do
  dev=$(readlink -f "/sys/class/net/$iface/device/.." 2>/dev/null)
  sn=$(cat "$dev/serial" 2>/dev/null)
  tgt="${MAP[$sn]:-}"
  if [ -n "$tgt" ]; then
    ip link set "$iface" name "$tgt"
  fi
done
for c in can0 can1 can2 can3; do
  ip link set "$c" up type can bitrate 1000000 2>/dev/null || true
done
'
ip -o link show type can | awk -F': ' '{print "  -", $2}'

echo "[3/6] 停止冲突服务 cam-stream.service (如有)..."
if systemctl is-active --quiet cam-stream.service 2>/dev/null; then
  echo "$SUDO_PASS" | sudo -S systemctl stop cam-stream.service 2>/dev/null || true
fi

echo "[4/6] 加载 ROS2 + Conda 环境并启动双臂驱动..."
UMA_ENV="source $NERO_HOME/env.sh; source /home/asus/miniconda3/etc/profile.d/conda.sh; conda activate uma; source /opt/ros/humble/setup.bash; source $NERO_HOME/src/arm/uma/install/setup.bash"
ROS_ENV="source $NERO_HOME/env.sh; source $NERO_HOME/src/arm/uma/install/setup.bash"

nohup bash -lc "$UMA_ENV && ros2 launch uma_bringup demo_nero_horizontal.launch.py backend:=cpp side:=right right_arm_port:=can0 right_port_name:=can2 profile_path:=$NERO_HOME/src/arm/uma/install/uma_bringup/share/uma_bringup/config/nero_herizontal.yaml start_arm:=true start_teleop:=false speed_percent:=10" > /tmp/launch_right.log 2>&1 &
sleep 0.5
nohup bash -lc "$UMA_ENV && ros2 launch uma_bringup demo_nero_horizontal.launch.py backend:=cpp side:=left left_arm_port:=can1 left_port_name:=can3 profile_path:=$NERO_HOME/src/arm/uma/install/uma_bringup/share/uma_bringup/config/nero_herizontal_left.yaml start_arm:=true start_teleop:=false start_recording_control:=false speed_percent:=10" > /tmp/launch_left.log 2>&1 &
sleep 1.0

echo "[5/6] 启动深度相机、Revo2 灵巧手桥接与 8091 WebUI..."
nohup bash -lc "$ROS_ENV && python3 $NERO_HOME/bin/depth_publisher.py" > /tmp/depth_pub.log 2>&1 &
sleep 1.5
RIGHT_EFF=$(python3 -c 'import json; print(json.load(open("/home/asus/nero/models/right_effector.json")).get("right_effector","revo2_ws"))' 2>/dev/null || echo "revo2_ws")
echo "  -> 右臂末端模式: $RIGHT_EFF"
if [ "$RIGHT_EFF" = "revo2_ws" ]; then
  nohup bash -lc "$ROS_ENV && python3 $NERO_HOME/bin/hand_ros.py --arm 10.90.0.150" > /tmp/hand_ros.log 2>&1 &
fi
sleep 0.5
nohup bash -lc "$ROS_ENV && python3 $NERO_HOME/webui/collect_app.py" > /tmp/collect_app.log 2>&1 &

echo "[6/6] 启动双臂直接映射遥操 (默认暂停，可在网页一键开启)..."
nohup bash -lc "$ROS_ENV && python3 $NERO_HOME/bin/direct_joint_teleop.py --side right --effector $RIGHT_EFF --signs=-1.0,-1.0,1.0 --scales=1.0,1.0,1.0 --joy-signs=-1.0,1.0,1.0 --joy-swap" > /home/asus/nero/logs/direct_right.log 2>&1 &
nohup bash -lc "$ROS_ENV && python3 $NERO_HOME/bin/direct_joint_teleop.py --side left --effector agx_gripper --signs=-1.0,1.0,-1.0 --scales=1.0,1.0,1.0 --joy-swap" > /home/asus/nero/logs/direct_left.log 2>&1 &

echo "等待节点就绪 (6秒)..."
sleep 6
echo "=== 平台健康状态 (http://10.120.79.242:8091/) ==="
HEALTH_TXT=$(curl -s http://127.0.0.1:8091/api/status | python3 -c "import sys,json; d=json.load(sys.stdin); h=d.get('health',{}); cams=', '.join(f'{k}:{\"在线\" if v.get(\"online\") else \"离线\"}' for k,v in h.get('cameras',{}).items()); print(f'WebUI: http://10.120.79.242:8091/\n左臂 CAN1: {h.get(\"left_arm\")}\n右臂 CAN0: {h.get(\"right_arm\")}\n右夹爪: {h.get(\"right_gripper\")}\n相机: {cams}')" 2>/dev/null || echo "WebUI 尚未就绪，请检查 /tmp/collect_app.log")
echo "$HEALTH_TXT"
if [ -z "${SSH_CONNECTION:-}" ] && command -v zenity >/dev/null 2>&1; then
  DISPLAY="${DISPLAY:-:0}" zenity --info --title="OpenEmbodied 平台已启动" --width=360 --text="$HEALTH_TXT" 2>/dev/null &
fi
