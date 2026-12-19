#!/usr/bin/env python3
"""机械臂 WebSocket → ROS2 话题桥接

订阅机械臂 Web 服务（ws://<arm>:9090/ws），发布：
  /hand/joint_states   sensor_msgs/JointState   (6 通道，0~1000)
  /hand/tactile        std_msgs/Float32MultiArray
                       5 指 × [法向 N, 切向 N, 方向 deg(-1=无效), 接近距离 mm]
  /arm/joint_states_ws sensor_msgs/JointState   (7 关节，弧度)
  /arm/tcp_pose_ws     geometry_msgs/PoseStamped
  /arm/status_json     std_msgs/String          (armStates 原样 JSON)

用法：
    python3 bin/hand_ros.py --arm 10.90.0.150
"""
import argparse
import asyncio
import json
import queue
import threading

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, String

try:
    import websockets
except ImportError:
    websockets = None

HAND_JOINTS = ["thumb_flex", "thumb_aux", "index", "middle", "ring", "little"]
HAND_KEYS = ["thumbFlex", "thumbAux", "index", "middle", "ring", "little"]
FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]


class WsBridge(Node):
    def __init__(self, arm_ip):
        super().__init__("arm_ws_bridge")
        self.arm_ip = arm_ip
        self.q = queue.Queue(maxsize=2000)

        self.pub_hand_js = self.create_publisher(JointState, "/hand/joint_states", 10)
        self.pub_touch = self.create_publisher(Float32MultiArray, "/hand/tactile", 10)
        self.pub_arm_js = self.create_publisher(JointState, "/arm/joint_states_ws", 10)
        self.pub_tcp = self.create_publisher(PoseStamped, "/arm/tcp_pose_ws", 10)
        self.pub_status = self.create_publisher(String, "/arm/status_json", 10)

        self.create_timer(0.01, self.drain)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._ws_thread, daemon=True)
        self._thread.start()
        self.get_logger().info("WS 桥接已启动: ws://%s:9090/ws" % arm_ip)

    # ---------- WebSocket 线程 ----------
    def _ws_thread(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._ws_main())
        except Exception as e:
            self.get_logger().error("WS 线程异常: %s" % e)
        finally:
            loop.close()

    async def _ws_main(self):
        url = "ws://%s:9090/ws" % self.arm_ip
        while not self._stop.is_set():
            try:
                async with websockets.connect(url, open_timeout=5) as ws:
                    for u in ("/tactileHandFeedback", "/jointStates",
                              "/poseStates", "/armStates"):
                        await ws.send(json.dumps({"uri": u, "data": {}}))
                    self.get_logger().info("WebSocket 已连接")
                    while not self._stop.is_set():
                        raw = await ws.recv()
                        try:
                            msg = json.loads(raw)
                        except Exception:
                            continue
                        try:
                            self.q.put_nowait(msg)
                        except queue.Full:
                            pass
            except Exception as e:
                self.get_logger().warning("WS 断开，2s 后重连: %s" % str(e)[:80])
                await asyncio.sleep(2)

    # ---------- 主线程派发 ----------
    def drain(self):
        now = self.get_clock().now().to_msg()
        for _ in range(200):
            try:
                msg = self.q.get_nowait()
            except queue.Empty:
                return
            uri = msg.get("uri")
            data = msg.get("data") or {}

            if uri == "/tactileHandFeedback":
                jp = data.get("jointPositions") or {}
                js = JointState()
                js.header.stamp = now
                js.name = HAND_JOINTS
                js.position = [float(jp.get(k, 0)) for k in HAND_KEYS]
                self.pub_hand_js.publish(js)

                arr = Float32MultiArray()
                arr.layout.dim = [MultiArrayDimension(
                    label="finger", size=len(FINGER_ORDER),
                    stride=4 * len(FINGER_ORDER))]
                by_name = {f.get("name"): f for f in data.get("fingers", [])}
                vals = []
                for fn in FINGER_ORDER:
                    f = by_name.get(fn) or {}
                    nf = float(f.get("normalForce") or 0) / 100.0
                    tf = float(f.get("tangentialForce") or 0) / 100.0
                    dg = int(f.get("directionDeg") or 0)
                    dg = -1.0 if dg >= 65535 else float(dg % 360)
                    px = int(f.get("proximity") or 0) & 0xFFFF
                    dist = 10.0 * (1.0 - px / 65535.0)
                    vals += [nf, tf, dg, dist]
                arr.data = vals
                self.pub_touch.publish(arr)

            elif uri == "/jointStates":
                js = JointState()
                js.header.stamp = now
                js.name = ["joint%d" % i for i in data.get("joint_ids", range(1, 8))]
                js.position = [float(x) for x in data.get("position", [])]
                js.velocity = [float(x) for x in data.get("velocity", [])]
                self.pub_arm_js.publish(js)

            elif uri == "/poseStates":
                ps = PoseStamped()
                ps.header.stamp = now
                ps.header.frame_id = "base_link"
                ps.pose.position.x = float(data.get("x", 0))
                ps.pose.position.y = float(data.get("y", 0))
                ps.pose.position.z = float(data.get("z", 0))
                import math
                roll = float(data.get("roll", 0))
                pitch = float(data.get("pitch", 0))
                yaw = float(data.get("yaw", 0))
                cr, sr = math.cos(roll / 2), math.sin(roll / 2)
                cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
                cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
                ps.pose.orientation.x = sr * cp * cy - cr * sp * sy
                ps.pose.orientation.y = cr * sp * cy + sr * cp * sy
                ps.pose.orientation.z = cr * cp * sy - sr * sp * cy
                ps.pose.orientation.w = cr * cp * cy + sr * sp * sy
                self.pub_tcp.publish(ps)

            elif uri == "/armStates":
                self.pub_status.publish(String(data=json.dumps(data, ensure_ascii=False)))

    def destroy_node(self):
        self._stop.set()
        super().destroy_node()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="10.90.0.150")
    args, _ = ap.parse_known_args()
    if websockets is None:
        print("缺 websockets 库")
        return 1
    rclpy.init()
    node = WsBridge(args.arm)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
