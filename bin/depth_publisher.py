#!/usr/bin/env python3
"""Orbbec Dabai DC1 多路深度发布节点（使用 Orbbec SDK v1）

自动发现所有 DaBai DC1 设备，只开启 DEPTH_SENSOR (640x400 Y16)，
应用 180° 倒装旋转后以 ROS2 sensor_msgs/Image (16UC1) 发布到:
  /ob_depth/cam_0, /ob_depth/cam_1, ...
"""
import os
import sys
import threading
import time

ORBBEC_LIB = "/home/asus/nero/src/camera/orbbec/pysdk_v1/install/lib"
if ORBBEC_LIB not in sys.path:
    sys.path.insert(0, ORBBEC_LIB)

import cv2
import numpy as np
import pyorbbecsdk as ob
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class DepthPublisher(Node):
    def __init__(self, rotate_180: bool = True):
        super().__init__("ob_depth_publisher")
        self.rotate_180 = rotate_180
        self._stop = threading.Event()
        self.ctx = ob.Context()
        devs = self.ctx.query_devices()
        count = devs.get_count()
        self.get_logger().info(f"发现 {count} 台 Orbbec 深度相机")

        self.workers = []
        for i in range(count):
            dev = devs.get_device_by_index(i)
            sn = dev.get_device_info().get_serial_number() or f"idx_{i}"
            topic = f"/ob_depth/cam_{i}"
            pub = self.create_publisher(Image, topic, 5)
            pub_sn = self.create_publisher(Image, '/ob_depth/sn_' + sn, 5)
            t = threading.Thread(
                target=self._cam_loop, args=(i, sn, dev, pub, pub_sn), daemon=True
            )
            t.start()
            self.workers.append(t)

    def _cam_loop(self, idx: int, sn: str, dev, pub, pub_sn):
        while rclpy.ok() and not self._stop.is_set():
            pipe = None
            try:
                pipe = ob.Pipeline(dev)
                cfg = ob.Config()
                pl = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
                prof = None
                for j in range(pl.get_count()):
                    p = pl.get_stream_profile_by_index(j).as_video_stream_profile()
                    if p.get_width() == 640 and p.get_fps() <= 15:
                        prof = p
                        break
                if prof is None:
                    prof = pl.get_default_video_stream_profile()
                cfg.enable_stream(prof)
                pipe.start(cfg)
                self.get_logger().info(
                    f"深度流已启动 cam_{idx} (sn={sn}) {prof.get_width()}x{prof.get_height()}@{prof.get_fps()}"
                )
                while rclpy.ok() and not self._stop.is_set():
                    fs = pipe.wait_for_frames(800)
                    if not fs:
                        continue
                    df = fs.get_depth_frame()
                    if df is None:
                        continue
                    h, w = df.get_height(), df.get_width()
                    arr = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(h, w)
                    if self.rotate_180:
                        arr = arr[::-1, ::-1]
                    arr = np.ascontiguousarray(arr)
                    msg = Image()
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.header.frame_id = f"cam_{idx}_{sn}"
                    msg.height = h
                    msg.width = w
                    msg.encoding = "16UC1"
                    msg.is_bigendian = 0
                    msg.step = w * 2
                    msg.data = arr.tobytes()
                    pub.publish(msg)
                    pub_sn.publish(msg)
            except Exception as e:
                self.get_logger().error(f"cam_{idx} 深度流异常，2秒后重试: {e}")
                time.sleep(2.0)
            finally:
                if pipe is not None:
                    try:
                        pipe.stop()
                    except Exception:
                        pass

    def destroy_node(self):
        self._stop.set()
        super().destroy_node()


def main():
    rclpy.init()
    node = DepthPublisher(rotate_180=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
