"""Bridge ROS2 image topics to latest JPEG files for OpenPI inference.

Run this with the system ROS Python, not ``uv``:

    ROS_DOMAIN_ID=33 /usr/bin/python3 examples/tianji/ros_image_bridge.py

The OpenPI process can then run in its own Python environment and read the
latest files with ``--image-source files``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_system_default
from sensor_msgs.msg import Image


DEFAULT_TOPICS = {
    "orbbec_camera_front": "/orbbec_camera_front_left/color/image_raw",
    "camera_hand_left": "/camera_hand_left/image_raw",
}


def _qos_profile(reliability: str) -> QoSProfile:
    if reliability == "system_default":
        return qos_profile_system_default
    reliability_map = {
        "best_effort": ReliabilityPolicy.BEST_EFFORT,
        "reliable": ReliabilityPolicy.RELIABLE,
    }
    return QoSProfile(
        reliability=reliability_map[reliability],
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )


class ImageBridge(Node):
    def __init__(self, output_dir: Path, topics: dict[str, str], reliability: str):
        super().__init__("openpi_tianji_ros_image_bridge")
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.bridge = CvBridge()
        self.counts = {name: 0 for name in topics}
        self.last_report = time.time()

        qos = _qos_profile(reliability)
        self.get_logger().info(f"QoS reliability: {reliability}")
        for name, topic in topics.items():
            self.create_subscription(
                Image,
                topic,
                lambda msg, camera_name=name: self._image_callback(camera_name, msg),
                qos,
            )
            self.get_logger().info(f"{name} <- {topic}")

    def _image_callback(self, name: str, msg: Image) -> None:
        try:
            frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn(f"{name} cv_bridge failed: {exc}")
            return

        final_path = self.output_dir / f"{name}.jpg"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".jpg", dir=self.output_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            cv2.imwrite(str(tmp_path), frame_bgr)
            os.replace(tmp_path, final_path)
            self.counts[name] += 1
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

        now = time.time()
        if now - self.last_report >= 2.0:
            self.last_report = now
            self.get_logger().info(f"frames: {self.counts}")

    def report_idle(self) -> None:
        self.get_logger().info(f"waiting for frames: {self.counts}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/tmp/openpi_ros_images")
    parser.add_argument("--front-topic", default=DEFAULT_TOPICS["orbbec_camera_front"])
    parser.add_argument("--left-wrist-topic", default=DEFAULT_TOPICS["camera_hand_left"])
    parser.add_argument("--right-wrist-topic", default=None)
    parser.add_argument(
        "--qos-reliability",
        choices=["best_effort", "reliable", "system_default"],
        default="best_effort",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topics = {
        "orbbec_camera_front": args.front_topic,
        "camera_hand_left": args.left_wrist_topic,
    }
    if args.right_wrist_topic:
        topics["camera_hand_right"] = args.right_wrist_topic

    rclpy.init()
    node = ImageBridge(Path(args.output_dir), topics, args.qos_reliability)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=1.0)
            now = time.time()
            if now - node.last_report >= 2.0:
                node.last_report = now
                node.report_idle()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
