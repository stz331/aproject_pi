"""Serve latest TianJi ROS camera frames as JPEG over HTTP.

Run this on the robot, where ROS camera topics are published:

    source /opt/ros/humble/setup.bash
    export ROS_DOMAIN_ID=33
    /usr/bin/python3 image_http_bridge.py --host 0.0.0.0 --port 18080

Then the 4090 machine can read:

    http://192.168.5.100:18080/orbbec_camera_front.jpg
    http://192.168.5.100:18080/camera_hand_left.jpg
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Any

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
    return QoSProfile(
        reliability={
            "best_effort": ReliabilityPolicy.BEST_EFFORT,
            "reliable": ReliabilityPolicy.RELIABLE,
        }[reliability],
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )


class LatestImageStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._images: dict[str, bytes] = {}
        self._counts: dict[str, int] = {}
        self._updated_at: dict[str, float] = {}

    def put(self, name: str, jpg: bytes) -> None:
        with self._lock:
            self._images[name] = jpg
            self._counts[name] = self._counts.get(name, 0) + 1
            self._updated_at[name] = time.time()

    def get(self, name: str) -> bytes | None:
        with self._lock:
            return self._images.get(name)

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            return {
                name: {
                    "count": self._counts.get(name, 0),
                    "age_s": None if name not in self._updated_at else round(now - self._updated_at[name], 3),
                    "bytes": len(self._images[name]) if name in self._images else 0,
                }
                for name in sorted(set(self._counts) | set(self._images))
            }


class CameraNode(Node):
    def __init__(self, store: LatestImageStore, topics: dict[str, str], reliability: str, jpeg_quality: int):
        super().__init__("openpi_tianji_image_http_bridge")
        self.store = store
        self.bridge = CvBridge()
        self.jpeg_quality = int(jpeg_quality)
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
            self.get_logger().info(f"{name}.jpg <- {topic}")

    def _image_callback(self, name: str, msg: Image) -> None:
        try:
            frame_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                raise RuntimeError("cv2.imencode returned false")
        except Exception as exc:
            self.get_logger().warn(f"{name} encode failed: {exc}")
            return
        self.store.put(name, encoded.tobytes())
        self.counts[name] += 1
        now = time.time()
        if now - self.last_report >= 2.0:
            self.last_report = now
            self.get_logger().info(f"frames: {self.counts}")


def make_handler(store: LatestImageStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/status":
                import json

                payload = json.dumps(store.status()).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            name = self.path.strip("/")
            if name.endswith(".jpg"):
                name = name[:-4]
            image = store.get(name)
            if image is None:
                self.send_error(HTTPStatus.NOT_FOUND, f"No image yet: {name}")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(image)))
            self.end_headers()
            self.wfile.write(image)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--front-topic", default=DEFAULT_TOPICS["orbbec_camera_front"])
    parser.add_argument("--left-wrist-topic", default=DEFAULT_TOPICS["camera_hand_left"])
    parser.add_argument("--right-wrist-topic", default=None)
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable", "system_default"], default="best_effort")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    topics = {
        "orbbec_camera_front": args.front_topic,
        "camera_hand_left": args.left_wrist_topic,
    }
    if args.right_wrist_topic:
        topics["camera_hand_right"] = args.right_wrist_topic

    store = LatestImageStore()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"[HTTP] serving on http://{args.host}:{args.port}", flush=True)

    rclpy.init()
    node = CameraNode(store, topics, args.qos_reliability, args.jpeg_quality)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=1.0)
            now = time.time()
            if now - node.last_report >= 2.0:
                node.last_report = now
                node.get_logger().info(f"waiting for frames: {node.counts}")
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
