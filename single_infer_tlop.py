"""OpenPI inference for TianJi using the tlop teleop control stack.

This follows the xArm ``single_infer.py`` structure, but replaces xArm calls
with the TianJi teleop interfaces used by
``teleop_arm_waist_tianji_add_reset_ziyanzhuzhan_profile_bak1.py``:

* ``tlop.start(...)`` creates the arm controller.
* ``controller.get_psn()`` reads current left/right joint angles in radians.
* ``controller.get_matrix("L" / "R")`` reads current FK matrices.
* ``DualArmWaistIK.compute_ik(...)`` is used in arms-only mode: head and waist
  are fixed, and only arm joint commands are consumed.
* ``controller.step(left_joints, right_joints)`` sends joint commands.

By default this script is dry-run: it loads the policy, reads robot/cameras,
solves IK, and prints the command. Add ``--execute`` to actually move the arm.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


THIS_FILE = Path(__file__).resolve()
OPENPI_ROOT = THIS_FILE.parents[2]
PROJECT_ROOT = OPENPI_ROOT.parent

for dependency_path in (
    OPENPI_ROOT / "src",
    OPENPI_ROOT / "packages" / "openpi-client" / "src",
    Path("/home/server/pyroki/src"),
):
    sys.path.insert(0, str(dependency_path))

from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as train_config  # noqa: E402
from openpi_client import image_tools  # noqa: E402


DEFAULT_CHECKPOINT_DIR = "/home/server/aproject_pi/checkpoint/tianji_lora_lefthand_rot6d/5000"
MODE1_ACTION_DIM = 10
MODE1_ROTATION_FORMAT = "rot6d"


@dataclass
class TianJiTlopConfig:
    config_name: str = "pi05_tianji_lora_rot6d"
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    action_mode: int = 1
    teleop_root: str = "/home/server/aproject_pi/teleop_test_100"
    prompt: str = "pick up the metal component"
    image_source: str = "http"
    ros_domain_id: int = 33
    front_topic: str = "/orbbec_camera_front_left/color/image_raw"
    left_wrist_topic: str = "/camera_hand_left/image_raw"
    right_wrist_topic: str | None = None
    image_dir: str = "/tmp/openpi_ros_images"
    front_image_url: str = "http://10.10.12.1:18080/orbbec_camera_front.jpg"
    left_wrist_image_url: str = "http://10.10.12.1:18080/camera_hand_left.jpg"
    right_wrist_image_url: str | None = None
    front_camera: str = "/dev/orbbec_camera_front"
    left_wrist_camera: str = "/dev/camera_hand_left"
    right_wrist_camera: str | None = None
    camera_width: int = 224
    camera_height: int = 224
    control_hz: float = 5.0
    action_hz: float = 10.0
    max_steps: int = 30
    execute_steps: int = 30
    execute: bool = False
    max_xyz_delta_m: float = 0.03
    max_rot_delta_rad: float = 0.20
    grasp_threshold: float = 0.8
    open_threshold: float = 0.2
    finish_lift_delta_m: float = 0.10
    zero_right_arm: bool = True
    arms_only_ik: bool = True
    dummy_images: bool = False
    policy_dry_run: bool = False
    log_full_policy_output: bool = True
    record_debug_dir: str | None = None
    bridge_host: str = "127.0.0.1"
    bridge_port: int = 17088


def _camera_source(value: str):
    return int(value) if value.isdigit() else value


def _transform_to_rpy_pose(transform: np.ndarray) -> np.ndarray:
    pose = np.zeros(6, dtype=np.float32)
    pose[:3] = transform[:3, 3]
    pose[3:6] = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
    return pose


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / max(norm, 1e-8)


def _ortho6d_to_rotmat(ortho6d: np.ndarray) -> np.ndarray:
    x_raw = np.asarray(ortho6d[:3], dtype=np.float64)
    y_raw = np.asarray(ortho6d[3:6], dtype=np.float64)
    if not np.all(np.isfinite(ortho6d)):
        raise ValueError(f"Non-finite rotation-6D action: {ortho6d}")
    if np.linalg.norm(x_raw) < 1e-6 or np.linalg.norm(np.cross(x_raw, y_raw)) < 1e-6:
        raise ValueError(f"Degenerate rotation-6D action: {ortho6d}")
    x = _normalize_vector(x_raw)
    z = _normalize_vector(np.cross(x, y_raw))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def _mode1_observation_state(action_dim: int, gripper_state: float) -> np.ndarray:
    if action_dim != MODE1_ACTION_DIM:
        raise ValueError(
            f"Mode 1 rotation-6D requires action_dim={MODE1_ACTION_DIM}, got {action_dim}. "
            "Check that --config-name matches the training config."
        )
    state = np.zeros(action_dim, dtype=np.float32)
    state[3] = 1.0
    state[7] = 1.0
    state[9] = float(gripper_state)
    return state


def _validate_action_contract(cfg: TianJiTlopConfig, training_config) -> None:
    training_mode = getattr(training_config.data, "action_mode", None)
    rotation_format = getattr(training_config.data, "rotation_format", None)
    action_dim = training_config.model.action_dim

    errors = []
    if cfg.action_mode != 1:
        errors.append(f"inference action_mode must be 1, got {cfg.action_mode}")
    if training_mode != cfg.action_mode:
        errors.append(f"training action_mode={training_mode}, inference action_mode={cfg.action_mode}")
    if rotation_format != MODE1_ROTATION_FORMAT:
        errors.append(f"training rotation_format={rotation_format!r}, expected {MODE1_ROTATION_FORMAT!r}")
    if action_dim != MODE1_ACTION_DIM:
        errors.append(f"training action_dim={action_dim}, expected {MODE1_ACTION_DIM}")
    if errors:
        details = "\n  - ".join(errors)
        raise ValueError(
            "Training/inference action contract mismatch:\n"
            f"  - {details}\n"
            "Use config pi05_tianji_lora_rot6d with the matching rotation-6D checkpoint."
        )


def _validate_checkpoint_contract(cfg: TianJiTlopConfig, training_config) -> None:
    checkpoint_dir = Path(cfg.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    assets = training_config.data.assets
    asset_id = assets.asset_id or training_config.data.repo_id
    norm_stats_path = checkpoint_dir / "assets" / asset_id / "norm_stats.json"
    if not norm_stats_path.is_file():
        raise FileNotFoundError(f"Checkpoint norm stats not found: {norm_stats_path}")

    with norm_stats_path.open(encoding="utf-8") as f:
        payload = json.load(f)
    stats = payload.get("norm_stats", payload)
    expected_state_pose = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float64)

    errors = []
    for key in ("state", "actions"):
        values = stats.get(key, {}).get("mean")
        if not isinstance(values, list) or len(values) != MODE1_ACTION_DIM:
            length = None if not isinstance(values, list) else len(values)
            errors.append(f"checkpoint {key} norm dimension={length}, expected {MODE1_ACTION_DIM}")

    state_q01 = stats.get("state", {}).get("q01")
    state_q99 = stats.get("state", {}).get("q99")
    if not (
        isinstance(state_q01, list)
        and isinstance(state_q99, list)
        and len(state_q01) == MODE1_ACTION_DIM
        and len(state_q99) == MODE1_ACTION_DIM
        and np.allclose(state_q01[:9], expected_state_pose, atol=1e-5)
        and np.allclose(state_q99[:9], expected_state_pose, atol=1e-5)
    ):
        errors.append("checkpoint state stats do not match mode1 zero-pose/identity-rotation input")

    if errors:
        details = "\n  - ".join(errors)
        raise ValueError(
            "Checkpoint action contract mismatch:\n"
            f"  - {details}\n"
            f"Checked: {norm_stats_path}"
        )


def _validate_action_chunk(action_chunk: np.ndarray, action_dim: int) -> None:
    if action_chunk.ndim != 2 or action_chunk.shape[0] == 0 or action_chunk.shape[1] != action_dim:
        raise ValueError(
            f"Policy returned actions with shape {action_chunk.shape}; expected (horizon, {action_dim})"
        )
    if not np.all(np.isfinite(action_chunk)):
        raise ValueError("Policy returned NaN or Inf actions; execution stopped")


def _log_policy_output(
    *,
    step: int,
    action_chunk: np.ndarray,
    infer_ms: float,
    enabled: bool,
) -> None:
    if not enabled:
        return
    print(
        f"[PolicyOutput] step={step:04d} shape={action_chunk.shape} infer_ms={infer_ms:.1f}",
        flush=True,
    )
    for chunk_index, action in enumerate(action_chunk):
        print(
            f"[PolicyOutput] step={step:04d} chunk_index={chunk_index:03d} "
            f"action={json.dumps([float(value) for value in action])}",
            flush=True,
        )


def _transform_to_xyzwxyz(transform: np.ndarray) -> np.ndarray:
    x, y, z = transform[:3, 3]
    qx, qy, qz, qw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    return np.array([x, y, z, qw, qx, qy, qz], dtype=np.float64)


class CameraSet:
    def __init__(self, cfg: TianJiTlopConfig):
        self._cfg = cfg
        self._dummy_images = cfg.dummy_images
        self._width = cfg.camera_width
        self._height = cfg.camera_height
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._ros_node = None
        self._ros_executor = None
        self._ros_thread = None
        self._ros_lock = threading.Lock()
        self._ros_images: dict[str, np.ndarray] = {}
        if self._dummy_images:
            print("[Camera] dummy image mode enabled; no camera device will be opened.")
            return
        if cfg.image_source == "files":
            print(f"[Camera] reading latest ROS-bridge images from {cfg.image_dir}")
            return
        if cfg.image_source == "http":
            print("[Camera] reading images over HTTP:")
            print(f"  orbbec_camera_front <- {cfg.front_image_url}")
            print(f"  camera_hand_left <- {cfg.left_wrist_image_url}")
            if cfg.right_wrist_image_url:
                print(f"  camera_hand_right <- {cfg.right_wrist_image_url}")
            return
        if cfg.image_source == "ros":
            self._open_ros(cfg)
            return
        self._open("orbbec_camera_front", cfg.front_camera, cfg)
        self._open("camera_hand_left", cfg.left_wrist_camera, cfg)
        if cfg.right_wrist_camera:
            self._open("camera_hand_right", cfg.right_wrist_camera, cfg)

    def _open_ros(self, cfg: TianJiTlopConfig) -> None:
        os.environ.setdefault("ROS_DOMAIN_ID", str(cfg.ros_domain_id))
        try:
            import rclpy  # noqa: PLC0415
            from cv_bridge import CvBridge  # noqa: PLC0415
            from rclpy.executors import MultiThreadedExecutor  # noqa: PLC0415
            from rclpy.node import Node  # noqa: PLC0415
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: PLC0415
            from sensor_msgs.msg import Image  # noqa: PLC0415
        except Exception as exc:
            raise RuntimeError(
                "Failed to import ROS2 image dependencies. Make sure ROS2 is sourced and the Python "
                "environment matches ROS Humble's rclpy/cv_bridge. You can still use --image-source opencv "
                "with /dev/video* devices. Original error: "
                f"{exc}"
            ) from exc

        if not rclpy.ok():
            rclpy.init(args=None)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        class ImageNode(Node):
            pass

        self._bridge = CvBridge()
        self._ros_node = ImageNode("openpi_tianji_infer_images")
        topics = {
            "orbbec_camera_front": cfg.front_topic,
            "camera_hand_left": cfg.left_wrist_topic,
        }
        if cfg.right_wrist_topic:
            topics["camera_hand_right"] = cfg.right_wrist_topic

        for name, topic in topics.items():
            self._ros_node.create_subscription(
                Image,
                topic,
                lambda msg, camera_name=name: self._ros_image_callback(camera_name, msg),
                qos,
            )
            print(f"[Camera] ROS image subscription: {name} <- {topic}")

        self._ros_executor = MultiThreadedExecutor(num_threads=2)
        self._ros_executor.add_node(self._ros_node)
        self._ros_thread = threading.Thread(target=self._ros_executor.spin, daemon=True)
        self._ros_thread.start()

    def _ros_image_callback(self, name: str, msg) -> None:
        try:
            frame_bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_rgb = image_tools.convert_to_uint8(frame_rgb)
        except Exception as exc:
            print(f"[WARN] failed to decode ROS image {name}: {exc}")
            return
        with self._ros_lock:
            self._ros_images[name] = frame_rgb

    def _open(self, name: str, source: str, cfg: TianJiTlopConfig) -> None:
        cap = cv2.VideoCapture(_camera_source(source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            candidates = sorted(str(path) for path in Path("/dev").glob("video*"))
            candidates += [
                str(path)
                for path in (
                    Path("/dev/orbbec_camera_front"),
                    Path("/dev/camera_hand_left"),
                    Path("/dev/camera_hand_right"),
                )
                if path.exists()
            ]
            hint = ", ".join(candidates) if candidates else "no /dev/video* devices found"
            raise RuntimeError(
                f"Failed to open camera {name}: {source}. Available camera-like devices: {hint}. "
                "Pass --front-camera/--left-wrist-camera with the correct device, or use --dummy-images "
                "to test policy/IK without real images."
            )
        self._captures[name] = cap

    def flush(self, frames: int = 5) -> None:
        if self._dummy_images:
            return
        if self._cfg.image_source == "files":
            deadline = time.time() + 5.0
            required = {
                "orbbec_camera_front": Path(self._cfg.image_dir) / "orbbec_camera_front.jpg",
                "camera_hand_left": Path(self._cfg.image_dir) / "camera_hand_left.jpg",
            }
            while time.time() < deadline:
                if all(path.exists() for path in required.values()):
                    return
                time.sleep(0.02)
            missing = [name for name, path in required.items() if not path.exists()]
            raise RuntimeError(
                f"Timed out waiting for bridged image files in {self._cfg.image_dir}. "
                f"Missing: {missing}. Start the bridge with: "
                "ROS_DOMAIN_ID=33 /usr/bin/python3 examples/tianji/ros_image_bridge.py"
            )
        if self._cfg.image_source == "ros":
            deadline = time.time() + 5.0
            required = {"orbbec_camera_front", "camera_hand_left"}
            while time.time() < deadline:
                with self._ros_lock:
                    ready = required.issubset(self._ros_images)
                if ready:
                    return
                time.sleep(0.02)
            with self._ros_lock:
                got = sorted(self._ros_images)
            raise RuntimeError(
                "Timed out waiting for ROS image topics. "
                f"Need {sorted(required)}, got {got}. "
                f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')}"
            )
        if self._cfg.image_source == "http":
            deadline = time.time() + 5.0
            last_error = None
            while time.time() < deadline:
                try:
                    self.read()
                    return
                except Exception as exc:
                    last_error = exc
                    time.sleep(0.1)
            raise RuntimeError(f"Timed out waiting for HTTP camera images. Last error: {last_error}") from last_error
        for _ in range(frames):
            for cap in self._captures.values():
                cap.read()

    def read(self) -> dict[str, np.ndarray]:
        if self._dummy_images:
            dummy = np.zeros((self._height, self._width, 3), dtype=np.uint8)
            return {
                "orbbec_camera_front": dummy,
                "camera_hand_left": dummy,
            }
        if self._cfg.image_source == "files":
            paths = {
                "orbbec_camera_front": Path(self._cfg.image_dir) / "orbbec_camera_front.jpg",
                "camera_hand_left": Path(self._cfg.image_dir) / "camera_hand_left.jpg",
            }
            if self._cfg.right_wrist_topic:
                paths["camera_hand_right"] = Path(self._cfg.image_dir) / "camera_hand_right.jpg"
            images = {}
            for name, path in paths.items():
                frame_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    raise RuntimeError(f"Failed to read bridged image file: {path}")
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                images[name] = image_tools.convert_to_uint8(frame_rgb)
            return images
        if self._cfg.image_source == "ros":
            with self._ros_lock:
                images = {key: value.copy() for key, value in self._ros_images.items()}
            if "orbbec_camera_front" not in images or "camera_hand_left" not in images:
                raise RuntimeError(f"ROS images are not ready yet, got {sorted(images)}")
            return images
        if self._cfg.image_source == "http":
            urls = {
                "orbbec_camera_front": self._cfg.front_image_url,
                "camera_hand_left": self._cfg.left_wrist_image_url,
            }
            if self._cfg.right_wrist_image_url:
                urls["camera_hand_right"] = self._cfg.right_wrist_image_url
            images = {}
            for name, url in urls.items():
                cap = cv2.VideoCapture(url)
                ok, frame_bgr = cap.read()
                cap.release()
                if not ok or frame_bgr is None:
                    raise RuntimeError(f"Failed to read HTTP camera image: {name} <- {url}")
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                images[name] = image_tools.convert_to_uint8(frame_rgb)
            return images
        images: dict[str, np.ndarray] = {}
        for name, cap in self._captures.items():
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"Failed to read camera frame: {name}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            images[name] = image_tools.convert_to_uint8(frame_rgb)
        return images

    def close(self) -> None:
        if self._ros_executor is not None:
            self._ros_executor.shutdown()
        if self._ros_node is not None:
            self._ros_node.destroy_node()
        for cap in self._captures.values():
            cap.release()

#-0.7071099877357483, 0.7071099877357483, 0.0, 0.0， 0.31949999928474426, 0.012500000186264515, 1.3274999856948853, 
class TianJiTlopHardware:
    def __init__(self, cfg: TianJiTlopConfig):
        self.cfg = cfg
        self.teleop_root = Path(cfg.teleop_root).resolve()
        self.controller = None
        self.ik_solver = None
        self.current_gripper_state = 0.0
        self.grasp_start_height_m: float | None = None
        self.body_waist_q = [0.5, 0.0]
        self.locked_body_waist_q: list[float] | None = None
        self.tool_tf = np.eye(4)
        # self.tool_tf[2, 3] = 0.2
        # self.tool_tf = np.array([
        #     [ 0.0,  1.0, 0.0, 0.0 ],
        #     [-1.0,  0.0, 0.0, 0.0 ],
        #     [ 0.0,  0.0, 1.0, 0.21],
        #     [ 0.0,  0.0, 0.0, 1.0 ],
        # ], dtype=np.float64)

        self.left_arm_pose = [-0.7071099877357483, 0.7071099877357483, 0.0, 0.0, 0.3195, 0.012500000, 1.3275]
        self.right_arm_pose = [0.707105, 0.707108, -0.000005, 0.000005, 0.319484, -0.012501, 1.327505]
        self.fixed_head_pose_xyzwxyz = np.array([0.3, 0.0, 1.3, 0.354649, -0.045577, 1.239027, -0.313173])
        self.fixed_head_pose_xyzwxyz = np.array([0.3195, -0., 1.391, -0., 1., 0., 0.])

        self._bridge_sock = None
        self._bridge_file = None

        if self.cfg.arms_only_ik:
            self.arm_start_index = 0
        else:
            self.arm_start_index = 2
        self.warmup = 0

    def _bridge_connect(self) -> None:
        self._bridge_sock = socket.create_connection((self.cfg.bridge_host, self.cfg.bridge_port), timeout=5.0)
        self._bridge_file = self._bridge_sock.makefile("rwb")
        self._bridge_request({"cmd": "ping"})

    def _bridge_request(self, request: dict) -> dict:
        if self._bridge_file is None:
            raise RuntimeError("TianJi robot bridge is not connected")
        self._bridge_file.write((json.dumps(request) + "\n").encode("utf-8"))
        self._bridge_file.flush()
        response_line = self._bridge_file.readline()
        if not response_line:
            raise RuntimeError("TianJi robot bridge closed the connection")
        response = json.loads(response_line.decode("utf-8"))
        if not response.get("ok"):
            raise RuntimeError(f"TianJi robot bridge error: {response.get('error')}")
        return response.get("result", {})

    def connect(self) -> None:
        os.chdir(self.teleop_root)
        for path in (
            "python",
            "demo",
            "tlop_arm_driver",
        ):
            sys.path.insert(0, str(self.teleop_root / path))

        from utils.kine_model import wxyzxyz_to_transform  # noqa: PLC0415
        from utils.marvin_dual_arm_waist_teleop import DualArmWaistIK  # noqa: PLC0415

        self._wxyzxyz_to_transform = wxyzxyz_to_transform
        self.left_base_tf = wxyzxyz_to_transform(self.left_arm_pose)
        self.right_base_tf = wxyzxyz_to_transform(self.right_arm_pose)

        if self.cfg.arms_only_ik:
            urdf = str(self.teleop_root / "models/spiderrobot/robot_marvin_arms.urdf")
        else:
            urdf = str(self.teleop_root / "models/spiderrobot/robot_marvin.urdf")
        print("urdf: ", urdf)

        self.ik_solver = DualArmWaistIK(
            urdf_path=urdf,
            enable_viewer=True,
            delta_mode=False,
            enable_error_check=True,
            left_pos_weight=300,
            left_ori_weight=300,
        )
        self.ik_solver.set_scale(1.0, 1.0)
        self.ik_solver.start()
        self._bridge_connect()
        self._lock_arms_only_seed()

    def _lock_arms_only_seed(self) -> None:
        if not self.cfg.arms_only_ik:
            return
        current_ql, current_qr = self.get_joint_state()
        current_cfg = list(self.body_waist_q) + list(current_qr) + list(current_ql)
        self.locked_body_waist_q = [float(current_cfg[0]), float(current_cfg[1])]
        print(
            "[IK] arms-only mode: fixed head=",
            np.round(self.fixed_head_pose_xyzwxyz, 5).tolist(),
            "locked waist=",
            np.round(self.locked_body_waist_q, 5).tolist(),
            flush=True,
        )

    def get_ik_state(self, link_name: str = "L_tcp", cfg = None) -> np.ndarray:
        if cfg is None:
            left_joints, right_joints = self.get_joint_state()
            joints = np.zeros(left_joints.shape[0] + right_joints.shape[0] + self.arm_start_index)
            # if self.cfg.arms_only_ik:
                # joints[0] = self.body_waist_q[0]
                # joints[1] = self.body_waist_q[1]
            joints[self.arm_start_index:self.arm_start_index+7] = right_joints
            joints[self.arm_start_index+7:self.arm_start_index+14] = left_joints
        else:
            joints = cfg
        return self.ik_solver.get_current_pose(joints, link_name)

    def get_joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        state = self._bridge_request({"cmd": "get_state"})
        return np.asarray(state["left_q"], dtype=np.float64), np.asarray(state["right_q"], dtype=np.float64)

    def get_tcp_transform(self, arm: str = "L") -> np.ndarray:
        state = self._bridge_request({"cmd": "get_state"})
        if arm == "L":
            return self.left_base_tf @ np.asarray(state["left_matrix"], dtype=np.float64) @ self.tool_tf
        return self.right_base_tf @ np.asarray(state["right_matrix"], dtype=np.float64) @ self.tool_tf

    def get_observation_state(self, action_dim: int, action_mode: int) -> np.ndarray:
        if action_mode != 1:
            raise ValueError(f"This inference entry point only supports action mode 1, got {action_mode}")
        return _mode1_observation_state(action_dim, self.current_gripper_state)

    def initialize_gripper_open(self) -> None:
        if self.cfg.execute:
            self._bridge_request({"cmd": "set_gripper", "side": "L", "open": True})
        self.current_gripper_state = 0.0
        self.grasp_start_height_m = None
        print(f"[Init] left gripper open (command sent={self.cfg.execute})", flush=True)

    def solve_left_target(self, target_left_tf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        current_ql, current_qr = self.get_joint_state()
        if not self.cfg.arms_only_ik:
            current_cfg = list(self.body_waist_q) + list(current_qr) + list(current_ql)
        else:
            current_cfg = list(current_qr) + list(current_ql)
        # if self.cfg.arms_only_ik:
        #     if self.locked_body_waist_q is None:
        #         self._lock_arms_only_seed()
        #     current_cfg[0] = self.locked_body_waist_q[0]
        #     current_cfg[1] = self.locked_body_waist_q[1]

        right_target_tf = self.get_tcp_transform("R")
        current_left_tf = self.get_tcp_transform("L")
        # ik_tf = self.get_ik_state("L")
        left_pose_xyzwxyz = _transform_to_xyzwxyz(target_left_tf)
        right_pose_xyzwxyz = _transform_to_xyzwxyz(right_target_tf)
        print(
            "[IK-in] left_current_xyz_rpy=",
            np.round(_transform_to_rpy_pose(current_left_tf), 5).tolist(),
            "left_target_xyz_rpy=",
            np.round(_transform_to_rpy_pose(target_left_tf), 5).tolist(),
            # "left_ikcurrent_xyzwxyz=",
            # np.round(ik_tf, 5).tolist(),
            "right_target_xyz_rpy=",
            np.round(_transform_to_rpy_pose(right_target_tf), 5).tolist(),
            flush=True,
        )
        print(
            "[IK-in] left_target_xyzwxyz=",
            np.round(left_pose_xyzwxyz, 5).tolist(),
            "right_target_xyzwxyz=",
            np.round(right_pose_xyzwxyz, 5).tolist(),
            flush=True,
        )

        solver_cfg, pin_error = self.ik_solver.compute_ik(
            current_cfg,
            self.fixed_head_pose_xyzwxyz,
            right_pose_xyzwxyz,
            left_pose_xyzwxyz,
        )
        print("ik error: ", pin_error)
        solver_cfg = np.asarray(solver_cfg, dtype=np.float64)

        # if self.cfg.arms_only_ik and self.locked_body_waist_q is not None:
        #     solver_cfg[0] = self.locked_body_waist_q[0]
        #     solver_cfg[1] = self.locked_body_waist_q[1]
       
        left_cmd = solver_cfg[self.arm_start_index+7:]
        right_cmd = np.zeros(7, dtype=np.float64) if self.cfg.zero_right_arm else solver_cfg[self.arm_start_index:self.arm_start_index+7]
        return left_cmd, right_cmd, np.asarray(pin_error)

    def execute_target_transform(self, target_tf: np.ndarray, gripper_value: float) -> bool:
        if self.warmup == 0:
            self.warmup = 1
            for i in range(5):
                left_cmd, right_cmd, pin_error = self.solve_left_target(target_tf)

        left_cmd, right_cmd, pin_error = self.solve_left_target(target_tf)

        if gripper_value > self.cfg.grasp_threshold and self.current_gripper_state < 0.5:
            if self.cfg.execute:
                self.grasp_start_height_m = float(self.get_tcp_transform("L")[2, 3])
            else:
                self.grasp_start_height_m = float(target_tf[2, 3])
            self.current_gripper_state = 1.0
            if self.cfg.execute:
                self._bridge_request({"cmd": "set_gripper", "side": "L", "open": False})
            print(
                f"gripper closed at TCP z={self.grasp_start_height_m:.4f} m",
                flush=True,
            )
        elif gripper_value < self.cfg.open_threshold and self.current_gripper_state > 0.5:
            self.current_gripper_state = 0.0
            self.grasp_start_height_m = None
            if self.cfg.execute:
                self._bridge_request({"cmd": "set_gripper", "side": "L", "open": True})
            print("gripper opened", flush=True)

        print(
            "ik_left_deg=",
            np.round(np.rad2deg(left_cmd), 3).tolist(),
            "right_cmd=",
            np.round(right_cmd, 6).tolist(),
            "pin_error=",
            np.round(pin_error, 5).tolist(),
            flush=True,
        )

        if not self.cfg.execute:
            return True
        self._bridge_request({"cmd": "step", "left_cmd": left_cmd.tolist(), "right_cmd": right_cmd.tolist()})
        return True

    def finish_condition_reached(self, planned_target_tf: np.ndarray) -> bool:
        if self.current_gripper_state < 0.5 or self.grasp_start_height_m is None:
            return False
        if self.cfg.execute:
            current_height_m = float(self.get_tcp_transform("L")[2, 3])
        else:
            current_height_m = float(planned_target_tf[2, 3])
        lift_delta_m = current_height_m - self.grasp_start_height_m
        if lift_delta_m < self.cfg.finish_lift_delta_m:
            return False
        print(
            f"[Finish] gripper closed and TCP lifted {lift_delta_m:.4f} m "
            f"(required {self.cfg.finish_lift_delta_m:.4f} m, current z={current_height_m:.4f} m)",
            flush=True,
        )
        return True

    def close(self) -> None:
        if self._bridge_file is not None:
            try:
                self._bridge_request({"cmd": "close"})
            except Exception:
                pass
            self._bridge_file.close()
            self._bridge_file = None
        if self._bridge_sock is not None:
            self._bridge_sock.close()
            self._bridge_sock = None


def build_observation(
    robot: TianJiTlopHardware,
    cameras: CameraSet,
    action_dim: int,
    action_mode: int,
    prompt: str,
) -> dict:
    return {
        **cameras.read(),
        "state": robot.get_observation_state(action_dim, action_mode),
        "prompt": prompt,
    }


def delta_action_to_target_transform(
    action: np.ndarray,
    current_transform: np.ndarray,
    arm_base_rotation_world: np.ndarray,
    action_dim: int,
    *,
    action_mode: int,
    max_xyz_delta_m: float,
    max_rot_delta_rad: float,
) -> tuple[np.ndarray, float]:
    if action_mode != 1:
        raise ValueError(f"This inference entry point only supports action mode 1, got {action_mode}")
    action = np.asarray(action, dtype=np.float64)
    if action_dim != MODE1_ACTION_DIM:
        raise ValueError(f"Mode 1 rotation-6D requires action_dim={MODE1_ACTION_DIM}, got {action_dim}")
    if action.shape != (action_dim,):
        raise ValueError(f"Expected one action with shape ({action_dim},), got {action.shape}")
    if not np.all(np.isfinite(action)):
        raise ValueError(f"Non-finite action: {action}")
    if max_xyz_delta_m <= 0 or max_rot_delta_rad <= 0:
        raise ValueError("Action safety limits must be greater than zero")
    arm_base_rotation_world = np.asarray(arm_base_rotation_world, dtype=np.float64)
    if arm_base_rotation_world.shape != (3, 3):
        raise ValueError(
            "arm_base_rotation_world must have shape (3, 3), "
            f"got {arm_base_rotation_world.shape}"
        )
    if not np.all(np.isfinite(arm_base_rotation_world)):
        raise ValueError(f"Non-finite arm base rotation: {arm_base_rotation_world}")

    xyz_delta_arm = np.clip(action[:3], -max_xyz_delta_m, max_xyz_delta_m)
    xyz_delta_world = arm_base_rotation_world @ xyz_delta_arm
    delta_rotation = Rotation.from_matrix(_ortho6d_to_rotmat(action[3:9]))
    rotation_vector = delta_rotation.as_rotvec()
    rotation_angle = np.linalg.norm(rotation_vector)
    if rotation_angle > max_rot_delta_rad:
        rotation_vector *= max_rot_delta_rad / rotation_angle
        delta_rotation = Rotation.from_rotvec(rotation_vector)

    target_tf = np.array(current_transform, copy=True)
    target_tf[:3, 3] = current_transform[:3, 3] + xyz_delta_world
    target_tf[:3, :3] = current_transform[:3, :3] @ delta_rotation.as_matrix()
    return target_tf, float(action[9])


def save_debug_record(
    cfg: TianJiTlopConfig,
    *,
    step: int,
    obs: dict,
    action_chunk: np.ndarray,
    start_transform: np.ndarray,
    current_transform: np.ndarray,
    action_dim: int,
    infer_ms: float,
) -> None:
    if not cfg.record_debug_dir:
        return
    record_dir = Path(cfg.record_debug_dir) / time.strftime("%Y%m%d_%H%M%S") / f"step_{step:04d}"
    record_dir.mkdir(parents=True, exist_ok=True)

    for key, filename in (
        ("orbbec_camera_front", "front.png"),
        ("camera_hand_left", "hand_left.png"),
        ("camera_hand_right", "hand_right.png"),
    ):
        image = obs.get(key)
        if image is not None:
            cv2.imwrite(str(record_dir / filename), cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

    np.save(record_dir / "state.npy", np.asarray(obs["state"], dtype=np.float32))
    np.save(record_dir / "actions.npy", np.asarray(action_chunk, dtype=np.float32))
    np.save(record_dir / "start_transform.npy", np.asarray(start_transform, dtype=np.float64))
    np.save(record_dir / "current_transform.npy", np.asarray(current_transform, dtype=np.float64))

    metadata = {
        "config_name": cfg.config_name,
        "checkpoint_dir": cfg.checkpoint_dir,
        "prompt": obs.get("prompt", cfg.prompt),
        "step": step,
        "action_mode": cfg.action_mode,
        "rotation_format": MODE1_ROTATION_FORMAT,
        "action_dim": action_dim,
        "execute": cfg.execute,
        "infer_ms": infer_ms,
        "action0": np.asarray(action_chunk[0]).tolist(),
        "state": np.asarray(obs["state"]).tolist(),
        "start_pose_rpy": _transform_to_rpy_pose(start_transform).tolist(),
        "current_pose_rpy": _transform_to_rpy_pose(current_transform).tolist(),
    }
    with (record_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"[Debug] saved record: {record_dir}", flush=True)


def parse_args() -> TianJiTlopConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default=TianJiTlopConfig.config_name)
    parser.add_argument("--checkpoint-dir", default=TianJiTlopConfig.checkpoint_dir)
    parser.add_argument(
        "--action-mode",
        type=int,
        choices=[1],
        default=TianJiTlopConfig.action_mode,
        help="Inference action contract. This rotation-6D entry point only supports mode 1.",
    )
    parser.add_argument("--teleop-root", default=TianJiTlopConfig.teleop_root)
    parser.add_argument("--prompt", default=TianJiTlopConfig.prompt)
    parser.add_argument("--image-source", choices=["files", "http", "ros", "opencv"], default=TianJiTlopConfig.image_source)
    parser.add_argument("--ros-domain-id", type=int, default=TianJiTlopConfig.ros_domain_id)
    parser.add_argument("--front-topic", default=TianJiTlopConfig.front_topic)
    parser.add_argument("--left-wrist-topic", default=TianJiTlopConfig.left_wrist_topic)
    parser.add_argument("--right-wrist-topic", default=None)
    parser.add_argument("--image-dir", default=TianJiTlopConfig.image_dir)
    parser.add_argument("--front-image-url", default=TianJiTlopConfig.front_image_url)
    parser.add_argument("--left-wrist-image-url", default=TianJiTlopConfig.left_wrist_image_url)
    parser.add_argument("--right-wrist-image-url", default=None)
    parser.add_argument("--front-camera", default=TianJiTlopConfig.front_camera)
    parser.add_argument("--left-wrist-camera", default=TianJiTlopConfig.left_wrist_camera)
    parser.add_argument("--right-wrist-camera", default=None)
    parser.add_argument("--control-hz", type=float, default=TianJiTlopConfig.control_hz)
    parser.add_argument("--action-hz", type=float, default=TianJiTlopConfig.action_hz)
    parser.add_argument("--max-steps", type=int, default=TianJiTlopConfig.max_steps)
    parser.add_argument("--execute-steps", type=int, default=TianJiTlopConfig.execute_steps)
    parser.add_argument("--max-xyz-delta-m", type=float, default=TianJiTlopConfig.max_xyz_delta_m)
    parser.add_argument("--max-rot-delta-rad", type=float, default=TianJiTlopConfig.max_rot_delta_rad)
    parser.add_argument(
        "--finish-lift-delta-m",
        type=float,
        default=TianJiTlopConfig.finish_lift_delta_m,
        help="Stop after the closed gripper TCP rises this many meters above its grasp height.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-right-arm", action="store_false", dest="zero_right_arm")
    parser.add_argument("--full-body-ik", action="store_false", dest="arms_only_ik")
    parser.add_argument("--dummy-images", action="store_true")
    parser.add_argument(
        "--policy-dry-run",
        action="store_true",
        help="Only load the policy and run inference on dummy observations. Does not connect to cameras or robot bridge.",
    )
    parser.add_argument(
        "--no-log-full-policy-output",
        action="store_false",
        dest="log_full_policy_output",
        help="Only print the action0 summary instead of every action in the model output chunk.",
    )
    parser.add_argument(
        "--record-debug-dir",
        default=None,
        help="Save camera images, state, actions, and transforms for each inference step to this directory.",
    )
    parser.add_argument("--bridge-host", default=TianJiTlopConfig.bridge_host)
    parser.add_argument("--bridge-port", type=int, default=TianJiTlopConfig.bridge_port)
    return TianJiTlopConfig(**vars(parser.parse_args()))


def run_policy_dry_run(cfg: TianJiTlopConfig) -> None:
    config = train_config.get_config(cfg.config_name)
    action_dim = config.model.action_dim
    policy = policy_config.create_trained_policy(config, cfg.checkpoint_dir)
    dummy_image = np.zeros((cfg.camera_height, cfg.camera_width, 3), dtype=np.uint8)
    obs = {
        "orbbec_camera_front": dummy_image,
        "camera_hand_left": dummy_image,
        "state": _mode1_observation_state(action_dim, gripper_state=0.0),
        "prompt": cfg.prompt,
    }

    for step in range(cfg.max_steps):
        result = policy.infer(obs)
        action_chunk = np.asarray(result["actions"], dtype=np.float32)
        _validate_action_chunk(action_chunk, action_dim)
        infer_ms = result.get("policy_timing", {}).get("infer_ms", -1)
        _log_policy_output(
            step=step,
            action_chunk=action_chunk,
            infer_ms=infer_ms,
            enabled=cfg.log_full_policy_output,
        )
        print(
            f"dry_run_step={step:04d} action_shape={action_chunk.shape} "
            f"action0={np.round(action_chunk[0], 4).tolist()} "
            f"infer_ms={infer_ms:.1f}",
            flush=True,
        )


def main() -> None:
    cfg = parse_args()
    train_cfg = train_config.get_config(cfg.config_name)
    _validate_action_contract(cfg, train_cfg)
    _validate_checkpoint_contract(cfg, train_cfg)
    action_dim = train_cfg.model.action_dim
    print(f"Config: {cfg.config_name}")
    print(f"Checkpoint: {cfg.checkpoint_dir}")
    print(f"Action dim: {action_dim}")
    print(f"Action contract: mode={cfg.action_mode}, rotation={MODE1_ROTATION_FORMAT}")
    print("State: zero xyz + identity rotation-6D + current gripper")
    print("Action: delta xyz in left-arm base frame; delta rotation-6D right-multiplied on current TCP")
    print("Contract check: training config and checkpoint norm stats passed")
    print(f"Teleop root: {cfg.teleop_root}")
    print(f"Prompt: {cfg.prompt}")
    print(f"Execute robot: {cfg.execute}")
    print(f"Arms-only IK: {cfg.arms_only_ik}")
    print(f"Image source: {cfg.image_source}, ROS_DOMAIN_ID={cfg.ros_domain_id}")
    print(f"TianJi bridge: {cfg.bridge_host}:{cfg.bridge_port}")
    print(f"Control Hz: {cfg.control_hz}, action Hz: {cfg.action_hz}, execute steps: {cfg.execute_steps}")
    print(f"Finish condition: gripper closed and TCP lift >= {cfg.finish_lift_delta_m:.4f} m")
    print(f"Camera target size: {cfg.camera_width}x{cfg.camera_height}")
    print(f"Policy dry-run: {cfg.policy_dry_run}")
    print(f"Log full policy output: {cfg.log_full_policy_output}")
    print(f"Record debug dir: {cfg.record_debug_dir}")

    if cfg.policy_dry_run:
        print("[Safety] policy dry-run mode: robot bridge, IK, and cameras are not initialized.")
        run_policy_dry_run(cfg)
        return

    policy = policy_config.create_trained_policy(train_cfg, cfg.checkpoint_dir)
    robot = TianJiTlopHardware(cfg)
    cameras = CameraSet(cfg)
    if cfg.control_hz <= 0 or cfg.action_hz <= 0:
        raise ValueError("--control-hz and --action-hz must be greater than 0")
    if cfg.finish_lift_delta_m <= 0:
        raise ValueError("--finish-lift-delta-m must be greater than 0")
    period = 1.0 / cfg.control_hz
    action_period = 1.0 / cfg.action_hz

    try:
        robot.connect()
        robot.initialize_gripper_open()
        cameras.flush()
        start_transform = robot.get_tcp_transform("L")
        start_pose = _transform_to_rpy_pose(start_transform)
        print("Start pose:", np.round(start_pose, 5).tolist())

        print(np.round(robot.get_ik_state("link_head"), 5))

        task_finished = False
        for step in range(cfg.max_steps):
            loop_start = time.monotonic()
            obs = build_observation(robot, cameras, action_dim, cfg.action_mode, cfg.prompt)
            result = policy.infer(obs)
            action_chunk = np.asarray(result["actions"], dtype=np.float32)
            _validate_action_chunk(action_chunk, action_dim)
            infer_ms = result.get("policy_timing", {}).get("infer_ms", -1)
            _log_policy_output(
                step=step,
                action_chunk=action_chunk,
                infer_ms=infer_ms,
                enabled=cfg.log_full_policy_output,
            )
            current_transform = robot.get_tcp_transform("L")
            save_debug_record(
                cfg,
                step=step,
                obs=obs,
                action_chunk=action_chunk,
                start_transform=start_transform,
                current_transform=current_transform,
                action_dim=action_dim,
                infer_ms=infer_ms,
            )
            steps_to_run = min(cfg.execute_steps, len(action_chunk))

            print(
                f"step={step:04d} state={np.round(obs['state'], 4).tolist()} "
                f"action0={np.round(action_chunk[0], 4).tolist()} "
                f"infer_ms={infer_ms:.1f}",
                flush=True,
            )

            # Open-loop accumulate deltas from the pose at inference time.
            # Avoids compounding observation/feedback delay inside the chunk.
            planned_tf = np.array(current_transform, copy=True)
            next_action_time = time.monotonic()
            for idx in range(steps_to_run):
                now = time.monotonic()
                if now < next_action_time:
                    time.sleep(next_action_time - now)
                action = action_chunk[idx]
                target_tf, gripper_value = delta_action_to_target_transform(
                    action,
                    planned_tf,
                    robot.left_base_tf[:3, :3],
                    action_dim,
                    action_mode=cfg.action_mode,
                    max_xyz_delta_m=cfg.max_xyz_delta_m,
                    max_rot_delta_rad=cfg.max_rot_delta_rad,
                )
                planned_tf = np.array(target_tf, copy=True)
                if not robot.execute_target_transform(target_tf, gripper_value):
                    break
                if robot.finish_condition_reached(target_tf):
                    task_finished = True
                    break
                next_action_time += action_period

            if task_finished:
                break
            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, period - elapsed))
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cameras.close()
        robot.close()


if __name__ == "__main__":
    main()
