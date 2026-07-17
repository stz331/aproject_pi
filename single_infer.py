"""Run one-machine OpenPI inference for the TianJi/Marvin robot.

This script is intentionally conservative: by default it only reads the robot
state, captures camera frames, runs the policy, and prints the action. Add
``--execute-joint-delta`` only after you confirm the trained action space is
joint-angle deltas in degrees.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


THIS_FILE = Path(__file__).resolve()
OPENPI_ROOT = THIS_FILE.parents[2]
PROJECT_ROOT = OPENPI_ROOT.parent
SDK_ROOT = PROJECT_ROOT / "TJ_FX_ROBOT_CONTRL_SDK"

for dependency_path in (
    OPENPI_ROOT / "src",
    OPENPI_ROOT / "packages" / "openpi-client" / "src",
    SDK_ROOT,
):
    sys.path.insert(0, str(dependency_path))

from SDK_PYTHON.fx_robot import DCSS, Marvin_Robot  # noqa: E402
from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as train_config  # noqa: E402
from openpi_client import image_tools  # noqa: E402


DEFAULT_CHECKPOINT_DIR = "/home/server/aproject_pi/15000"


@dataclass
class TianJiInferenceConfig:
    config_name: str = "pi05_tianji_full"
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    robot_ip: str = "10.10.13.12"
    arm: str = "A"
    prompt: str = "pick up the metal component"
    front_camera: str = "/dev/orbbec_camera_front"
    left_wrist_camera: str = "/dev/camera_hand_left"
    right_wrist_camera: str | None = None
    camera_width: int = 224
    camera_height: int = 224
    control_hz: float = 5.0
    max_steps: int = 30
    vel_ratio: int = 5
    acc_ratio: int = 5
    max_joint_delta_deg: float = 2.0
    execute_joint_delta: bool = False


def _camera_source(value: str):
    if value.isdigit():
        return int(value)
    return value


class CameraSet:
    def __init__(self, cfg: TianJiInferenceConfig):
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._open("orbbec_camera_front", cfg.front_camera, cfg)
        self._open("camera_hand_left", cfg.left_wrist_camera, cfg)
        if cfg.right_wrist_camera:
            self._open("camera_hand_right", cfg.right_wrist_camera, cfg)

    def _open(self, name: str, source: str, cfg: TianJiInferenceConfig) -> None:
        cap = cv2.VideoCapture(_camera_source(source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.camera_height)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {name}: {source}")
        self._captures[name] = cap

    def read(self) -> dict[str, np.ndarray]:
        images = {}
        for name, cap in self._captures.items():
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"Failed to read camera frame: {name}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            images[name] = image_tools.convert_to_uint8(frame_rgb)
        return images

    def flush(self, frames: int = 5) -> None:
        for _ in range(frames):
            for cap in self._captures.values():
                cap.read()

    def close(self) -> None:
        for cap in self._captures.values():
            cap.release()


class TianJiHardware:
    def __init__(self, cfg: TianJiInferenceConfig):
        self.cfg = cfg
        self.dcss = DCSS()
        self.robot = Marvin_Robot()
        self.arm_index = 0 if cfg.arm.upper() == "A" else 1
        self.connected = False

    def connect(self) -> None:
        if self.robot.connect(self.cfg.robot_ip) == 0:
            raise RuntimeError(f"Failed to connect TianJi robot at {self.cfg.robot_ip}")

        self.robot.check_error_and_clear(self.dcss)
        self._wait_for_frames()

        self.robot.clear_set()
        self.robot.set_state(arm=self.cfg.arm, state=1)
        self.robot.set_vel_acc(
            arm=self.cfg.arm,
            velRatio=self.cfg.vel_ratio,
            AccRatio=self.cfg.acc_ratio,
        )
        self.robot.send_cmd()
        self.connected = True

    def _wait_for_frames(self) -> None:
        last_frame = None
        changed = 0
        for _ in range(20):
            data = self.robot.subscribe(self.dcss)
            frame = data["outputs"][self.arm_index]["frame_serial"]
            if frame and frame != last_frame:
                changed += 1
                last_frame = frame
            if changed >= 2:
                return
            time.sleep(0.02)
        raise RuntimeError("Robot UDP subscribe frames are not updating.")

    def get_joint_state_deg(self) -> np.ndarray:
        data = self.robot.subscribe(self.dcss)
        joints = data["outputs"][self.arm_index]["fb_joint_pos"]
        return np.asarray(joints, dtype=np.float32)[:7]

    def send_joint_delta_deg(self, delta_deg: np.ndarray) -> None:
        current = self.get_joint_state_deg()
        clipped = np.clip(
            np.asarray(delta_deg, dtype=np.float32)[:7],
            -self.cfg.max_joint_delta_deg,
            self.cfg.max_joint_delta_deg,
        )
        target = (current + clipped).astype(float).tolist()
        self.robot.clear_set()
        self.robot.set_joint_cmd_pose(arm=self.cfg.arm, joints=target)
        self.robot.send_cmd()

    def close(self) -> None:
        if self.connected:
            self.robot.clear_set()
            self.robot.set_state(arm=self.cfg.arm, state=0)
            self.robot.send_cmd()
        self.robot.release_robot()


def load_policy(cfg: TianJiInferenceConfig):
    config = train_config.get_config(cfg.config_name)
    return policy_config.create_trained_policy(config, cfg.checkpoint_dir)


def build_observation(
    robot: TianJiHardware,
    cameras: CameraSet,
    prompt: str,
) -> dict:
    images = cameras.read()
    obs = {
        **images,
        "state": robot.get_joint_state_deg(),
        "prompt": prompt,
    }
    return obs


def parse_args() -> TianJiInferenceConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default=TianJiInferenceConfig.config_name)
    parser.add_argument("--checkpoint-dir", default=TianJiInferenceConfig.checkpoint_dir)
    parser.add_argument("--robot-ip", default=TianJiInferenceConfig.robot_ip)
    parser.add_argument("--arm", default=TianJiInferenceConfig.arm, choices=["A", "B"])
    parser.add_argument("--prompt", default=TianJiInferenceConfig.prompt)
    parser.add_argument("--front-camera", default=TianJiInferenceConfig.front_camera)
    parser.add_argument("--left-wrist-camera", default=TianJiInferenceConfig.left_wrist_camera)
    parser.add_argument("--right-wrist-camera", default=None)
    parser.add_argument("--control-hz", type=float, default=TianJiInferenceConfig.control_hz)
    parser.add_argument("--max-steps", type=int, default=TianJiInferenceConfig.max_steps)
    parser.add_argument("--vel-ratio", type=int, default=TianJiInferenceConfig.vel_ratio)
    parser.add_argument("--acc-ratio", type=int, default=TianJiInferenceConfig.acc_ratio)
    parser.add_argument(
        "--max-joint-delta-deg",
        type=float,
        default=TianJiInferenceConfig.max_joint_delta_deg,
    )
    parser.add_argument(
        "--execute-joint-delta",
        action="store_true",
        help="Actually command the robot, interpreting policy actions as joint deltas in degrees.",
    )
    args = parser.parse_args()
    return TianJiInferenceConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    period = 1.0 / cfg.control_hz

    print(f"Config: {cfg.config_name}")
    print(f"Checkpoint: {cfg.checkpoint_dir}")
    print(f"Robot: {cfg.robot_ip}, arm {cfg.arm}")
    print(f"Execute joint delta: {cfg.execute_joint_delta}")

    policy = load_policy(cfg)
    robot = TianJiHardware(cfg)
    cameras = CameraSet(cfg)

    try:
        robot.connect()
        cameras.flush()

        for step in range(cfg.max_steps):
            start = time.monotonic()
            obs = build_observation(robot, cameras, cfg.prompt)
            result = policy.infer(obs)
            actions = np.asarray(result["actions"], dtype=np.float32)
            action = actions[0] if actions.ndim == 2 else actions

            print(
                f"step={step:04d} state={np.round(obs['state'], 3).tolist()} "
                f"action0={np.round(action, 4).tolist()} "
                f"infer_ms={result.get('policy_timing', {}).get('infer_ms', -1):.1f}",
                flush=True,
            )

            if cfg.execute_joint_delta:
                robot.send_joint_delta_deg(action)

            elapsed = time.monotonic() - start
            time.sleep(max(0.0, period - elapsed))
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        cameras.close()
        robot.close()


if __name__ == "__main__":
    main()
