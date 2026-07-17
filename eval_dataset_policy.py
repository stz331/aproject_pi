"""Compare TianJi policy predictions with dataset ground-truth actions.

This script runs OpenPI inference on recorded LeRobot parquet samples instead
of live cameras/robot state. It prints and optionally saves the difference
between predicted actions and ground-truth dataset actions.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


THIS_FILE = Path(__file__).resolve()
OPENPI_ROOT = THIS_FILE.parents[2]

for dependency_path in (
    OPENPI_ROOT / "src",
    OPENPI_ROOT / "packages" / "openpi-client" / "src",
):
    sys.path.insert(0, str(dependency_path))

from openpi.policies import policy_config  # noqa: E402
from openpi.training import config as train_config  # noqa: E402
from openpi_client import image_tools  # noqa: E402


DEFAULT_DATASET_DIR = "/home/server/aproject_pi/datafactory/data/converted/grasp_20260703_lefthand_filter"
DEFAULT_CHECKPOINT_DIR = "/home/server/aproject_pi/15000"
ACTION_NAMES = ["L_dx", "L_dy", "L_dz", "L_dr", "L_dp", "L_dyaw", "L_grip"]


@dataclass(frozen=True)
class EvalConfig:
    config_name: str
    checkpoint_dir: str
    dataset_dir: str
    episode: int
    start: int
    num_frames: int
    compare_horizon: bool
    output_csv: str | None
    print_every: int


def parse_args() -> EvalConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default="pi05_tianji_full")
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument(
        "--compare-horizon",
        action="store_true",
        help="Compare the full predicted action chunk with future GT actions when possible.",
    )
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--print-every", type=int, default=1)
    return EvalConfig(**vars(parser.parse_args()))


def load_policy(cfg: EvalConfig):
    config = train_config.get_config(cfg.config_name)
    return policy_config.create_trained_policy(config, cfg.checkpoint_dir)


def episode_path(dataset_dir: Path, episode: int) -> Path:
    return dataset_dir / "data" / f"chunk-{episode // 1000:03d}" / f"episode_{episode:06d}.parquet"


def decode_image(value) -> np.ndarray:
    if isinstance(value, dict) and value.get("bytes") is not None:
        image = Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        return image_tools.convert_to_uint8(np.asarray(image))
    if isinstance(value, dict) and value.get("path"):
        raise ValueError(
            "Image row only contains a relative path, but this script expected embedded bytes. "
            f"Got path={value['path']!r}"
        )
    raise TypeError(f"Unsupported image value type: {type(value)!r}")


def make_observation(row: pd.Series) -> dict:
    return {
        "orbbec_camera_front": decode_image(row["observation.images.orbbec_camera_front_left"]),
        "camera_hand_left": decode_image(row["observation.images.camera_hand_left"]),
        "state": np.asarray(row["observation.state"], dtype=np.float32)[:7],
        "prompt": row["language_instruction"],
    }


def compare_one(policy, df: pd.DataFrame, row_index: int, *, compare_horizon: bool) -> list[dict]:
    obs = make_observation(df.iloc[row_index])
    result = policy.infer(obs)
    pred_chunk = np.asarray(result["actions"], dtype=np.float32)[..., :7]

    if compare_horizon:
        horizon = min(len(pred_chunk), len(df) - row_index)
    else:
        horizon = 1

    rows = []
    for horizon_index in range(horizon):
        gt = np.asarray(df.iloc[row_index + horizon_index]["action"], dtype=np.float32)[:7]
        pred = pred_chunk[horizon_index]
        diff = pred - gt
        rows.append(
            {
                "frame_index": int(df.iloc[row_index]["frame_index"]),
                "episode_index": int(df.iloc[row_index]["episode_index"]),
                "horizon_index": horizon_index,
                "prompt": str(obs["prompt"]),
                "pred": pred,
                "gt": gt,
                "diff": diff,
                "mae": float(np.mean(np.abs(diff))),
                "max_abs": float(np.max(np.abs(diff))),
                "infer_ms": float(result.get("policy_timing", {}).get("infer_ms", -1.0)),
            }
        )
    return rows


def format_vector(vector: np.ndarray) -> str:
    return "[" + ", ".join(f"{x:.5f}" for x in vector.tolist()) + "]"


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        fieldnames = [
            "episode_index",
            "frame_index",
            "horizon_index",
            "prompt",
            "mae",
            "max_abs",
            "infer_ms",
            *[f"pred_{name}" for name in ACTION_NAMES],
            *[f"gt_{name}" for name in ACTION_NAMES],
            *[f"diff_{name}" for name in ACTION_NAMES],
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                "episode_index": row["episode_index"],
                "frame_index": row["frame_index"],
                "horizon_index": row["horizon_index"],
                "prompt": row["prompt"],
                "mae": row["mae"],
                "max_abs": row["max_abs"],
                "infer_ms": row["infer_ms"],
            }
            for prefix, values in (("pred", row["pred"]), ("gt", row["gt"]), ("diff", row["diff"])):
                for name, value in zip(ACTION_NAMES, values, strict=True):
                    flat[f"{prefix}_{name}"] = float(value)
            writer.writerow(flat)


def main() -> None:
    cfg = parse_args()
    dataset_dir = Path(cfg.dataset_dir)
    parquet_path = episode_path(dataset_dir, cfg.episode)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Episode parquet not found: {parquet_path}")

    print(f"Config: {cfg.config_name}")
    print(f"Checkpoint: {cfg.checkpoint_dir}")
    print(f"Dataset: {dataset_dir}")
    print(f"Episode: {cfg.episode} <- {parquet_path}")
    print(f"Start: {cfg.start}, num frames: {cfg.num_frames}, compare horizon: {cfg.compare_horizon}")

    policy = load_policy(cfg)
    df = pd.read_parquet(parquet_path)
    end = min(len(df), cfg.start + cfg.num_frames)
    if cfg.start < 0 or cfg.start >= len(df):
        raise ValueError(f"--start must be in [0, {len(df) - 1}], got {cfg.start}")

    all_rows: list[dict] = []
    for row_index in range(cfg.start, end):
        rows = compare_one(policy, df, row_index, compare_horizon=cfg.compare_horizon)
        all_rows.extend(rows)
        first = rows[0]
        if (row_index - cfg.start) % cfg.print_every == 0:
            print(
                f"frame={first['frame_index']:04d} horizon={first['horizon_index']:02d} "
                f"mae={first['mae']:.6f} max_abs={first['max_abs']:.6f} infer_ms={first['infer_ms']:.1f}"
            )
            print(f"  pred = {format_vector(first['pred'])}")
            print(f"  gt   = {format_vector(first['gt'])}")
            print(f"  diff = {format_vector(first['diff'])}")

    mae_values = np.asarray([row["mae"] for row in all_rows], dtype=np.float32)
    max_values = np.asarray([row["max_abs"] for row in all_rows], dtype=np.float32)
    print("")
    print(f"Compared rows: {len(all_rows)}")
    print(f"Mean MAE: {float(np.mean(mae_values)):.6f}")
    print(f"Median MAE: {float(np.median(mae_values)):.6f}")
    print(f"Mean max_abs: {float(np.mean(max_values)):.6f}")
    print(f"Max max_abs: {float(np.max(max_values)):.6f}")

    if cfg.output_csv:
        output_path = Path(cfg.output_csv)
        write_csv(output_path, all_rows)
        print(f"Saved CSV: {output_path}")


if __name__ == "__main__":
    main()
