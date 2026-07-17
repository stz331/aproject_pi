from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from openpi.policies import policy_config
from openpi.training import config as train_config


def _decode_image(cell) -> np.ndarray:
    image = Image.open(BytesIO(cell["bytes"])).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episode",
        default="/home/server/aproject_pi/datafactory/data/converted/6D/lefthand/data/chunk-000/episode_000000.parquet",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="/home/server/aproject_pi/checkpoint/tianji_lora_lefthand_rot6d/5000",
    )
    parser.add_argument("--config-name", default="pi05_tianji_lora_rot6d")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument(
        "--frames",
        default="0",
        help="Comma-separated frame indices to use as observations, or 'sample:N' to compare N evenly spaced frames.",
    )
    args = parser.parse_args()

    episode_path = Path(args.episode)
    print(f"episode: {episode_path}", flush=True)
    print(f"checkpoint: {args.checkpoint_dir}", flush=True)
    df = pd.read_parquet(episode_path)
    if args.frames.startswith("sample:"):
        sample_count = int(args.frames.split(":", 1)[1])
        frame_indices = np.linspace(0, len(df) - 1, sample_count, dtype=int).tolist()
    else:
        frame_indices = [int(item) for item in args.frames.split(",") if item.strip()]

    print("loading policy...", flush=True)
    config = train_config.get_config(args.config_name)
    policy = policy_config.create_trained_policy(config, args.checkpoint_dir)

    rows = []
    for frame_idx in frame_indices:
        if frame_idx < 0 or frame_idx >= len(df):
            raise IndexError(f"frame {frame_idx} out of range for episode length {len(df)}")
        row = df.iloc[frame_idx]
        obs = {
            "orbbec_camera_front": _decode_image(row["observation.images.orbbec_camera_front_left"]),
            "camera_hand_left": _decode_image(row["observation.images.camera_hand_left"]),
            "state": np.asarray(row["observation.state"], dtype=np.float32),
            "prompt": row["language_instruction"],
        }
        true_actions = np.stack(df["action"].iloc[frame_idx : frame_idx + max(args.horizon, 50)].to_numpy()).astype(
            np.float32
        )
        print(f"\nframe={frame_idx} prompt={obs['prompt']}", flush=True)
        print(f"state: {np.round(obs['state'], 6).tolist()}", flush=True)
        print("running infer...", flush=True)
        result = policy.infer(obs)
        pred = np.asarray(result["actions"], dtype=np.float32)
        compare_n = min(args.horizon, len(pred), len(true_actions))
        xyz_rmse = np.sqrt(np.mean((pred[:compare_n, :3] - true_actions[:compare_n, :3]) ** 2))
        rot6d_rmse = np.sqrt(np.mean((pred[:compare_n, 3:9] - true_actions[:compare_n, 3:9]) ** 2))
        gripper_mae = np.mean(np.abs(pred[:compare_n, 9] - true_actions[:compare_n, 9]))
        rows.append((frame_idx, xyz_rmse, rot6d_rmse, gripper_mae, pred[0, 9], true_actions[0, 9]))
        print(f"pred_shape: {pred.shape}", flush=True)
        print(f"infer_ms: {result.get('policy_timing', {}).get('infer_ms', -1)}", flush=True)
        print(
            "idx | pred_xyz | true_xyz | xyz_err_norm | pred_grip | true_grip | pred_rot6d | true_rot6d",
            flush=True,
        )
        for i in range(compare_n):
            p = pred[i]
            t = true_actions[i]
            print(
                f"{i:02d} | "
                f"{np.round(p[:3], 6).tolist()} | "
                f"{np.round(t[:3], 6).tolist()} | "
                f"{float(np.linalg.norm(p[:3] - t[:3])):.6f} | "
                f"{float(p[9]):.6f} | {float(t[9]):.6f} | "
                f"{np.round(p[3:9], 6).tolist()} | "
                f"{np.round(t[3:9], 6).tolist()}",
                flush=True,
            )
        print(
            f"summary_frame_{frame_idx}: xyz_rmse={float(xyz_rmse):.6f} "
            f"rot6d_rmse={float(rot6d_rmse):.6f} gripper_mae={float(gripper_mae):.6f} "
            f"pred_gripper_minmax=({float(pred[:compare_n, 9].min()):.6f}, {float(pred[:compare_n, 9].max()):.6f}) "
            f"true_gripper_minmax=({float(true_actions[:compare_n, 9].min()):.6f}, {float(true_actions[:compare_n, 9].max()):.6f})",
            flush=True,
        )

    print("\nall_frame_summary:", flush=True)
    print("frame | xyz_rmse | rot6d_rmse | gripper_mae | pred_action0_grip | true_action0_grip", flush=True)
    for row in rows:
        print(
            f"{row[0]:04d} | {float(row[1]):.6f} | {float(row[2]):.6f} | {float(row[3]):.6f} | "
            f"{float(row[4]):.6f} | {float(row[5]):.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
