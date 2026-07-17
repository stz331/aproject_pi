from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image

from openpi.policies import policy_config
from openpi.training import config as train_config


EPISODE = "/root/autodl-tmp/openpi/data/lefthand/data/chunk-000/episode_000000.parquet"
CHECKPOINT = "/root/autodl-tmp/openpi/checkpoints/pi05_tianji_lora_rot6d/tianji_lora_lefthand_rot6d/5000"
FRAMES = [0, 45, 91, 136, 182, 228]
HORIZON = 10


def _decode_image(cell) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(cell["bytes"])).convert("RGB"), dtype=np.uint8)


def _relative_error(pred: np.ndarray, true: np.ndarray, eps: float) -> float:
    return float(np.linalg.norm(pred - true) / (np.linalg.norm(true) + eps))


def main() -> None:
    df = pd.read_parquet(EPISODE)
    config = train_config.get_config("pi05_tianji_lora_rot6d")
    policy = policy_config.create_trained_policy(config, CHECKPOINT)

    rows = []
    print(
        "frame | xyz_rel_eps1e-6 | xyz_rel_eps1e-3 | rot6d_rel | "
        "grip_rel_eps1e-3 | true_xyz_norm_mean | pred_grip0 | true_grip0",
        flush=True,
    )
    for frame in FRAMES:
        row = df.iloc[frame]
        obs = {
            "orbbec_camera_front": _decode_image(row["observation.images.orbbec_camera_front_left"]),
            "camera_hand_left": _decode_image(row["observation.images.camera_hand_left"]),
            "state": np.asarray(row["observation.state"], dtype=np.float32),
            "prompt": row["language_instruction"],
        }
        true = np.stack(df["action"].iloc[frame : frame + HORIZON].to_numpy()).astype(np.float32)
        pred = np.asarray(policy.infer(obs)["actions"], dtype=np.float32)[:HORIZON]

        xyz_rel_raw = np.mean([_relative_error(pred[i, :3], true[i, :3], 1e-6) for i in range(HORIZON)])
        xyz_rel_mm = np.mean([_relative_error(pred[i, :3], true[i, :3], 1e-3) for i in range(HORIZON)])
        rot_rel = np.mean([_relative_error(pred[i, 3:9], true[i, 3:9], 1e-6) for i in range(HORIZON)])
        grip_rel = np.mean(
            [abs(float(pred[i, 9] - true[i, 9])) / (abs(float(true[i, 9])) + 1e-3) for i in range(HORIZON)]
        )
        true_xyz_norm = float(np.mean(np.linalg.norm(true[:, :3], axis=1)))
        rows.append((xyz_rel_raw, xyz_rel_mm, rot_rel, grip_rel))
        print(
            f"{frame:04d} | {xyz_rel_raw:.3f} | {xyz_rel_mm:.3f} | {rot_rel:.4f} | "
            f"{grip_rel:.3f} | {true_xyz_norm:.6f} | {float(pred[0, 9]):.6f} | {float(true[0, 9]):.6f}",
            flush=True,
        )

    means = [np.mean([row[i] for row in rows]) for i in range(4)]
    print(f"mean | {means[0]:.3f} | {means[1]:.3f} | {means[2]:.4f} | {means[3]:.3f}", flush=True)


if __name__ == "__main__":
    main()
