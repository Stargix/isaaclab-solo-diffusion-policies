"""Compare achieved and command-integrated labels; no policy training."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from scripts.diffusion_policy.train.conditioning.goal_builder import build_goal_vector
from scripts.diffusion_policy.train.conditioning.command_path import integrate


def label(pos, height, dt, *, quat=None, yaw=None):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1))]
    origin_quat = quat[0] if quat is not None else np.array([1., 0., 0., 0.])
    return build_goal_vector(pos, distance, 0, len(pos) - 1, pos[0], origin_quat,
                             quat_w=quat, yaws_w=yaw, dt=dt, v_req_clip=2.0,
                             goal_representation="hindsight_geom_profile16", height_profile_w=height)


def audit(path, stride):
    results = defaultdict(list)
    counts = defaultdict(set)
    with h5py.File(path, "r") as handle:
        data = handle["data"]
        schema = data.attrs.get("condition_schema")
        if schema != "velocity_xyyaw_plus_desired_base_height_v1":
            raise ValueError(f"Unsupported command schema: {schema!r}")
        dt = 1. / float(data.attrs["control_rate_hz"])
        horizon = round(2 / dt)
        if not np.isclose(horizon * dt, 2):
            raise ValueError("Expected a two-second horizon on the sample grid")
        for name, demo in data.items():
            obs = demo["obs"]
            cmd, pos, quat, height = (obs[key][:] for key in
                                     ("command_speed", "root_pos_w", "root_quat_w", "desired_base_height"))
            height = height.reshape(-1)
            if cmd.shape != (len(pos), 3) or len(quat) != len(pos) or len(height) != len(pos):
                raise ValueError(f"Misaligned observations in {name}")
            posture = "crouch" if height[0] < .23 else "walk"
            if np.ptp(height) > 1e-5:
                raise ValueError(f"Expected a constant commanded height in {name}")
            for start in range(0, len(pos) - horizon, stride):
                end = start + horizon
                sl = slice(start, end + 1)
                reached = label(pos[sl], height[sl], dt, quat=quat[sl])
                nominal_pos, nominal_yaw = integrate(cmd[start:end], dt)
                nominal = label(nominal_pos, height[sl], dt, yaw=nominal_yaw)
                differences = reached[:12].reshape(4, 3)[:, :2] - nominal[:12].reshape(4, 3)[:, :2]
                distance = np.linalg.norm(differences, axis=1)
                yaw_error = np.angle(complex(reached[14], reached[13]) *
                                     complex(nominal[14], -nominal[13]))
                row = [float(np.sqrt(np.mean(distance**2))), float(distance[-1]),
                       float(abs(yaw_error)), float(abs(reached[-1] - nominal[-1]))]
                if not np.isfinite(row).all():
                    raise ValueError(f"Nonfinite labels in {name}")
                speed = float(reached[-1])
                speed_bin = "<0.4" if speed < .4 else "0.4–0.65" if speed < .65 else ">=0.65"
                turn = "turn" if abs(nominal_yaw[-1]) >= .3 else "small_net_turn"
                for key in (posture, f"{posture}/{speed_bin}", f"{posture}/{turn}"):
                    results[key].append(row)
                    counts[key].add(name)
    metrics = ("preview_rmse_m", "endpoint_error_m", "terminal_yaw_error_rad", "pace_error_m_s")
    if not results:
        raise ValueError("No complete windows")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return dict(dataset=str(path), sha256=digest, window_s=2, stride_frames=stride,
                turn_definition="absolute net integrated yaw >= 0.3 rad",
                groups={key: dict(demos=len(counts[key]), windows=len(rows),
                                  **{m: dict(median=float(a), p90=float(b)) for m, a, b in
                                     zip(metrics, *np.quantile(rows, [.5, .9], axis=0), strict=True)})
                        for key, rows in sorted(results.items())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--stride", type=int, default=25, help="sample one window start per N frames")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    report = json.dumps(audit(args.dataset.resolve(), args.stride), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            file.write(report + "\n")
    for group in ("walk", "crouch"):
        print(group, json.loads(report)["groups"].get(group))
