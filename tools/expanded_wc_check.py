"""Check cached-goal parity and achieved speed coverage by posture and command."""
from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np
import torch

from scripts.diffusion_policy.train.data.dataset import SpatialHindsightDataset

# Achieved-speed bins. Straight fast crouch is gated up to 0.90 m/s because the
# 1.0 m/s command is a ceiling, not a promise that every window reaches it.
# Turns are gated only through 0.65 m/s. On the original walk dataset, collected
# with an 0.80 m/s arc cap, achieved turn speed almost never reached 0.65-0.80.
STRAIGHT_BINS = (1, 4, 5)  # 0.25-0.40, 0.65-0.80, 0.80-0.90
TURN_BINS = (3,)  # 0.50-0.65
MIN_DEMOS = 10
EXPECTED_LIMITS = {
    "forward_speed_min": 0.10,
    "forward_speed_max": 1.00,
    "arc_forward_speed_max": 0.90,
    "reverse_speed_abs_max": 0.50,
    "lateral_speed_abs_max": 0.25,
    "lateral_forward_speed_min": 0.15,
    "lateral_forward_speed_max": 0.35,
    "yaw_rate_abs_max": 0.50,
    "stop_probability": 0.08,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("dataset")
    parser.add_argument("--walk-hdf5")
    parser.add_argument("--crouch-hdf5")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.walk_hdf5 or args.crouch_hdf5:
        if not (args.walk_hdf5 and args.crouch_hdf5):
            raise SystemExit("Pass both --walk-hdf5 and --crouch-hdf5.")
        check_collection_limits(args.walk_hdf5, "walk")
        check_collection_limits(args.crouch_hdf5, "crouch")
    with open(args.config, encoding="utf-8") as stream:
        config = json.load(stream)
    dataset_cfg = config.get("dataset", config)
    keys = (
        "history", "prediction_horizon", "execution_offset", "goal_horizon_steps",
        "waypoint_time_offsets_s", "step_stride", "dt", "v_req_clip", "goal_source",
        "goal_representation", "include_padded_starts", "startup_sample_multiplier",
        "symmetry_mode",
    )
    dataset = SpatialHindsightDataset(
        [args.dataset], **{key: dataset_cfg[key] for key in keys if key in dataset_cfg}
    )
    rng = np.random.default_rng(42)
    symmetry = dataset._symmetry_count
    base = rng.choice(len(dataset.samples), min(512, len(dataset.samples)), replace=False)
    indices = [int(i) * symmetry + j for i in base for j in range(symmetry)]
    indices += list(range(min(symmetry * 8, len(dataset))))

    os.environ["PATHDIFF_CACHE_GOALS"] = "0"
    start = time.perf_counter()
    expected = [dataset[i] for i in indices]
    uncached_s = time.perf_counter() - start
    os.environ["PATHDIFF_CACHE_GOALS"] = "1"
    start = time.perf_counter()
    dataset.warm_goal_cache()
    warm_s = time.perf_counter() - start
    start = time.perf_counter()
    cached = [dataset[i] for i in indices]
    cached_s = time.perf_counter() - start
    for left, right in zip(expected, cached):
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
    start = time.perf_counter()
    for index in indices:
        dataset[index]
    repeat_s = time.perf_counter() - start

    edges = [0.0, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 1.05, np.inf]
    support: dict[str, dict[str, np.ndarray]] = {}
    horizon = dataset.goal_horizon_steps
    with h5py.File(args.dataset, "r") as source:
        for demo in dataset.demos:
            add_coverage(source, demo, support, horizon, dataset.dt, edges)

    report = {
        "bin_edges": edges[:-1] + ["inf"],
        "coverage": support,
        "parity_samples": len(indices),
        "uncached_fetch_s": uncached_s,
        "cache_build_s": warm_s,
        "cached_fetch_s": cached_s,
        "cached_repeat_s": repeat_s,
        "gates": {
            "straight_bins": list(STRAIGHT_BINS),
            "turn_bins": list(TURN_BINS),
            "min_demos": MIN_DEMOS,
            "lateral_and_reverse": "reported_only",
        },
    }
    print(json.dumps(report, default=lambda value: value.tolist(), indent=2))
    if not args.smoke:
        for posture in ("walk", "crouch"):
            _require(support, f"{posture}/straight", STRAIGHT_BINS)
            _require(support, f"{posture}/turn_left", TURN_BINS)
            _require(support, f"{posture}/turn_right", TURN_BINS)
    print("[PARITY_OK]")


def check_collection_limits(path: str, skill: str) -> None:
    with h5py.File(path, "r") as source:
        raw = source["data"].attrs.get("route_generation_config_json")
        if raw is None:
            raise SystemExit(f"{path}: missing route_generation_config_json")
        if isinstance(raw, bytes):
            raw = raw.decode()
        config = json.loads(raw)
        limits = config.get("phase_a_command_distribution", {})
        mismatches = {
            key: (limits.get(key), expected)
            for key, expected in EXPECTED_LIMITS.items()
            if limits.get(key) != expected
        }
        if mismatches:
            raise SystemExit(f"{skill} collection limits differ from the unified envelope: {mismatches}")
        print(f"[LIMITS_OK] {skill} {path}")


def _require(support: dict, key: str, bins: tuple[int, ...]) -> None:
    group = support.get(key)
    if group is None or (group["demos_per_bin"][list(bins)] < MIN_DEMOS).any():
        raise SystemExit(f"Insufficient achieved coverage for {key}: inspect report.")


def add_coverage(source, demo, support, horizon, dt, edges) -> None:
    arc = demo.cumulative_xy
    if len(arc) <= horizon:
        return
    speed = (arc[horizon:] - arc[:-horizon]) / (horizon * dt)
    heights = demo.desired_base_height
    posture = "crouch" if heights is not None and float(np.median(heights)) < 0.23 else "walk"
    obs = source["data"][demo.demo_name]["obs"]
    groups = {"all": speed}
    if "command_speed" not in obs:
        raise KeyError(f"{demo.demo_name}: missing obs/command_speed")
    cmd = obs["command_speed"][:]
    changed = np.any(np.abs(np.diff(cmd[:, :3], axis=0)) > 1e-5, axis=1)
    prefix = np.r_[0, np.cumsum(changed)]
    stable = prefix[horizon:] == prefix[:-horizon]
    vx, vy, wz = cmd[:-horizon, :3].T
    forward = stable & (vx > 0.05) & (np.abs(vy) <= 0.10)
    groups.update(
        straight=speed[forward & (np.abs(wz) <= 0.12)],
        turn_left=speed[forward & (wz >= 0.25)],
        turn_right=speed[forward & (wz <= -0.25)],
        lateral=speed[stable & (np.abs(vy) >= 0.15)],
        reverse=speed[stable & (vx < -0.10)],
    )
    for mode, speeds in groups.items():
        stats = support.setdefault(
            f"{posture}/{mode}",
            {"windows": np.zeros(8, dtype=int), "demos_per_bin": np.zeros(8, dtype=int)},
        )
        counts = np.histogram(speeds, bins=edges)[0]
        stats["windows"] += counts
        stats["demos_per_bin"] += counts > 0


if __name__ == "__main__":
    main()
