"""Check cached-goal parity and achieved crouch-speed coverage."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from scripts.diffusion_policy.train.data.dataset import SpatialHindsightDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("dataset")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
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
    expected = [dataset[i] for i in indices]
    os.environ["PATHDIFF_CACHE_GOALS"] = "1"
    dataset.warm_goal_cache()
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
    for demo in dataset.demos:
        arc = demo.cumulative_xy
        if len(arc) <= horizon:
            continue
        speed = (arc[horizon:] - arc[:-horizon]) / (horizon * dataset.dt)
        heights = demo.desired_base_height
        posture = "crouch" if heights is not None and float(np.median(heights)) < 0.23 else "walk"
        stats = support.setdefault(
            posture,
            {"windows": np.zeros(8, dtype=int), "demos_per_bin": np.zeros(8, dtype=int)},
        )
        counts = np.histogram(speed, bins=edges)[0]
        stats["windows"] += counts
        stats["demos_per_bin"] += counts > 0

    report = {
        "bin_edges": edges[:-1] + ["inf"],
        "coverage": support,
        "parity_samples": len(indices),
        "cached_fetch_s": cached_s,
        "cached_repeat_s": repeat_s,
    }
    print(json.dumps(report, default=lambda value: value.tolist(), indent=2))
    if not args.smoke:
        crouch = support.get("crouch")
        if crouch is None or int(crouch["demos_per_bin"][2]) < 10 or int(crouch["demos_per_bin"][4:7].min()) < 10:
            raise SystemExit("Too little fast-crouch coverage. Inspect the report before training.")
    print("[PARITY_OK]")


if __name__ == "__main__":
    main()
