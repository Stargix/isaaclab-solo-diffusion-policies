"""Score only complete, matched holdout outputs; preserve each actor's attempts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.diffusion_policy.evaluation.diagnostic_v2 import _interpolate_first_passage
from scripts.diffusion_policy.evaluation.metrics import project_trajectory_to_polyline
from .frequency_holdout import BASE, HIGH, LOW, REPEATS, SPEEDS
from .suite import sha


def sections_for(progress, height, edges, targets):
    sections = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        left = a + (.04 if i == 0 else 0)
        right = b - (.15 if i == len(targets) - 1 else 0)
        n = max(1, int(np.ceil((right - left) / .01)))
        grid = left + (np.arange(n) + .5) * (right - left) / n
        h = _interpolate_first_passage(progress, height, grid)
        observed = np.isfinite(h)
        covered = bool(observed.all() or (i == 0 and n > 1 and not observed[0] and observed[1:].all()))
        mae = float(np.mean(abs(h[observed] - targets[i]))) if observed.any() else None
        sections.append(dict(complete=covered, mae_m=mae, conforms=covered and mae <= .04))
    return sections


def condition(s, block):
    speed = float(s["requested_speed_m_s"])
    arc = np.asarray(s["path_cumulative_m"])
    high, low = float(HIGH), float(LOW)
    if block == "constant":
        targets = (float(s["path_height_m"]),)
        name = "stand" if targets[0] > .23 else "crouch"
        boundaries = ()
    elif block == "single":
        name = s["transition_direction"]
        if name not in ("walk_to_crouch", "crouch_to_walk") or s["transition_fraction"] != .5:
            raise ValueError("Unexpected single-change schedule")
        targets = (high, low) if name == "walk_to_crouch" else (low, high)
        boundaries = (float(arc[-1]) * .5,)
    else:
        name = block
        targets = (high, low, high, low, high) if name == "repeat_walk" else (low, high, low, high, low)
        if len(s["height_schedule_m"]) != 5 or not np.allclose(s["height_schedule_m"], targets) or s["height_segment_m"] != .8:
            raise ValueError("Unexpected repeated schedule")
        boundaries = (.8, 1.6, 2.4, 3.2)
    edges = (0., *boundaries, float(arc[-1]))
    key = s["path_shape"], int(s["repeat"]), speed, name
    return key, edges, targets


def analyze(root):
    protocol = json.loads((root / "protocol.json").read_text())
    expected = {(f, i, float(v), p) for f in BASE for i in range(REPEATS) for v in SPEEDS
                for p in ("stand", "crouch", "walk_to_crouch", "crouch_to_walk", "repeat_walk", "repeat_crouch")}
    seen, geometry, rows = defaultdict(set), {}, []
    for job in protocol["jobs"]:
        stamp = root / "state" / (job["id"] + ".json")
        if not stamp.is_file():
            raise ValueError(f"Unfinished job: {job['id']}")
        record = json.loads(stamp.read_text())
        if record["job"] != job or any(sha(p) != h for p, h in record["outputs"].items()):
            raise ValueError(f"Output or job changed: {job['id']}")
        folder = Path(job["output"])
        raw = json.loads((folder / "episode_metrics.json").read_text())
        meta = json.loads((folder / "timeseries_metadata.json").read_text())
        if len(raw) != job["expected"] or not np.isclose(meta["dt_s"], .02):
            raise ValueError(f"Unexpected episode count or timebase: {job['id']}")
        with np.load(folder / "timeseries.npz") as traces:
            for i, (r, s) in enumerate(zip(raw, meta["scenarios"], strict=True)):
                key, edges, targets = condition(s, job["profile"])
                actor = job["actor"]
                if key[0] != job["family"] or key not in expected or key in seen[actor]:
                    raise ValueError(f"Invalid or duplicate {key} for {actor}")
                seen[actor].add(key)
                path = np.asarray(s["path_xy"])
                aligned = path - path[0]
                ref = geometry.setdefault(key, aligned)
                if aligned.shape != ref.shape or not np.allclose(aligned, ref, atol=1e-5, rtol=0):
                    raise ValueError(f"Unpaired geometry: {key}")
                n = int(r["active_steps"])
                if not traces["valid"][:n, i].all():
                    raise ValueError(f"Invalid trace: {job['id']} / {i}")
                progress, cte = project_trajectory_to_polyline(traces["positions_xy"][:n, i], path) if n else (np.array([]), np.array([]))
                rmse = float(np.sqrt(np.mean(cte**2))) if n else None
                if n and not np.isclose(rmse, r["active_cross_track_rmse_m"], atol=1e-5):
                    raise ValueError(f"CTE mismatch: {job['id']} / {i}")
                sections = sections_for(progress, traces["achieved_height_m"][:n, i], edges, targets)
                arrived = bool(r["task_arrived"])
                nominal = float(r["route_target_progress_m"]) / key[2]
                timing = float(r["task_success_time_s"]) / nominal - 1 if arrived else None
                rows.append(dict(actor=actor, condition=key, arrived=arrived, survived=bool(r["survived"]),
                                 task_pass=bool(r["task_success"]), tracking_pass=bool(r["task_success"] and n and rmse <= .1),
                                 active_cte_m=rmse, sections=sections, all_sections=all(s["conforms"] for s in sections),
                                 relative_arrival_time_error=timing))
    if set(seen) != {a["id"] for a in protocol["actors"]} or any(v != expected for v in seen.values()):
        raise ValueError("Expected every registered actor on all 384 matched conditions")
    groups = defaultdict(list)
    for r in rows:
        groups[r["actor"], r["condition"][3], r["condition"][2]].append(r)
    summary = []
    for (actor, profile, speed), g in sorted(groups.items()):
        cte = [r["active_cte_m"] for r in g if r["active_cte_m"] is not None]
        timing = [abs(r["relative_arrival_time_error"]) for r in g if r["arrived"]]
        summary.append(dict(actor=actor, profile=profile, speed_m_s=speed, n=len(g),
                            **{f: sum(r[f] for r in g) for f in ("arrived", "survived", "task_pass", "tracking_pass", "all_sections")},
                            cte_n=len(cte), mean_active_cte_m=float(np.mean(cte)) if cte else None,
                            timing_n=len(timing), mean_absolute_relative_arrival_error=float(np.mean(timing)) if timing else None))
    (root / "frequency_analysis.json").write_text(json.dumps(dict(summary=summary, attempts=rows), allow_nan=False))
    print(f"Verified and scored {len(rows)} matched attempts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    analyze(p.parse_args().protocol)
