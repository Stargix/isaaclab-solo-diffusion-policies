"""Score the frozen expanded WC bank without selecting checkpoints or thresholds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.diffusion_policy.evaluation.metrics import project_trajectory_to_polyline
from .analyze_frequency_holdout import condition, sections_for
from .strict_arrival import crossing
from .suite import sha
from .expanded_spatial_audit import adjusted_sections, local_change, settled_start, spatial_summary


def transition(progress, height, boundary, targets, dt, sections):
    """Individual 20–80% traversal near the change; neither effort nor jerk."""
    if not all(x["conforms"] for x in sections):
        return None
    if not len(progress) or min(progress) > boundary - .4 or max(progress) < boundary + .4:
        return None
    fraction = (height - targets[0]) / (targets[1] - targets[0])
    within = (progress[:-1] >= boundary - .4) & (progress[1:] <= boundary + .4)
    crossings = []
    for level in (.2, .8):
        indices = np.flatnonzero(within & (fraction[:-1] < level) & (fraction[1:] >= level))
        if crossings:
            indices = indices[indices >= crossings[-1][0]]
        if not len(indices):
            return None
        i = int(indices[0])
        alpha = float((level - fraction[i]) / (fraction[i + 1] - fraction[i]))
        crossings.append((i, alpha))
    (i, a), (j, b) = crossings
    delta = (j + b - i - a) * dt
    if delta <= 0:
        return None
    start, end = i + a, j + b
    return dict(duration_s=delta, start_offset_m=float(np.interp(start, np.arange(len(progress)), progress) - boundary),
                end_offset_m=float(np.interp(end, np.arange(len(progress)), progress) - boundary))


def score(root, *, spatial_audit=False):
    protocol = json.loads((root / "protocol.json").read_text())
    rows, seen, geometry = [], set(), {}
    for job in protocol["jobs"]:
        stamp = json.loads((root / "state" / (job["id"] + ".json")).read_text())
        if stamp["job"] != job or any(sha(p) != h for p, h in stamp["outputs"].items()):
            raise ValueError(f"Artifact changed: {job['id']}")
        folder = Path(job["output"])
        raw = json.loads((folder / "episode_metrics.json").read_text())
        meta = json.loads((folder / "timeseries_metadata.json").read_text())
        dt = meta["dt_s"]
        if len(raw) != job["expected"] or not np.isclose(dt, .02):
            raise ValueError(f"Wrong count or timebase: {job['id']}")
        if job["pace"] == "scalar_frozen" and not meta["scalar_only_intervention"]:
            raise ValueError(f"Missing scalar-only intervention: {job['id']}")
        with np.load(folder / "timeseries.npz", allow_pickle=False) as trace:
            for i, (r, s) in enumerate(zip(raw, meta["scenarios"], strict=True)):
                key, edges, targets = condition(s, job["profile"])
                identity = (job["actor"], job["pace"], key)
                route_key = f"{key[0]}:{key[1]}"
                if (identity in seen or key[0] != job["family"] or s["index"] != i
                    or not 0 <= key[1] < protocol["repeats"]
                    or key[2] not in map(float, protocol["speeds"])):
                    raise ValueError(f"Invalid or duplicate attempt: {identity}")
                seen.add(identity)
                path = np.asarray(s["path_xy"])
                if not np.allclose(geometry.setdefault(key[:2], path - path[0]), path - path[0], atol=1e-5, rtol=0):
                    raise ValueError(f"Unpaired route: {key}")
                n = int(r["active_steps"])
                valid = trace["valid"][:, i]
                stop = int(valid.sum())
                if n > stop or not np.array_equal(np.flatnonzero(valid), np.arange(stop)):
                    raise ValueError(f"Invalid active trace: {identity}")
                xy, height = trace["positions_xy"][:n, i], trace["achieved_height_m"][:n, i]
                progress, cte = project_trajectory_to_polyline(xy, path) if n else (np.array([]), np.array([]))
                rmse = float(np.sqrt(np.mean(cte**2))) if n else None
                if n and not np.isclose(rmse, r["active_cross_track_rmse_m"], atol=1e-5):
                    raise ValueError(f"CTE mismatch: {identity}")
                sections = sections_for(progress, height, edges, targets)
                duration = float(r["route_target_progress_m"]) / key[2]
                arrived = bool(r["task_arrived"])
                entry = float(r["task_success_time_s"]) / duration - 1 if arrived else None
                # Active tracking stops at goal-region entry; endpoint timing does not.
                terminal = crossing(trace["positions_xy"][:stop, i], path, dt)
                change = transition(progress, height, edges[1], targets, dt, sections) if (
                    job["profile"] == "single" and n) else None
                if change is not None:
                    window = np.abs(progress - edges[1]) <= .4
                    delta = trace["action_delta_rms"][:n, i][window]
                    delta = delta[np.isfinite(delta)]
                    change["window_action_delta_rms_p95"] = float(np.quantile(delta, .95)) if delta.size else None
                tracking = bool(r["task_success"] and n and rmse <= .10)
                rows.append(dict(actor=job["actor"], pace=job["pace"], condition=key,
                                 in_envelope=key[2] <= protocol["route_ceiling_m_s"][route_key] + 1e-6,
                                 arrived=arrived, survived=bool(r["survived"]), task_pass=bool(r["task_success"]),
                                 tracking=tracking, on_time=bool(tracking and entry is not None and abs(entry) <= .05),
                                 cte_m=rmse, height_mae_m=float(r["active_height_mae_m"]) if n else None,
                                 entry_error=entry, endpoint_error=None if terminal is None else terminal / duration - 1,
                                 sections=sections, all_sections=all(x["conforms"] for x in sections),
                                 transition=change))
                if spatial_audit:
                    start = settled_start(edges[-1], float(r["route_target_progress_m"]), key[2])
                    rows[-1].update(
                        settled_start_m=start,
                        adjusted_sections=adjusted_sections(progress, height, edges, targets, start),
                        local_change=local_change(progress, height, edges[1], targets, dt,
                                                  trace["action_delta_rms"][:n, i],
                                                  trace["tangent_speed_m_s"][:n, i])
                        if job["profile"] == "single" and job["pace"] == "checkpoint" else None,
                    )
    return rows


def summarize(rows, *, collapse=False):
    buckets = defaultdict(list)
    for r in rows:
        family, _, speed, profile = r["condition"]
        if collapse:
            profile = "repeated" if profile.startswith("repeat_") else "core"
        buckets[r["actor"], r["pace"], r["in_envelope"],
                "all" if collapse else family, 0.0 if collapse else speed, profile].append(r)
    output = []
    for group, items in sorted(buckets.items()):
        metrics = {}
        for key in ("cte_m", "height_mae_m", "entry_error", "endpoint_error", "transition"):
            values = [r[key] for r in items if r[key] is not None]
            if key == "transition":
                values = [x["duration_s"] for x in values]
            metrics[key] = dict(n=len(values), mae=float(np.mean(np.abs(values))) if values else None)
        counts = {k: sum(r[k] for r in items) for k in ("arrived", "survived", "task_pass",
                                                       "tracking", "on_time", "all_sections")}
        output.append(dict(group=group, n=len(items), counts=counts, metrics=metrics))
    return output


def common_tracking(rows, actors):
    """Diagnostic only: compare errors on exactly the same successful requests."""
    by_case = defaultdict(dict)
    for row in rows:
        if row["pace"] == "checkpoint" and row["tracking"]:
            by_case[row["condition"]][row["actor"]] = row
    return summarize([row for case in by_case.values() if set(case) == actors
                      for row in case.values()], collapse=True)


def paired_pace(rows):
    fixed = {(r["actor"], r["condition"]): r for r in rows if r["pace"] == "scalar_frozen"}
    groups = defaultdict(list)
    for r in rows:
        key = r["actor"], r["condition"]
        if r["pace"] == "checkpoint" and key in fixed:
            groups[r["actor"], r["condition"][2], r["in_envelope"]].append((r, fixed.pop(key)))
    if fixed:
        raise ValueError("Unmatched pace intervention attempts")
    output = []
    for group, pairs in sorted(groups.items()):
        result = dict(group=group, n=len(pairs))
        for key in ("entry_error", "endpoint_error"):
            a, b = zip(*[(r[key], f[key]) for r, f in pairs])
            paired = [(abs(x), abs(y)) for x, y in zip(a, b) if x is not None and y is not None]
            result[key] = dict(dynamic_n=sum(x is not None for x in a), fixed_n=sum(y is not None for y in b),
                               paired_n=len(paired), paired_mae=np.mean(paired, axis=0).tolist() if paired else None)
        result["on_time"] = [sum(pair[i]["on_time"] for pair in pairs) for i in (0, 1)]
        output.append(result)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--spatial-audit", action="store_true",
                   help="Write separate diagnostics without replacing analysis.json")
    args = p.parse_args()
    root = args.root
    rows = score(root, spatial_audit=args.spatial_audit)
    if args.spatial_audit:
        (root / "spatial_audit.json").write_text(json.dumps(
            dict(attempts=rows, **spatial_summary(rows)), allow_nan=False))
        print(f"[SPATIAL_AUDIT] {len(rows)} attempts")
        raise SystemExit(0)
    protocol = json.loads((root / "protocol.json").read_text())
    data = dict(attempts=rows, by_actor=summarize(rows), headline_by_actor=summarize(rows, collapse=True),
                paired_pace=paired_pace(rows))
    if protocol["mode"] == "main":
        data["common_tracking_by_actor"] = common_tracking(rows, {a["id"] for a in protocol["actors"]})
    (root / "analysis.json").write_text(json.dumps(data, allow_nan=False))
    print(f"[SCORED] {len(rows)} attempts")
