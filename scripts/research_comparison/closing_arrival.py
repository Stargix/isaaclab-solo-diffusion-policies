"""Audit first goal entry separately from crossing the terminal station."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def crossing(xy, path, dt, eps=1e-5):
    """Cross the endpoint plane within +/-15 cm across the final tangent."""
    tangent = path[-1] - path[-2]
    tangent /= np.linalg.norm(tangent)
    relative = np.asarray(xy, dtype=np.float64) - path[-1]
    along = relative @ tangent
    lateral = relative @ np.array([-tangent[1], tangent[0]])
    for j in np.flatnonzero(along >= -eps):
        if j and along[j-1] < -eps:
            f = (-eps - along[j-1]) / (along[j] - along[j-1])
            if abs(lateral[j-1] + f*(lateral[j] - lateral[j-1])) <= .15:
                return float((j+f)*dt)
        if abs(lateral[j]) <= .15:
            return float((j+1)*dt)
    return None


def analyze(root):
    rows = []
    for folder in sorted((root / "outputs").iterdir()):
        actor, _, profile = folder.name.partition("_")
        if not profile.endswith(("_single", "_constant")):
            continue
        ep = json.loads((folder / "episode_metrics.json").read_text())
        meta = json.loads((folder / "timeseries_metadata.json").read_text())
        dt = meta["dt_s"]
        with np.load(folder / "timeseries.npz", allow_pickle=False) as z:
            valid, xy = z["valid"], z["positions_xy"]
        for i, (e, s) in enumerate(zip(ep, meta["scenarios"], strict=True)):
            assert s["index"] == i
            assert np.array_equal(np.flatnonzero(valid[:, i]), np.arange(valid[:, i].sum()))
            path = np.array(s["path_xy"], dtype=np.float64)
            trace = xy[valid[:, i], i]
            target = e["route_target_progress_m"]/e["requested_speed"]
            gate = e["task_success_time_s"] if e["task_arrived"] else None
            assert gate is not None and np.isfinite(target) and target > 0
            times = {str(eps): crossing(trace, path, dt, eps) for eps in (0., 1e-6, 1e-5, 1e-4)}
            distance = None
            if len(trace) * dt >= target >= dt:
                t = (np.arange(len(trace)) + 1)*dt
                pos = np.array([np.interp(target, t, trace[:, k]) for k in (0, 1)])
                distance = float(np.linalg.norm(pos - path[-1]))
            rows.append(dict(actor=actor, key=[profile, s["repeat"], s["requested_speed_m_s"],
                             s["path_height_m"], s["transition_direction"]], target=target,
                             gate=gate, endpoint=times, distance_at_target_m=distance,
                             samples=len(trace), legacy_endpoint=bool(e["route_arrived"])))
    assert len(rows) == 2304 and len({(r["actor"], tuple(r["key"])) for r in rows}) == 2304
    pairs = defaultdict(list)
    for row in rows:
        pairs[tuple(row["key"])].append(row)
    assert len(pairs) == 256 and all(len(p) == 9 for p in pairs.values())
    common = {k for k, group in pairs.items() if all(r["endpoint"]["1e-05"] is not None for r in group)}

    def aggregate(group, event):
        out = []
        for row in group:
            t = row["gate"] if event == "gate" else row["endpoint"][event]
            if t is not None:
                out.append((t-row["target"])/row["target"]*100)
        return dict(arrived=len(out), mae_pct=float(np.mean(np.abs(out))) if out else None,
                    signed_pct=float(np.mean(out)) if out else None)

    results = {}
    for actor in sorted({r["actor"] for r in rows} | {"wc", "h", "g"}):
        group = [r for r in rows if r["actor"].rstrip("0123456789") == actor or r["actor"] == actor]
        shared = [r for r in group if tuple(r["key"]) in common]
        results[actor] = dict(n=len(group), gate=aggregate(group, "gate"),
                              legacy_endpoint=sum(r["legacy_endpoint"] for r in group),
                              terminal_station={e: aggregate(group, e) for e in rows[0]["endpoint"]},
                              common=dict(gate=aggregate(shared, "gate"),
                                          terminal_station=aggregate(shared, "1e-05")),
                              samples_after_gate=sum(r["samples"]*.02 > r["gate"]+.02 for r in group))
    return dict(common_conditions=len(common), summary=results, attempts=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    path = np.array([[0., 0.], [1., 0.]])
    assert crossing([[.9, 0], [.99, 0]], path, .02) is None
    assert abs(crossing([[.9, 0], [1.1, 0]], path, .02, 0.) - .03) < 1e-9
    assert crossing([[.9, 1], [1.1, 1]], path, .02) is None
    assert crossing([[.9, 0], [.999999, 0]], path, .02) is not None
    report = analyze(a.root)
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({k: report["summary"][k] for k in ("wc", "h", "g")}, indent=2))
