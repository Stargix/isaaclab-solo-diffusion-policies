"""Summarize saved matched-bank outcomes; does not rerun simulation."""
import argparse
import csv
import hashlib
import io
import json
import statistics
import zipfile
from pathlib import Path

from .audit_saved_sections import summarize as summarize_sections
from .closing_arrival import crossing as legacy_crossing
from .strict_arrival import crossing as strict_crossing
from .analyze_frequency_holdout import condition

SEEDS = (42, 43, 44)


def normalized_args(job):
    args = list(job["args"])
    for option in ("--checkpoint", "--output_dir"):
        args[args.index(option) + 1] = "<ignored>"
    return tuple(args)


def mean_sd(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values)}


def collect_core(jobs, read, geometry):
    import numpy as np

    metrics = {}
    for job in jobs:
        profile = job["profile"]
        if profile not in ("constant", "single"):
            continue
        raw = json.loads(read(job, "episode_metrics.json"))
        meta = json.loads(read(job, "timeseries_metadata.json"))
        with np.load(io.BytesIO(read(job, "timeseries.npz")), allow_pickle=False) as arrays:
            xy, valid = arrays["positions_xy"], arrays["valid"]
        dt = meta["dt_s"]
        for i, (row, scenario) in enumerate(zip(raw, meta["scenarios"], strict=True)):
            key, _, _ = condition(scenario, profile)
            if key in metrics or i != scenario["index"]:
                raise ValueError(f"misindexed or duplicate trajectory: {key}")
            path = np.asarray(scenario["path_xy"], dtype=float)
            if not np.array_equal(geometry.setdefault(key, path), path):
                raise ValueError(f"unaligned route: {key}")
            mask = valid[:, i]
            if not np.array_equal(np.flatnonzero(mask), np.arange(mask.sum())):
                raise ValueError(f"noncontiguous trace: {key}")
            target = row["route_target_progress_m"] / row["requested_speed"]
            errors = {}
            for name, crossing in (("legacy", legacy_crossing), ("strict", strict_crossing)):
                t = crossing(xy[mask, i], path, dt)
                errors[name] = float(t / target - 1) if t is not None else None
            metrics[key] = errors
    if len(metrics) != 256:
        raise ValueError("incomplete core trajectory bank")
    return metrics


def build(archive, bank):
    original = json.loads((bank / "protocol.json").read_text())
    digest = hashlib.sha256()
    with (bank / "routes.npz").open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest().lower() != original["inputs"][original["bank"]].lower():
        raise ValueError("local route bank bytes do not match protocol")
    old = json.loads((bank / "frequency_analysis.json").read_text())["attempts"]
    results, arm_rows, endpoints, geometry, learning = {}, {}, {}, {}, {}
    with zipfile.ZipFile(archive) as z:
        for seed in SEEDS:
            protocol = json.loads(z.read(f"eval_{seed}/protocol.json"))
            if protocol["inputs"][original["bank"]] != original["inputs"][original["bank"]]:
                raise ValueError("route-bank digest mismatch")
            original_jobs = [normalized_args(j) for j in original["jobs"] if j["actor"] == f"wc{seed}"]
            new_jobs = [normalized_args(j) for j in protocol["jobs"] if j["actor"] == "alignedlast"]
            if sorted(original_jobs) != sorted(new_jobs):
                raise ValueError(f"evaluation arguments differ for seed {seed}")
            rows = json.loads(z.read(f"eval_{seed}/frequency_analysis.json"))["attempts"]
            learning[str(seed)] = {}
            for actor in protocol["actors"]:
                name = actor["id"]
                if not name.startswith(("aligned", "masked")):
                    continue
                core = [r for r in rows if r["actor"] == name
                        and not r["condition"][3].startswith("repeat_")]
                if len(core) != 256 or len({tuple(r["condition"]) for r in core}) != 256:
                    raise ValueError(f"incomplete learning snapshot: {seed}/{name}")
                learning[str(seed)][name] = {
                    "steps": actor["total_physics_steps"], "attempts": len(core),
                    "arrived": sum(r["arrived"] for r in core),
                    "timed_tracking_pass": sum(r["tracking_pass"] and r["arrived"] and
                        abs(r["relative_arrival_time_error"]) <= .05 for r in core),
                    "cte_cm": statistics.mean(r["active_cte_m"] * 100 for r in core
                                              if r["active_cte_m"] is not None),
                }
            for arm in ("alignedlast", "maskedlast"):
                arm_rows[(arm, seed)] = [r for r in rows if r["actor"] == arm]
                if len(arm_rows[(arm, seed)]) != 384:
                    raise ValueError(f"unexpected result count: {arm} {seed}")
                summarize_sections(arm_rows[(arm, seed)])
            for arm in ("alignedlast", "maskedlast"):
                heights = []
                endpoints[arm, seed] = collect_core(
                    [j for j in protocol["jobs"] if j["actor"] == arm],
                    lambda j, name: z.read(f"eval_{seed}/metrics/{j['id']}/{name}"),
                    geometry)
                for job in protocol["jobs"]:
                    if job["actor"] != arm or job["profile"] not in ("constant", "single"):
                        continue
                    data = z.read(f"eval_{seed}/metrics/{job['id']}/evaluation_summary.csv").decode("utf-8-sig")
                    heights.extend(float(r["active_height_mae_m"]) * 100 for r in csv.DictReader(io.StringIO(data)))
                if len(heights) != 256:
                    raise ValueError(f"height count mismatch: {arm} {seed}")
                results[(arm, seed)] = heights
        for prefix in ("h", "g", "wc"):
            for seed in SEEDS:
                actor = f"{prefix}{seed}"
                endpoints[prefix, seed] = collect_core(
                    [j for j in original["jobs"] if j["actor"] == actor],
                    lambda j, name: (bank / "outputs" / j["id"] / name).read_bytes(),
                    geometry)
                arm_rows[(prefix, seed)] = [r for r in old if r["actor"] == actor]
                if len(arm_rows[(prefix, seed)]) != 384:
                    raise ValueError(f"unexpected result count: {actor}")
                summarize_sections(arm_rows[(prefix, seed)])
                heights = []
                for job in original["jobs"]:
                    if job["actor"] == actor and job["profile"] in ("constant", "single"):
                        path = bank / "outputs" / job["id"] / "evaluation_summary.csv"
                        with path.open(encoding="utf-8-sig", newline="") as stream:
                            heights.extend(float(r["active_height_mae_m"]) * 100 for r in csv.DictReader(stream))
                if len(heights) != 256:
                    raise ValueError(f"height count mismatch: {actor}")
                results[(prefix, seed)] = heights
    output = {}
    for arm in ("alignedlast", "maskedlast", "h", "g", "wc"):
        per_seed = {}
        for seed in SEEDS:
            rows = arm_rows[(arm, seed)]
            core = [r for r in rows if not r["condition"][3].startswith("repeat_")]
            repeated = [r for r in rows if r["condition"][3].startswith("repeat_")]
            if len(core) != 256 or len(repeated) != 128:
                raise ValueError(f"wrong profile counts: {arm} {seed}")
            arrivals = [r for r in core if r["arrived"]]
            timings = endpoints[arm, seed]
            if set(timings) != {tuple(r["condition"]) for r in core}:
                raise ValueError(f"trajectory and analysis conditions differ: {arm}/{seed}")
            per_seed[str(seed)] = {
                "core_arrivals": len(arrivals),
                "tracking_pass": sum(r["tracking_pass"] for r in core),
                "timed_tracking_pass": sum(r["tracking_pass"] and r["arrived"] and
                    abs(r["relative_arrival_time_error"]) <= .05 for r in core),
                "cte_cm": statistics.mean(r["active_cte_m"] * 100 for r in core if r["active_cte_m"] is not None),
                "height_cm": statistics.mean(results[(arm, seed)]),
                "entry_abs_percent": statistics.mean(abs(r["relative_arrival_time_error"]) * 100 for r in arrivals),
                "repeated_all_sections": sum(r["all_sections"] for r in repeated),
                "sections": summarize_sections(rows),
                "plane": {
                    mode: {"crossed": len(errors), "on_time": sum(abs(e) <= .05 for e in errors),
                           "signed_percent": 100 * statistics.mean(errors) if errors else None,
                           "mae_percent": 100 * statistics.mean(map(abs, errors)) if errors else None}
                    for mode in ("legacy", "strict")
                    for errors in [[e[mode] for e in timings.values() if e[mode] is not None]]
                },
            }
        output[arm] = {"seeds": per_seed, "actor_mean_sd": {
            key: mean_sd([per_seed[str(seed)][key] for seed in SEEDS])
            for key in ("cte_cm", "height_cm", "entry_abs_percent")}}
    paired = {}
    for cohort in ("alignedlast", "wc"):
        arms = (cohort, "h", "g")
        for mode in ("legacy", "strict"):
            common = {k for k in geometry if all(endpoints[a, s][k][mode] is not None
                                                 for a in arms for s in SEEDS)}
            paired[f"{cohort}_{mode}"] = {
                "common_conditions": len(common),
                "mae_percent": {a: 100 * statistics.mean(abs(endpoints[a, s][k][mode])
                                                         for s in SEEDS for k in common)
                                for a in arms} if common else {}}
    output["paired_planes"] = paired
    output["learning"] = learning
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pace-summary", type=Path)
    parser.add_argument("--figure-evidence", type=Path)
    args = parser.parse_args()
    result = build(args.archive, args.bank)
    if args.pace_summary is not None:
        result["historical_feedback"] = {
            actor: row["by_speed"]
            for actor, row in json.loads(args.pace_summary.read_text())["pace"].items()
        }
    if args.figure_evidence is not None:
        result.setdefault("historical_feedback", {})["wc42"] = json.loads(
            args.figure_evidence.read_text())["pace"]["paired_arrival_time_by_speed"]
    encoded = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    print(json.dumps({k: v.get("actor_mean_sd", v) for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
