"""Post-settle coverage and local transition diagnostics for saved WC rollouts."""
from collections import defaultdict

import numpy as np

from .analyze_frequency_holdout import sections_for
from scripts.diffusion_policy.evaluation.diagnostic_v2 import _interpolate_first_passage


def settled_start(length, target, speed, horizon=24.0):
    """Recover s0 only when the recorded target was not horizon-limited."""
    if not np.isfinite(target) or not 0 < target <= length + 1e-5:
        return None
    if target >= speed * horizon - 1e-5:
        return None
    return max(0., length - target)


def adjusted_sections(progress, height, edges, targets, start):
    if start is None or start + .04 >= edges[1]:
        return None
    # Adapt only the initial buffer. Never shift any commanded transition.
    return sections_for(progress, height, (start, *edges[1:]), targets)


def local_change(progress, height, boundary, targets, dt, action_delta, speed=None):
    """An ordered 20–80% crossing, independent of full-route section scores."""
    if len(progress) < 2:
        return None
    arc = np.maximum.accumulate(progress)
    if arc[0] > boundary - .4 or arc[-1] < boundary + .4:
        return None
    fraction = (height - targets[0]) / (targets[1] - targets[0])
    # Restrict to the first visit; never splice two passes after a reversal.
    left, right = np.searchsorted(arc, [boundary - .4, boundary + .4])
    window = np.zeros(len(progress), dtype=bool)
    window[left:right + 1] = True
    if np.any(progress[window] < boundary - .4):
        return None
    eligible = window[:-1] & window[1:]
    crossings = []
    for level in (.2, .8):
        found = np.flatnonzero(eligible & (fraction[:-1] < level) & (fraction[1:] >= level))
        candidates = [i + (level - fraction[i]) / (fraction[i+1] - fraction[i]) for i in found]
        candidates = [t for t in candidates if not crossings or t > crossings[-1]]
        if not candidates:
            return None
        crossings.append(candidates[0])
    offsets = np.interp(crossings, np.arange(len(progress)), progress) - boundary
    delta = action_delta[window]
    if not np.isfinite(delta).all():
        delta = np.array([])
    def stable(grid, target):
        observed = _interpolate_first_passage(progress, height, grid)
        return bool(np.isfinite(observed).all() and np.mean(np.abs(observed - target) <= .03) >= .9)

    # Match duration as well as speed: longer windows have more chances for a peak.
    # Select the reference without looking at the action amplitudes.
    reference = np.array([])
    speed_gap = None
    if speed is not None and delta.size >= 10 and np.isfinite(speed[window]).all():
        valid = (np.abs(progress - boundary) >= .6) & np.isfinite(speed) & np.isfinite(action_delta)
        candidates = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid, delta.size).all(axis=1))
        if candidates.size:
            speeds = np.lib.stride_tricks.sliding_window_view(speed, delta.size)[candidates]
            gaps = np.abs(np.median(speeds, axis=1) - np.median(speed[window]))
            best = int(np.argmin(gaps))
            if gaps[best] <= .10:
                start = candidates[best]
                reference = action_delta[start:start + delta.size]
                speed_gap = float(gaps[best])
    return dict(duration_s=float(np.diff(crossings)[0] * dt),
                start_offset_m=float(offsets[0]), end_offset_m=float(offsets[1]),
                stable_before=stable(boundary + np.linspace(-.4, -.25, 16), targets[0]),
                stable_after=stable(boundary + np.linspace(.25, .4, 16), targets[1]),
                action_delta_p95=float(np.quantile(delta, .95)) if delta.size else None,
                action_delta_peak=float(np.max(delta)) if delta.size else None,
                window_n=int(window.sum()), reference_n=int(reference.size), speed_gap_m_s=speed_gap,
                action_delta_reference_peak=float(np.max(reference)) if reference.size else None,
                action_delta_reference_p95=float(np.quantile(reference, .95)) if reference.size >= 10 else None)


def paired_metrics(cases, actors):
    result = {}
    for actor in actors:
        changes = [case[actor]["local_change"] for case in cases]
        metrics = {}
        for key in ("duration_s", "start_offset_m", "end_offset_m"):
            metrics[key] = float(np.median([c[key] for c in changes])) if changes else None
        for stat in ("peak", "p95"):
            key = "action_delta_" + stat
            ref = "action_delta_reference_" + stat
            for field in (key, ref):
                values = [c[field] for c in changes if c[field] is not None]
                metrics[field] = float(np.median(values)) if values else None
                metrics[field + "_n"] = len(values)
            differences = [c[key] - c[ref] for c in changes if c[ref] is not None]
            metrics[key + "_excess"] = float(np.median(differences)) if differences else None
        result[actor] = metrics
    return result


def spatial_summary(rows):
    groups, cases = defaultdict(list), defaultdict(dict)
    for r in rows:
        if r["pace"] != "checkpoint" or not r["in_envelope"]:
            continue
        profile = r["condition"][3]
        groups[r["actor"], profile].append(r)
        if profile in ("walk_to_crouch", "crouch_to_walk"):
            cases[tuple(r["condition"])][r["actor"]] = r
    results = []
    for group, records in sorted(groups.items()):
        adjusted = [r["adjusted_sections"] for r in records if r["adjusted_sections"] is not None]
        results.append(dict(group=group, attempts=len(records), adjusted_available=len(adjusted),
                            legacy_pass=sum(r["all_sections"] for r in records),
                            adjusted_covered=sum(all(s["complete"] for s in x) for x in adjusted),
                            adjusted_pass=sum(all(s["conforms"] for s in x) for x in adjusted),
                            locally_eligible=sum(r["local_change"] is not None for r in records),
                            locally_stable=sum(c["stable_before"] and c["stable_after"]
                                               for r in records if (c := r["local_change"]) is not None)))
    actors = sorted({r["actor"] for r in rows if r["actor"].startswith(("path_diff", "hierarchy"))
                     and r["pace"] == "checkpoint"})
    paired = []
    for direction in ("walk_to_crouch", "crouch_to_walk"):
        eligible = [case for key, case in cases.items() if key[3] == direction and actors
                    and all(a in case and case[a]["local_change"] is not None for a in actors)]
        stable = [c for c in eligible if all(c[a]["local_change"]["stable_before"]
                                          and c[a]["local_change"]["stable_after"] for a in actors)]
        matched = [c for c in stable if all(c[a]["local_change"]["reference_n"] for a in actors)]
        paired.append(dict(direction=direction, common_cases=len(eligible), stable_common_cases=len(stable),
                           matched_stable_cases=len(matched), actors=paired_metrics(eligible, actors),
                           stable_actors=paired_metrics(stable, actors),
                           matched_stable_actors=paired_metrics(matched, actors)))
    return dict(by_actor_profile=results, common_path_diff_hierarchy=paired)
