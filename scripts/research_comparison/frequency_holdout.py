"""Prepare and run the independent matched bank; never select checkpoints here."""
import argparse
import json
import os
from pathlib import Path
import re

from scripts.diffusion_policy.evaluation.route_bank import generate_bank, save_route_bank
from scripts.research_comparison.suite import FAMILIES, REPO, run, sha, source_hashes

BASE = tuple(FAMILIES[:4])
SPEEDS = ("0.25", "0.35")
REPEATS = 8
ROUTE_SEED = 2026120201
EVAL_SEED = "2026120202"
HIGH, LOW = "0.2932", "0.1705"
PROFILES = {
    "constant": (2, ("--path_heights", HIGH, LOW)),
    "single": (2, ("--transition_fractions", "0.5", "--transition_directions", "both")),
    "repeat_walk": (1, ("--height_profile", "interleaved", "--height_segment_m", "0.8",
                        "--height_cycle", HIGH, LOW)),
    "repeat_crouch": (1, ("--height_profile", "interleaved", "--height_segment_m", "0.8",
                          "--height_cycle", LOW, HIGH)),
}


def jobs_for(actors, inputs, bank, output, *, speeds=SPEEDS, repeats=REPEATS, profiles=PROFILES):
    jobs = []
    for actor in actors:
        for family in BASE:
            for profile, (count, flags) in profiles.items():
                job = f"{actor['id']}_{family}_{profile}"
                dest = str(output / "outputs" / job)
                hierarchy = actor["family"] == "hierarchy"
                args = ["scripts/diffusion_policy/evaluate_policy.py", "--checkpoint",
                        inputs["reference"] if hierarchy else actor["checkpoint"],
                        "--route_bank", str(bank), "--path_shapes", family, "--speeds", *speeds,
                        "--repeats", str(repeats), "--route_length_m", "4", "--duration_s", "24",
                        "--warmup_steps", "25", "--posture_settle_steps", "50",
                        "--profile_transition_margin_m", "0.25", "--record_staging_failures",
                        "--deterministic_resets", "--require_empty_output_dir", "--save_timeseries",
                        "--exec_horizon", "4", "--seed", EVAL_SEED, "--headless", "--device", "cuda:0",
                        "--output_dir", dest, *flags]
                if hierarchy:
                    args += ["--hierarchy_checkpoint", actor["checkpoint"], "--walk_checkpoint",
                             inputs["walk"], "--crouch_checkpoint", inputs["crouch"],
                             "--save_hierarchy_trace"]
                jobs.append(dict(id=job, group="eval", actor=actor["id"], output=dest,
                                 family=family, profile=profile, args=args,
                                 expected=repeats * len(speeds) * count))
    return jobs


def prepare(config, output):
    cfg = json.loads(config.read_text())
    def resolve(s):
        s = os.path.expandvars(s)
        if "$" in s or not Path(s).is_absolute():
            raise ValueError(f"Use a resolved absolute artifact path: {s}")
        return str(Path(s).resolve(strict=True))
    inputs = {key: resolve(cfg["inputs"][key]) for key in ("reference", "walk", "crouch")}
    actors = []
    required = {(family, seed) for family in ("hierarchy", "diffusion", "gaussian_bc")
                for seed in (42, 43, 44)}
    for actor in cfg["actors"]:
        family, seed = actor["family"], actor["seed"]
        if not re.fullmatch(r"[a-z0-9]+", actor["id"]):
            raise ValueError("Invalid actor ID")
        checkpoint = resolve(actor["checkpoint"])
        if family in ("hierarchy", "gaussian_bc") and Path(checkpoint).name != "last.pt":
            raise ValueError("Hierarchy and Gaussian must use their fixed-budget last.pt")
        expected_selection = ("historically_selected" if family == "diffusion" else "fixed_budget_last")
        if actor["selection"] != expected_selection:
            raise ValueError(f"{actor['id']}: expected selection {expected_selection}")
        actors.append(dict(actor, checkpoint=checkpoint))
    if len(actors) != 9 or len({a["id"] for a in actors}) != 9 or {
        (a["family"], a["seed"]) for a in actors
    } != required:
        raise ValueError("Expected exactly three seeds per controller family")
    if len({a["checkpoint"] for a in actors}) != 9:
        raise ValueError("Actor checkpoints cannot be reused as independent runs")
    hashes = {p: sha(p) for p in set(inputs.values()) | {a["checkpoint"] for a in actors}}
    if len({hashes[a["checkpoint"]] for a in actors}) != 9:
        raise ValueError("Duplicate actor weights under different paths")
    # These are the user's trusted training artifacts. Only inspect metadata here.
    import torch
    experts = {name: hashes[inputs[name]] for name in ("walk", "crouch")}
    for actor in actors:
        if actor["family"] != "hierarchy":
            continue
        state = torch.load(actor["checkpoint"], map_location="cpu", weights_only=False)
        cfg_h = state["run_config"]
        if (state["algorithm"] != "hierarchical_expert_ppo_v2"
            or cfg_h["execution_steps"] != 4 or cfg_h["rollout_chunks"] != 40
            or cfg_h["num_envs"] != 4096 or cfg_h["seed"] != actor["seed"]
            or cfg_h["command_range_mode"] != "shared"
            or state["expert_sha256"] != experts
            or state["planned_interaction_budget"] != 80_000_000
            or state["total_50hz_env_transitions"] != 80_609_280
            or state["metrics"].get("checkpoint_phase") == "pre_update"):
            raise ValueError(f"Unexpected hierarchy training contract: {actor['id']}")
    sources = source_hashes()
    own = Path(__file__).resolve().relative_to(REPO).as_posix()
    sources[own] = sha(REPO / own)
    output.mkdir(parents=True, exist_ok=False)
    bank = output / "routes.npz"
    save_route_bank(bank, generate_bank(BASE, routes_per_family=REPEATS,
                                        base_seed=ROUTE_SEED, split="independent_frequency_v1"))
    hashes[str(bank)] = sha(bank)
    jobs = jobs_for(actors, inputs, bank, output)
    protocol = dict(version=1, status="prepared independently; no outcomes inspected",
                    actors=actors, requested_inputs=inputs, inputs=hashes, sources=sources,
                    bank=str(bank), jobs=jobs, routes_per_family=REPEATS,
                    controls=dict(decision_hz=12.5, joint_hz=50, route_seed=ROUTE_SEED,
                                  rollout_seed=EVAL_SEED, sampled_speeds_m_s=[.25,.35],
                                  startup="end-to-end, common procedure, not common state after settle",
                                  simulated_horizon_s=24, warmup_steps=25, posture_settle_steps=50),
                    outcomes=dict(legacy_pass="unchanged", gated_pass="legacy plus active CTE <= 10 cm",
                                  sections="full-coverage spatial MAE <= 4 cm in each section, separately reported",
                                  timing="first task arrival, report non-arrivals and timing error separately"),
                    scope="matched system comparison; distinct recipes and checkpoint selection")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"Prepared {len(jobs)} jobs and {sum(j['expected'] for j in jobs)} episodes. No simulation run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("prepare")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    r = modes.add_parser("run")
    r.add_argument("--protocol", type=Path, required=True)
    r.add_argument("--job")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.config.resolve(), args.output.resolve())
    else:
        run(args.protocol.resolve(), "eval", args.job)


if __name__ == "__main__":
    main()
