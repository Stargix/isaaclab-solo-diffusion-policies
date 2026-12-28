"""Freeze expanded WC evaluation inputs before examining any outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.diffusion_policy.evaluation.route_bank import generate_bank, save_route_bank
from scripts.dppo_diffusion_rl.route_feasibility import PhaseASupportEnvelopeV2, maximum_feasible_mean_speed_v2
from .frequency_holdout import BASE, PROFILES, jobs_for
from .suite import run, sha, source_hashes

SEEDS = (42, 43, 44)
STEPS = 78_643_200
SPEEDS = ("0.25", "0.50", "0.65", "0.85")
POINTS = {"prior": None, "early": "model_20.pt", "mid": "model_70.pt", "final": "last.pt"}
CORE = {k: PROFILES[k] for k in ("constant", "single")}


def ceiling(route):
    xy = route.xy
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    yaw = torch.from_numpy(route.yaw.copy())[None]
    return maximum_feasible_mean_speed_v2(
        yaw, torch.zeros_like(yaw), torch.as_tensor(arc, dtype=yaw.dtype)[None],
        # Match SupportedHybridV3RouteBank's expanded WC branch, not the
        # default V2 envelope used by the older WCT sampler.
        envelope=PhaseASupportEnvelopeV2(expanded_crouch=True, crouch_speed_cap_mps=.6,
                                       straight_speed_cap_mps=1., moderate_turn_speed_cap_mps=.9),
    ).item()


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def prepare(root, output, mode, seeds, experts=None):
    campaign = root / "campaign"
    reference = campaign / "path_diff_42/online/last.pt"
    experts = experts or root / "experts"
    inputs = dict(reference=str(reference), walk=str(experts / "walk_final.pt"),
                  crouch=str(experts / "crouch_final.pt"))
    hashes = {p: sha(p) for p in inputs.values()}
    actors = []

    def add(name, family, seed, path, **metadata):
        digest = hashes[str(path)] = sha(path)
        if any(a["sha256"] == digest for a in actors):
            raise ValueError(f"Duplicate actor artifact for {name}: {path}")
        actors.append(dict(id=name, family=family, seed=seed, checkpoint=str(path),
                           sha256=digest, **metadata))

    if mode == "main":
        if seeds != SEEDS:
            raise ValueError("The main comparison requires all three seeds")
        for seed in seeds:
            for model, family in (("path_diff", "diffusion"), ("gaussian_ppo", "gaussian_bc"),
                                  ("hierarchy", "hierarchy")):
                folder = campaign / f"{model}_{seed}"
                path = (folder / "online" if model == "path_diff" else folder) / "last.pt"
                state = read_checkpoint(path)
                if family == "hierarchy":
                    cfg = state["run_config"]
                    if (state["planned_interaction_budget"] != STEPS
                        or state["total_50hz_env_transitions"] != STEPS
                        or cfg["execution_steps"] != 4 or cfg["command_range_mode"] != "shared"
                        or cfg["rollout_chunks"] != 40 or cfg["seed"] != seed
                        or state["expert_sha256"] != {k: hashes[inputs[k]] for k in ("walk", "crouch")}):
                        raise ValueError(f"Unexpected hierarchy contract: {path}")
                elif state["total_physics_steps"] != STEPS or state["iteration"] != 149:
                    raise ValueError(f"Unexpected final online budget: {path}")
                add(f"{model}{seed}", family, seed, path, budget=STEPS)
    elif mode == "gaussian-dev":
        for seed in seeds:
            for iterations, run_dir in ((150, campaign / f"gaussian_ppo_{seed}"),
                                        (300, root / f"gaussian_budget_v1/seed_{seed}")):
                path = run_dir / "last.pt"
                budget = STEPS * iterations // 150
                state = read_checkpoint(path)
                if state["iteration"] != iterations - 1 or state["total_physics_steps"] != budget:
                    raise ValueError(f"Unexpected Gaussian budget: {path}")
                add(f"gaussian{seed}i{iterations}", "gaussian_bc", seed, path, budget=budget)
    else:
        controls = ("aligned", "command") if mode == "command-dev" else ("aligned", "masked", "shuffled")
        for seed in seeds:
            for arm in controls:
                if arm == "aligned":
                    folder = campaign / f"path_diff_{seed}"
                else:
                    parent = "command_geometry_v1" if arm == "command" else "geometry_v1"
                    folder = root / parent / f"{arm}_{seed}"
                prior_digest = None
                for point, filename in POINTS.items():
                    path = (folder / "phase_a/checkpoint_epoch_0050.pt" if filename is None
                            else folder / "online" / filename)
                    budget = {"prior": 0, "early": 21, "mid": 71, "final": 150}[point] * (STEPS // 150)
                    state = read_checkpoint(path)
                    if point == "prior":
                        split = state["split_manifest"]
                        if (state["epoch"] != 50 or split["seed"] != 42
                            or bool(split["mask_offline_geometry"]) != (arm == "masked")
                            or bool(split.get("shuffle_offline_geometry")) != (arm == "shuffled")
                            or bool(split.get("command_offline_geometry")) != (arm == "command")
                            or state["config"]["optim"]["seed"] != seed):
                            raise ValueError(f"Unexpected imitation contract: {path}")
                        prior_digest = sha(path)
                    elif (state["total_physics_steps"] != budget
                          or state["source_checkpoint_sha256"] != prior_digest):
                        raise ValueError(f"Unexpected ablation budget: {path}")
                    add(f"{arm}{seed}_{point}", "diffusion", seed, path,
                        arm=arm, point=point, budget=budget)
    # Gaussian budget selection must not see the confirmatory routes.
    development = mode in ("gaussian-dev", "command-dev") or (mode == "geometry" and seeds != SEEDS)
    route_seed = 2026122903 if development else 2026122901
    repeats = 8 if development else 16
    routes = list(generate_bank(BASE, routes_per_family=repeats, base_seed=route_seed, split=mode))
    support = {f"{r.family}:{r.repeat}": ceiling(r) for r in routes}
    output.mkdir(parents=True, exist_ok=False)
    bank = output / "routes.npz"
    save_route_bank(bank, routes)
    hashes[str(bank)] = sha(bank)
    jobs = jobs_for(actors, inputs, bank, output, speeds=SPEEDS, repeats=repeats,
                    profiles=PROFILES if mode == "main" else CORE)
    for job in jobs:
        job["group"] = "eval"
        job["pace"] = "checkpoint"
    if mode == "main":
        for job in tuple(jobs):
            if job["actor"].startswith("path_diff") and job["profile"] == "single":
                dest = job["output"] + "_fixed"
                args = list(job["args"])
                args[args.index("--output_dir") + 1] = dest
                args += ["--pace_budget_mode", "scalar_frozen"]
                jobs.append(dict(job, id=job["id"] + "_fixed", output=dest, args=args, pace="scalar_frozen"))
    protocol = dict(mode=mode, route_seed=route_seed, source_campaign="expanded_wc_v2",
                    bank=str(bank), actors=actors, jobs=jobs, sources=source_hashes(),
                    inputs=hashes, repeats=repeats, speeds=SPEEDS, route_ceiling_m_s=support)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"[FROZEN] {len(jobs)} blocks, {sum(j['expected'] for j in jobs)} attempts: {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("mode", choices=("main", "gaussian-dev", "geometry", "command-dev"))
    prep.add_argument("root", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    prep.add_argument("--experts", type=Path)
    execute = sub.add_parser("run")
    execute.add_argument("output", type=Path)
    execute.add_argument("--job")
    a = p.parse_args()
    if a.command == "prepare":
        if len(a.seeds) != len(set(a.seeds)):
            p.error("Duplicate seeds")
        prepare(a.root.resolve(), a.output.resolve(), a.mode, tuple(a.seeds),
                a.experts.resolve() if a.experts else None)
    else:
        run(a.output.resolve(), "eval", a.job)


if __name__ == "__main__":
    main()
