"""Paired checkpoint evaluations on the frozen frequency bank."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .frequency_holdout import jobs_for
from .suite import sha, source_hashes


def prepare(original, output, checkpoints, selection):
    import torch

    original = original.resolve()
    output = output.resolve()
    protocol = json.loads((original / "protocol.json").read_text())
    bank = (original / "routes.npz").resolve(strict=True)
    if sha(bank) != protocol["inputs"][protocol["bank"]]:
        raise ValueError("Frozen route bank checksum mismatch")
    actors, inputs = [], {str(bank): sha(bank)}
    if not checkpoints or len({name for name, _, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Actor IDs must be distinct")
    for name, seed, path in checkpoints:
        if not name.isalnum():
            raise ValueError(f"Invalid actor ID: {name}")
        path = path.resolve(strict=True)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        steps = ckpt.get("total_physics_steps", 0)
        if selection == "fixed_budget_last" and (
            path.name != "last.pt" or steps != 4096 * 150 * 32 * 4
            or ckpt.get("algorithm") != "dppo"
            or ckpt.get("source_checkpoint_sha256") != "b94a6ae7e1da298ff0a33b314adc5e6639a059a61452d423cd926fd9103fedbd"
        ):
            raise ValueError(f"Unexpected WC final checkpoint: {path}")
        if selection == "fixed_budget_last":
            command = json.loads((path.parent / "run_config.json").read_text())["command"]
            if command["seed"] != seed or command["route_distribution"] != "supported_hybrid_v3":
                raise ValueError(f"Unexpected WC final run config: {path}")
            inputs[str(path.parent / "run_config.json")] = sha(path.parent / "run_config.json")
        actors.append(dict(id=name, family="diffusion", seed=seed, selection=selection,
                           checkpoint=str(path), total_physics_steps=steps))
        inputs[str(path)] = sha(path)
    output.mkdir(parents=True, exist_ok=False)
    jobs = jobs_for(actors, {}, bank, output)
    (output / "protocol.json").write_text(json.dumps(dict(
        actors=actors, jobs=jobs, inputs=inputs, sources=source_hashes(), bank=str(bank),
        reference_protocol_sha256=sha(original / "protocol.json")), indent=2))
    print(f"Prepared {len(jobs)} blocks, {sum(j['expected'] for j in jobs)} attempts")


def summarize(analysis, output):
    attempts = json.loads(analysis.read_text())["attempts"]
    groups = {}
    for r in attempts:
        subset = "repeated" if r["condition"][3].startswith("repeat_") else "core"
        groups.setdefault((r["actor"], subset), []).append(r)
    rows = []
    for (actor, subset), group in sorted(groups.items()):
        times = [abs(r["relative_arrival_time_error"]) for r in group if r["arrived"]]
        cte = [r["active_cte_m"] for r in group if r["active_cte_m"] is not None]
        rows.append(dict(actor=actor, subset=subset, attempts=len(group),
                         **{key: sum(r[key] for r in group) for key in (
                             "arrived", "survived", "task_pass", "tracking_pass", "all_sections")},
                         section_coverage=sum(all(s["complete"] for s in r["sections"]) for r in group),
                         timed_tracking_pass=sum(r["tracking_pass"] and r["arrived"] and
                                                 abs(r["relative_arrival_time_error"]) <= .05 for r in group),
                         mean_cte_m=mean(cte) if cte else None,
                         mean_abs_entry_error=mean(times) if times else None))
    output.write_text(json.dumps(rows, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    last = sub.add_parser("prepare")
    last.add_argument("--original", type=Path, required=True)
    last.add_argument("--output", type=Path, required=True)
    last.add_argument("--selection", choices=("fixed_budget_last", "learning_curve"), required=True)
    last.add_argument("--actor", nargs=3, action="append", metavar=("ID", "SEED", "CHECKPOINT"), required=True)
    score = sub.add_parser("summarize")
    score.add_argument("--analysis", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.original, args.output, [(n, int(s), Path(c)) for n, s, c in args.actor],
                args.selection)
    else:
        summarize(args.analysis, args.output)


if __name__ == "__main__":
    main()
