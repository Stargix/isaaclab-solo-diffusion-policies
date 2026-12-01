# Independent evaluation after the frequency pilot

Do not choose weights from this evaluation. The development pilot compared WC42
and one 12.5 Hz hierarchy against a historical 5 Hz checkpoint. The latter used
`best.pt`, not the same selection rule as the new hierarchy. Keep it as a
diagnostic, not the main baseline or an isolated frequency ablation.

## Replication

Use the same GPU environment, command ranges, frozen expert files, seed-42 task
reference and run root as job 5301. On an allocated GPU node:

```bash
bash scripts/hierarchical_experts/run_cluster.sh v2fasttrain 43
bash scripts/hierarchical_experts/run_cluster.sh v2fasttrain 44
```

Use independent allocations if desired, with separate output directories.
No need to repeat the 42 training. Use `last.pt` from each completed run:
80,609,280 physical interactions after 123 updates. Gaussian BC + PPO uses its
fixed-budget final weights; WC retains the three previously selected actors.
Disclose the difference in selection, training recipes, compute and offline
starting points. This is a system comparison, not an architecture ablation.

## Freeze and evaluate once the nine actors are available

Set `ARTIFACT_ROOT`, `HIERARCHY_RUN_ROOT` and `GAUSSIAN_RUN_ROOT` to absolute
paths in the existing environment. Copy the example if your checkpoint names
differ; check the WC and Gaussian identities against the historical bank. The
launcher hashes all inputs and rejects incomplete or mismatched hierarchy
training contracts. Archive the manifest before looking at results.

```bash
HOLDOUT="$PWD/scratch/frequency_holdout_v1"
python -m scripts.research_comparison.frequency_holdout prepare \
  --config scripts/research_comparison/frequency_holdout.example.json \
  --output "$HOLDOUT"
python -m scripts.research_comparison.frequency_holdout run --protocol "$HOLDOUT"
python -m scripts.research_comparison.analyze_frequency_holdout --protocol "$HOLDOUT"
```

This prepares 32 geometries, six profiles and two requested means (0.25 and
0.35 m/s) for 384 conditions per actor, 3,456 total. Geometry samples are new,
not a new label on the old bank. Jobs are sequential within one protocol and
have at most 32 simultaneous environments. Use `--job <id>` if you need to
split across allocations sequentially. Keep raw outputs even on failure.

The task is end-to-end, including policy-controlled settling; common
initialization procedure is not identical physical state at route start.
Report the legacy task pass, CTE-gated pass, complete-section diagnostic,
arrival fraction and conditional relative arrival-time error separately.
The posture diagnostic uses first-passage samples, 4 cm MAE per section,
including transitions, with a common 4 cm initial exclusion, at most one
missing first grid cell, and a 15 cm terminal exclusion. Do not impute
missing interior samples or drop failed episodes to compare controllers.
Report the diagnostic as operational, not a validated physical safety
tolerance. Do not infer motion smoothness from the count of skill switches.

Aggregate over actors, and keep per-actor and per-profile results. If testing
smoothness later, first validate aligned telemetry and compare only completed
transitions, reporting coverage alongside any conditional score. That
experiment, broader speed support and hardware are separate from this bank.
