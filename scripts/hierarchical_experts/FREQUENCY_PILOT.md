# Hierarchy frequency pilot

Compare the existing 5 Hz V2 to a separately trained 12.5 Hz V2. Both freeze the same expert checkpoints and use the same task, command ranges and curriculum. At 50 Hz low-level control, 10 and 4 steps hold each high-level skill and velocity command for 0.20 s and 0.08 s respectively. Path Diff also replans at 12.5 Hz, but generates action chunks rather than selecting experts; matching frequency does not isolate architecture.

The 12.5 Hz configuration uses 40 decisions per rollout versus 16, preserving 160 low-level steps (3.2 s) per environment. Gamma remains 1; GAE lambda is 0.95^(4/10), preserving exponential decay in physical time. The original 5 Hz lambda remains 0.95. Both default to 80 million low-level transitions. At equal physical interaction this gives 2.5 times as many decision samples and minibatch updates; training compute and optimizer updates are not matched. Report both. Rewards are summed over low-level steps; do not scale the physical-step reward merely for this change. This is a frequency ablation, not an equivalence proof.

Training refuses dirty worktrees. Preserve unrelated local changes; prepare a clean checkout with only reviewed, committed experiment changes before execution. Do not suppress the dirty check for production. This file is not proof of simulation validation.

On a GPU node, with matching `artifacts/experts/{walk_final,crouch_final}.pt` and `artifacts/weights/wc_seed42.pt`, use:

```bash
python -m unittest scripts.hierarchical_experts.test_frequency_contract -v
bash scripts/hierarchical_experts/run_cluster.sh v2fastsmoke 42
bash scripts/hierarchical_experts/run_cluster.sh v2fasttrain 42
bash scripts/hierarchical_experts/run_cluster.sh v2fasteval 42 scratch/hierarchy_runs/v2_fast_seed42/last.pt
```

Smoke checks terminal handling, curriculum, update and checkpoint; run it and check `[SMOKE_OK]` before training. Pilot first, assess fixed validation conditions including both posture transitions, falls and skill-switch frequency before launching further seeds. Last checkpoint is not necessarily the same selection rule as the historical actors: agree a validation-based selection rule before confirmation. Evaluation requires the checkpoint's trained horizon and the same expert hashes. Fresh output directories are required. Resume with `v2fastresume 42 <post-update-checkpoint>`. Do not choose the checkpoint using the confirmatory bank.
