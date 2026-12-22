# WC follow-up: frozen checkpoints and offline geometry control

## 1. Fixed-budget sensitivity

The main comparison used the historical WC weights. Keep that analysis intact. Score WC42/43/44 `last.pt` on the **same** archived frequency holdout and compare core and repeated profiles separately. This is 48 blocks, 1,152 attempts. The existing analyzer checks complete condition coverage, raw file hashes and matched geometry. Report the trained actor as the unit of replication. Changed ranking is sensitivity to selection, not permission to swap checkpoints. Goal-entry error is conditional on arrival; show arrival, tracking pass, section coverage and all-section counts too.

Windows inputs: `../hierarchical-experts/scratch/wc_seeds_received_20261117/wc_dppo_seeds_42_43_44`, archived bank `scratch/holdout_cluster_received/frequency_holdout_v1`. The download contains best and last only. On the cluster, inspect the original run directories before assuming periodic snapshots are absent:

```bash
find scripts/dppo_diffusion_rl/runs -maxdepth 2 -type f \( -name model_20.pt -o -name model_70.pt -o -name last.pt \) | grep dppo_wc_supported_hybrid_v3
```

To run sensitivity on a cluster GPU only if the local run is unavailable, from the existing frequency worktree with the four files below synchronized, with `env_isaaclab` activated:

```bash
BANK="$PWD/scratch/frequency_holdout_v1"
OLD="$HOME/i2r/isaaclab-solo-diffusion-policies/scripts/dppo_diffusion_rl/runs"
OUT="$PWD/scratch/wc_last_sensitivity_v1"
python -m scripts.research_comparison.wc_followup prepare --original "$BANK" --output "$OUT" \
  --selection fixed_budget_last \
  --actor wc42last 42 "$OLD/dppo_wc_supported_hybrid_v3/last.pt" \
  --actor wc43last 43 "$OLD/dppo_wc_supported_hybrid_v3_seed43/last.pt" \
  --actor wc44last 44 "$OLD/dppo_wc_supported_hybrid_v3_seed44/last.pt"
python -m scripts.research_comparison.frequency_holdout run --protocol "$OUT"
python -m scripts.research_comparison.analyze_frequency_holdout --protocol "$OUT"
python -m scripts.research_comparison.wc_followup summarize --analysis "$OUT/frequency_analysis.json" --output "$OUT/summary.json"
```

Resume with the same frozen directory, skipping `prepare`. If interrupted, confirm no process still owns the lock before touching it; archive any partial block before resuming. Never replace a completed block.

## 2. Geometry ablation

Both arms train for 50 offline epochs with the exact historical WC dataset and config (checksums enforced), the same train/validation split and normalization sampling (seed 42), and paired initialization/training seeds. Masked Phase A replaces the four XY pairs and terminal yaw sine/cosine with their training means (normalized zero), for every history token in both train and validation. Four preview heights, current height and mean pace are retained. These can correlate with geometry; the control removes the explicit planar input, not all indirect geometric information. The normalizer is the same in both arms. DPPO then gets the full interface in both arms and runs the WC-v3 recipe for 78,643,200 interactions per actor. Select epoch 50 in both arms, not their best validation epochs. The archived historical WC runs, even if intermediate snapshots exist, are not automatically the aligned arm: first check exact initialization, split, offline checkpoint and snapshot timing. The scripts default to a fresh matched pair to avoid assuming equivalence.

Evaluate at 0, 11,010,048, 37,224,448 and 78,643,200 interactions (post-update indices 20 and 70 plus last). Use the common frozen route bank but do not use its outcomes to select training settings or checkpoints. Primary: core tracking pass **with goal entry within 5% of the target time**, counting all attempts; show tracking separately and absolute timing conditional on arrival. Secondary: core CTE and all-section passes/coverage on repeated profiles. The score measures first entry, not stop time. If the primary curve saturates, report that the chosen checkpoints fail to resolve earlier learning; do not switch the claim to a secondary metric post hoc. No multiple online seeds from one prior count as independent offline replications.

Run seed 42 as a pilot. If it is stable, submit paired seeds 43 and 44 without changing the contract. A one-pair difference is a diagnostic; after replication report differences at the same budgets per seed, not p-values over routes as if each were a new training. A positive result supports the value of exposing the model to correct geometry during imitation under this recipe, not necessity of diffusion or the only way to relabel. The masked channels are new at the switch to RL; this is part of this particular control.

From the frequency checkout on the cluster (both launchers use the submit directory):

```bash
BANK="$PWD/scratch/frequency_holdout_v1"
DATA="$HOME/i2r/isaaclab-solo-diffusion-policies/scripts/diffusion_policy/data/datasets/walk_crouch_phase_a_waypoint_v3.hdf5"
ROOT="$PWD/scratch/wc_geometry_ablation_v1"
SEED=42
A=$(sbatch --parsable tools/wc_geometry_ablation.sbs aligned "$SEED" "$DATA" "$ROOT")
M=$(sbatch --parsable tools/wc_geometry_ablation.sbs masked "$SEED" "$DATA" "$ROOT")
sbatch --dependency="afterok:${A%%;*}:${M%%;*}" tools/wc_geometry_eval.sbs "$BANK" "$ROOT" "$SEED" "$ROOT/eval_$SEED"
```

Transfer `scripts/diffusion_policy/train/train.py`, `scripts/research_comparison/wc_followup.py`, `tools/wc_geometry_ablation.sbs` and `tools/wc_geometry_eval.sbs` to the same paths in the **frequency checkout**, not an older evaluation branch. Before applying the change to the tracked trainer, check that it has no remote edits. The bank directory must contain both `protocol.json` and `routes.npz`; the evaluator checks the bank against its archived digest. Neither launcher uploads results, changes the existing checkpoints, nor touches the robot.
