# Shuffled WC follow-up

Only the Shuffled arm is new. Existing aligned, masked and holdout outputs
must remain unchanged. No hardware or new baseline is involved.

## Transfer and run

Use a fresh detached worktree at the pushed commit so the existing cluster
checkout and its uncommitted changes remain untouched. Both launchers are
explicitly tracked. The frozen bank stays in the original checkout.
Review the preflight output
before running the submission block; the validation matching is looser than
the training matching and must be described as such.

```bash
cd "$HOME/i2r/isaaclab-hierarchy-12hz"
git fetch origin codex/hierarchy-12hz
git worktree add --detach "$HOME/i2r/isaaclab-wc-shuffle" FETCH_HEAD
cd "$HOME/i2r/isaaclab-wc-shuffle"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate env_isaaclab
ROOT="$PWD/scratch/wc_geometry_shuffle_v1"
BANK="$HOME/i2r/isaaclab-hierarchy-12hz/scratch/frequency_holdout_v1"
DATA="$HOME/i2r/isaaclab-solo-diffusion-policies/scripts/diffusion_policy/data/datasets/walk_crouch_phase_a_waypoint_v3.hdf5"
CFG=scripts/diffusion_policy/train/configs/walk_crouch_hindsight_geom_profile16_a0_faithful_k10.json
git rev-parse HEAD
bash -n tools/wc_geometry_ablation.sbs
bash -n tools/wc_geometry_eval.sbs
printf '%s  %s\n' \
  00aea50b71d7ce3fb69c05996f51ae43f6a56623ac8a3314f7b684ae903e3a3f "$DATA" \
  df066b2a27be2c56c3d59b051ebf6f2f04b6f217ef990758c6967d47fc803a87 "$CFG" \
  b25be494891c6c8b4fec39f88a2d0f9d61d399efafd389d32a6fead934475124 "$BANK/routes.npz" \
  | sha256sum -c - && \
python -m scripts.diffusion_policy.train.train --config "$CFG" --datasets "$DATA" \
  --output_dir "$ROOT/preflight" --seed 42 --split_seed 42 --device cpu \
  --shuffle_offline_geometry --shuffle_preflight
```

After successful preflight, run this in the same shell. One GPU job at a time;
dependencies chain on technical success, not on scores.

```bash
(
  set -euo pipefail
  python - "$ROOT/preflight/split_manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))["shuffle_offline_geometry"]
assert m["train"]["digest"] == "6b57355bd019356829a93fc59b1f95a8bcc8908e14ab20f181708e447a75e856"
assert m["validation"]["digest"] == "d7b964b26b8b8bc0bee95b3a48f36ae3eff7e9c72dac9b511ec3b6baacefc740"
PY
  for seed in 42 43 44; do
    test ! -e "$ROOT/shuffled_$seed"
    test ! -e "$ROOT/eval_$seed"
  done
  dep=()
  for seed in 42 43 44; do
    train=$(sbatch --parsable "${dep[@]}" tools/wc_geometry_ablation.sbs shuffled "$seed" "$DATA" "$ROOT")
    eval_job=$(sbatch --parsable --dependency="afterok:${train%%;*}" tools/wc_geometry_eval.sbs \
      "$BANK" "$ROOT" "$seed" "$ROOT/eval_$seed" shuffled)
    printf 'seed=%s train=%s evaluation=%s\n' "$seed" "$train" "$eval_job"
    dep=(--dependency="afterok:${eval_job%%;*}")
  done
)
squeue -u "$USER"
```

If evaluation is interrupted, inspect the state and lock before resubmitting
the same evaluation command with the same output directory. Never remove a
completed block. Do not use the training launcher to resume an interrupted
shuffled offline fit.

After all evaluations, package without downloading policy weights:

```bash
tar --exclude='*.pt' --exclude='*.pth' -czf "$HOME/i2r/tmp/wc_geometry_shuffle_v1_results.tar.gz" \
  -C "$(dirname "$ROOT")" "$(basename "$ROOT")"
sha256sum "$HOME/i2r/tmp/wc_geometry_shuffle_v1_results.tar.gz"
```

```powershell
scp sflores@10.4.26.33:/home/sflores/i2r/tmp/wc_geometry_shuffle_v1_results.tar.gz scratch/
Get-FileHash scratch/wc_geometry_shuffle_v1_results.tar.gz -Algorithm SHA256
```
