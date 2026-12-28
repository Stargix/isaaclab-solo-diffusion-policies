# Follow-up: act on a useful comparison, not another degraded control

Run the read-only audit on the expanded dataset before selecting another run:

```bash
cd /home/sflores/i2r/isaaclab-expanded-wc-paper
source /etc/profile.d/conda.sh
conda activate env_isaaclab
python -m scripts.research_comparison.command_geometry_audit \
  /home/sflores/i2r/expanded_wc_v2/collect/wc.hdf5 \
  --output /home/sflores/i2r/expanded_wc_v2/command_geometry_audit.json
```

The diagnostic resets the nominal path to the actual pose at each window
start (equivalently zero in the per-window body frame). It integrates the
commands the expert saw, not the logged generator reference. Both paths
go through the same 16D hindsight encoder. Four arc-fraction positions,
the endpoint and yaw are compared; the audit also reports the difference
in achieved versus integrated mean speeds. The turn strata are based on
net yaw, not peak curvature. Overlapping windows are descriptive samples,
not independent trials. The diagnostic does not measure policy performance.

If the expanded data show meaningful label differences, the first
competitive control is **command-derived geometry**. Preserve achieved
pace, desired heights, actions, demo split, normalization procedure,
architecture, seed and budget; replace only preview XY and terminal
sin/cos during imitation. Compute command-derived XY/yaw in the current
window's start frame; do not integrate the entire demo and slice it.
Evaluate both offline checkpoints and identical online budgets on
development routes before deciding on the confirmatory replication.
If replacing pace too, name it a separate full-label comparison: it
answers a broader question.

The seed-42 launcher is `tools/expanded_wc_paper.sbs command-train 42`
followed by `command-eval 42` with an `afterok` dependency. It reads the
existing Aligned 42 checkpoints, trains only the new arm, and evaluates
both using epoch 50, model_20, model_70 and last. It writes under
`expanded_wc_v2/command_geometry_v1`. The new Slurm jobs must use a
separate clean worktree via `WC_PAPER_REPO`: existing evaluation jobs
and their immutable manifests must stay on their original source tree.

A **temporal reference** tests a different hypothesis. Use the same route,
height profile and overall duration, the same four preview slots, and
sample a clock-indexed reference at +0.5, +1, +1.5 and +2 s. Keep actual
robot observations, training budgets and scoring fixed. Define the
reference's time allocation explicitly and include a late-start or
delay test; simply resampling a constant-speed preview rooted at actual
progress may reproduce the spatial encoder. A clocked baseline with
uniform speed alone cannot establish superiority over trajectory tracking
under a good speed planner. Do not treat the fixed-pace intervention as
that comparison.

Retain the expanded holdout, Gaussian-budget diagnostic and fixed-pace
comparison already prepared. Do not queue new controls or richer inputs
just because the offline label distances are nonzero.
