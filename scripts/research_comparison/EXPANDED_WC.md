# Expanded WC paper runs

Use a dedicated, clean checkout based on `49da320`. Do not change the
weekend campaign worktree or overwrite any trained artifacts. The launcher
uses the same Slurm resources, Conda environment and Isaac Lab entry point as
the successful weekend job. It does not submit any jobs itself.

| Mode | Input | Output under `/home/sflores/i2r/expanded_wc_v2` |
| --- | --- | --- |
| `main` | All nine fixed-budget weekend actors | `expanded_eval_v1` |
| `gaussian 42` | Shared Gaussian BC prior, existing PPO42 | `gaussian_budget_v1` |
| `geometry-check 42 43 44` | Aligned intermediate checkpoints, expanded dataset | `geometry_preflight_v1` |
| `geometry-train 42` | Expanded dataset | `geometry_v1/{masked,shuffled}_42` |
| `geometry-eval 42` | Aligned, Masked and Shuffled 42 | `geometry_v1/eval_42` (development) |
| `geometry-train 43 44` | Expanded dataset | Remaining four controls |
| `geometry-eval 42 43 44` | All three arms and seeds | `geometry_v1/eval_42_43_44` |

Main: 16 new routes per family, four geometry families, four requested speeds
(0.25, 0.50, 0.65, 0.85 m/s), two constants, two directions of a single
change and two repeated profiles. Report four-change tasks separately.
Requests beyond a route's geometric mean-speed envelope are stress tests,
not part of the in-envelope claim. This flag describes the online sampler
envelope, not proof of coverage of every local speed in the demos.
The primary comparison is always the original 78.6M online budget.

The pace intervention freezes only the pace scalar in the three diffusion
actors on single-change routes. Report arrivals and on-time tracking over all
attempts, then paired errors on common arrivals; never hide the denominator.
The analysis tracks goal-region entry and terminal-plane crossings separately.
Single-change traversal durations are measured per attempt, with spatial
start/end offsets and the number of eligible transitions. They do not imply
less torque, lower energy or better hardware safety.

Gaussian: start a new 300-iteration job from the same BC prior, with unchanged
PPO settings (not a resume). Compare against the 150-iteration actor on
development geometries only. If the result justifies running seeds 43/44,
repeat with `gaussian 43 44`; report as a budget sensitivity comparison, not
as an equal-interaction replacement. All Gaussian actors still share a prior.

Geometry: freeze the four checkpoints (epoch 50, model_20, model_70, last)
and pair the data, seed, split, recipe and online budgets. Check both donor
splits before training. A one-seed result is a development diagnostic, not
the final ablation. The three-seed ablation uses the main route geometries.
Shuffling controls input variability but can introduce conflicting targets.

Each finished block has a hash-verified stamp. A failed partial output is
intentionally retained; inspect its log before moving that block's partial
directory/log aside to retry. A leftover RUNNING lock must be checked against
Slurm before removal. Do not retry into a modified protocol.
