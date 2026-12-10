# Local VMAS scenarios

This directory mirrors VMAS scenario files maintained alongside the
BenchMARL repository. Scenarios here are tracked in git; they need to be
kept in sync with the VMAS install used at runtime (currently
`miniconda3/envs/benchmarl/lib/python3.10/site-packages/vmas/scenarios/`).

## Files

| Scenario | Purpose | Synced from VMAS |
|---|---|---|
| `navigation_obs_avoidance.py` | Single-holonomic-agent navigation with N static obstacles; 9-dim observation `[pos, vel, goal_rel, nearest_obstacle_rel, has_flag]`. | new — added 2026-07-30 for the HAN obstacle-avoidance experiment |

## Sync workflow

When you edit a scenario file:

```bash
SRC=/home/zhaozeming/BenchMARL/vmas/scenarios/<scenario>.py
DST=/home/zhaozeming/miniconda3/envs/benchmarl/lib/python3.10/site-packages/vmas/scenarios/<scenario>.py
cp "$SRC" "$DST"
```

And re-register in `vmas/__init__.py` (the `scenarios` sorted list) if it is a
new scenario. The BenchMARL runtime always imports the VMAS package from
site-packages — files under `vmas/scenarios/` in this repo are the
git-tracked source of truth.

## Multi-agent obstacle avoidance

BenchMARL loads the `multi_navigation_obs_avoidance` scenario directly from
its Python package. Each of two or four agents navigates to its own goal using
local observations. The default actor input has 20 values per agent: its
two-dimensional velocity, displacement to its goal, and one 16-ray Lidar
scan. Each ray reports the nearest return from a static obstacle, the moving
obstacle, or another agent. The `mixed` layout samples static, visible-blocker,
and occluded-blocker intersections. Visible and occluded layouts use the same
map distribution and blocker motion. The occluded layout sets a contiguous
sector of 3–5 rays to `-1` for 4–8 steps. Other rays remain readable.

The `balanced` scenario preset gives the moving obstacle a radius of 0.09,
a speed of 0.22 world units per second, and a shorter path through the
intersection. The `gentle` preset uses a radius of 0.075 and a speed of 0.15,
with a wider passage. Each agent's first arrival is recorded, and the episode
terminates as soon as every agent has arrived at least once. Agents continue
moving and interacting after arrival until the episode ends. Evaluation
reports team arrival and collision-free team success separately.

Use `--lidar-mode dual` for the original two 16-ray scans and the dynamic
scan's validity flag. The original scenario and reward can be reproduced with
`--lidar-mode dual --scenario-preset legacy --goal-completion simultaneous
--first-contact-penalty 0 --obstacle-proximity-penalty -0.01`. Loading a
checkpoint retains its saved observation and task settings.

The comparison command trains ENN with and without trace reads, GRU at the same
hidden width, and GRU at the nearest actor parameter count. It defaults to
three seeds and 3 million environment steps per run. It retains checkpoints
every 600,000 steps, selects one on 128 validation maps across the three
layouts, then evaluates the selected and final checkpoints on 512 held-out maps.
The new GRU runner saves the rollout hidden state for sequence replay.
Each training run exports MP4 simulations from the final checkpoint and from
the validation-selected checkpoint when it differs. The default is two clips
per layout, written under the run's `videos/` directory. Export uses VMAS
offscreen rendering and PyAV with H.264 support.

```bash
python examples/compare_multi_navigation.py --train --jobs 4
```

By default, training, standalone evaluation, and exported simulation videos
are stored under `examples/outputs/ENN_multi_agent_navigation`.

To verify the full train and evaluation path on CPU with a short run, use a
fresh output directory and reduce the training and map budgets.

```bash
python examples/compare_multi_navigation.py --train \
    --output examples/outputs/ENN_multi_agent_navigation/smoke --seeds 0 --jobs 4 \
    --frames 240 --frames-per-batch 120 --n-envs 4 --max-steps 40 \
    --minibatch-size 60 --minibatch-iters 1 --checkpoint-interval 120 \
    --validation-episodes 6 --test-episodes 8 --videos-per-layout 1
```

The comparison writes `comparison.json` with per-seed metrics for all three
layouts. To evaluate an existing run, pass `label:experiment-folder` or
`label:checkpoint.pt` and `--output` to the same command.

For frequent recovery saves, pass `--checkpoint-interval 12000` and
`--exclude-buffer-from-checkpoint`. PPO collects a fresh batch after
resuming from a lightweight checkpoint. Use
`--validation-checkpoint-interval 600000` to select policies at the original
validation milestones. Continue an individual run with
`run_ippo_multi_navigation_obs_avoidance.py --resume-checkpoint <latest-checkpoint>`.

## Swarm navigation

`vmas/swarm_navigation` runs four agents with a common goal in open space,
among static circles, or through a door or corridor. A crossing blocker can
appear in open space or at either kind of passage. Each actor receives its
own velocity, the relative goal, 32 first-hit LiDAR distances, and the
relative positions and velocities of up to two nearby teammates. The scan
includes teammates, obstacles, and walls. Every form of contact or loss of
range-graph connectivity ends the episode. Success requires the entire
team to settle in the goal region for six consecutive steps.

```bash
python examples/compare_swarm_navigation.py --train --jobs 3
```

The suite trains ENN, ENN without trace reads, and a parameter-matched GRU
for three seeds. It saves per-run logs, and writes `comparison.json` with
validation-selected and final checkpoint metrics, including paired outcomes
on held-out maps and success for single-file openings. Video export uses
PyAV and VMAS offscreen rendering. Pass `--videos-per-layout 0` to skip export.
The same entry point accepts `LABEL:EXPERIMENT_FOLDER` or
`LABEL:CHECKPOINT_PATH` in place of `--train` for evaluation. To resume a run, use
`python examples/running/run_ippo_swarm_navigation.py --resume-checkpoint CHECKPOINT`.
