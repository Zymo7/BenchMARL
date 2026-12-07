"""IPPO training on ``navigation_obs_avoidance`` with lidar obstacle sensing.

Same task, actors (``--actor enn|gru``) and training loop as
``run_ippo_enn_navigation_obs_avoidance.py``; only the obstacle part of the
observation changes. The agent carries a 360-degree VMAS Lidar that sees
obstacles only, and the observation is

    [pos (2), vel (2), goal_rel (2), lidar (n_rays)]   # 22 dims with 16 rays

with lidar values ``(range - d) / range`` in [0, 1] (0 = clear, 1 = touching).
A holonomic agent never rotates, so ray i always points at world angle
``2*pi*i/n_rays``.

The defaults match the best fixed-input ENN baseline
(``a21c9980``: penW, one_time goal bonus 1.0, lr 1e-4, hidden 32, MLP
[32, 32], critic [64, 64], minibatch 3000, 3M frames) so results are
directly comparable. Every flag of the base script is still accepted.
"""
from run_ippo_enn_navigation_obs_avoidance import build_parser, main


def parse_args():
    p = build_parser()
    p.description = __doc__.splitlines()[0]
    p.set_defaults(
        obs_mode="lidar",
        agent_collision_penalty=-0.1,
        obstacle_proximity_penalty=-0.01,
        goal_bonus_mode="one_time",
        final_reward=1.0,
        lr=1e-4,
        hidden_size=32,
        mlp_cells=[32, 32],
        critic_cells=[64, 64],
        minibatch_size=3000,
        evaluation_interval=150_000,
        evaluation_episodes=30,
    )
    args = p.parse_args()
    if args.obs_mode != "lidar":
        p.error("this entry point is for --obs-mode lidar; use "
                "run_ippo_enn_navigation_obs_avoidance.py for the others")
    return args


if __name__ == "__main__":
    main(parse_args())
