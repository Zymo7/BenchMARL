#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#

from dataclasses import dataclass


@dataclass
class TaskConfig:
    # Scenario limits
    max_steps: int = 200

    # Static obstacles
    n_static_obstacles: int = 3
    obstacle_radius: float = 0.15
    obstacle_sense_range: float = 0.6
    # Observation layout: "nearest" (9-dim) or "nearest_k" (6 + 3*k dims).
    obs_mode: str = "nearest"
    # Number of obstacle slots to expose in "nearest_k" mode.
    nearest_k: int = 3
    # Distance margin before a slot may swap obstacles (world units).
    slot_swap_margin: float = 0.10

    # World spawning area
    world_spawning_x: float = 1.0
    world_spawning_y: float = 1.0

    # Reward configuration
    shared_rew: bool = False
    final_reward: float = 0.01
    goal_bonus_mode: str = "per_step"
    agent_collision_penalty: float = -1.0
    obstacle_proximity_penalty: float = 0.0
    obstacle_safety_distance: float = 0.3

    # Agent geometry
    agent_radius: float = 0.10