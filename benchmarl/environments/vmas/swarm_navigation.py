"""Public configuration for the VMAS swarm navigation task."""

from dataclasses import dataclass


LAYOUTS = (
    "open",
    "circles",
    "door",
    "corridor",
    "moving_open",
    "moving_door",
    "moving_corridor",
)
N_AGENTS = 4
LIDAR_RAYS = 32
NEIGHBOR_COUNT = 2
OBSERVATION_SIZE = 4 + LIDAR_RAYS + 5 * NEIGHBOR_COUNT


@dataclass
class TaskConfig:
    max_steps: int = 240
    separate_time_limit: bool = True
    layout: str = "mixed"
    lidar_range: float = 1.2
    neighbor_range: float = 0.85
    cohesion_soft: float = 0.45
    cohesion_limit: float = 0.65
    goal_radius: float = 0.42
    goal_speed: float = 0.15
    goal_hold_steps: int = 6
    progress_weight: float = 2.0
    cohesion_penalty: float = 0.04
    proximity_penalty: float = 0.03
    step_cost: float = 0.002
    success_reward: float = 2.0
    failure_penalty: float = 1.5
