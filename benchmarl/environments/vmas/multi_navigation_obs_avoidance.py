from dataclasses import dataclass


LAYOUTS = ("static", "visible", "occluded")
LIDAR_RAYS = 16
OBSERVATION_SIZES = {
    "single": 4 + LIDAR_RAYS,
    "peer": 4 + 2 * LIDAR_RAYS,
    "dual": 5 + 2 * LIDAR_RAYS,
}
GOAL_COMPLETIONS = ("individual", "simultaneous")


@dataclass(frozen=True)
class ScenarioPreset:
    obstacle_centers: tuple
    blocker_radius: float
    blocker_speed: float
    blocker_extent: float
    blocker_y_at_mask: float
    mask_start_steps: tuple
    release_steps: int


SCENARIO_PRESETS = {
    "legacy": ScenarioPreset(
        ((0.58, 0.16), (-0.25, 0.62), (-0.61, -0.47)),
        0.15,
        0.45,
        0.98,
        0.28,
        (20, 28),
        4,
    ),
    "balanced": ScenarioPreset(
        ((0.58, 0.25), (-0.33, 0.65), (-0.61, -0.54)),
        0.09,
        0.22,
        0.56,
        0.12,
        (26, 36),
        6,
    ),
    "gentle": ScenarioPreset(
        ((0.58, 0.33), (-0.33, 0.70), (-0.61, -0.59)),
        0.075,
        0.15,
        0.48,
        0.10,
        (26, 36),
        8,
    ),
}


@dataclass
class TaskConfig:
    max_steps: int = 200
    separate_time_limit: bool = True
    n_agents: int = 4
    layout: str = "mixed"
    lidar_mode: str = "single"
    scenario_preset: str = "balanced"
    goal_completion: str = "individual"
    lidar_range: float = 0.8
    final_reward: float = 1.0
    agent_collision_penalty: float = -0.1
    obstacle_collision_penalty: float = -0.1
    obstacle_proximity_penalty: float = -0.025
    first_contact_penalty: float = -0.2
    pair_reward: str = "r0"
    gate_jitter: bool = False
