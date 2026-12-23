"""Mixed-layout decentralized navigation with an individual reward."""

from dataclasses import dataclass

LAYOUTS = ("open", "crossing", "static", "moving", "passage", "occluded")


NEW_LAYOUTS = (
    "single_disc",
    "head_on",
    "variable_gap",
    "pair_gap",
    "reverse",
    "stop",
    "blackout",
    "hidden_turn",
)
ALL_LAYOUTS = LAYOUTS + NEW_LAYOUTS

# Relative reset frequencies in five equal portions of the training budget.
# Keep earlier skills in the mixture when introducing harder layouts.
COURSE_WEIGHTS = (
    (25, 20, 0, 0, 0, 0, 30, 25, 0, 0, 0, 0, 0, 0),
    (8, 10, 22, 0, 0, 0, 10, 10, 25, 15, 0, 0, 0, 0),
    (5, 5, 10, 20, 15, 0, 5, 5, 15, 20, 0, 0, 0, 0),
    (4, 4, 6, 8, 10, 10, 4, 4, 6, 8, 9, 9, 9, 9),
    (5, 5, 10, 10, 10, 10, 5, 5, 7, 7, 7, 6, 7, 6),
)


@dataclass
class TaskConfig:
    max_steps: int = 200
    separate_time_limit: bool = True
    n_agents: int = 4
    layout: str = "mixed"
    lidar_range: float = 1.0
    progress_weight: float = 1.0
    final_reward: float = 1.0
    contact_cost: float = 0.1
    first_contact_cost: float = 0.5
    proximity_cost: float = 0.015
    safety_distance: float = 0.15
    step_cost: float = 0.002
    safe_arrival_only: bool = False
    stall_cost: float = 0.0
    risk_weighted_stall: bool = False
    swarm_obs: str = "none"
    cohesion: bool = False
    closing_cost: float = 0.0
    risk_discount: float = 0.0


# G1–G4 isolate individual terms. G5–G7 combine contact and stall costs.
REWARD_OVERRIDES = {
    "Swarm1": {"first_contact_cost": 1.5, "closing_cost": 0.12, "cohesion": True},
    "T5A": {"first_contact_cost": 1.5, "safe_arrival_only": True},
    "T5B": {"first_contact_cost": 1.5, "closing_cost": 0.12},
    "T5C": {"first_contact_cost": 1.5, "risk_discount": 1.0},
    "G0": {},
    "G1": {"first_contact_cost": 1.5},
    "G2": {"safe_arrival_only": True},
    "G3": {"safety_distance": 0.30},
    "G4": {"stall_cost": 0.01},
    "G5": {"first_contact_cost": 1.5, "stall_cost": 0.01},
    "G6": {"first_contact_cost": 1.5, "stall_cost": 0.005},
    "G8": {"first_contact_cost": 1.5, "stall_cost": 0.005, "risk_weighted_stall": True},
    "G7": {"first_contact_cost": 1.0, "stall_cost": 0.005},
}
