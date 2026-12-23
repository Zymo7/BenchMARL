#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#
import copy
from typing import Callable, Dict, List, Optional

from torchrl.data import Composite
from torchrl.envs import EnvBase, StepCounter, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv

from benchmarl.environments.common import Task, TaskClass
from benchmarl.utils import DEVICE_TYPING


class VmasClass(TaskClass):
    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: Optional[int],
        device: DEVICE_TYPING,
    ) -> Callable[[], EnvBase]:
        config = copy.deepcopy(self.config)
        separate_time_limit = config.pop("separate_time_limit", False)
        time_limit = config.pop("max_steps") if separate_time_limit else None

        def make_env():
            scenario = self.name.lower()
            step_counter = StepCounter
            if scenario == "multi_navigation_obs_avoidance":
                from ._multi_navigation_scenario import Scenario

                scenario = Scenario()
            elif scenario == "general_navigation":
                if config.get("universal", False):
                    from ._universal_navigation import Scenario
                else:
                    from ._general_navigation import Scenario

                scenario = Scenario()
            elif scenario == "swarm_navigation":
                from ._swarm_navigation_scenario import Scenario, SwarmStepCounter

                scenario = Scenario()
                step_counter = SwarmStepCounter
            env = VmasEnv(
                scenario=scenario,
                num_envs=num_envs,
                continuous_actions=continuous_actions,
                seed=seed,
                device=device,
                categorical_actions=True,
                clamp_actions=True,
                **config,
            )
            if separate_time_limit:
                # VMAS combines its internal horizon with scenario termination.
                env = TransformedEnv(env, step_counter(max_steps=time_limit))
            return env

        return make_env

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return self.name.lower() != "swarm_navigation"

    def has_render(self, env: EnvBase) -> bool:
        return True

    def max_steps(self, env: EnvBase) -> int:
        return self.config["max_steps"]

    def group_map(self, env: EnvBase) -> Dict[str, List[str]]:
        if hasattr(env, "group_map"):
            return env.group_map
        return {"agents": [agent.name for agent in env.agents]}

    def state_spec(self, env: EnvBase) -> Optional[Composite]:
        return None

    def action_mask_spec(self, env: EnvBase) -> Optional[Composite]:
        return None

    def observation_spec(self, env: EnvBase) -> Composite:
        observation_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            if "info" in observation_spec[group]:
                del observation_spec[(group, "info")]
        return observation_spec

    def info_spec(self, env: EnvBase) -> Optional[Composite]:
        info_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            del info_spec[(group, "observation")]
        for group in self.group_map(env):
            if "info" in info_spec[group]:
                return info_spec
        else:
            return None

    def action_spec(self, env: EnvBase) -> Composite:
        return env.full_action_spec_unbatched

    @staticmethod
    def env_name() -> str:
        return "vmas"


class VmasTask(Task):
    """Enum for VMAS tasks."""

    BALANCE = None
    SAMPLING = None
    NAVIGATION = None
    NAVIGATION_OBS = None
    NAVIGATION_DYNAMIC_OBS = None
    NAVIGATION_OBS_AVOIDANCE = None
    MULTI_NAVIGATION_OBS_AVOIDANCE = None
    GENERAL_NAVIGATION = None
    SWARM_NAVIGATION = None
    NAVIGATION_STATIC_DYNAMIC_OBS = None
    TRANSPORT = None
    REVERSE_TRANSPORT = None
    WHEEL = None
    DISPERSION = None
    MULTI_GIVE_WAY = None
    DROPOUT = None
    GIVE_WAY = None
    WIND_FLOCKING = None
    PASSAGE = None
    JOINT_PASSAGE = None
    JOINT_PASSAGE_SIZE = None
    BALL_PASSAGE = None
    BALL_TRAJECTORY = None
    BUZZ_WIRE = None
    FLOCKING = None
    FLOCKING_LF = None
    FLOCKING_LIGHT = None
    FLOCKING_SIGNAL = None
    DISCOVERY = None
    FOOTBALL = None
    FORMATION = None
    BENCHMARL_HGN_FORMATION = None
    SIMPLE_ADVERSARY = None
    SIMPLE_CRYPTO = None
    SIMPLE_PUSH = None
    SIMPLE_REFERENCE = None
    SIMPLE_SPEAKER_LISTENER = None
    SIMPLE_SPREAD = None
    SIMPLE_TAG = None
    SIMPLE_TAG_V1 = None
    SIMPLE_WORLD_COMM = None

    @staticmethod
    def associated_class():
        return VmasClass
