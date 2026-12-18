"""Env config for train.py: the balisong spaces (the policy is evaluated in the batched MJWarp env,
see metamotivo/evaluations/balisong.py, not in a gym env)."""


import typing as tp

import gymnasium
import numpy as np

from metamotivo.base import BaseConfig

from .warp_env import N_HAND, OBS_DIM


class BalisongSpaces(gymnasium.Env):
    """Observation / action spaces only: train.py reads them to build the agent."""

    observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
    action_space = gymnasium.spaces.Box(-1.0, 1.0, (N_HAND,), dtype=np.float32)

    def step(self, action):
        raise NotImplementedError("use BalisongWarpEnv for rollouts")

    def reset(self, *, seed=None, options=None):
        raise NotImplementedError("use BalisongWarpEnv for rollouts")


class BalisongGymEnvConfig(BaseConfig):
    name: tp.Literal["balisong"] = "balisong"
    task: str = "open"
    obs_type: tp.Literal["state"] = "state"
    frame_stack: int = 1

    def build(self) -> tuple[gymnasium.Env, tp.Any]:
        return BalisongSpaces(), {}

    def get_relabel_fn(self, task):
        raise NotImplementedError("balisong rewards are inferred at evaluation time (evaluations/balisong.py)")
