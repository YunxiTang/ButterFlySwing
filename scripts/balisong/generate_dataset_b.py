"""Dataset B: reward-free exploration data from varied initial states (MuJoCo Warp, GPU).

Every episode starts from the ResetConfig mixture (knife resting on the palm, or mid-air above
the hand with random hinge angles, spin and velocity) and is driven by a smooth random policy:
an Ornstein-Uhlenbeck process around the initial hand posture, with per-episode random time
scale and amplitude, plus occasional wrist flicks.

    python -m scripts.balisong.generate_dataset_b --out_dir datasets/balisong_b/buffer --num_transitions 5_000_000

The output folder follows the repo layout (<root>/<domain>/buffer/*.npz) and gets a meta.json.
"""

import dataclasses
import json
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.recorder import EpisodeRecorder
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, OBS_LAYOUT, BalisongEnvConfig, BalisongWarpEnv


@dataclasses.dataclass
class NoisePolicyConfig:
    tau_steps: tuple[float, float] = (3.0, 60.0)  # OU correlation time, log-uniform, in control steps
    sigma: tuple[float, float] = (0.05, 0.6)  # stationary std of the OU process, uniform
    flick_prob: float = 0.02  # per step, per env: start a wrist flick
    flick_steps: int = 8
    flick_scale: float = 0.8


class OUNoisePolicy:
    """Smooth random actions around each episode's initial hand posture."""

    def __init__(self, cfg: NoisePolicyConfig, num_envs: int, device, gen: torch.Generator):
        self.cfg, self.N, self.device, self.gen = cfg, num_envs, device, gen
        self.mu = torch.zeros((num_envs, N_HAND), device=device)
        self.x = torch.zeros_like(self.mu)
        self.theta = torch.zeros((num_envs, 1), device=device)
        self.sigma = torch.zeros((num_envs, 1), device=device)
        self.flick = torch.zeros((num_envs, 6), device=device)
        self.flick_left = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, mask: torch.Tensor, start_action: torch.Tensor) -> None:
        idx = mask.nonzero().squeeze(-1)
        n = len(idx)
        lo, hi = torch.log(torch.tensor(self.cfg.tau_steps))
        tau = torch.exp(lo + (hi - lo) * torch.rand(n, 1, device=self.device, generator=self.gen))
        self.theta[idx] = 1.0 / tau
        s0, s1 = self.cfg.sigma
        self.sigma[idx] = s0 + (s1 - s0) * torch.rand(n, 1, device=self.device, generator=self.gen)
        self.mu[idx] = start_action[idx]
        self.x[idx] = start_action[idx]
        self.flick_left[idx] = 0

    def __call__(self) -> torch.Tensor:
        c = self.cfg
        eps = torch.randn(self.x.shape, device=self.device, generator=self.gen)
        self.x = self.x + self.theta * (self.mu - self.x) + self.sigma * torch.sqrt(2 * self.theta) * eps
        start = (self.flick_left == 0) & (torch.rand(self.N, device=self.device, generator=self.gen) < c.flick_prob)
        if start.any():
            d = torch.randn((int(start.sum()), 6), device=self.device, generator=self.gen)
            d[:, :3] *= 0.3  # mostly rotational flicks
            self.flick[start] = c.flick_scale * d
            self.flick_left[start] = c.flick_steps
        action = self.x.clone()
        active = self.flick_left > 0
        action[active, :6] += self.flick[active]
        self.flick_left = (self.flick_left - 1).clamp(min=0)
        return action.clamp(-1, 1)


@dataclasses.dataclass
class Args:
    out_dir: str = "datasets/balisong_b/buffer"
    num_transitions: int = 1_000_000
    env: BalisongEnvConfig = dataclasses.field(default_factory=BalisongEnvConfig)
    policy: NoisePolicyConfig = dataclasses.field(default_factory=NoisePolicyConfig)


def main(args: Args) -> None:
    env = BalisongWarpEnv(args.env)
    out = Path(args.out_dir)
    rec = EpisodeRecorder(env.num_envs, OBS_DIM, N_HAND, env.mj_model.nq + env.mj_model.nv, args.env.episode_steps, out, env.device)
    policy = OUNoisePolicy(args.policy, env.num_envs, env.device, env.gen)

    obs = env.reset()
    all_envs = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    policy.reset(all_envs, env.prev_action)
    rec.start(obs, env.physics())

    meta = {
        "obs_layout": OBS_LAYOUT,
        "action": "28 actuator targets in [-1, 1]: 6 float-base (x, y, z, roll, pitch, yaw) then 22 finger joints",
        "actuators": [env.mj_model.actuator(i).name for i in range(env.mj_model.nu)],
        "physics": "concat(qpos[37], qvel[36]); knife qpos = 7 free joint + bite_hinge + safe_hinge",
        "joints": [env.mj_model.joint(i).name for i in range(env.mj_model.njnt)],
        "env": dataclasses.asdict(args.env),
        "policy": dataclasses.asdict(args.policy),
        "mujoco_warp": __import__("mujoco_warp").__version__ if hasattr(__import__("mujoco_warp"), "__version__") else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    t0, steps = time.time(), 0
    while rec.n_transitions < args.num_transitions:
        action = policy()
        obs, terminated, truncated, info = env.step(action)
        rec.record(action, obs, env.physics(), terminated, truncated, info)
        done = terminated | truncated
        if done.any():
            policy.reset(done, env.prev_action)
        steps += 1
        if steps % 100 == 0:
            el = time.time() - t0
            print(f"{rec.n_transitions:,} transitions in {rec.n_episodes:,} episodes | "
                  f"{steps * env.num_envs / el:,.0f} env steps/s | dropped {rec.n_terminated / max(1, rec.n_episodes):.0%}")  # fmt: skip
    rec.close()
    print(f"Done: {rec.n_transitions:,} transitions, {rec.n_episodes:,} episodes in {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
