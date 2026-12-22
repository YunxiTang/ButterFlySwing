"""Easier start states for "open_rev": the knife caught somewhere along a reverse opening.

A fraction f ~ U(0, 1) of the opening is already done: the knife just above the fingers, rolled f * 150 deg the
requested way round the palm's finger axis, handles f open (+- noise), still turning and swinging the right way.
f near 0 is a closed knife that has just been flicked, f near 1 a knife that only has to be caught.

With --near_frac p, a share p of the draws is nearly closed instead: f ~ U(0, near_max), spin and hinge velocity scaled
by a random factor, and the knife anywhere between its closed rest position and the air box. That bridges the gap to
the closed rest start: an expert trained on the plain bank (rev3) learned to finish the opening but not to begin it.

    PYTHONPATH=. python -m scripts.balisong.make_roll_bank --out datasets/balisong_starts/open_rev_roll.pt
    PYTHONPATH=. python -m scripts.balisong.make_roll_bank --near_frac 0.75 --out datasets/balisong_starts/open_rev_near.pt
    PYTHONPATH=. python -m scripts.balisong.make_roll_bank --min_f 0.3 --free_roll_deg 180 --balance_pool 4 \
        --out datasets/balisong_starts/open_rev_late.pt
"""

import dataclasses
import math
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.warp_env import (BalisongEnvConfig, BalisongWarpEnv, ResetConfig, axis_angle_quat, quat_mul,
                                               quat_to_mat)


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/open_rev_roll.pt"
    size: int = 65536
    sign: float = -1.0  # roll direction, as in tasks.DirectedOpening
    max_roll_deg: float = 150.0
    max_spin: float = 10.0  # rad/s
    max_hinge_vel: float = 10.0
    min_f: float = 0.0  # f ~ U(min_f, 1) for the draws that are not nearly closed
    free_roll_deg: float = 0.0  # > 0: roll ~ U(f * max_roll_deg, this) instead of exactly f * max_roll_deg
    # > 0: sample a pool this many times larger and draw evenly over 10 deg bins of the mean hinge angle from
    # balance_from_deg up. Part-open handles mostly overlap the hand and are rejected, so plain draws pile up near open
    balance_pool: int = 0
    balance_from_deg: float = 60.0
    near_frac: float = 0.0
    near_max: float = 0.3
    device: str = "cuda:0"
    seed: int = 1


class RollEnv(BalisongWarpEnv):
    roll_args: Args

    def _sample_knife_local(self, mode):
        n, dev, a = len(mode), self.device, self.roll_args
        z = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
        x = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
        near = self._rand(n) < a.near_frac
        u = self._rand(n)
        f = torch.where(near, a.near_max * u, a.min_f + (1 - a.min_f) * u)
        speed = torch.where(near, self._rand(n), torch.ones(n, device=dev))
        lo, hi = torch.tensor([0.03, -0.02, 0.10], device=dev), torch.tensor([0.08, 0.02, 0.15], device=dev)
        pos = lo + (hi - lo) * self._rand(n, 3)
        rest = self._rest_poses["closed"][0].expand(n, 3)
        pos = torch.where(near[:, None], rest + self._rand(n)[:, None] * (pos - rest), pos)
        q0 = self._rest_poses["closed"][1].expand(n, 4)
        yaw = self.cfg.reset.rest_yaw_noise * (2 * self._rand(n) - 1)
        roll = f * math.radians(a.max_roll_deg)
        if a.free_roll_deg > 0:
            roll = roll + self._rand(n) * (math.radians(a.free_roll_deg) - roll)
        quat = quat_mul(axis_angle_quat(z, a.sign * roll), quat_mul(axis_angle_quat(x, yaw), q0))
        hinge = (math.pi * (f[:, None] + torch.where(near, 0.05, 0.15)[:, None] * self._randn(n, 2))).clamp(0, math.pi)
        spin = a.sign * a.max_spin * (speed * self._rand(n))[:, None] * z  # palm frame; the free joint wants the knife frame
        w = (quat_to_mat(quat).transpose(-1, -2) @ spin[..., None]).squeeze(-1)
        return pos, quat, hinge, 0.1 * self._randn(n, 3), w, a.max_hinge_vel * speed[:, None] * self._rand(n, 2)


def main(a: Args) -> None:
    RollEnv.roll_args = a
    env = RollEnv(BalisongEnvConfig(num_envs=8192, device=a.device, seed=a.seed,
                                    reset=ResetConfig(p_rest_closed=0.0, p_rest_open=0.0, p_air=1.0, state_bank_size=a.size * max(a.balance_pool, 1))))
    idx = torch.arange(len(env.bank_qpos), device=a.device)
    if a.balance_pool:
        hinge = torch.rad2deg(env.bank_qpos[:, env.kq + 7 : env.kq + 9].mean(-1))
        b = ((hinge - a.balance_from_deg) / 10).floor().long().clamp(max=int((180 - a.balance_from_deg) / 10) - 1)
        n_bin = torch.bincount(b[b >= 0])
        print("pool per 10 deg bin:", n_bin.tolist(), flush=True)
        w = torch.where(b >= 0, 1.0 / n_bin[b.clamp(min=0)].float(), 0.0)
        idx = torch.multinomial(w, a.size, replacement=True, generator=env.gen)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": env.bank_qpos[idx].cpu(), "qvel": env.bank_qvel[idx].cpu(), "act": env.bank_act[idx].cpu(), "source": "make_roll_bank"}, out)
    print(f"{len(idx)} states -> {out} (acceptance {env.bank_acceptance:.2f})", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
