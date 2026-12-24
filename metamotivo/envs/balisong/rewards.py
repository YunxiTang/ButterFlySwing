"""Candidate trick rewards, computed from the knife state in the palm frame.

All rewards are functions of the stored physics vector ([qpos, qvel]) so they can be used both
online (training the per-trick experts of dataset C) and offline (relabeling any dataset for
zero-shot reward inference). `knife_state_from_physics` recovers the palm-frame knife state with
CPU forward kinematics; online, BalisongWarpEnv.knife_in_palm() gives the same quantities.

Palm frame: +x = palm normal (out of the palm), +z = towards the fingertips.
Knife frame: +x = along the blade (tip), +y = spine side, +z = normal to the blade face.
"""

from __future__ import annotations

import math
from typing import Callable

import mujoco
import numpy as np
import torch

from .warp_env import ARM_LIMITS, N_HAND, PALM_BODY, blade_and_hand_geoms, quat_to_mat

# palm-frame point the knife pivot should stay near while "held" (centre of the palm surface)
PALM_CENTER = (0.03, 0.0, 0.06)
HOLD_RADIUS = 0.08


def knife_state_from_physics(model: mujoco.MjModel, physics: np.ndarray) -> dict[str, torch.Tensor]:
    """physics (B, nq + nv) -> palm-frame knife state, plus blade-hand contacts (needs collision detection)."""
    B = physics.shape[0]
    d = mujoco.MjData(model)
    palm = model.body(PALM_BODY).id
    is_blade, is_hand = blade_and_hand_geoms(model)
    p_palm, q_palm, n_cut = np.zeros((B, 3)), np.zeros((B, 4)), np.zeros(B)
    for i in range(B):
        d.qpos[:] = physics[i, : model.nq]
        mujoco.mj_fwdPosition(model, d)
        p_palm[i], q_palm[i] = d.xpos[palm], d.xquat[palm]
        c = d.contact[: d.ncon]
        g1, g2 = c.geom1, c.geom2
        n_cut[i] = np.sum(((is_blade[g1] & is_hand[g2]) | (is_hand[g1] & is_blade[g2])) & (c.dist < 0))
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
    qpos, qvel = t(physics[:, : model.nq]), t(physics[:, model.nq :])
    Rp = quat_to_mat(t(q_palm))
    Rt = Rp.transpose(-1, -2)
    k = N_HAND
    R_knife = quat_to_mat(qpos[:, k + 3 : k + 7])
    w_world = (R_knife @ qvel[:, k + 3 : k + 6, None]).squeeze(-1)
    return {
        "pos": (Rt @ (qpos[:, k : k + 3] - t(p_palm))[..., None]).squeeze(-1),
        "rot": Rt @ R_knife,
        "linvel": (Rt @ qvel[:, k : k + 3, None]).squeeze(-1),
        "angvel": (Rt @ w_world[..., None]).squeeze(-1),
        "hinge": qpos[:, k + 7 : k + 9],
        "hinge_vel": qvel[:, k + 6 : k + 8],
        "blade_contact": t(n_cut),
    }


def held(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """Soft indicator that the knife pivot is near the palm (1 inside HOLD_RADIUS, decaying outside)."""
    dist = (s["pos"] - torch.tensor(PALM_CENTER, device=s["pos"].device)).norm(dim=-1)
    return torch.exp(-torch.relu(dist - HOLD_RADIUS) / 0.02)


def r_hold(s):
    return held(s)


def r_open(s):
    """Both handles opened (hinges -> pi) while held. Scored on the *less* open handle, so swinging
    one handle open and leaving the other closed earns nothing."""
    return held(s) * s["hinge"].min(-1).values.clamp(min=0) / math.pi


def r_close(s):
    """Both handles closed (hinges -> 0) while held."""
    return held(s) * (1 - s["hinge"].sum(-1) / (2 * math.pi))


def r_flip(s, vmax: float = 30.0):
    """Keep the handles swinging (repeated basic openings / closings) while held."""
    return held(s) * (s["hinge_vel"].abs().sum(-1) / vmax).clamp(max=1.0)


def cut(s):
    """1 while the blade (edge / tip) touches the hand."""
    return (s["blade_contact"] > 0).float()


WRIST_LIMITS = ARM_LIMITS


def wrist_load(s, limits=WRIST_LIMITS):
    """(N, 4) motion of the hand's base as a share of the arm's limits; above 1 the arm could not follow."""
    v, a = s["wrist_vel"], s["wrist_acc"]
    x = torch.stack([v[:, :3].norm(dim=-1), a[:, :3].norm(dim=-1), v[:, 3:].norm(dim=-1), a[:, 3:].norm(dim=-1)], -1)
    return torch.nan_to_num(x, nan=0.0, posinf=1e3) / torch.tensor(limits, device=x.device)


def wrist_excess(s, limits=WRIST_LIMITS):
    """How far the base motion is over the limits, summed over the four; 0 while within all of them."""
    return torch.relu(wrist_load(s, limits) - 1).clamp(max=10).sum(-1)


def r_rollover(s, wmax: float = 30.0):
    """Spin the knife about its own blade axis (rollover family) while held."""
    blade_axis = s["rot"][..., :, 0]  # knife x axis in the palm frame
    spin = (s["angvel"] * blade_axis).sum(-1)
    return held(s) * (spin.abs() / wmax).clamp(max=1.0)


def r_blade_up(s):
    """Open knife, blade pointing away from the palm (tip along +x of the palm frame)."""
    return held(s) * r_open(s) * s["rot"][..., 0, 0].clamp(min=0)


REWARDS: dict[str, Callable] = {
    "hold": r_hold,
    "open": r_open,
    "close": r_close,
    "flip": r_flip,
    "rollover": r_rollover,
    "blade_up": r_blade_up,
}


def make_relabel_fn(model: mujoco.MjModel, task: str):
    """Relabel function with the repo signature fn(physics, action) -> (B, 1) rewards."""
    fn = REWARDS[task]

    def relabel(physics: np.ndarray, action: np.ndarray) -> np.ndarray:
        return fn(knife_state_from_physics(model, physics)).numpy().reshape(-1, 1)

    return relabel
