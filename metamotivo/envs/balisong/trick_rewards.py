"""Rewards that tell the tricks apart from the knife's state alone, for z-conditioned agents (TD-JEPA).

An open knife looks the same whichever way it was opened, so "open" and "open_rev" also pay for the direction the knife
rolls about the palm's finger axis, and "rollover" for spin about the blade. The knife state is stored per transition as
KNIFE_DIM numbers (pack_knife), so rewards can be changed without recording again.
"""

from __future__ import annotations

import math

import torch

from .rewards import cut, held, r_open, r_rollover
from .tasks import close_success, open_success, r_close_both

TRICKS = ("open", "close", "open_rev", "close_rev", "rollover")  # same order as scripts/balisong/trick_sequences.py
KNIFE_FIELDS = {"pos": (3,), "rot": (3, 3), "linvel": (3,), "angvel": (3,), "hinge": (2,), "hinge_vel": (2,), "blade_contact": ()}
KNIFE_DIM = 23


def pack_knife(s: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([s[k].float().reshape(len(s["pos"]), -1) for k in KNIFE_FIELDS], -1)


def unpack_knife(x: torch.Tensor) -> dict[str, torch.Tensor]:
    out, i = {}, 0
    for k, shape in KNIFE_FIELDS.items():
        n = int(torch.Size(shape).numel())
        out[k] = x[:, i : i + n].reshape(len(x), *shape)
        i += n
    return out


def rolling(s, sign: float, weight: float = 2.0, wmax: float = 10.0) -> torch.Tensor:
    """How fast the knife rolls about the palm's finger axis (z), positive the requested way, while held and only while the
    handles are partway: a rollover turns about the same axis with the knife open, and would earn it all the time."""
    h = (s["hinge"].mean(-1) / math.pi).clamp(0, 1)
    return weight * held(s) * 4 * h * (1 - h) * (sign * s["angvel"][:, 2] / wmax).clamp(-1, 1)


def _open(s, sign):
    return r_open(s) + open_success(s).float() + rolling(s, sign) + 0.2 * held(s) - cut(s)


def _close(s, sign):
    return r_close_both(s) + close_success(s).float() + rolling(s, sign) + 0.2 * held(s) - cut(s)


def _rollover(s):
    return r_open(s) * (0.5 + 2 * r_rollover(s)) + 0.2 * held(s) - cut(s)


TRICK_REWARDS = {
    "open": lambda s: _open(s, +1.0),
    "close": lambda s: _close(s, -1.0),
    "open_rev": lambda s: _open(s, -1.0),
    "close_rev": lambda s: _close(s, +1.0),
    "rollover": _rollover,
}


def trick_rewards(s: dict[str, torch.Tensor]) -> torch.Tensor:
    """(N, len(TRICKS))"""
    return torch.stack([TRICK_REWARDS[k](s) for k in TRICKS], -1)
