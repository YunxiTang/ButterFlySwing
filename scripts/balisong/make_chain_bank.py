"""Initial-state bank for the flip expert, from the chain episodes of dataset C (open expert -> close expert
-> open expert ...). They cover every stage of a flip (closed, opening, open, closing, mid-swing with the
handles moving), so the flip policy starts mid-opening and mid-closing as well as from the two ends.

Keeps states with the knife held and the blade off the hand, balanced over the mean hinge angle, and stores
the actuator targets in effect at each state (action[t] in the dataset is the action that led to obs[t]).

    python -m scripts.balisong.make_chain_bank --data datasets/balisong_c/buffer \
        --out datasets/balisong_starts/chain_c.pt
"""

import dataclasses
import glob
import math
import random

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.rewards import held, knife_state_from_physics
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig


@dataclasses.dataclass
class Args:
    data: str = "datasets/balisong_c/buffer"
    out: str = "datasets/balisong_starts/chain_c.pt"
    pattern: str = "episode_chain_*.npz"
    num_episodes: int = 3000
    per_episode: int = 60  # candidate states drawn per episode
    size: int = 131072
    num_bins: int = 6  # balance over mean hinge angle in [0, pi]
    device: str = "cuda:0"  # only for the actuator ranges
    seed: int = 0


def main(a: Args) -> None:
    rng = random.Random(a.seed)
    files = sorted(glob.glob(f"{a.data}/{a.pattern}"))
    files = rng.sample(files, min(a.num_episodes, len(files)))
    # a tiny env, only for the model and the actuator ranges (no real reset-state bank needed)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=16, device=a.device, seed=a.seed,
                                            reset=ResetConfig(state_bank_size=16)))
    nq = env.mj_model.nq
    phys, acts = [], []
    for f in files:
        ep = np.load(f)
        L = len(ep["physics"])
        if L < 2:
            continue
        t = np.array(sorted(rng.sample(range(1, L), min(a.per_episode, L - 1))))
        phys.append(ep["physics"][t])
        acts.append(ep["action"][t])
    phys, acts = np.concatenate(phys).astype(np.float64), np.concatenate(acts)
    s = knife_state_from_physics(env.mj_model, phys)
    ok = ((held(s) > 0.5) & (s["blade_contact"] == 0)).numpy()
    mean_hinge = s["hinge"].clamp(0, math.pi).mean(-1).numpy()
    print(f"{len(files)} episodes, {len(phys)} candidates, {ok.mean():.2f} held and clean", flush=True)

    bins = np.minimum((mean_hinge / math.pi * a.num_bins).astype(int), a.num_bins - 1)
    nprng = np.random.default_rng(a.seed)
    per_bin = a.size // a.num_bins
    keep = []
    for b in range(a.num_bins):
        idx = np.flatnonzero(ok & (bins == b))
        print(f"  mean hinge {180 * b / a.num_bins:5.0f}-{180 * (b + 1) / a.num_bins:3.0f} deg: {len(idx)} states", flush=True)
        if len(idx):
            keep.append(nprng.choice(idx, per_bin, replace=len(idx) < per_bin))
    keep = np.concatenate(keep)
    dev = env.device
    phys_t = torch.as_tensor(phys[keep], dtype=torch.float32, device=dev)
    act = env.action_to_ctrl(torch.as_tensor(acts[keep], dtype=torch.float32, device=dev))
    torch.save({"qpos": phys_t[:, :nq].contiguous(), "qvel": phys_t[:, nq:].contiguous(), "act": act,
                "mean_hinge": torch.as_tensor(mean_hinge[keep]), "source": f"{a.data}/{a.pattern}"}, a.out)
    print(f"saved {len(keep)} states to {a.out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
