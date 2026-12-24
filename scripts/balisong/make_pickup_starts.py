"""Start states for train_pickup.py from dataset D: closed grips in which a reverse opening is about to begin, and the
states on the way to the moments (--moments) where the index finger was in the V, back to the closed knife if there was one.

--moments: a .pt with `files` (episode paths) and `t` (steps).
"""

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.trick_rewards import TRICKS
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig


@dataclasses.dataclass
class Args:
    moments: str
    data: str = "datasets/balisong_d/buffer"
    out: str = "datasets/balisong_starts/pickup.pt"
    lead: int = 120  # at most this many steps before a moment
    max_closed: int = 20000
    device: str = "cuda:1"


def main(a: Args) -> None:
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=8, device=a.device, reset=ResetConfig(state_bank_size=16)))
    act = lambda x: env.action_to_ctrl(torch.from_numpy(np.stack(x)).to(env.device)).cpu()  # noqa: E731
    k = TRICKS.index("open_rev")

    def closed(f: Path) -> list:
        d = np.load(f)
        t = d["trick"][1:, 0].astype(int)
        at = np.nonzero((t == k) & (np.r_[-1, t[:-1]] != k))[0]
        p, o = d["physics"], d["observation"]
        return [(p[i], o[i, -28:]) for i in at if (p[i, 35:37] < np.radians(20)).all()]

    with ThreadPoolExecutor(12) as pool:
        rows = [r for x in pool.map(closed, sorted(Path(a.data).glob("*.npz"))) for r in x]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))[: a.max_closed]]
    m, demo, path, lead = torch.load(a.moments), [], [], []
    for n, (f, t) in enumerate(zip(m["files"], m["t"])):
        d = np.load(f)
        shut = np.nonzero((d["physics"][:t, 35:37] < np.radians(20)).all(-1))[0]
        for i in range(max(0, t - a.lead, shut[-1] - 5 if len(shut) else 0), t):
            demo.append((d["physics"][i], d["observation"][i, -28:]))
            path.append(n)
            lead.append(t - i)
    out = {}
    for name, x in (("closed", rows), ("demo", demo)):
        p = torch.from_numpy(np.stack([r[0] for r in x])).float()
        out[name] = {"qpos": p[:, :37], "qvel": p[:, 37:], "act": act([r[1] for r in x])}
    out["demo"] |= {"path": torch.tensor(path), "lead": torch.tensor(lead)}
    torch.save(out, a.out)
    print({k: len(v["qpos"]) for k, v in out.items()}, "->", a.out)


if __name__ == "__main__":
    main(tyro.cli(Args))
