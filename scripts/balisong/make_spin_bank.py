"""Start states for the "rollover" task: real open grips of the two openers, and easier copies of them in which the open
knife has just left the fingers and is already spinning about its long axis.

    PYTHONPATH=. python -m scripts.balisong.make_spin_bank --out datasets/balisong_starts/rollover.pt
"""

import dataclasses
import math

import torch
import tyro

from metamotivo.envs.balisong.rewards import held
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig, quat_mul


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/rollover.pt"
    banks: tuple[str, ...] = ("datasets/balisong_starts/open_expert_partclosed.pt",
                              "datasets/balisong_starts/open_rev_expert_partclosed.pt")
    size: int = 65536
    spin_frac: float = 0.5
    lift: tuple[float, float] = (0.015, 0.05)  # m, along the palm normal
    spin: tuple[float, float] = (3.0, 20.0)  # rad/s, either way
    up: tuple[float, float] = (0.0, 0.6)  # m/s, along the palm normal
    device: str = "cuda:1"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    dev, N = a.device, 8192
    torch.manual_seed(a.seed)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=dev, reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0,
                                                                                    state_bank_size=N)))
    n_spin = int(a.spin_frac * a.size)
    n_real = a.size - n_spin
    grips = []
    for path in a.banks:
        b = torch.load(path, map_location=dev)
        ok = b["qpos"][:, -2:].min(-1).values > math.radians(160)
        if "partial" in b:
            ok &= ~b["partial"].bool()
        k = ok.nonzero().squeeze(-1)
        k = k[torch.randperm(len(k), device=dev)[: a.size // len(a.banks)]]
        grips.append([b[x][k] for x in ("qpos", "qvel", "act")])
    q, v, c = (torch.cat(x) for x in zip(*grips))
    keep = torch.randperm(len(q), device=dev)[:n_real]
    out = [[q[keep], v[keep], c[keep]]]
    total, tries, kq, kv = 0, 0, env.kq, env.kv
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(N, device=dev)  # noqa: E731
    while total < n_spin:
        j = torch.randint(0, len(q), (N,), device=dev)
        qb, vb, cb = q[j].clone(), v[j].clone(), c[j].clone()
        env.qpos[:], env.qvel[:] = qb, vb
        env._forward_position()
        normal = env.palm_frame()[2][:, :, 0]
        half = 0.5 * U(-math.pi, math.pi)
        turn = torch.stack([torch.cos(half), torch.sin(half), torch.zeros_like(half), torch.zeros_like(half)], -1)
        qb[:, kq : kq + 3] += normal * U(*a.lift)[:, None]
        qb[:, kq + 3 : kq + 7] = quat_mul(qb[:, kq + 3 : kq + 7], turn)
        vb[:, kv:] = 0
        vb[:, kv : kv + 3] = normal * U(*a.up)[:, None]
        vb[:, kv + 3] = U(*a.spin) * (2 * (torch.rand(N, device=dev) < 0.5).float() - 1)  # knife frame, x = long axis
        env.qpos[:], env.qvel[:] = qb, vb
        env._forward_position()
        ok = ~env._penetrating_worlds() & (env.blade_contacts() == 0) & (held({"pos": env.knife_in_palm()[0]}) > 0.5)
        out.append([qb[ok], vb[ok], cb[ok]])
        total, tries = total + int(ok.sum()), tries + N
    Q, V, C = (torch.cat(x)[: a.size].cpu() for x in zip(*out))
    partial = torch.arange(len(Q)) >= n_real
    torch.save({"qpos": Q, "qvel": V, "act": C, "partial": partial, "source": "make_spin_bank"}, a.out)
    print(f"{n_real} open grips (of {len(q)}) + {n_spin} spinning copies (acceptance {total / tries:.2f}) -> {a.out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
