"""Start states for the "thumb_rollover" task: open grips of the openers, and easier ones with the knife already on the
thumb and turning about it.

On-thumb states put the hinge axis along the thumb. In half of them the thumb sits in the fork between the two splayed
handles, in the other half it lies along the outside of a handle near the pivot.

With --finger index the same for the chaplin: the knife turns about the index finger, which lies in the fork, along a
handle, along the blade's spine near the pivot, or between the spine and the safe handle.

    PYTHONPATH=. python -m scripts.balisong.make_thumb_bank --out datasets/balisong_starts/thumb_rollover.pt
    PYTHONPATH=. python -m scripts.balisong.make_thumb_bank --finger index --out datasets/balisong_starts/chaplin.pt
"""

import dataclasses
import math

import torch
import tyro

from metamotivo.envs.balisong.rewards import held
from metamotivo.envs.balisong.tasks import around_thumb
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig, quat_to_mat


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/thumb_rollover.pt"
    grips: str = "datasets/balisong_starts/rollover.pt"  # its states with partial = False are real open grips
    finger: str = "thumb"
    size: int = 65536
    thumb_frac: float = 0.6
    spin: tuple[float, float] = (3.0, 20.0)  # rad/s, either way
    up: tuple[float, float] = (0.0, 0.7)  # m/s, against gravity
    device: str = "cuda:1"
    seed: int = 0


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N, 3, 3) -> quaternions (w, x, y, z), via the largest eigenvector (no special cases)."""
    m = R.transpose(-1, -2).reshape(-1, 9).unbind(-1)  # column by column
    xx, yx, zx, xy, yy, zy, xz, yz, zz = m
    o = torch.zeros_like(xx)
    K = torch.stack([xx + yy + zz, o, o, o, zy - yz, xx - yy - zz, o, o, xz - zx, yx + xy, yy - xx - zz, o,
                     yx - xy, zx + xz, zy + yz, zz - xx - yy], -1).view(-1, 4, 4)
    return torch.linalg.eigh(K)[1][..., -1]


@torch.no_grad()
def main(a: Args) -> None:
    dev, N = a.device, 8192
    torch.manual_seed(a.seed)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=dev, seed=a.seed,
                                            reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0, state_bank_size=N)))
    U = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(N, *s, device=dev)  # noqa: E731
    n_thumb = int(a.thumb_frac * a.size)
    n_grip = a.size - n_thumb
    b = torch.load(a.grips, map_location=dev)
    k = (~b["partial"].bool()).nonzero().squeeze(-1)
    k = k[torch.randint(0, len(k), (n_grip,), device=dev)]
    out, total, tries, kq, kv = [[b[x][k] for x in ("qpos", "qvel", "act")]], 0, 0, env.kq, env.kv
    dist_seen = []
    while total < n_thumb:
        j = torch.randint(0, len(b["qpos"]), (N,), device=dev)
        # hands: half from real grips, half random with the fingers out of the way
        _, q, v, c = env._sample_valid_states()
        real = torch.rand(N, device=dev) < 0.5
        q[real, :kq], c[real] = b["qpos"][j[real], :kq], b["act"][j[real]]
        v[:] = 0
        env.qpos[:], env.qvel[:] = q, v
        env._forward_position()
        p, _, R = env.palm_frame()
        th = env.thumb_in_palm() if a.finger == "thumb" else env.index_in_palm()
        A, B = (p + (R @ th[:, i, :, None]).squeeze(-1) for i in (0, 1))
        u = torch.nn.functional.normalize(B - A, dim=-1)
        z = u * (2 * (torch.rand(N, 1, device=dev) < 0.5).float() - 1)
        # blade direction: any in the plane across the thumb, the upper side three times as often (there the thumb carries it)
        x = torch.nn.functional.normalize(torch.linalg.cross(z, torch.randn(N, 3, device=dev)), dim=-1)
        x = x * torch.where((x[:, 2] < 0) & (torch.rand(N, device=dev) < 0.5), -1.0, 1.0)[:, None]
        y = torch.linalg.cross(z, x)
        Rk = torch.stack([x, y, z], -1)
        fork = torch.rand(N, device=dev) < 0.5
        side = 2 * (torch.rand(N, device=dev) < 0.5).float() - 1
        # the thumb's axis in the knife frame (x, y)
        tx = torch.where(fork, U(-0.045, -0.018), U(-0.035, 0.0))
        ty = torch.where(fork, U(-0.004, 0.004), side * U(0.022, 0.032))
        splay = torch.where(fork[:, None], U(0.3, 1.3, 2), U(0.0, 0.3, 2))
        if a.finger == "index":
            # half of them: finger on the spine, or between the spine and the safe handle folded back to angle h
            spine, nip = torch.rand(N, device=dev) < 0.5, torch.rand(N, device=dev) < 0.5
            h, gap = U(1.0, 2.2), U(0.024, 0.027)
            d = gap / torch.sin(h / 2)
            tx = torch.where(spine, torch.where(nip, d * torch.cos(h / 2), U(0.005, 0.045)), tx)
            ty = torch.where(spine, torch.where(nip, 0.0065 + d * torch.sin(h / 2), gap), ty)
            splay[spine & nip, 1] = (math.pi - h)[spine & nip]
        centre = A + U(0.45, 0.85)[:, None] * (B - A)
        pos = centre - tx[:, None] * x - ty[:, None] * y
        w = U(*a.spin) * (2 * (torch.rand(N, device=dev) < 0.5).float() - 1)
        q[:, kq : kq + 3], q[:, kq + 3 : kq + 7], q[:, kq + 7 : kq + 9] = pos, mat_to_quat(Rk), math.pi - splay
        v[:, kv : kv + 3] = torch.linalg.cross(w[:, None] * z, pos - centre)
        v[:, kv + 2] += U(*a.up)
        v[:, kv + 5] = w  # free joint: angular velocity in the knife frame, whose z is the thumb direction here
        assert (quat_to_mat(q[:, kq + 3 : kq + 7]) - Rk).abs().max() < 1e-3
        env.qpos[:], env.qvel[:] = q, v
        env._forward_position()
        s = env.knife_state()
        ok = ~env._penetrating_worlds() & (s["edge_contact"] == 0) & (held(s) > (0.3 if a.finger == "thumb" else 0.05))
        dist_seen.append(torch.stack(around_thumb(s, a.finger)[1:], -1)[ok])
        out.append([q[ok], v[ok], c[ok]])
        total, tries = total + int(ok.sum()), tries + N
    Q, V, C = (torch.cat(x)[: a.size].cpu() for x in zip(*out))
    torch.save({"qpos": Q, "qvel": V, "act": C, "partial": torch.arange(len(Q)) >= n_grip, "source": "make_thumb_bank"}, a.out)
    m = torch.cat(dist_seen)
    print(f"{n_grip} open grips + {n_thumb} on the thumb (acceptance {total / tries:.2f}; pivot {1000 * m[:, 0].median():.0f} mm from "
          f"the thumb, {m[:, 1].median():.2f} along it, |cos| {m[:, 2].min():.2f}+) -> {a.out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
