"""Start states for the chaplin's release: the V over the index finger, the safe handle still gripped by the other fingers.

This is the position the trick starts from (hold the safe handle, lay the blade's spine over the index finger). Found by
trial, by default with the hand and the index finger close to their chaplin pose, so that letting go is all that is left: the knife is put on the finger in a random pose, the other fingers close around it without gravity, and the states
that then stay put under gravity are kept. Later rounds repeat the successful tries with small changes. All states that
descend from one first-round success form a family; whole families can be held out for testing.

    systemd-run --user --scope -p MemoryMax=16G --quiet .venv/bin/python -m scripts.balisong.make_chaplin_grips
"""

import dataclasses
import math
import time
from pathlib import Path

import torch
import tyro

from scripts.balisong.chaplin_feasibility import COMBOS, NAMES, PARAMS, Chaplin
from scripts.balisong.chaplin_feasibility import Args as SimArgs

RANGES = {"mcp_fe": (-0.17, 1.2), "mcp_aa": (-0.34, 0.34), "pip": (0.0, 1.4), "dip": (0.0, 0.9), "s0": (-0.04, 0.02), "v_angle": (1.0, 2.6),
          "pitch0": (-1.0, 1.0), "roll0": (-1.0, 1.0), "com_angle": (-math.pi, math.pi)}  # fmt: skip
START = {"MCP_FE": (0.0, 1.4), "PIP": (0.0, 1.4), "DIP": (0.0, 0.6)}  # middle, ring and pinky before ...
CLOSED = {"MCP_FE": (0.7, 1.57), "PIP": (0.7, 1.7), "DIP": (0.3, 1.2)}  # ... and after closing; the thumb goes anywhere

NEAR = {"mcp_fe": 0.3, "mcp_aa": 0.2, "pip": 0.35, "dip": 0.25, "pitch0": 0.4, "roll0": 0.3}  # rad, allowed difference with --near


@dataclasses.dataclass
class Args:
    out: str = "runs/chaplin_grips/grips.pt"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    side: float = 1.0  # face of the knife that is outward, as in chaplin_feasibility.COMBOS
    num_envs: int = 8192
    near: str | None = "checkpoints/balisong/chaplin/controller.pt"  # keep hand and index finger close to this chaplin's pose
    finger_up: float = 30.0  # degrees, with --near
    first_rounds: int = 14
    rounds: int = 8
    change: float = 0.04  # size of the changes in the later rounds, as a share of each range
    device: str = "cuda:0"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    t0 = time.time()
    sim = Chaplin(SimArgs(num_envs=a.num_envs, sharpa_root=a.sharpa_root, device=a.device, seed=a.seed, finger_up=a.finger_up if a.near else None))
    env, dev, N, act = sim.env, sim.dev, a.num_envs, sim.act
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    gravity = env.wp.to_torch(env.m.opt.gravity)
    g0 = gravity.clone()
    body = torch.as_tensor(env.mj_model.geom_bodyid, device=dev)
    rest = [i for n, i in act.items() if i >= 6 and not n.startswith("index")]

    def limits(ranges: dict) -> tuple[torch.Tensor, torch.Tensor]:
        lo, hi = env.act_lo.clone(), env.act_hi.clone()
        for f in ("middle", "ring", "pinky"):
            for j, (low, high) in ranges.items():
                lo[act[f"{f}_{j}"]], hi[act[f"{f}_{j}"]] = low, high
        return torch.maximum(lo, env.act_lo)[rest], torch.minimum(hi, env.act_hi)[rest]

    # one try = one row: the nine numbers of RANGES, the fingers before closing, the fingers after
    lo, hi = (torch.cat(t) for t in zip([torch.tensor([r[i] for r in RANGES.values()], device=dev) for i in (0, 1)], *[limits(START), limits(CLOSED)]))
    K, F = len(RANGES), len(rest)
    if a.near:  # with finger_up, start() sets the pitch so that the fingertip points that far up, give or take pitch0 (0.1 rad)
        mean = dict(zip(NAMES, torch.load(a.near)["mean"][COMBOS.index((1, int(a.side)))].tolist()))
        for i, (n, (low, high)) in enumerate(RANGES.items()):
            if n in NEAR:
                lo[i], hi[i] = max(low, mean[n] - NEAR[n]), min(high, mean[n] + NEAR[n])

    def run(target: torch.Tensor, steps: int) -> None:
        for _ in range(steps):
            env.ctrl[:] = target
            torch.cuda.synchronize(dev)
            env.wp.capture_launch(env._step_graph)
            env.wp.synchronize_device(env.cfg.device)

    def gripped() -> torch.Tensor:
        """Number of hand links other than the index finger's that touch the safe handle."""
        n = int(env.nacon[0].item())
        g, w, near = env.contact_geom[:n].long(), env.contact_world[:n].long(), env.contact_dist[:n] < 1e-4
        touch = torch.zeros((N, env.mj_model.nbody), device=dev)
        for i, j in ((0, 1), (1, 0)):
            k = near & (env.geom_handle[g[:, i]] == 1) & sim.other_hand_geom[g[:, j]]
            touch[w[k], body[g[k, j]]] = 1
        return touch.sum(-1)

    good, family, states = [], [], []
    n_family = 0
    for r in range(a.first_rounds + a.rounds):
        if r < a.first_rounds:
            Y = lo + (hi - lo) * torch.rand((N, len(lo)), device=dev, generator=gen)
        else:
            G, fam = torch.cat(good), torch.cat(family)
            pick = torch.randint(0, n_family, (N,), device=dev, generator=gen)  # every family gets the same share
            score = torch.rand((N, len(G)), device=dev, generator=gen) * (fam[None] == pick[:, None])
            Y = G[score.argmax(-1)] + a.change * (hi - lo) * torch.randn((N, len(lo)), device=dev, generator=gen)
            Y = torch.maximum(torch.minimum(Y, hi), lo)
        x = {n: torch.full((N,), float(PARAMS[n][0]), device=dev) for n in NAMES}
        x |= dict(zip(RANGES, Y[:, :K].T)) | {"omega0": torch.zeros(N, device=dev), "amp0": torch.zeros(N, device=dev)}
        before = torch.zeros((N, 28), device=dev)
        before[:, rest] = Y[:, K : K + F]
        gravity[:] = 0
        one = torch.ones(N, device=dev)
        tgt, ok = sim.start(x | {"fingers": before}, one, a.side * one, gen)
        ok = ok & sim.track()[2] & ~env._penetrating_worlds()
        closed = tgt.clone()
        closed[:, rest] = Y[:, K + F :]
        for k in range(40):
            run(tgt + (closed - tgt) * (k + 1) / 40, 1)
        run(closed, 20)
        gravity[:] = g0
        run(closed, 60)
        env._forward_position()
        ok &= sim.track()[2] & (gripped() >= 2) & ~sim.contacts()[0] & (env.qvel[:, env.kv : env.kv + 3].norm(dim=-1) < 0.15)
        ok &= torch.isfinite(env.physics()).all(-1)
        good.append(Y[ok])
        if r < a.first_rounds:
            family.append(torch.arange(n_family, n_family + int(ok.sum()), device=dev))
            n_family += int(ok.sum())
        else:
            family.append(pick[ok])
        states.append([env.qpos[ok].clone(), env.qvel[ok].clone(), closed[ok].clone()])
        print(f"round {r}: {int(ok.sum())} of {N} held; {n_family} families, {sum(len(f) for f in family)} states ({time.time() - t0:.0f}s)", flush=True)
    q, v, c = (torch.cat(t).cpu() for t in zip(*states))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": q, "qvel": v, "act": c, "family": torch.cat(family).cpu(), "side": a.side}, out)
    print(f"saved {len(q)} states -> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
