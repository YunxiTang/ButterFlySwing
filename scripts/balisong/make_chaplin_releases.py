"""Ways to let go of the safe handle that leave the knife hanging on the index finger, for train_chaplin.py --grips.

From the gripping states of make_chaplin_grips.py, the other fingers open to random poses. Kept are the tries after which,
twice, the knife hangs on the index finger and touches nothing else. Each gives two start states: the grip itself, with the
opening pose as the controller's first target (it goes on to the chaplin pose after `hang` seconds), and the moment after.

    systemd-run --user --scope -p MemoryMax=16G --quiet .venv/bin/python -m scripts.balisong.make_chaplin_releases
"""

import dataclasses
from pathlib import Path

import torch
import tyro

from scripts.balisong.chaplin_feasibility import Args as SimArgs
from scripts.balisong.chaplin_feasibility import Chaplin


@dataclasses.dataclass
class Args:
    grips: str = "runs/chaplin_grips/level.pt"
    out: str = "runs/chaplin_grips/releases.pt"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    num_envs: int = 8192
    rounds: int = 24
    stay: float = 1.2  # s, the knife must stay on for this long if the hand does nothing more; many slide off just after `hang`
    change: float = 0.03  # rad, change of the opening pose in the second try
    hang: float = 0.4  # s, from the grip to the check
    device: str = "cuda:0"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    sim = Chaplin(SimArgs(num_envs=a.num_envs, sharpa_root=a.sharpa_root, device=a.device, seed=a.seed))
    env, dev, N = sim.env, sim.dev, a.num_envs
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    g = torch.load(a.grips, map_location=dev)
    share = 1.0 / torch.bincount(g["family"])[g["family"]]  # every family gets the same share
    rest = [i for n, i in sim.act.items() if i >= 6 and not n.startswith("index")]

    def play(q: torch.Tensor, v: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Does the knife stay on the finger all the time, and touch nothing else after `hang` and in the end? And the state after `hang`."""
        env.qpos[:], env.qvel[:], env.qacc_warmstart[:] = q, v, 0
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        for t in range(round(a.stay / sim.dt)):
            env.ctrl[:] = target
            torch.cuda.synchronize(dev)
            env.wp.capture_launch(env._step_graph)
            env.wp.synchronize_device(env.cfg.device)
            ok &= sim.track()[2]
            if t + 1 in (round(a.hang / sim.dt), round(a.stay / sim.dt)):
                env._forward_position()
                edge, other = sim.contacts()
                ok &= torch.isfinite(env.physics()).all(-1) & ~edge & ~other
            if t + 1 == round(a.hang / sim.dt):
                q1, v1 = env.qpos.clone(), env.qvel.clone()
        return ok, q1, v1

    rows = []
    for r in range(a.rounds):
        j = torch.multinomial(share, N, replacement=True, generator=gen)
        q, v = g["qpos"][j], g["qvel"][j]
        f = torch.rand((N, len(rest)), device=dev, generator=gen)
        f = torch.where(torch.rand(f.shape, device=dev, generator=gen) < 0.3, f.round(), f)  # often all the way
        opened = g["act"][j]
        opened[:, rest] = env.act_lo[rest] + f * (env.act_hi - env.act_lo)[rest]
        ok, _, _ = play(q, v, opened)
        first = ok.float().mean().item()
        # once more, with slightly different openings: some first successes are luck
        opened[:, rest] += a.change * torch.randn(f.shape, device=dev, generator=gen)
        opened = torch.maximum(torch.minimum(opened, env.act_hi), env.act_lo)
        again, q1, v1 = play(q, v, opened)
        ok &= again
        n = int(ok.sum())
        for state, delay in (((q, v), a.hang), ((q1, v1), 0.0)):
            rows.append([state[0][ok].clone(), state[1][ok].clone(), opened[ok], g["family"][j][ok], torch.full((n,), delay, device=dev)])
        print(f"round {r}: {first:.3f} hang free, {n} of {N} do so twice", flush=True)
    q, v, act, family, delay = (torch.cat(t).cpu() for t in zip(*rows))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": q, "qvel": v, "act": act, "family": family, "delay": delay, "side": g["side"]}, a.out)
    print(f"saved {len(q)} states from {len(family.unique())} families -> {a.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
