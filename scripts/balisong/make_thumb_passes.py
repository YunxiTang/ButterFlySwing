"""Record the moments just after the index finger has passed a spinning knife to the thumb, as starts for train_chaplin.py --passes.

Runs a pass found by search_index_to_thumb.py on many recorded chaplins. A state is kept `delay` seconds after the thumb first
carries the knife alone, whatever becomes of the knife afterwards. Training and test states come from different recordings.

    .venv/bin/python -m scripts.balisong.make_thumb_passes --found runs/index_to_thumb/s1/pass.pt --which 4
"""

import dataclasses
from pathlib import Path

import torch
import tyro

from scripts.balisong.search_index_to_thumb import Args as PassArgs
from scripts.balisong.search_index_to_thumb import Pass


@dataclasses.dataclass
class Args:
    found: str = "runs/index_to_thumb/s1/pass.pt"
    which: int = 4  # row of the search's test
    out: str = "runs/index_to_thumb/passes.pt"
    spins: str = "runs/six_gentle2/spins90.pt"
    test_spins: str = "runs/six_gentle2/spins92.pt"
    sharpa_root: str = "third_party/sharpa-urdf-usd-xml"
    num_envs: int = 8192
    rounds: int = 4  # of training passes, num_envs each
    delays: tuple[float, ...] = (0.0, 0.03, 0.06, 0.1)  # s
    noise: float = 0.02  # on the numbers of the pass (s, rad; a tenth of it on m), in half of the training passes


@torch.no_grad()
def main(a: Args) -> None:
    p = Pass(PassArgs(spins=a.spins, test_spins=a.test_spins, sharpa_root=a.sharpa_root, num_envs=a.num_envs, seconds=0.45, out=str(Path(a.out).parent)))
    x, env, N = torch.load(a.found)["X"][a.which].to(p.dev), p.env, a.num_envs
    n = len(x) // 2 - 1  # numbers per key pose
    size = torch.full_like(x, a.noise)
    size[1:3] /= 4  # times
    for i in (3, 3 + n):
        size[i + n - 6 : i + n - 3] /= 10  # m
    step = torch.tensor([round(d / p.dt) for d in a.delays], device=p.dev)[torch.arange(N, device=p.dev) % len(a.delays)]

    def collect(X: torch.Tensor, bank: dict, seed: int) -> dict:
        since, got = torch.full((N,), -1, device=p.dev), torch.zeros(N, dtype=torch.bool, device=p.dev)
        s = {"qpos": env.qpos.clone(), "qvel": env.qvel.clone(), "act": env.ctrl.clone(), "at": torch.zeros(N, dtype=torch.long, device=p.dev)}
        cut, film = got.clone(), []

        def watch(t, alone, on_thumb, edge):
            film.append(env.qpos.clone())
            since[(since < 0) & alone] = t
            k = ~got & (since >= 0) & (t == since + step) & on_thumb & torch.isfinite(env.qpos).all(-1)
            for name, v in (("qpos", env.qpos), ("qvel", env.qvel), ("act", env.ctrl)):
                s[name][k] = v[k]
            s["at"][k] = t
            cut[k] = edge[k]
            got[k] = True

        p.rollout(X, bank, seed=seed, watch=watch)
        w = torch.stack([got[step == round(d / p.dt)].float().mean() for d in a.delays]).tolist()
        print("reached, by delay:", {d: round(v, 3) for d, v in zip(a.delays, w)}, "edge touched before:", round(cut[got].float().mean().item(), 3), flush=True)
        r = {k: v[got].cpu() for k, v in s.items()} | {"delay": (step * p.dt)[got].cpu(), "edge": cut[got].cpu()}
        return r, torch.stack(film, 1)[got].cpu(), w

    train = []
    for r in range(a.rounds):
        X = x + size * torch.randn(N, len(x), device=p.dev) * (torch.rand(N, 1, device=p.dev) < 0.5)
        train.append(collect(X, p.spins, 200 + r)[0])
    test, film, share = collect(x.expand(N, -1), p.tests, 300)
    test["film"] = film  # the pass itself, for videos: frames up to `at`
    torch.save({"train": {k: torch.cat([t[k] for t in train]) for k in train[0]}, "test": test, "reached": dict(zip(a.delays, share)), "args": dataclasses.asdict(a)}, a.out)
    print(f"{sum(len(t['at']) for t in train)} training and {len(test['at'])} test states in {a.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
