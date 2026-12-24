"""Motions for the "aerial_copy" task: gentle throws of search_aerial_throws.py --gentle, played again with noise on the
fingers; kept are tries that were caught open, stayed near the arm's limits and never touched the hand with edge or tip.

    PYTHONPATH=. python -m scripts.balisong.make_aerial_refs --out datasets/balisong_starts/aerial_refs.pt
"""

import dataclasses

import torch
import tyro

from scripts.balisong.search_aerial_throws import Args as SearchArgs
from scripts.balisong.search_aerial_throws import Thrower, pick


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/aerial_refs.pt"
    throws: tuple[str, ...] = ("datasets/balisong_starts/aerial_gentle_0.pt", "datasets/balisong_starts/aerial_gentle_1.pt")
    noise: tuple[float, ...] = (0.0, 0.01)
    per_throw: int = 2
    refs: int = 256
    max_load: float = 1.08
    num_envs: int = 4096
    device: str = "cuda:0"
    seed: int = 3


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    dev, N = a.device, a.num_envs
    files = [torch.load(p, map_location=dev, weights_only=False) for p in a.throws]
    known = {x.name for x in dataclasses.fields(SearchArgs)}
    th = Thrower(SearchArgs(**{k: v for k, v in files[0]["args"].items() if k in known} | {"num_envs": N, "seed": a.seed, "device": dev}))
    genes = {k: torch.cat([f["genes"][k].to(dev) for f in files]) for k in files[0]["genes"]}
    rate = torch.cat([f["results"]["catch within arm limits too"]["rate"] for f in files]).to(dev)
    found = []
    for noise in a.noise:
        i = torch.multinomial((rate - 0.2).clamp(min=0), N, replacement=True)
        o, q = th.run(pick(genes, i), noise=noise, limit_catch=True, record=True)
        load = torch.maximum(o["load_t"], o["load_c"]).max(-1).values
        ok = (genes["pol"][i] != 1) & o["caught"] & (o["turn"] >= 330) & (o["cut"] == 0) & (load <= a.max_load)
        st = genes["start"][i]
        goal, ctrl, net, plan = (torch.stack(x, 1) for x in (th.rec_goal, th.rec_ctrl, th.rec_net, th.rec_plan))
        q0 = torch.cat([th.qpos[st], th.qvel[st]], -1)
        found.append([x[ok].cpu() for x in (i, load, torch.cat([q0[:, None], q], 1), goal, ctrl, net, st, plan)])
        print(f"noise {noise}: caught {o['caught'].float().mean():.3f}, usable {int(ok.sum())} from {len(i[ok].unique())} throws", flush=True)
    i, load, q, goal, ctrl, net, st, plan = (torch.cat(x) for x in zip(*found, strict=True))
    order, count, keep = load.argsort(), {}, []
    for j in order.tolist():
        n = int(i[j])
        if count.get(n, 0) < a.per_throw and len(keep) < a.refs:
            count[n] = count.get(n, 0) + 1
            keep.append(j)
    k = torch.tensor(keep)
    # ctrl / net belong to the state before each step: the start grip has its own targets and no flight
    ctrl = torch.cat([th.ctrl[st[k].to(dev)].cpu()[:, None], ctrl[k]], 1)
    net = torch.cat([torch.zeros(len(k), 1, 5), net[k]], 1)
    nq = th.qpos.shape[1]
    torch.save({"qpos": q[k][..., :nq], "qvel": q[k][..., nq:], "goal": goal[k], "ctrl": ctrl, "net": net, "throw": i[k], "start": st[k], "load": load[k],
                "plan": plan[k], "take": genes["take"][i[k].to(dev)].cpu(), "pol": genes["pol"][i[k].to(dev)].cpu(), "policies": th.a.policies, "open_loop": th.a.knots * th.a.knot_steps}, a.out)
    print(f"{len(k)} motions of {len(count)} throws from {len(st[k].unique())} start grips, peak load {load[k].min():.2f} to {load[k].max():.2f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
