"""Start states for the "aerial" task: open grips, points along throws found by search_aerial_throws.py before the knife
leaves the hand, and points in flight (each with its flight so far, AerialTracker.pass_state, as "net").

Throws are run again with noise on the fingers. Only those are used whose hand stayed within the arm's limits up to the
release, that turned the knife fully, and that an expert caught open.

    PYTHONPATH=. python -m scripts.balisong.make_aerial_bank --out datasets/balisong_starts/aerial.pt
"""

import dataclasses

import torch
import tyro

from scripts.balisong.search_aerial_throws import Args as SearchArgs
from scripts.balisong.search_aerial_throws import Thrower, pick


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/aerial.pt"
    throws: tuple[str, ...] = ("datasets/balisong_starts/aerial_strict_0.pt", "datasets/balisong_starts/aerial_strict_1.pt")
    runs: int = 6
    size: int = 65536
    grip_frac: float = 0.25
    throw_frac: float = 0.25  # the rest are in flight
    before: int = 30  # steps before the release from which to start
    noise: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03)
    num_envs: int = 8192
    device: str = "cuda:0"
    seed: int = 1


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    dev, N = a.device, a.num_envs
    files = [torch.load(p, map_location=dev, weights_only=False) for p in a.throws]
    f = files[0]
    known = {x.name for x in dataclasses.fields(SearchArgs)}
    th = Thrower(SearchArgs(**{k: v for k, v in f["args"].items() if k in known} | {"num_envs": N, "seed": a.seed, "device": dev}))
    genes = {k: torch.cat([x["genes"][k].to(dev) for x in files]) for k in f["genes"]}
    w = torch.cat([sum(x["results"][n]["rate"].to(dev) for n in ("noisy fingers", "exact")) for x in files]).clamp(max=0.5)  # not only the single best throw
    throwing, flying, full_turn = [], [], th.tracker.turn
    for run in range(a.runs):
        o, q = th.run(pick(genes, torch.multinomial(w, N, replacement=True)), noise=a.noise[run % len(a.noise)], record=True)
        ctrl, net, full = (torch.stack(x, 1) for x in (th.rec_ctrl, th.rec_net, th.rec_full))
        good = o["caught"] & (o["over"] == 0) & full.any(1)
        x = torch.cat([q, ctrl, net], -1)[good]
        F = full[good]
        t_full = F.float().argmax(1)
        # the release: the last step before the one the turn was completed in that was not in flight
        steps = torch.arange(x.shape[1], device=dev)
        up = (x[..., -1] > 0) & (steps[None] <= t_full[:, None])
        rel = torch.where(~up & (steps[None] < t_full[:, None]), steps[None], -1).max(1).values
        d = steps[None] - rel[:, None]
        thrown = x[(d <= 0) & (d > -a.before)]
        throwing.append(thrown.cpu())
        flying.append(x[(d > 0) & (x[..., -1] > 0) & (steps[None] <= t_full[:, None] + 12)
                        & ((steps[None] <= t_full[:, None]) | (x[..., -5].abs() >= full_turn))].cpu())  # not a bounce after it
        print(f"run {run}: full turn {full.any(1).float().mean():.3f} caught {(full.any(1) & o['caught']).float().mean():.3f} usable throws {int(good.sum())}, "
              f"flight steps to the full turn {(t_full - rel).float().quantile(torch.tensor([.1, .5, .9], device=dev)).tolist() if good.any() else '-'}", flush=True)
    throwing, flying = torch.cat(throwing), torch.cat(flying)
    # the flight's turn so far evenly spread, so that late, easy catches are as common as fresh throws
    k = (flying[:, -5].abs() / 5.76 * 12).long().clamp(max=11)
    p = 1.0 / torch.bincount(k, minlength=12).clamp(min=1)[k]
    n_g, n_t = int(a.grip_frac * a.size), int(a.throw_frac * a.size)
    g = torch.randint(0, len(th.qpos), (n_g,), device=dev)
    grip = torch.cat([th.qpos[g], th.qvel[g], th.ctrl[g], torch.zeros(n_g, 5, device=dev)], -1).cpu()
    throwing[:, -5:] = 0
    X = torch.cat([grip, throwing[torch.randint(0, len(throwing), (n_t,))], flying[torch.multinomial(p.double(), a.size - n_g - n_t, replacement=True)]])
    nq, nv = th.qpos.shape[1], th.qvel.shape[1]
    kind = torch.cat([torch.zeros(n_g), torch.ones(n_t), torch.full((a.size - n_g - n_t,), 2.0)]).long()
    torch.save({"qpos": X[:, :nq], "qvel": X[:, nq : nq + nv], "act": X[:, nq + nv : -5], "net": X[:, -5:], "kind": kind,
                "partial": kind > 0, "source": "make_aerial_bank"}, a.out)
    print(f"{n_g} open grips, {n_t} of {len(throwing)} throwing states, {a.size - n_g - n_t} of {len(flying)} flight states -> {a.out}; per 30 deg {torch.bincount(k, minlength=12).tolist()}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
