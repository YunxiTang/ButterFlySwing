"""Getting out of the chaplin: catch the knife that spins on the index finger, then go on with other tricks.

The catch expert (task catch_open of train_ppo.py) starts from recorded spins and ends with an open knife in the hand. Its
grips differ from those the other tricks end in, so the five-trick policy also practises from them (ppo_commanded.py
--caught). There is a task catch_close too, but the next trick failed after a quarter of its catches.

    python -m scripts.balisong.chaplin_exit --mode spins  --out runs/chaplin_exit/spins.pt               # spins of the six-trick policy
    python -m scripts.balisong.chaplin_exit --mode caught --out runs/chaplin_exit/caught.pt              # grips after the catch
    python -m scripts.balisong.chaplin_exit --mode grips --spins runs/chaplin_exit/caught.pt             # which grips the next trick fails from
    python -m scripts.balisong.chaplin_exit --mode test                                                  # spin, catch, two tricks
"""

import dataclasses
import json
from pathlib import Path
from typing import Literal

import torch
import tyro

from metamotivo.envs.balisong.tasks import close_success, open_success
from scripts.balisong.chain_experts import CappedExpert, Expert
from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.distill_six import ChaplinWorlds, ExitWorlds, five_obs, load_policy
from scripts.balisong.trick_sequences import TRICKS, TrickSequences

FOLLOW = {"close": (("open", "close"), ("open_rev", "close_rev")),
          "open": (("close", "open"), ("close_rev", "open_rev"), ("rollover", "close"))}


@dataclasses.dataclass
class Args:
    mode: Literal["spins", "caught", "grips", "test"] = "test"
    six: str = "checkpoints/balisong/six_tricks/six_tricks.pt"
    five: str = "checkpoints/balisong/chaplin_exit/five_after_gentle.pt"
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup_gentle.pt"
    by_experts: bool = False  # spins: those of the experts in `pickup` instead, for a policy that has not learned them yet
    by_six: bool = False  # caught: the six-trick policy catches the knife, commanded either opening, instead of the catch expert
    catch_open: str | None = "checkpoints/balisong/chaplin_exit/catch_open_gentle.pt"
    catch_close: str | None = None
    catch_cap: float = 0.8  # share of the arm's limits that the catch expert was trained to stay within; 0: no cap
    catch_lead: float = 0.03  # env.arm_lead of that training
    spins: str = "runs/chaplin_exit/spins.pt"  # starts for the other two modes; test with other ones (--seed) than those trained on
    out: str = "runs/chaplin_exit/test.json"
    num_envs: int = 2048
    hold: int = 100  # caught: the grip is recorded up to this many steps after the catch
    seed: int = 77
    device: str = "cuda:0"


def record_spins(a: Args) -> None:
    """States of the six-trick policy's chaplins, from 0.3 s after the finger got into the V."""
    e, six, rows = ChaplinWorlds(a.pickup, a.num_envs, a.device, a.seed, 10**9), load_policy(a.six, a.device), []
    for _ in range(520):
        _, done, _ = e.step(e.label() if a.by_experts else six.act(e.six_obs(), True))
        e.restart(done)
        w = e.mode & (e.age > 30) & (torch.rand(a.num_envs, device=e.dev) < 0.02)
        rows.append([x[w].clone() for x in (e.env.qpos, e.env.qvel, e.env.ctrl)])
    q, v, u = (torch.cat(x) for x in zip(*rows))
    ok = torch.isfinite(q).all(-1) & torch.isfinite(v).all(-1)
    torch.save({"qpos": q[ok].cpu(), "qvel": v[ok].cpu(), "act": u[ok].cpu()}, a.out)
    print("spins:", int(ok.sum()))


def spinning_worlds(a: Args) -> TrickSequences:
    """Trick sequences that restart in a spin; the knife may be further from the palm than usual before it counts as dropped."""
    seq, b = ExitWorlds(a.num_envs, a.device, a.seed, back=0.0) if a.by_six else TrickSequences(a.num_envs, a.device, a.seed), torch.load(a.spins)
    seq.env.cfg = dataclasses.replace(seq.env.cfg, drop_below=0.2, drop_distance=0.35)
    seq.env.bank_qpos, seq.env.bank_qvel, seq.env.bank_act = (b[k].to(a.device) for k in ("qpos", "qvel", "act"))
    seq.limit = 10**9
    return seq


def record_caught(a: Args) -> None:
    seq, N, dev = spinning_worlds(a), a.num_envs, a.device
    everyone, out = torch.ones(N, dtype=torch.bool, device=dev), {k: [] for k in ("qpos", "qvel", "act", "prev")}
    seq.switch_after = 10**6
    six = load_policy(a.six, dev) if a.by_six else None
    for end, good in (("open", open_success), ("close", close_success)):
        if getattr(a, f"catch_{end}") is None:
            continue
        path, n = getattr(a, f"catch_{end}"), 0
        if not a.by_six:
            ex = CappedExpert(path, seq.env, a.catch_cap, a.catch_lead) if a.catch_cap else Expert(path, dev)
        for _ in range(5):
            seq.restart(everyone)
            if not a.by_six:
                ex.reset(None, seq.state)
            streak, dead, taken = torch.zeros(N, device=dev), ~everyone, ~everyone
            when = 10 + torch.randint(0, a.hold + 1, (N,), device=dev) * (torch.rand(N, device=dev) < 0.5)
            for _ in range(400):
                o = seq.step(six.act(five_obs(seq), True) if a.by_six else ex.act(seq.obs, True).clamp(-1, 1))
                dead |= o["dropped"]
                streak = (streak + 1) * good(o["state"])
                w = (streak >= when) & ~dead & ~taken
                taken |= w
                for k, x in zip(("qpos", "qvel", "act"), (seq.env.qpos, seq.env.qvel, seq.env.ctrl)):
                    out[k].append(x[w].cpu())
                out["prev"].append(seq.cmd[w].cpu() if a.by_six else torch.full((int(w.sum()),), TRICKS.index(end)))
            n += int(taken.sum())
        print(f"caught {end}: {n} of {5 * N}", flush=True)
    torch.save({k: torch.cat(v) for k, v in out.items()}, a.out)


def test_grips(a: Args) -> dict:
    """Every trick that can follow, from every grip of the bank `spins`: which grips does the policy fail from?"""
    b = {k: v.to(a.device) for k, v in torch.load(a.spins).items()}
    N, dev, r = len(b["prev"]), a.device, {"prev": b["prev"].cpu()}
    seq, five = TrickSequences(N, dev, a.seed), load_policy(a.five, dev)
    everyone = torch.ones(N, dtype=torch.bool, device=dev)
    for k in ("close", "close_rev", "rollover"):
        seq.start_from(everyone, b)
        seq.obs = seq.env.reset_to(everyone, b["qpos"], b["qvel"], b["act"])  # in the bank's order
        seq.prev[:], seq.cmd[:], seq.state = b["prev"], TRICKS.index(k), seq.env.knife_state()
        for j in seq.judges:
            j.reset(None, seq.state)
        seq.limit, first = 300, torch.zeros(N, dtype=torch.long, device=dev)  # 1 done, 2 dropped, 3 stuck
        for _ in range(seq.limit):
            o = seq.step(five.act(commanded_obs(seq), True))
            first = torch.where((first == 0) & o["new"], torch.where(o["success"], 1, torch.where(o["dropped"], 2, 3)), first)
        r[k] = first.cpu()
        print(k, {n: round(100 * (first == i).float().mean().item(), 2) for i, n in ((1, "done"), (2, "dropped"), (3, "stuck"))}, flush=True)
    bad = torch.stack([r[k] != 1 for k in ("close", "close_rev", "rollover")]).sum(0)
    print("grips by number of tricks that fail:", [round(100 * (bad == i).float().mean().item(), 2) for i in range(4)], flush=True)
    torch.save(r, a.out)


def test(a: Args) -> dict:
    """Spin -> catch -> two more tricks, each commanded once the one before has succeeded for 10 steps."""
    seq, five, N, dev, r = spinning_worlds(a), load_policy(a.five, a.device), a.num_envs, a.device, {}
    everyone, i = torch.ones(N, dtype=torch.bool, device=dev), torch.arange(N, device=dev)
    for end, good in (("open", open_success), ("close", close_success)):
        if getattr(a, f"catch_{end}") is None:
            continue
        path = getattr(a, f"catch_{end}")
        ex = CappedExpert(path, seq.env, a.catch_cap, a.catch_lead) if a.catch_cap else Expert(path, dev)
        for nxt in FOLLOW[end]:
            seq.restart(everyone)
            ex.reset(None, seq.state)
            plan = torch.tensor([TRICKS.index(k) for k in (*nxt, nxt[-1])], device=dev)
            stage, dead, at = torch.zeros(N, dtype=torch.long, device=dev), ~everyone, torch.zeros(4, N, device=dev)
            streak, steps, cut, edge, over = (torch.zeros(N, device=dev) for _ in range(5))
            for t in range(1000):
                c = stage == 0
                act = torch.where(c[:, None], ex.act(seq.obs, True).clamp(-1, 1), five.act(commanded_obs(seq), True))
                seq.switch_after = torch.where(c, 10**6, 10)
                o = seq.step(act)
                on = c & ~dead
                steps, cut, over = steps + on, cut + (o["cut"] & on), over + ((o["wrist"] > 1).any(-1) & on)
                edge += (o["state"]["edge_contact"] > 0) & on
                dead |= o["dropped"] & (stage < 3)
                streak = (streak + 1) * (good(o["state"]) & c & ~dead)
                won = torch.where(c, streak >= 10, o["success"] & (stage < 3)) & ~dead
                at[stage, i] += won * (t + 1)
                stage += won
                seq.cmd = plan[(stage - 1).clamp(0, 2)]
                got = won & (stage == 1)
                if got.any():
                    seq.state = seq.env.knife_state()  # (step() only refreshes it when a command ends)
                    for j in seq.judges:
                        j.reset(got, seq.state)
                    seq.streak[got], seq.since[got] = 0, 0
            share, m = (lambda x: round(100 * x.float().mean().item(), 1)), stage >= 1  # noqa: E731
            r[f"spin -> catch_{end} -> {' -> '.join(nxt)}"] = {
                "caught": share(m), "then_1": share(stage >= 2), "then_2": share(stage >= 3), "dropped": share(dead),
                "catch_median_s": round(at[0][m].median().item() / 100, 2), "catches_with_edge_contact": share(edge > 0), "blade_steps_catch": round(100 * (cut.sum() / steps.sum()).item(), 1),
                "wrist_over_steps_catch": round(100 * (over.sum() / steps.sum()).item(), 1)}
            print(list(r)[-1], list(r.values())[-1], flush=True)
    return r


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "spins":
        record_spins(a)
    elif a.mode == "caught":
        record_caught(a)
    elif a.mode == "grips":
        test_grips(a)
    else:
        Path(a.out).write_text(json.dumps(test(a), indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
