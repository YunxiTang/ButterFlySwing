"""Where does each trick leave the knife and the hand, and from where does the next trick work?

Every policy ("giver") plays random sequences, and the states in which its tricks are complete are recorded. Every policy
("receiver") then tries each trick that can follow from each of these states. So one sees how the ends of a trick and the
suitable starts of the next one lie to each other, and whether training on handovers changed the ends or the starts.
`experts` stands for the five single-trick experts, each used for its own trick.

    python -m scripts.balisong.handover_maps --out runs/handover/maps_1.pt --policies experts \\
        imitation=runs/commanded/dagger1/checkpoint_250.pt usual=runs/handover/single_1/checkpoint_latest.pt \\
        recorded=runs/handover/previous_1/checkpoint_latest.pt sequences=runs/handover/sequences_1/checkpoint_latest.pt
"""

import dataclasses
import json
from pathlib import Path

import torch
import tyro

from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.handover_test import load
from scripts.balisong.trick_sequences import EXPERTS, REST, TRICKS, Teachers, TrickSequences


@dataclasses.dataclass
class Args:
    policies: tuple[str, ...]  # name=checkpoint, or experts
    out: str = "runs/handover/maps.pt"
    receivers: tuple[str, ...] = ()  # names; default: all
    per_trick: int = 400  # states per giver and finished trick
    num_envs: int = 8192
    steps: int = 500  # of the sequences in which the ends are recorded
    device: str = "cuda:0"
    seed: int = 41


class Player:
    def __init__(self, spec: str, seq: TrickSequences):
        self.name, _, path = spec.partition("=")
        self.seq, self.ac, self.experts = seq, load(path, seq.dev) if path else None, None if path else Teachers(seq, EXPERTS)

    def act(self) -> torch.Tensor:
        return self.ac.act(commanded_obs(self.seq), True) if self.ac else self.experts.act(self.seq.obs)

    def observe(self, out: dict) -> None:
        if self.experts:
            self.experts.observe(out)

    def begin(self) -> None:
        """After the worlds were set to new states."""
        for e in self.experts.ex if self.experts else []:
            e.reset(None, self.seq.env.knife_state())


def knife(seq: TrickSequences) -> dict[str, torch.Tensor]:
    s = seq.env.knife_state()
    return {"pos": s["pos"], "rot": s["rot"].flatten(1), "hinge": s["hinge"]}


@torch.no_grad()
def ends(p: Player, seq: TrickSequences, a: Args) -> dict[str, torch.Tensor]:
    """States in which a trick has just been completed, up to `per_trick` for each trick, as drawn by the policy's own sequences."""
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    p.begin()
    rows = []
    for _ in range(a.steps):
        o = seq.step(p.act())
        w = o["success"]
        if w.any():  # the state goes on after a success: the environment still holds it
            e = seq.env
            rows.append({k: v[w].cpu() for k, v in {"qpos": e.qpos, "qvel": e.qvel, "act": e.ctrl, "prev": o["cmd"], "before": o["prev"], **knife(seq)}.items()})
        p.observe(o)
    b = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    i = torch.randperm(len(b["prev"]))
    i = torch.cat([i[b["prev"][i] == k][: a.per_trick] for k in range(REST)])
    return {k: v[i] for k, v in b.items()}


@torch.no_grad()
def tries(p: Player, seq: TrickSequences, b: dict[str, torch.Tensor], cmd: torch.Tensor) -> torch.Tensor:
    """1 if the trick cmd[i] succeeds from state i, else 0."""
    out = []
    for at in range(0, len(cmd), seq.N):
        n = min(seq.N, len(cmd) - at)
        j = torch.arange(at, at + seq.N) % len(cmd)  # the last batch is filled up
        seq.obs = seq.env.reset_to(torch.ones(seq.N, dtype=torch.bool, device=seq.dev), *(b[k][j].to(seq.dev) for k in ("qpos", "qvel", "act")))
        seq.prev[:], seq.cmd[:] = b["prev"][j].to(seq.dev), cmd[j].to(seq.dev)
        seq.streak[:], seq.since[:], seq.wrong[:] = 0, 0, 0
        seq.state = seq.env.knife_state()
        for k in seq.judges:
            k.reset(None, seq.state)
        p.begin()
        first = torch.zeros(seq.N, device=seq.dev)  # 1 done, 2 not
        for t in range(seq.limit):
            o = seq.step(p.act())
            p.observe(o)
            first = torch.where((first == 0) & o["new"], torch.where(o["success"], 1.0, 2.0), first)
            if t % 20 == 19 and (first > 0).all():
                break
        out.append((first[:n] == 1).cpu())
    return torch.cat(out)


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    seq = TrickSequences(a.num_envs, a.device, a.seed)
    seq.stop_wrong = True  # as in the comparison of practice
    players = [Player(s, seq) for s in a.policies]
    names = [p.name for p in players]
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    rest = {k: v[:2000].cpu() for k, v in {"qpos": seq.env.qpos, **knife(seq)}.items()}
    banks = []
    for g, p in enumerate(players):
        b = ends(p, seq, a)
        b["giver"] = torch.full_like(b["prev"], g)
        banks.append(b)
        print("ends", p.name, dict(zip(TRICKS, torch.bincount(b["prev"], minlength=REST).tolist())), flush=True)
    b = {k: torch.cat([x[k] for x in banks]) for k in banks[0]}
    allowed = seq.allowed.cpu()
    pairs = [(i, k) for i in range(len(b["prev"])) for k in range(REST) if allowed[b["prev"][i], k] > 0]
    state, cmd = (torch.tensor(x) for x in zip(*pairs))
    starts = {k: b[k][state] for k in ("qpos", "qvel", "act", "prev")}
    ok = {}
    for p in players:
        if a.receivers and p.name not in a.receivers:
            continue
        ok[p.name] = tries(p, seq, starts, cmd)
        by = {g: round(100 * ok[p.name][b["giver"][state] == i].float().mean().item(), 1) for i, g in enumerate(names)}
        print("receiver", p.name, "success from the ends of", json.dumps(by), flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"givers": names, "tricks": TRICKS, "ends": b, "rest": rest, "state": state, "cmd": cmd, "ok": ok}, a.out)
    print("done", len(cmd), "starts", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
