"""Does it matter that a skill is trained on the states which the skill before it leaves? A controlled comparison.

The same distilled policy (distill_commanded.py) trains on with the same PPO, reward and number of steps, in three ways
(ppo_commanded.py --practice): `single` starts every trick in its standard state, `previous` in recorded grips left by every
trick that it can follow, and `sequences` practises whole random sequences.

    python -m scripts.balisong.handover_test --mode record --seed 31 --out runs/handover/grips_train.pt
    python -m scripts.balisong.handover_test --mode record --seed 32 --out runs/handover/grips_test.pt
    python -m scripts.balisong.ppo_commanded --practice single --init_from runs/commanded/dagger1/checkpoint_250.pt \\
        --total_steps 131072000 --run_dir runs/handover/single_1 --seed 1                      # and the others, more seeds
    python -m scripts.balisong.handover_test --mode test --checkpoints runs/handover/*/checkpoint_latest.pt --out runs/handover/test.json
"""

import dataclasses
import json
from pathlib import Path
from typing import Literal

import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND
from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import REST, TRICKS, Score, TrickSequences


@dataclasses.dataclass
class Args:
    mode: Literal["record", "test"] = "test"
    out: str = "runs/handover/test.json"
    checkpoints: tuple[str, ...] = ("runs/commanded/dagger1/checkpoint_250.pt",)  # record: only the first
    grips: str = "runs/handover/grips_test.pt"  # test: other ones than those trained on
    per_trick: int = 20000  # record: grips to keep per trick
    row: int = 10  # test: how many tricks in a row count as a full sequence
    num_envs: int = 8192
    steps: int = 1400
    device: str = "cuda:0"
    seed: int = 32


def load(path: str, dev) -> ActorCritic:
    ck = torch.load(path, map_location=dev, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(dev)
    ac.load_state_dict(ck["model"])
    return ac


@torch.no_grad()
def record(a: Args, seq: TrickSequences) -> None:
    """The moments in which a trick of a random sequence is complete, with a little action noise in half of the worlds."""
    ac, rows = load(a.checkpoints[0], a.device), []
    noise = 0.1 * (torch.arange(seq.N, device=seq.dev) % 2 == 0).float()[:, None]
    for _ in range(a.steps):
        act = ac.act(commanded_obs(seq), True)
        o = seq.step(act + noise * torch.randn_like(act))
        w, e = o["success"], seq.env
        if w.any():
            rows.append([t[w].cpu() for t in (e.qpos, e.qvel, e.ctrl, o["cmd"], o["prev"])])
    bank = dict(zip(("qpos", "qvel", "act", "prev", "before"), (torch.cat(t) for t in zip(*rows))))
    i = torch.randperm(len(bank["prev"]))
    std = (bank["prev"][i] == 0) & (bank["before"][i] == REST)  # the standard grip; kept apart, as `single` uses nothing else
    parts = [i[std][: a.per_trick]]
    parts += [i[(bank["prev"][i] == k) & ~std][: a.per_trick] for k in range(REST)]
    bank = {k: v[torch.cat(parts)] for k, v in bank.items()}
    torch.save(bank, a.out)
    n = torch.bincount(bank["prev"], minlength=REST).tolist()
    print("grips after", dict(zip(TRICKS, n)), "of these standard:", len(parts[0]), flush=True)


@torch.no_grad()
def alone(ac: ActorCritic, seq: TrickSequences, bank: dict, single: bool, steps: int = 700) -> dict:
    seq.practise_alone(bank, single)
    seq.start_alone(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    score = Score(seq, steps - seq.limit)
    for _ in range(steps):
        o = seq.step(ac.act(commanded_obs(seq), True))
        score.add(o)
        seq.start_alone(o["new"])
    return score.result()


@torch.no_grad()
def in_sequences(ac: ActorCritic, seq: TrickSequences, steps: int, row: int) -> tuple[dict, float]:
    """Success per pair of tricks, and the share of worlds whose first `row` commands from rest all succeed."""
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    score = Score(seq, steps - seq.limit)
    run, failed = torch.zeros(seq.N, device=seq.dev), torch.zeros(seq.N, dtype=torch.bool, device=seq.dev)
    for _ in range(steps):
        o = seq.step(ac.act(commanded_obs(seq), True))
        score.add(o)
        run += o["success"] & ~failed
        failed |= (o["dropped"] | o["late"]) & (run < row)
    return score.result(), round(100 * (run >= row).float().mean().item(), 1)


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    seq = TrickSequences(a.num_envs, a.device, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "record":
        return record(a, seq)
    seq.stop_wrong = True  # as in training
    bank = {k: v.to(a.device) for k, v in torch.load(a.grips).items()}
    res = {}
    for path in a.checkpoints:
        ac = load(path, a.device)
        r = {"single": alone(ac, seq, bank, True), "previous": alone(ac, seq, bank, False)}
        r["sequences"], r["all_in_a_row"] = in_sequences(ac, seq, a.steps, a.row)
        res[path] = r
        worst = min((v["success"], k) for k, v in r["sequences"].items() if k != "all")
        print(f"{path}: standard starts {r['single']['all']['success']}, recorded grips {r['previous']['all']['success']}, in sequences "
              f"{r['sequences']['all']['success']} (worst {worst[1]} {worst[0]}), first {a.row} all done {r['all_in_a_row']}", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
