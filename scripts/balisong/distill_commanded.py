"""One policy for all the tricks, told which one to do: the per-trick experts teach it in the simulator (DAgger).

The policy sees the environment observation, the commanded trick (one-hot) and a small task memory (turn since the
command). It drives random trick sequences (trick_sequences.py) itself, more and more as training goes on, and is
regressed onto what the commanded trick's expert would do in every state it reaches.

    MUJOCO_GL=egl python -m scripts.balisong.distill_commanded --run_dir runs/commanded/dagger1
    MUJOCO_GL=egl python -m scripts.balisong.distill_commanded --eval runs/commanded/dagger1/checkpoint_latest.pt
"""

import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import EXPERTS, TRICKS, Score, Teachers, TrickSequences, show

MEMORY_DIM = 7  # commanded roll (3: how far, done yet, needed), rollover turn (4); zero where the trick does not use it
COMMANDED_DIM = OBS_DIM + len(TRICKS) + MEMORY_DIM


def commanded_obs(seq: TrickSequences) -> torch.Tensor:
    mem = torch.zeros(seq.N, MEMORY_DIM, device=seq.dev)
    for k, j in enumerate(seq.judges):
        f = j.features()
        at = 3 if f.shape[1] == 4 else 0
        on = seq.cmd == k
        mem[on, at : at + f.shape[1]] = f[on]
    return torch.cat([seq.obs, torch.nn.functional.one_hot(seq.cmd, len(TRICKS)).float(), mem], -1)


@dataclasses.dataclass
class Args:
    run_dir: str = "runs/commanded/dagger1"
    eval: str | None = None  # only score this checkpoint
    num_envs: int = 8192
    iters: int = 1500
    horizon: int = 32
    buffer: int = 8_000_000
    updates: int = 48
    batch: int = 16384
    lr: float = 1e-3
    lr_end: float = 5e-5
    teacher_iters: int = 200  # the share of worlds driven by the experts falls from 1 to 0 over these iterations
    noise: float = 0.1  # action noise on half of the worlds, so that the data covers small mistakes
    hidden: tuple[int, ...] = (1024, 512, 256)
    log_every: int = 10
    eval_every: int = 250
    eval_steps: int = 900
    device: str = "cuda:1"
    seed: int = 0


@torch.no_grad()
def evaluate(ac: ActorCritic, seq: TrickSequences, steps: int) -> dict:
    """The policy alone, without noise, on fresh sequences from the closed knife at rest."""
    everyone = torch.ones(seq.N, dtype=torch.bool, device=seq.dev)
    seq.obs = seq.env.reset(everyone)
    seq.prev[:] = len(TRICKS)
    seq.cmd = seq._draw(seq.prev)
    seq.streak[:], seq.since[:] = 0, 0
    seq.state = seq.env.knife_state()
    for j in seq.judges:
        j.reset(everyone, seq.state)
    score = Score(seq, steps - seq.limit)
    for _ in range(steps):
        score.add(seq.step(ac.act(commanded_obs(seq), True)))
    return score.result()


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    seq = TrickSequences(a.num_envs, a.device, a.seed + (1000 if a.eval else 0))
    if a.eval:
        ck = torch.load(a.eval, map_location=a.device, weights_only=False)
        ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(a.device)
        ac.load_state_dict(ck["model"])
        show(evaluate(ac, seq, a.eval_steps))
        return
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**dataclasses.asdict(a), "experts": EXPERTS}, indent=1))
    cfg = PPOConfig(hidden=a.hidden)
    ac = ActorCritic(COMMANDED_DIM, N_HAND, cfg).to(a.device)
    opt = torch.optim.Adam(ac.actor.parameters(), lr=a.lr)
    teach = Teachers(seq, EXPERTS)
    size = a.buffer // seq.N * seq.N
    X, Y = torch.zeros((size, COMMANDED_DIM), device=a.device), torch.zeros((size, N_HAND), device=a.device)
    head = filled = 0
    score, t0, rows, loss_sum = Score(seq, 10**12), time.time(), None, 0.0
    log_f = open(out / "log.csv", "w", newline="")
    noisy = (torch.arange(seq.N, device=a.device) % 2 == 0).float()[:, None]
    for it in range(a.iters):
        p_teacher = max(0.0, 1 - it / a.teacher_iters)
        for g in opt.param_groups:
            g["lr"] = a.lr_end + 0.5 * (a.lr - a.lr_end) * (1 + math.cos(math.pi * it / a.iters))
        with torch.no_grad():
            by_teacher = torch.rand(seq.N, 1, device=a.device) < p_teacher
            for _ in range(a.horizon):
                x, y = commanded_obs(seq), teach.act(seq.obs)
                X[head : head + seq.N], Y[head : head + seq.N] = x, y
                head, filled = (head + seq.N) % size, min(filled + seq.N, size)
                if it < a.teacher_iters:
                    ac.obs_norm.update(x)
                act = torch.where(by_teacher, y, ac.act(x, True)) + a.noise * noisy * torch.randn_like(y)
                o = seq.step(act)
                teach.observe(o)
                score.add(o)
        for _ in range(a.updates):
            i = torch.randint(0, filled, (a.batch,), device=a.device)
            loss = (ac.actor(ac.obs_norm(X[i])) - Y[i]).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
        last = it == a.iters - 1
        if (it + 1) % a.log_every == 0:
            r = score.result()["all"]
            row = {"iter": it + 1, "env_steps": (it + 1) * a.horizon * seq.N, "minutes": round((time.time() - t0) / 60, 1),
                   "teacher_share": round(p_teacher, 2), "mse": round(loss_sum / a.log_every / a.updates, 5), **r}
            print(row, flush=True)
            if rows is None:
                rows = csv.DictWriter(log_f, fieldnames=list(row))
                rows.writeheader()
            rows.writerow(row)
            log_f.flush()
            score, loss_sum = Score(seq, 10**12), 0.0
        if (it + 1) % a.eval_every == 0 or last:
            torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(cfg), "task": "commanded", "tricks": TRICKS,
                        "env_steps": (it + 1) * a.horizon * seq.N, "obs_dim": COMMANDED_DIM}, out / "checkpoint_latest.pt")
            r = evaluate(ac, seq, a.eval_steps)
            (out / f"eval_{it + 1:05d}.json").write_text(json.dumps(r, indent=1))
            print(f"== the policy alone after {it + 1} iterations")
            show(r)
            with torch.no_grad():  # the experts' task memory has to follow the evaluation's worlds
                for e in teach.ex:
                    e.reset(None, seq.env.knife_state())
                seq.since[:], seq.streak[:] = 0, 0
                for j in seq.judges:
                    j.reset(None, seq.env.knife_state())
            score = Score(seq, 10**12)
    log_f.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
