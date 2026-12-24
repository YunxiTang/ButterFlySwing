"""Copy a swing-up expert that only moves hand and index finger into a policy that can move all fingers.

The expert was trained with the other fingers standing still and reacts to differences of 1e-4 rad in their readings, so it
fails as soon as they have moved. Here a new network imitates it (DAgger: the network acts more and more itself, the expert
says what it would have done) from hanging starts, with the other fingers tucked but their readings replaced by random
ones. The result is what train_chaplin.py --grips starts from.

    systemd-run --user --scope -p MemoryMax=24G --quiet .venv/bin/python -m scripts.balisong.distill_chaplin
"""

import dataclasses
import json
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.warp_env import OBS_DIM
from scripts.balisong.train_chaplin import ACT, FREE, ChaplinEnv, evaluate, load_policy
from scripts.balisong.train_chaplin import Args as TrainArgs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig


@dataclasses.dataclass
class Args:
    teacher: str = "runs/chaplin_entry3/best_free.pt"
    controller: str = "checkpoints/balisong/chaplin/controller.pt"
    grips: str = "runs/chaplin_grips/releases.pt"
    out: str = "runs/chaplin_distill/student.pt"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    num_envs: int = 4096
    steps: int = 8000  # control steps in every world
    teacher_until: float = 0.3  # share of the steps over which the expert's part of the acting goes from 1 to 0
    epoch_steps: int = 16
    lr: float = 5e-4
    seed: int = 0


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    e = ChaplinEnv(TrainArgs(num_envs=a.num_envs, seed=a.seed, sharpa_root=a.sharpa_root, controller=a.controller, combos=(0,), entry=True, settle=0.8,
                             grace=2.2, hinge_start=FREE, grips=a.grips))
    dev, n, D = e.dev, len(ACT), OBS_DIM + 11 + len(e.names)
    ck = torch.load(a.teacher, map_location=dev, weights_only=False)
    cfg = PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])})
    teacher = ActorCritic(ck["obs_dim"], n, cfg).to(dev)
    teacher.load_state_dict(ck["model"])
    student = ActorCritic(D, len(e.names), cfg).to(dev)
    load_policy(student, ck["model"], e)
    act = torch.tensor([i for m, i in e.sim.act.items() if i >= 6 and not m.startswith("index")], device=dev)
    qpos = e.env.act_qposadr[act]
    fingers = torch.cat([qpos, 28 + qpos, OBS_DIM - 28 + act, torch.arange(D - len(e.names) + n, D, device=dev)])

    def scramble(o: torch.Tensor) -> torch.Tensor:
        o = o.clone()
        o[:, fingers] = student.obs_norm.mean[fingers] + student.obs_norm.var[fingers].sqrt() * torch.randn((len(o), len(fingers)), device=dev)
        return o

    report = lambda tag, r: print(tag, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k != "turns_by_side"}), flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    e.testing = True  # hanging starts only, no grips
    e.reset(torch.ones(e.N, dtype=torch.bool, device=dev))
    obs, buf, t0 = e.obs(), [], time.time()
    for t in range(a.steps):
        with torch.no_grad():
            tn = teacher.obs_norm(obs[:, : ck["obs_dim"]])  # same order: observation, features, then the actions both have
            want, value = teacher.dist(tn).mean.clamp(-1, 1), teacher.value(tn)
            seen = scramble(obs)
            mine = student.act(seen)[:, :n]
            lead = torch.rand((e.N, 1), device=dev) < 1 - t / (a.teacher_until * a.steps)
            action = torch.zeros((e.N, len(e.names)), device=dev)
            action[:, :n] = torch.where(lead, want, mine)
            buf.append((seen, want, value))
            _, term, trunc, _ = e.step(action)
            e.reset(term | trunc)
            obs = e.obs()
        if len(buf) == a.epoch_steps:
            seen, want, value = (torch.cat(x) for x in zip(*buf))
            buf = []
            for i in torch.randperm(len(seen), device=dev).chunk(8):
                on = student.obs_norm(seen[i])
                mean = student.dist(on).mean
                fit = (mean[:, :n] - want[i]).pow(2).mean()
                loss = fit + mean[:, n:].pow(2).mean() + 0.01 * (student.value(on) - value[i]).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
            for g in opt.param_groups:
                g["lr"] = a.lr * (1 - 0.9 * t / a.steps)
        if (t + 1) % 1000 == 0:
            print(f"step {t + 1}: action error {fit.item() ** 0.5:.3f}, {time.time() - t0:.0f}s", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.state_dict(), "ppo": ck["ppo"], "obs_dim": D, "teacher": a.teacher}, out)
    report("STUDENT hanging start", evaluate(e, student, FREE, 600, bank=e.hang_bank))
    report("STUDENT from the grip", evaluate(e, student, FREE, 600))


if __name__ == "__main__":
    main(tyro.cli(Args))
