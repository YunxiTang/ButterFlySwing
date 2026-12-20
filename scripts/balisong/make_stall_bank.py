"""Initial-state bank of stall states: where an expert ends a full episode neither succeeding nor dropping.

Rolls the expert out (sampled actions) in synchronised rounds of one episode from its task's reset, with the
reset mixture overridable (default: air starts only), and keeps the end state of every episode that never
reached success and never dropped the knife, with the actuator targets in effect there. For the open
expert from air starts these are mostly a knife caught nearly open with a finger or the palm between the
handles (one handle ~160 deg, the other stuck at ~120 deg). Fine-tune from them with train_ppo.py
--start_bank.

    python -m scripts.balisong.make_stall_bank --checkpoint runs/balisong_ppo/ft/open/checkpoint_latest.pt \\
        --out datasets/balisong_starts/open_air_stalls.pt \\
        --mix_bank datasets/balisong_starts/close_expert_closed.pt --mix_out datasets/balisong_starts/open_air_stalls_mixed.pt

--mix_bank / --mix_frac also write a combined bank (e.g. half stall states, half close-expert end states),
so one --start_bank file keeps both curricula.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.train_ppo import ActorCritic, PPOConfig


@dataclasses.dataclass
class Args:
    checkpoint: str = "runs/balisong_ppo/ft/open/checkpoint_latest.pt"
    out: str = "datasets/balisong_starts/open_air_stalls.pt"
    p_rest_closed: float = 0.0  # start mixture of the rollouts (overrides the task's)
    p_rest_open: float = 0.0
    p_air: float = 1.0
    num_envs: int = 8192
    size: int = 65536
    max_rounds: int = 60
    mix_bank: str | None = None  # optional: also write a bank mixing these states with this one
    mix_frac: float = 0.5  # fraction of the mixed bank taken from --mix_bank
    mix_out: str | None = None
    device: str = "cuda:0"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    task = TASKS[ck["task"]]
    rc = dataclasses.replace(task.reset, p_rest_closed=a.p_rest_closed, p_rest_open=a.p_rest_open, p_air=a.p_air,
                             state_bank_size=a.num_envs)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=a.num_envs, device=a.device, seed=a.seed, reset=rc))
    env.reward_fn = rf = make_reward_fn(task)
    ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    ac.to(env.device).eval()

    dev, N, T, nq = env.device, env.num_envs, env.cfg.episode_steps, env.mj_model.nq
    qs, vs, acts, hs = [], [], [], []
    n = episodes = n_succ = n_drop = 0
    for rnd in range(a.max_rounds):
        if rnd:
            env.build_state_bank(N)  # fresh start states every round
        obs = rf.policy_obs(env.reset())
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        succ, drop = ~alive, ~alive
        for t in range(T):
            act = ac.act(obs, deterministic=False)
            obs, term, trunc, info = env.step(act)
            obs = rf.policy_obs(obs)
            s = info["state"]
            succ |= task.success(s) & alive
            drop |= info["dropped"] & alive
            alive &= ~term
        stall = alive & ~succ  # survived all T steps (truncated, not terminated) without success
        phys = info["final_physics"][stall]  # state at the last step, before the auto-reset
        qs.append(phys[:, :nq].clone()), vs.append(phys[:, nq:].clone())
        acts.append(env.action_to_ctrl(act)[stall].clone()), hs.append(s["hinge"][stall].clone())
        n += int(stall.sum()); episodes += N; n_succ += int(succ.sum()); n_drop += int(drop.sum())
        print(f"round {rnd + 1}: {episodes} episodes | success {n_succ / episodes:.1%} drop {n_drop / episodes:.1%} "
              f"stall {n / episodes:.1%} | {n} stall states", flush=True)
        if n >= a.size:
            break

    q, v, act, h = torch.cat(qs), torch.cat(vs), torch.cat(acts), torch.cat(hs)
    keep = torch.randperm(len(q), device=dev)[: a.size]
    q, v, act, h = q[keep], v[keep], act[keep], h[keep]
    qd = lambda x: [round(math.degrees(y)) for y in torch.quantile(x, torch.tensor([.1, .5, .9], device=dev)).tolist()]
    print(f"{len(q)} stall states; hinge deg less-open p10/50/90 {qd(h.min(-1).values)}, more-open {qd(h.max(-1).values)}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": q.cpu(), "qvel": v.cpu(), "act": act.cpu(), "source": a.checkpoint,
                "reset": (a.p_rest_closed, a.p_rest_open, a.p_air)}, out)
    print(f"saved {out}", flush=True)

    if a.mix_bank:
        other = torch.load(a.mix_bank, map_location="cpu")
        n_other = int(round(a.mix_frac * a.size))
        j = torch.randperm(len(other["qpos"]))[:n_other]
        i = torch.randperm(len(q))[: a.size - n_other]
        mixed = {key: torch.cat([other[key][j], x.cpu()[i]]) for key, x in (("qpos", q), ("qvel", v), ("act", act))}
        mixed["stall"] = torch.cat([torch.zeros(len(j), dtype=torch.bool), torch.ones(len(i), dtype=torch.bool)])
        mixed["source"] = f"{a.mix_bank} + {out}"
        torch.save(mixed, a.mix_out)
        print(f"saved {a.mix_out} ({len(j)} from {a.mix_bank}, {len(i)} stall states)", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
