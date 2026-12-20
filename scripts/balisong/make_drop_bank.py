"""Initial-state bank of near-drop states: where an expert is about to lose the knife.

Rolls the expert out (sampled actions, from its task's reset mixture, optionally mixed with --start_bank
states) and keeps a short history of every world. Whenever a world drops the knife, a few of the states
--k_lo .. --k_hi steps (10 ms each) before the drop are kept, with the actuator targets in effect there.
Fine-tuning the expert from these (train_ppo.py --start_bank) teaches it to recover where it now fails.

    python -m scripts.balisong.make_drop_bank --checkpoint runs/balisong_ppo/ft/open/checkpoint_latest.pt \\
        --start_bank datasets/balisong_starts/close_expert_closed.pt --out datasets/balisong_starts/open_drops.pt

--mix_bank / --mix_frac write a combined bank (e.g. half near-drop states, half close-expert end states),
so one --start_bank file keeps both curricula.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.rewards import held
from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.train_ppo import ActorCritic, PPOConfig, load_start_bank


@dataclasses.dataclass
class Args:
    checkpoint: str = "runs/balisong_ppo/ft/open/checkpoint_latest.pt"
    out: str = "datasets/balisong_starts/open_drops.pt"
    start_bank: str | None = None  # some episodes start from this bank (e.g. close-expert end states)
    start_bank_frac: float = 0.5
    num_envs: int = 16384
    steps: int = 3000  # env steps to roll out
    k_lo: int = 8  # keep states between k_lo and k_hi steps before the drop
    k_hi: int = 40
    per_drop: int = 3  # states kept per drop
    min_step: int = 5  # and at least this far into the episode (not the start state itself)
    size: int = 65536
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
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=a.num_envs, device=a.device, seed=a.seed,
                                            reset=dataclasses.replace(task.reset, state_bank_size=a.num_envs)))
    env.reward_fn = rf = make_reward_fn(task)
    if a.start_bank:
        load_start_bank(env, a.start_bank, a.start_bank_frac, a.seed)
    ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    ac.to(env.device).eval()

    dev, N, K = env.device, env.num_envs, a.k_hi + 1
    nq = env.mj_model.nq
    nphys = nq + env.mj_model.nv
    hist_phys = torch.zeros(K, N, nphys, device=dev)  # ring buffer over global step t % K
    hist_ctrl = torch.zeros(K, N, N_HAND, device=dev)
    ar = torch.arange(N, device=dev)
    qs, vs, acts, ks, held_at = [], [], [], [], []
    drops = episodes = 0
    obs = rf.policy_obs(env.reset())
    for t in range(a.steps):
        act = ac.act(obs, deterministic=False)
        ctrl = env.action_to_ctrl(act)
        step_in_episode = env.step_count + 1  # of the state this step reaches (before any reset)
        obs, term, trunc, info = env.step(act)
        obs = rf.policy_obs(obs)
        hist_phys[t % K], hist_ctrl[t % K] = info["final_physics"], ctrl
        episodes += int((term | trunc).sum())
        dropped = info["dropped"] & term
        idx = dropped.nonzero().squeeze(-1)
        drops += len(idx)
        if len(idx):
            # per drop, per_drop offsets k in [k_lo, k_hi], limited to states at least min_step into the episode
            k_max = torch.clamp(step_in_episode[idx] - a.min_step, max=a.k_hi)
            ok = k_max >= a.k_lo
            idx, k_max = idx[ok], k_max[ok]
            if len(idx):
                k = a.k_lo + (torch.rand(len(idx), a.per_drop, device=dev) * (k_max - a.k_lo + 1)[:, None]).long()
                w = idx[:, None].expand_as(k).reshape(-1)
                k = k.reshape(-1)
                slot = (t - k) % K
                phys = hist_phys[slot, w]
                qs.append(phys[:, :nq].clone()), vs.append(phys[:, nq:].clone())
                acts.append(hist_ctrl[slot, w].clone()), ks.append(k)
        if (t + 1) % 250 == 0:
            n = sum(len(q) for q in qs)
            print(f"step {t + 1}: {episodes} episodes, {drops} drops ({drops / max(1, episodes):.1%}), {n} states", flush=True)

    q, v, act, k = torch.cat(qs), torch.cat(vs), torch.cat(acts), torch.cat(ks)
    keep = torch.randperm(len(q), device=dev)[: a.size]
    q, v, act, k = q[keep], v[keep], act[keep], k[keep]
    from metamotivo.envs.balisong.rewards import knife_state_from_physics

    s = knife_state_from_physics(env.mj_model, torch.cat([q, v], -1).double().cpu().numpy())
    h = (held(s) > 0.5).float().mean().item()
    print(f"{len(q)} near-drop states, k (steps before drop) mean {k.float().mean():.1f}; held at the state: {h:.2f}; "
          f"mean hinge deg {torch.rad2deg(s['hinge'].mean(-1)).mean():.0f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": q.cpu(), "qvel": v.cpu(), "act": act.cpu(), "steps_before_drop": k.cpu(),
                "source": a.checkpoint}, out)
    print(f"saved {out}", flush=True)

    if a.mix_bank:
        other = torch.load(a.mix_bank, map_location="cpu")
        n_other = int(round(a.mix_frac * a.size))
        j = torch.randperm(len(other["qpos"]))[:n_other]
        i = torch.randperm(len(q))[: a.size - n_other]
        mixed = {key: torch.cat([other[key][j], x.cpu()[i]]) for key, x in (("qpos", q), ("qvel", v), ("act", act))}
        mixed["near_drop"] = torch.cat([torch.zeros(len(j), dtype=torch.bool), torch.ones(len(i), dtype=torch.bool)])
        mixed["source"] = f"{a.mix_bank} + {out}"
        torch.save(mixed, a.mix_out)
        print(f"saved {a.mix_out} ({len(j)} from {a.mix_bank}, {len(i)} near-drop)", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
