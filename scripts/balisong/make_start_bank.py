"""Collect initial states for a follow-up trick from the rollouts of a trained expert.

    python -m scripts.balisong.make_start_bank --checkpoint runs/balisong_ppo/open/checkpoint_latest.pt \\
        --out datasets/balisong_starts/open_expert.pt

Rolls the expert out (sampled actions, so the states are varied) and keeps states where the knife is
held, the blade is off the hand and the handles are mostly open (mean hinge >= --min_mean_hinge_deg),
i.e. where the open expert leaves off and a close / flip expert should take over. Saves qpos, qvel and
the actuator targets (act), the format of the env's initial-state bank (train_ppo.py --start_bank).

--partial_frac adds partly-closed versions of those states (a curriculum for the close expert, which
otherwise never sees a close from the fully open grip): one handle keeps its pose in the hand, the blade
(and the other handle) swing about its pivot to random hinge angles, and states where the knife ends up
inside the hand or the blade on the hand are dropped. --from_bank reuses an existing bank instead of
rolling the expert out again:

    python -m scripts.balisong.make_start_bank --from_bank datasets/balisong_starts/open_expert.pt \\
        --partial_frac 0.5 --out datasets/balisong_starts/open_expert_partclosed.pt
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import mujoco
import torch
import tyro

from metamotivo.envs.balisong.knife import BITE_HINGE, SAFE_HINGE
from metamotivo.envs.balisong.scene import KNIFE_PREFIX
from metamotivo.envs.balisong.rewards import held
from metamotivo.envs.balisong.tasks import CLOSED_ANGLE, OPEN_ANGLE, TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv, quat_mul, quat_to_mat
from scripts.balisong.train_ppo import ActorCritic, PPOConfig, load_start_bank


@dataclasses.dataclass
class Args:
    checkpoint: str = "runs/balisong_ppo/open/checkpoint_latest.pt"
    out: str = "datasets/balisong_starts/open_expert.pt"
    from_bank: str | None = None  # skip the rollouts: start from this bank's states
    num_envs: int = 16384
    steps: int = 600  # env steps to roll out (episodes restart from the expert's own reset mixture)
    min_step: int = 20  # skip the first steps of each episode (start-state families, not expert states)
    per_step: int = 512  # states kept per env step at most
    size: int = 131072
    min_mean_hinge_deg: float = 120.0
    max_hinge_deg: float = 180.0  # keep only states whose more open handle is below this (e.g. 20: closed)
    start_bank: str | None = None  # the expert's episodes start from this bank (e.g. close: open-expert states)
    partial_frac: float = 0.0  # fraction of the output bank that is partly-closed states
    deterministic: bool = False
    device: str = "cuda:0"
    seed: int = 0


@torch.no_grad()
def collect_expert_states(args: Args, env: BalisongWarpEnv):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    rf = env.reward_fn
    ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    ac.to(env.device).eval()

    nq, min_hinge, max_hinge = env.mj_model.nq, math.radians(args.min_mean_hinge_deg), math.radians(args.max_hinge_deg)
    qs, vs, acts = [], [], []
    obs = rf.policy_obs(env.reset())
    for t in range(args.steps):
        a = ac.act(obs, deterministic=args.deterministic)
        ctrl = env.action_to_ctrl(a)
        step_in_episode = env.step_count + 1  # of the state reached by this step (before any reset)
        obs, term, trunc, info = env.step(a)
        obs = rf.policy_obs(obs)
        s = info["state"]  # pre-reset state, matching final_physics
        ok = (step_in_episode >= args.min_step) & ~term & (held(s) > 0.5) & (s["blade_contact"] == 0)
        ok &= (s["hinge"].mean(-1) >= min_hinge) & (s["hinge"].max(-1).values <= max_hinge)
        idx = ok.nonzero().squeeze(-1)
        idx = idx[torch.randperm(len(idx), device=idx.device)[: args.per_step]]
        phys = info["final_physics"][idx]
        qs.append(phys[:, :nq].clone()), vs.append(phys[:, nq:].clone()), acts.append(ctrl[idx].clone())
        if (t + 1) % 100 == 0:
            print(f"step {t + 1}: {sum(len(q) for q in qs)} states", flush=True)
    q, v, act = torch.cat(qs), torch.cat(vs), torch.cat(acts)
    keep = torch.randperm(len(q), device=q.device)[: args.size]
    return q[keep], v[keep], act[keep]


@torch.no_grad()
def partly_close(env: BalisongWarpEnv, q: torch.Tensor, v: torch.Tensor, act: torch.Tensor, n: int):
    """n valid states derived from (q, v, act) with the handles swung towards closed (see module doc)."""
    m, dev, kq = env.mj_model, env.device, env.kq
    # per handle: hinge index in the knife's 2 hinge qpos, pivot position in the blade frame, axis sign
    handles = []
    for name in (BITE_HINGE, SAFE_HINGE):
        jid = m.joint(KNIFE_PREFIX + name).id
        body = m.jnt_bodyid[jid]
        pivot = torch.tensor(m.body_pos[body], dtype=torch.float32, device=dev)
        sign = float(m.jnt_axis[jid][2])
        handles.append((int(m.jnt_qposadr[jid]) - kq - 7, pivot, sign))
    assert sorted(h[0] for h in handles) == [0, 1]
    z = torch.tensor([0.0, 0.0, 1.0], device=dev)

    def rz(angle):  # quaternion of a rotation about the blade-frame z axis
        return torch.cat([torch.cos(angle / 2)[:, None], z * torch.sin(angle / 2)[:, None]], -1)

    out_q, out_v, out_a, total, tries = [], [], [], 0, 0
    N = env.num_envs
    while total < n:
        j = torch.randint(0, len(q), (N,), device=dev)
        qb, vb, ab = q[j].clone(), v[j].clone(), act[j].clone()
        p_blade, q_blade = qb[:, kq : kq + 3], qb[:, kq + 3 : kq + 7]
        hinge = qb[:, kq + 7 : kq + 9]
        new_hinge = math.pi * torch.rand(N, 2, device=dev)  # both handles anywhere from closed to open
        held_idx = torch.randint(0, 2, (N,), device=dev)  # handle that keeps its pose in the hand
        new_q_blade, new_p_blade = q_blade.clone(), p_blade.clone()
        for h, (hi, pivot, sign) in enumerate(handles):
            sel = held_idx == h
            # handle orientation = blade orientation * Rz(sign * hinge); keep it, change the hinge
            q_handle = quat_mul(q_blade, rz(sign * hinge[:, hi]))
            qn = quat_mul(q_handle, rz(-sign * new_hinge[:, hi]))
            # the held handle's pivot stays put in the world
            P = p_blade + (quat_to_mat(q_blade) @ pivot)
            pn = P - (quat_to_mat(qn) @ pivot)
            new_q_blade[sel], new_p_blade[sel] = qn[sel], pn[sel]
        qb[:, kq : kq + 3], qb[:, kq + 3 : kq + 7], qb[:, kq + 7 : kq + 9] = new_p_blade, new_q_blade, new_hinge
        vb[:, env.kv :] = 0  # knife starts at rest relative to the world
        env.qpos[:], env.qvel[:] = qb, vb
        env._forward_position()
        pos = env.knife_in_palm()[0]
        ok = ~env._penetrating_worlds() & (env.blade_contacts() == 0) & (held({"pos": pos}) > 0.5)
        ok &= ~(new_hinge < CLOSED_ANGLE).all(-1)  # not already closed
        out_q.append(qb[ok]), out_v.append(vb[ok]), out_a.append(ab[ok])
        total += int(ok.sum())
        tries += N
    print(f"partly-closed states: acceptance {total / tries:.2f}")
    return torch.cat(out_q)[:n], torch.cat(out_v)[:n], torch.cat(out_a)[:n]


def describe(name: str, q: torch.Tensor, v: torch.Tensor) -> None:
    hinge = q[:, N_HAND + 7 : N_HAND + 9]
    both_open = (hinge > OPEN_ANGLE).all(-1).float().mean().item()
    lo = torch.rad2deg(hinge.min(-1).values)
    hi = torch.rad2deg(hinge.max(-1).values)
    print(f"{name}: {len(q)} states; both handles open (>160 deg): {both_open:.2f}; "
          f"min-hinge deg p10/50/90 {torch.quantile(lo, torch.tensor([.1, .5, .9], device=lo.device)).round().tolist()}; "
          f"max-hinge {torch.quantile(hi, torch.tensor([.1, .5, .9], device=hi.device)).round().tolist()}; "
          f"mean |knife vel| {v[:, N_HAND : N_HAND + 3].norm(dim=-1).mean().item():.2f} m/s")


@torch.no_grad()
def main(args: Args) -> None:
    task = TASKS["open"] if args.from_bank else TASKS[torch.load(args.checkpoint, map_location="cpu", weights_only=False)["task"]]
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=args.num_envs, device=args.device, seed=args.seed,
                                            reset=dataclasses.replace(task.reset, state_bank_size=args.num_envs)))
    env.reward_fn = make_reward_fn(task)
    torch.manual_seed(args.seed)
    if args.start_bank:
        load_start_bank(env, args.start_bank, 1.0, args.seed)

    if args.from_bank:
        bank = torch.load(args.from_bank, map_location=env.device)
        q, v, act, source = bank["qpos"], bank["qvel"], bank["act"], bank.get("source", args.from_bank)
    else:
        q, v, act = collect_expert_states(args, env)
        source = args.checkpoint
    describe("expert states", q, v)

    partial = torch.zeros(len(q), dtype=torch.bool, device=q.device)
    if args.partial_frac > 0:
        n_part = int(round(args.partial_frac * args.size))
        keep = torch.randperm(len(q), device=q.device)[: args.size - n_part]
        pq, pv, pa = partly_close(env, q, v, act, n_part)
        describe("partly-closed states", pq, pv)
        q, v, act = torch.cat([q[keep], pq]), torch.cat([v[keep], pv]), torch.cat([act[keep], pa])
        partial = torch.cat([torch.zeros(len(keep), dtype=torch.bool, device=q.device),
                             torch.ones(len(pq), dtype=torch.bool, device=q.device)])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"qpos": q.cpu(), "qvel": v.cpu(), "act": act.cpu(), "partial": partial.cpu(), "source": source}, out)
    print(f"saved {out} ({len(q)} states, {int(partial.sum())} partly closed)")


if __name__ == "__main__":
    main(tyro.cli(Args))
