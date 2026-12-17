"""Dataset C: rollouts of the per-trick PPO experts with per-episode action noise (MuJoCo Warp, GPU).

Each episode is driven in one of three modes (file names carry the mode):
  open   the open expert, from the open task's start states (closed knife on the palm / mid-air)
  close  the close expert, from open-expert states and partly-closed versions of them (--close_bank)
  chain  open expert from the open task's start states; whenever the active expert's success has held for
         --switch_after steps, hand over to the other one (open -> close -> open ...): flip-like data
Actions are the expert's mean plus its own exploration noise scaled per episode by U(noise_lo, noise_hi),
so the data covers near-optimal behaviour as well as perturbed attempts and their failures.

    python -m scripts.balisong.generate_dataset_c --out_dir datasets/balisong_c/buffer --num_transitions 5_000_000

Same layout as dataset B (one .npz per episode, see recorder.py); meta.json records the experts.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.recorder import EpisodeRecorder
from metamotivo.envs.balisong.tasks import TASKS
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, OBS_LAYOUT, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.train_ppo import ActorCritic, PPOConfig

MODES = ["open", "close", "chain"]


@dataclasses.dataclass
class Args:
    out_dir: str = "datasets/balisong_c/buffer"
    num_transitions: int = 5_000_000
    open_checkpoint: str = "runs/balisong_ppo/open/checkpoint_latest.pt"
    close_checkpoint: str = "runs/balisong_ppo/close/checkpoint_latest.pt"
    close_bank: str = "datasets/balisong_starts/open_expert_partclosed.pt"
    mode_probs: tuple[float, float, float] = (0.3, 0.3, 0.4)  # open, close, chain
    noise_lo: float = 0.0  # per-episode scale of the expert's own action std
    noise_hi: float = 1.5
    switch_after: int = 10  # chain: steps of continuous success before handing over (0.1 s)
    num_envs: int = 16384
    episode_steps: int = 400  # 4 s: room for open -> close -> open in chain mode
    device: str = "cuda:0"
    seed: int = 0


def load_expert(path: str, device) -> tuple[ActorCritic, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    obs_dim = ck.get("obs_dim", OBS_DIM)
    assert obs_dim == OBS_DIM, f"{path}: expert needs task-memory inputs ({obs_dim} > {OBS_DIM}), not supported here"
    ac = ActorCritic(obs_dim, N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    return ac.to(device).eval(), ck


@torch.no_grad()
def main(args: Args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # snapshot the experts next to the data (the close expert may still be training)
    expert_dir = out.parent / "experts"
    expert_dir.mkdir(exist_ok=True)
    shutil.copy(args.open_checkpoint, expert_dir / "open.pt")
    shutil.copy(args.close_checkpoint, expert_dir / "close.pt")

    cfg = BalisongEnvConfig(num_envs=args.num_envs, device=args.device, seed=args.seed,
                            episode_steps=args.episode_steps, reset=TASKS["open"].reset)
    env = BalisongWarpEnv(cfg)
    dev, N = env.device, env.num_envs
    env.reward_fn = lambda s, a: torch.zeros(len(a), device=dev)  # only to get info["state"] for success checks
    experts = [load_expert(str(expert_dir / "open.pt"), dev), load_expert(str(expert_dir / "close.pt"), dev)]
    success = [TASKS["open"].success, TASKS["close"].success]
    bank = torch.load(args.close_bank, map_location=dev)
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    rec = EpisodeRecorder(N, OBS_DIM, N_HAND, env.mj_model.nq + env.mj_model.nv, args.episode_steps, out, dev, tags=MODES)
    mode_p = torch.tensor(args.mode_probs, device=dev)
    mode = torch.zeros(N, dtype=torch.long, device=dev)
    skill = torch.zeros(N, dtype=torch.long, device=dev)  # 0 open expert, 1 close expert
    streak = torch.zeros(N, device=dev)
    noise = torch.zeros(N, 1, device=dev)
    switches = torch.zeros(N, device=dev)
    stats = {m: {"episodes": 0, "success": 0, "switches": 0, "dropped": 0} for m in MODES}
    ever_success = torch.zeros(N, dtype=torch.bool, device=dev)

    def new_episodes(mask: torch.Tensor) -> torch.Tensor:
        """Draw mode / noise for the worlds in mask; move close-mode worlds to close start states."""
        n = int(mask.sum())
        m = torch.multinomial(mode_p, n, replacement=True, generator=gen)
        mode[mask] = m
        skill[mask] = (m == 1).long()
        streak[mask], switches[mask], ever_success[mask] = 0, 0, False
        noise[mask] = args.noise_lo + (args.noise_hi - args.noise_lo) * torch.rand(n, 1, device=dev, generator=gen)
        close = mask.clone()
        close[mask] = m == 1
        if close.any():
            j = torch.randint(0, len(bank["qpos"]), (int(close.sum()),), device=dev, generator=gen)
            env.reset_to(close, bank["qpos"][j], bank["qvel"][j], bank["act"][j])
        return env.observe()

    meta = {
        "obs_layout": OBS_LAYOUT,
        "action": "28 actuator targets in [-1, 1]: 6 float-base (x, y, z, roll, pitch, yaw) then 22 finger joints",
        "physics": "concat(qpos[37], qvel[36]); knife qpos = 7 free joint + bite_hinge + safe_hinge",
        "modes": {"open": "open expert", "close": "close expert from open / partly-closed grips",
                  "chain": "open -> close -> open ... handing over after switch_after steps of success"},
        "experts": {"open": {"source": args.open_checkpoint, "env_steps": experts[0][1]["env_steps"]},
                    "close": {"source": args.close_checkpoint, "env_steps": experts[1][1]["env_steps"]}},
        "args": dataclasses.asdict(args),
        "env": dataclasses.asdict(cfg),
    }
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    env.reset()
    all_envs = torch.ones(N, dtype=torch.bool, device=dev)
    obs = new_episodes(all_envs)
    rec.start(obs, env.physics())
    rec.tag[:] = mode
    t0, steps = time.time(), 0
    while rec.n_transitions < args.num_transitions:
        acts = []
        for ac, _ in experts:
            d = ac.dist(ac.obs_norm(obs))
            acts.append(d.mean + noise * d.stddev * torch.randn(d.mean.shape, device=dev, generator=gen))
        action = torch.where(skill[:, None] == 0, acts[0], acts[1]).clamp(-1, 1)
        obs, terminated, truncated, info = env.step(action)
        s = info["state"]
        succ = torch.where(skill == 0, success[0](s), success[1](s))
        ever_success |= succ & (mode != 2)
        streak = (streak + 1) * succ.float()
        switch = (mode == 2) & (streak >= args.switch_after)
        skill = torch.where(switch, 1 - skill, skill)
        streak = torch.where(switch, torch.zeros_like(streak), streak)
        switches += switch.float()

        done = terminated | truncated
        if done.any():
            for k, name in enumerate(MODES):
                sel = done & (mode == k)
                stats[name]["episodes"] += int(sel.sum())
                stats[name]["dropped"] += int((sel & terminated).sum())
                stats[name]["switches"] += int(switches[sel].sum())
                stats[name]["success"] += int((sel & ever_success & ~terminated).sum())
            # the recorder saves the finished episodes under their old mode, then starts the new ones
            new_obs = new_episodes(done)
            rec.record(action, new_obs, env.physics(), terminated, truncated, info)
            rec.tag[done] = mode[done]
            obs = new_obs
        else:
            rec.record(action, obs, env.physics(), terminated, truncated, info)
        steps += 1
        if steps % 100 == 0:
            el = time.time() - t0
            summary = " | ".join(
                f"{m}: {v['episodes']} ep, drop {v['dropped'] / max(1, v['episodes']):.0%}"
                + (f", {v['switches'] / max(1, v['episodes']):.1f} handovers/ep" if m == "chain"
                   else f", success {v['success'] / max(1, v['episodes']):.0%}")
                for m, v in stats.items())
            print(f"{rec.n_transitions:,} transitions in {rec.n_episodes:,} episodes | {steps * N / el:,.0f} env steps/s | {summary}", flush=True)
    rec.close()
    meta["stats"] = stats
    meta["episodes_per_mode"] = rec.tag_counts
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Done: {rec.n_transitions:,} transitions, {rec.n_episodes:,} episodes in {out} | {rec.tag_counts}")


if __name__ == "__main__":
    main(tyro.cli(Args))
