"""Zero-shot rollouts of a TD-JEPA model on the balisong eval tasks, rendered to slow-motion videos.

For each task, z is inferred from the task reward alone (least squares on psi(next_obs), as in
evaluations/balisong.py) over transitions sampled from a dataset, then the model acts with that fixed z
from the task's eval start states. One video per task (tiles = episodes, see play_policy.py).

    MUJOCO_GL=egl python -m scripts.balisong.play_zero_shot \
        --model runs/td_jepa_balisong/c_bc3/0/checkpoint/model --out_dir runs/td_jepa_balisong/c_bc3/videos
"""

import dataclasses
import glob
import random
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.agents.td_jepa.model import TDJEPAModel
from metamotivo.envs.balisong.rewards import knife_state_from_physics
from metamotivo.envs.balisong.tasks import TASKS
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig
from metamotivo.evaluations.balisong import EVAL_TASKS, knife_phase
from scripts.balisong.play_policy import Args as PlayArgs
from scripts.balisong.play_policy import render_video


@dataclasses.dataclass
class Args:
    model: str = "runs/td_jepa_balisong/c_bc3/0/checkpoint/model"
    out_dir: str = ""  # default: <run>/videos
    tasks: tuple[str, ...] = ("hold", "open", "close", "flip")
    data: str = "datasets/balisong_c/buffer"
    num_episodes: int = 600  # dataset episodes to sample the reward-inference transitions from
    num_inference_samples: int = 50_000
    close_bank: str = "datasets/balisong_starts/open_expert_partclosed.pt"
    num_rollouts: int = 6
    cols: int = 3
    episode_steps: int = 300
    speed: float = 0.2
    width: int = 480
    height: int = 360
    device: str = "cuda:0"
    seed: int = 1


def load_transitions(a: Args) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(a.seed)
    files = rng.sample(sorted(glob.glob(f"{a.data}/*.npz")), a.num_episodes)
    obs, phys = [], []
    for f in files:
        ep = np.load(f)
        obs.append(ep["observation"][1:]), phys.append(ep["physics"][1:])
    obs, phys = np.concatenate(obs), np.concatenate(phys)
    idx = np.random.default_rng(a.seed).choice(len(obs), min(a.num_inference_samples, len(obs)), replace=False)
    return obs[idx].astype(np.float32), phys[idx].astype(np.float64)


@torch.no_grad()
def main(a: Args) -> None:
    out_dir = Path(a.out_dir or Path(a.model).parents[1] / "videos")
    out_dir.mkdir(parents=True, exist_ok=True)
    # the model config takes "cpu" / "cuda" only: pick the GPU with CUDA_VISIBLE_DEVICES and keep --device cuda:0
    model = TDJEPAModel.load(a.model, device="cuda" if a.device.startswith("cuda") else a.device)
    model.eval()
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=a.num_rollouts, device=a.device, seed=a.seed,
                                            episode_steps=a.episode_steps,
                                            reset=dataclasses.replace(TASKS["open"].reset, state_bank_size=4096)))
    env.reward_fn = lambda s, act: torch.zeros(len(act), device=env.device)
    banks = {"open_reset": (env.bank_qpos, env.bank_qvel, env.bank_act)}
    env.cfg.reset = ResetConfig(p_rest_closed=0.5, p_rest_open=0.5, p_air=0.0, state_bank_size=4096)
    env.build_state_bank(4096)
    banks["rest"] = (env.bank_qpos, env.bank_qvel, env.bank_act)
    b = torch.load(a.close_bank, map_location=env.device)
    banks["close_bank"] = (b["qpos"], b["qvel"], b["act"])

    next_obs, next_phys = load_transitions(a)
    s_data = knife_state_from_physics(env.mj_model, next_phys)
    nq = env.mj_model.nq
    for name in a.tasks:
        task = EVAL_TASKS[name]
        z = model.reward_inference(torch.as_tensor(next_obs), task.reward(s_data).reshape(-1, 1).float()).reshape(1, -1)
        torch.manual_seed(a.seed)
        env.bank_qpos, env.bank_qvel, env.bank_act = banks[task.start]
        obs = env.reset()
        N, T = a.num_rollouts, a.episode_steps
        qpos = np.zeros((T + 1, N, nq))
        qpos[0] = env.qpos.cpu().numpy()
        hud = np.zeros((T + 1, N, 6))  # hinge_bite, hinge_safe, cumulative reward, success, alive, blade on hand
        hud[0, :, :2] = env.qpos[:, env.kq + 7 : env.kq + 9].cpu().numpy()
        hud[0, :, 4] = 1
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        ret = torch.zeros(N, device=env.device)
        last_phase = torch.full((N,), -1, dtype=torch.long, device=env.device)
        half_flips = torch.zeros(N, device=env.device)
        n_cut = torch.zeros(N, device=env.device)
        ever = torch.zeros(N, dtype=torch.bool, device=env.device)
        end_reason = ["time limit"] * N
        for t in range(1, T + 1):
            act = model.act(obs.to(model.device), z.expand(N, -1), mean=True).to(env.device)
            obs, term, trunc, info = env.step(act)
            s = info["state"]
            phase = knife_phase(s)
            half_flips += (alive & (phase >= 0) & (last_phase >= 0) & (phase != last_phase)).float()
            last_phase = torch.where(alive & (phase >= 0), phase, last_phase)
            succ = (half_flips >= task.min_half_flips) if task.min_half_flips > 0 else task.success(s)
            ever |= succ & alive
            ret += task.reward(s) * alive
            cut = (s["blade_contact"] > 0).float()
            n_cut += cut * alive
            keep = alive.cpu().numpy()
            qpos[t] = np.where(keep[:, None], info["final_physics"][:, :nq].cpu().numpy(), qpos[t - 1])
            h = torch.stack([s["hinge"][:, 0], s["hinge"][:, 1], ret, succ.float(), alive.float(), cut], -1).cpu().numpy()
            hud[t] = np.where(keep[:, None], h, hud[t - 1])
            for i in torch.nonzero(term & alive).flatten().tolist():
                end_reason[i] = "unstable" if info["unstable"][i] else "dropped"
            alive &= ~(term | trunc)
            hud[t, :, 4] = alive.cpu().numpy()
            if not alive.any():
                qpos, hud = qpos[: t + 1], hud[: t + 1]
                break
        print(f"task {name}:")
        for i in range(N):
            print(f"  rollout {i}: reward {ret[i].item():7.1f} | success seen {bool(ever[i])} | half-flips {int(half_flips[i])}"
                  f" | blade on hand {int(n_cut[i])} steps | end: {end_reason[i]}", flush=True)
        pa = PlayArgs(checkpoint=str(out_dir / f"{name}.pt"), num_rollouts=N, cols=a.cols, out=str(out_dir / f"{name}.mp4"),
                      width=a.width, height=a.height, speed=a.speed)
        render_video(pa, env, {"task": name}, qpos, hud, end_reason, env.cfg.control_dt)


if __name__ == "__main__":
    main(tyro.cli(Args))
