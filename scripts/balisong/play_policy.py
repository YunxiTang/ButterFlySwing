"""Roll out a trained PPO expert in MJWarp and render the episodes to a video grid.

    MUJOCO_GL=egl python -m scripts.balisong.play_policy --checkpoint runs/balisong_ppo/open/checkpoint_latest.pt

Each tile is one episode, followed until it ends (knife dropped or time limit) and then frozen.
The camera follows the palm. The video plays at --speed x real time (default 0.5x, slow motion).
Use --viewer to replay the rollouts in the interactive MuJoCo viewer instead.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw

from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.train_ppo import ActorCritic, PPOConfig, load_start_bank


@dataclasses.dataclass
class Args:
    checkpoint: str = "runs/balisong_ppo/open/checkpoint_latest.pt"
    num_rollouts: int = 6
    cols: int = 3
    deterministic: bool = True  # policy mean instead of sampling
    out: str = ""  # default: <checkpoint dir>/rollouts.mp4
    width: int = 480
    height: int = 360
    speed: float = 0.5
    viewer: bool = False
    device: str = "cuda:0"
    seed: int = 1
    start_bank: str | None = None  # initial states from a file (as train_ppo.py --start_bank) instead of the task's reset


def rollout(args: Args):
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    task = TASKS[ck["task"]]
    cfg = BalisongEnvConfig(
        num_envs=args.num_rollouts,
        device=args.device,
        seed=args.seed,
        reset=dataclasses.replace(task.reset, state_bank_size=4096),
    )
    env = BalisongWarpEnv(cfg)
    env.reward_fn = rf = make_reward_fn(task)
    if args.start_bank:
        load_start_bank(env, args.start_bank, 1.0, args.seed)
    ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    ac.to(env.device).eval()

    N, T, nq = args.num_rollouts, cfg.episode_steps, env.mj_model.nq
    torch.manual_seed(args.seed)
    obs = rf.policy_obs(env.reset())
    qpos = np.zeros((T + 1, N, nq))
    qpos[0] = env.qpos.cpu().numpy()
    hud = np.zeros((T + 1, N, 6))  # hinge_bite, hinge_safe, cumulative return, success, alive, blade on hand
    hud[0, :, :2] = env.qpos[:, env.kq + 7 : env.kq + 9].cpu().numpy()
    hud[0, :, 4] = 1
    alive = torch.ones(N, dtype=torch.bool, device=env.device)
    ret = torch.zeros(N, device=env.device)
    ever_success = torch.zeros(N, dtype=torch.bool, device=env.device)
    n_cut = torch.zeros(N, device=env.device)
    end_reason = ["time limit"] * N
    half_flips = torch.zeros(N, device=env.device)
    for t in range(1, T + 1):
        obs, term, trunc, info = env.step(ac.act(obs, deterministic=args.deterministic))
        obs = rf.policy_obs(obs)
        s = info["state"]
        if "half_flips" in s:
            half_flips = torch.where(alive, s["half_flips"], half_flips)
        ret += info["reward"] * alive
        ever_success |= task.success(s) & alive
        q = info["final_physics"][:, :nq]  # pre-reset state
        keep = alive.cpu().numpy()
        qpos[t] = np.where(keep[:, None], q.cpu().numpy(), qpos[t - 1])
        cut = (s["blade_contact"] > 0).float()
        n_cut += cut * alive
        h = torch.stack([s["hinge"][:, 0], s["hinge"][:, 1], ret, task.success(s).float(), alive.float(), cut], -1).cpu().numpy()
        hud[t] = np.where(keep[:, None], h, hud[t - 1])
        for i in torch.nonzero(term & alive).flatten().tolist():
            end_reason[i] = "unstable" if info["unstable"][i] else "dropped"
        alive &= ~(term | trunc)
        hud[t, :, 4] = alive.cpu().numpy()
        if not alive.any():
            qpos, hud = qpos[: t + 1], hud[: t + 1]
            break
    print(f"task {ck['task']} | checkpoint at {ck['env_steps'] / 1e6:.0f}M env steps")
    for i in range(N):
        print(f"  rollout {i}: return {ret[i].item():7.1f} | success seen: {bool(ever_success[i])} | half-flips {int(half_flips[i])} | blade on hand {int(n_cut[i])} steps | end: {end_reason[i]}")
    return env, ck, qpos, hud, end_reason, cfg.control_dt


def render_video(args: Args, env, ck, qpos, hud, end_reason, dt):
    m = env.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.45, 125, -25
    palm = m.body("right_hand_C_MC").id
    T, N = qpos.shape[:2]
    rows = math.ceil(N / args.cols)
    W, H = args.cols * args.width, rows * args.height
    out = Path(args.out or Path(args.checkpoint).parent / "rollouts.mp4")
    fps = round(args.speed / dt)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if out.suffix == ".webm":
        cmd += ["-c:v", "libvpx-vp9", "-b:v", "4M"]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20"]
    proc = subprocess.Popen(cmd + [str(out)], stdin=subprocess.PIPE)
    lookat = [None] * N
    sheet = []
    for t in range(T):
        frame = np.zeros((H, W, 3), np.uint8)
        for i in range(N):
            d.qpos[:] = qpos[t, i]
            mujoco.mj_forward(m, d)
            target = d.xpos[palm] + np.array([0.0, 0.0, 0.03])
            lookat[i] = target if lookat[i] is None else 0.9 * lookat[i] + 0.1 * target  # smoothed follow cam
            cam.lookat[:] = lookat[i]
            r.update_scene(d, cam)
            img = Image.fromarray(r.render())
            g = ImageDraw.Draw(img)
            bite, safe, ret, succ, alive, cut = hud[t, i]
            g.text((8, 6), f"#{i}  t={t * dt:4.2f}s  return {ret:6.1f}", fill=(255, 255, 255))
            g.text((8, 20), f"bite {math.degrees(bite):5.1f} deg   safe {math.degrees(safe):5.1f} deg", fill=(255, 255, 255))
            if succ:
                g.text((8, 34), {"open": "OPEN + HELD", "close": "CLOSED + HELD", "hold": "HELD"}.get(ck["task"], "2+ CLEAN FLIPS"), fill=(80, 255, 80))
            if cut:
                g.text((8, 62), "BLADE ON HAND", fill=(255, 60, 60))
            if not alive:
                g.text((8, 48), end_reason[i].upper(), fill=(255, 90, 90))
            y, x = (i // args.cols) * args.height, (i % args.cols) * args.width
            frame[y : y + args.height, x : x + args.width] = np.asarray(img)
        proc.stdin.write(frame.tobytes())
        if t % max(1, T // 6) == 0:
            sheet.append(frame[: args.height * min(rows, 1)])  # first row, for a quick contact sheet
    proc.stdin.close()
    proc.wait()
    Image.fromarray(np.concatenate(sheet, 0)).save(out.with_suffix(".png"))
    print(f"wrote {out} ({T} frames at {fps} fps = {args.speed}x real time) and contact sheet {out.with_suffix('.png')}")


def replay_viewer(env, qpos, dt):
    import time

    import mujoco.viewer

    m = env.mj_model
    d = mujoco.MjData(m)
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            for i in range(qpos.shape[1]):
                for t in range(qpos.shape[0]):
                    if not v.is_running():
                        return
                    d.qpos[:] = qpos[t, i]
                    mujoco.mj_forward(m, d)
                    v.sync()
                    time.sleep(dt * 2)  # 0.5x
                time.sleep(0.8)


def main(args: Args) -> None:
    env, ck, qpos, hud, end_reason, dt = rollout(args)
    if args.viewer:
        replay_viewer(env, qpos, dt)
    else:
        render_video(args, env, ck, qpos, hud, end_reason, dt)


if __name__ == "__main__":
    main(tyro.cli(Args))
