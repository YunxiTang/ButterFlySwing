"""Test a train_chaplin.py checkpoint on free pivots from new random starts, and render its median and worst rollouts.

    MUJOCO_GL=egl .venv/bin/python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin/chaplin.pt
"""

import dataclasses
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from scripts.balisong.train_chaplin import FREE, ChaplinEnv, PPOConfig, evaluate
from scripts.balisong.train_chaplin import Args as TrainArgs
from scripts.balisong.train_ppo import ActorCritic


@dataclasses.dataclass
class Args:
    checkpoint: str = "checkpoints/balisong/chaplin/chaplin.pt"
    out: str = "runs/chaplin_play"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    num_envs: int = 1024
    seconds: float = 6.0
    start_speed: float | None = None  # share of the usual spin at the start, 0: hanging still; None: as the checkpoint was trained for
    seed: int = 777  # other starts than in training
    slow: float = 0.25  # playback speed


def video(m: mujoco.MjModel, qpos: np.ndarray, out: Path, fps: float) -> None:
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (-0.17, 0.18, 0.33)
    cam.distance, cam.azimuth, cam.elevation = 0.55, 35, -12
    frames = []
    with mujoco.Renderer(m, 480, 640) as ren:
        for q in qpos:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            ren.update_scene(d, cam)
            frames.append(ren.render().copy())
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", str(fps), "-i", "-"]
    subprocess.run(cmd + ["-pix_fmt", "yuv420p", "-crf", "20", str(out)], input=np.stack(frames).tobytes(), check=True)


def main(a: Args) -> None:
    ck = torch.load(a.checkpoint, weights_only=False)
    cfg = json.loads((Path(a.checkpoint).parent / "config.json").read_text())
    entry = cfg.get("entry", False) if a.start_speed is None else a.start_speed < 1
    e = ChaplinEnv(TrainArgs(entry=entry, grips=cfg.get("grips"), grace=cfg.get("grace", 1.5), settle=cfg.get("settle", 0.0) if a.start_speed is None else 0.0, num_envs=a.num_envs, seed=a.seed, controller=cfg["controller"], combos=tuple(cfg["combos"]), finger=cfg.get("finger", "index"), finger_up=cfg["finger_up"],
                             sharpa_root=a.sharpa_root))
    ac = ActorCritic(ck["obs_dim"], len(e.names), PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])})).to(e.dev)
    ac.load_state_dict(ck["model"])
    bank = None if a.start_speed is None else e.build_bank(a.start_speed, a.start_speed)
    r = evaluate(e, ac, FREE, round(a.seconds / e.dt), record=256, bank=bank)
    qpos, turns, life = r.pop("qpos"), r.pop("turns"), r.pop("life")
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = np.lexsort((turns, life))
    m = e.env.mj_model
    for name, i in (("median", int(np.argsort(turns)[len(turns) // 2])), ("worst", int(order[0]))):
        print(f"{name} of 256: {turns[i]:.1f} turns, {life[i]:.2f} s on the finger")
        n = min(len(qpos), int(life[i] / e.dt) + 60)  # a failed one goes on for 0.6 s after its end
        video(m, qpos[:n, i], out / f"chaplin_{name}_slow.mp4", a.slow / e.dt)
        if name == "median":
            video(m, qpos[::2, i], out / "chaplin_median_realtime.mp4", 0.5 / e.dt)
            sel = np.linspace(0, len(qpos) - 1, 6).astype(int)
            np.save(out / "median_qpos.npy", qpos[:, i])
            print("hinges (deg) over time:", np.degrees(qpos[sel, i, -2:]).round(0).tolist())


if __name__ == "__main__":
    main(tyro.cli(Args))
