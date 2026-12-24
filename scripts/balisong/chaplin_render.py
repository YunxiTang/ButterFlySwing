"""Contact sheet and slow-motion video of a controller from chaplin_feasibility.py.

    MUJOCO_GL=egl .venv/bin/python -m scripts.balisong.chaplin_render --mode locked --combo 0
"""

import dataclasses
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import tyro

from scripts.balisong.chaplin_feasibility import CAUSES, COMBOS, NAMES, PARAMS, Args, Chaplin, success


@dataclasses.dataclass
class RenderArgs:
    mode: str = "locked"  # controller to run
    params: str | None = None  # .pt from chaplin_feasibility (default: the initial guess)
    combo: int = 0
    pick: str = "median"  # "median" (time on the finger) or "best" (most turns)
    seconds: float = 3.0
    out: str = "runs/chaplin_feasibility/locked"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    friction: float | None = None
    hinge_friction: float | None = None
    finger_up: float | None = None
    every: int = 1  # video keeps every n-th control step; at 25 fps, 1 is 4x slow motion
    sheet_step: int = 4  # control steps between contact-sheet frames


def main(a: RenderArgs) -> None:
    n = 64
    sim = Chaplin(Args(num_envs=n, sharpa_root=a.sharpa_root, friction=a.friction, hinge_friction=a.hinge_friction, finger_up=a.finger_up))
    mu = torch.load(a.params)["mean"][a.combo] if a.params else torch.tensor([PARAMS[k][0] for k in NAMES])
    x = {k: torch.full((n,), float(v), device=sim.dev) for k, v in zip(NAMES, mu)}
    spin, side = (torch.full((n,), float(v), device=sim.dev) for v in COMBOS[a.combo])
    r = sim.rollout(x, spin, side, a.mode, a.seconds, seed=7, record=n)
    ok = success(r, a.seconds)
    i = int(r["life"].argsort()[n // 2] if a.pick == "median" else r["turns"].argmax())
    print(f"{int(ok.sum())}/{n} succeed; showing the {a.pick} one: {r['life'][i]:.2f} s on the finger, {r['turns'][i]:.1f} turns, "
          f"ended by {CAUSES[int(r['cause'][i])] if r['cause'][i] >= 0 else 'nothing'}, placed {r['placed'].float().mean():.2f}, finger radius {1000 * r['life'].new_tensor(sim.fit_radius[i]):.1f} mm")
    m = sim.env.mj_model
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (-0.17, 0.18, 0.30)
    cam.distance, cam.azimuth, cam.elevation = 0.48, 35, -12  # from beyond the fingertips
    frames = []
    with mujoco.Renderer(m, 480, 640) as ren:
        for q in r["qpos"][:: a.every, i]:
            d.qpos[:] = q[:-1]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            ren.update_scene(d, cam)
            frames.append(ren.render().copy())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    f = frames[:: a.sheet_step][:12]
    f += [np.zeros_like(frames[0])] * (12 - len(f))
    imageio.imwrite(a.out + ".png", np.vstack([np.hstack(f[j : j + 4]) for j in (0, 4, 8)]))
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25", "-i", "-",
           "-pix_fmt", "yuv420p", a.out + ".mp4"]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)
    print("wrote", a.out + ".mp4")


if __name__ == "__main__":
    main(tyro.cli(RenderArgs))
