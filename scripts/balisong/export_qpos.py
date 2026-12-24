"""Export a recorded rollout (.npy of qpos per control step, e.g. from play_chaplin.py) for blender_render.py.

    MUJOCO_GL=egl python -m scripts.balisong.export_qpos --qpos runs/chaplin_play/median_qpos.npy --out_dir runs/clips --clip chaplin
"""

import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import tyro

from metamotivo.envs.balisong.warp_env import PALM_BODY, BalisongEnvConfig, BalisongWarpEnv, ResetConfig
from scripts.balisong.export_blender import geom_export, poses, visual_geoms


@dataclasses.dataclass
class Args:
    qpos: str
    out_dir: str
    clip: str
    start: int = 0
    end: int | None = None
    device: str = "cuda:0"


def main(a: Args) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=8, device=a.device, reset=ResetConfig(state_bank_size=16)))
    m: mujoco.MjModel = env.mj_model
    traj = np.load(a.qpos)[a.start : a.end]
    assert traj.shape[1] == m.nq, traj.shape
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    pos, quat, palm, knife = poses(m, geoms, traj, m.body(PALM_BODY).id)
    np.savez_compressed(out / f"{a.clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife,
                        dt=np.float32(env.cfg.control_dt))
    print(f"{len(traj)} frames in {out / a.clip}.npz")


if __name__ == "__main__":
    main(tyro.cli(Args))
