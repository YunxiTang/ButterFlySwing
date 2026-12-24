"""One rollout of the five- or six-trick policy through a fixed list of tricks, exported for blender_render.py. The chaplin
is not one of them: see export_six.py.

Many worlds do the same list; the kept one finishes it without a drop or a timeout and with the fewest steps of blade
contact. The json also says when each command was given, for captions.

    MUJOCO_GL=egl python -m scripts.balisong.export_commanded --checkpoint runs/commanded/ppo1/checkpoint_latest.pt \
        --out_dir media/blender_rev
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND
from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.export_blender import geom_export, poses, visual_geoms
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import TRICKS, TrickSequences


@dataclasses.dataclass
class Args:
    checkpoint: str
    out_dir: str
    clip: str = "all_tricks"
    tricks: tuple[str, ...] = ("open", "close", "open_rev", "close_rev", "open", "rollover", "close")
    num_rollouts: int = 2048
    max_steps: int = 700
    skip: int = 0  # do these first tricks, but leave them out of the clip (closing needs an open knife)
    tail_steps: int = 40  # keep this many steps after the last trick
    device: str = "cuda:1"
    seed: int = 77


@torch.no_grad()
def main(a: Args) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location=a.device, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(a.device)
    ac.load_state_dict(ck["model"])
    seq = TrickSequences(a.num_rollouts, a.device, a.seed)
    env, N, K = seq.env, a.num_rollouts, len(a.tricks)
    prev = [len(TRICKS)] + [TRICKS.index(t) for t in a.tricks]
    assert all(seq.allowed[p, k] > 0 for p, k in zip(prev[:-1], prev[1:])), "a trick cannot follow the one before it"
    # the last trick stays commanded once the list is done
    plan = torch.tensor([*prev[1:], prev[-1]], device=a.device)
    seq.cmd[:] = plan[0]
    n_done = torch.zeros(N, dtype=torch.long, device=a.device)
    alive = torch.ones(N, dtype=torch.bool, device=a.device)
    when = torch.full((N, K), -1, device=a.device)  # step at which each trick was finished
    qpos, cut = [env.qpos.cpu().numpy()], []
    for t in range(a.max_steps):
        x = commanded_obs(seq)
        o = seq.step(ac.act(torch.nn.functional.pad(x, (0, ck["obs_dim"] - x.shape[1])), True))  # the six-trick policy has inputs for the chaplin, too
        qpos.append(o["final_physics"][:, : env.mj_model.nq].cpu().numpy())
        alive &= ~(o["dropped"] | (o["late"] & (n_done < K)))
        cut.append(o["cut"] & alive)
        fin = o["success"] & (n_done < K)
        when[fin, n_done[fin]] = t + 1
        n_done += fin
        seq.cmd = plan[n_done]
    cut, qpos = torch.stack(cut), np.stack(qpos)
    all_done = n_done == K
    end = when[:, -1] + a.tail_steps
    # not dropped at any later point either: `alive` runs to the end of the rollout
    good = all_done & alive & (end < a.max_steps)
    steps = torch.arange(a.max_steps, device=a.device)[:, None]
    n_cut = (cut & (steps < end)).sum(0)
    best = int((good.float() * 1e6 - 1e3 * n_cut - when[:, -1]).argmax())
    assert good[best], "no rollout finished the list"
    first = int(when[best, a.skip - 1]) if a.skip else 0
    traj = qpos[first : int(end[best]) + 1, best]
    m = env.mj_model
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
    np.savez_compressed(out / f"{a.clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife,
                        dt=np.float32(env.cfg.control_dt))
    s = {"checkpoint": a.checkpoint, "env_steps": ck.get("env_steps"), "tricks": a.tricks, "skipped": a.skip, "rollouts": N,
         "finished_list": all_done.float().mean().item(), "finished_and_not_dropped": good.float().mean().item(),
         "blade_contact_steps_median": n_cut[good].float().median().item(), "rollout": best,
         "clip_blade_contact_steps": int(n_cut[best]), "clip_done_at_step": when[best].tolist(), "frames": len(traj)}
    (out / f"{a.clip}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
