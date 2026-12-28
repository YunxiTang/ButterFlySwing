"""Rollouts of the six-trick policy (distill_six.py) through random lists of tricks, exported for blender_render.py.

Every list holds all six tricks, some of the first five more than once, and ends with the chaplin (export_exit.py has
chaplins in the middle). Many worlds do each list; one that finishes it is kept, with the fewest steps of blade contact. The jsons
say how many worlds finished and when each command was given (`given_at_step`, for captions).

    MUJOCO_GL=egl python -m scripts.balisong.export_six --out_dir runs/six_clips
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND
from scripts.balisong.distill_six import ChaplinWorlds, five_obs
from scripts.balisong.export_blender import geom_export, poses, visual_geoms
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import CLOSES, REST, TRICKS, TrickSequences


@dataclasses.dataclass
class Args:
    out_dir: str
    checkpoint: str = "checkpoints/balisong/six_tricks/six_tricks.pt"
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup_gentle.pt"  # only for the environment: the experts do not act
    lists: int = 10
    worlds: int = 512  # per list
    min_tricks: int = 6  # with the chaplin
    max_tricks: int = 10
    spin_steps: int = 250  # how much of the spin to show
    seed: int = 6


def random_lists(a: Args, allowed: np.ndarray) -> list[list[int]]:
    """Different random walks through the five tricks that contain them all and leave the knife closed."""
    rng, out = np.random.default_rng(a.seed), []
    while len(out) < a.lists:
        x, prev = [], REST
        for _ in range(rng.integers(a.min_tricks, a.max_tricks + 1) - 1):
            prev = int(rng.choice(REST, p=allowed[prev] / allowed[prev].sum()))
            x.append(prev)
        if set(x) == set(range(REST)) and x[-1] in CLOSES and x not in out:
            out.append(x)
    return out


def place(e: ChaplinWorlds, q: torch.Tensor, v: torch.Tensor, u: torch.Tensor) -> None:
    """World i goes on from state i, with the chaplin commanded."""
    everyone, env = torch.ones(e.N, dtype=torch.bool, device=e.dev), e.env
    e.restart(everyone)
    env.qpos[:], env.qvel[:], env.ctrl[:], env.qacc_warmstart[:] = q, v, u, 0
    env.prev_action[:] = env.ctrl_to_action(u)
    env._forward_position()
    e.roll.reset(everyone, e.roll_state())
    e.pot[:] = e.potential(e.geometry())


@torch.no_grad()
def main(a: Args) -> None:
    dev, N = "cuda:0", a.lists * a.worlds
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(dev)
    ac.load_state_dict(ck["model"])
    torch.manual_seed(a.seed)
    seq = TrickSequences(N, dev, a.seed)
    env = seq.env
    lists = random_lists(a, seq.allowed.cpu().numpy())
    L = max(map(len, lists))
    plan = torch.tensor([x + [x[-1]] * (L + 1 - len(x)) for x in lists], device=dev).repeat_interleave(a.worlds, 0)
    K = torch.tensor([len(x) for x in lists], device=dev).repeat_interleave(a.worlds)
    i = torch.arange(N, device=dev)
    seq.cmd[:] = plan[:, 0]
    n, failed = torch.zeros(N, dtype=torch.long, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
    when, cuts = torch.full((N, L), -1, device=dev), torch.zeros(N, device=dev)
    q, v, u = env.qpos.clone(), env.qvel.clone(), env.ctrl.clone()  # where the chaplin starts
    way = [env.qpos.cpu().numpy()]
    for t in range(150 * L):
        busy = (n < K) & ~failed
        if not busy.any():
            break
        o = seq.step(ac.act(five_obs(seq), True))
        way.append(o["final_physics"][:, : env.mj_model.nq].cpu().numpy())
        failed |= busy & (o["dropped"] | o["late"])
        cuts += busy & o["cut"]
        ok = busy & o["success"] & ~failed
        when[i[ok], n[ok]] = t + 1
        n += ok
        end = ok & (n == K)
        q[end], v[end], u[end] = env.qpos[end], env.qvel[end], env.ctrl[end]
        seq.cmd = plan[i, n]
    five_done = (n == K) & ~failed
    e = ChaplinWorlds(a.pickup, N, dev, a.seed, 10**9)
    place(e, q, v, u)
    alive, life, edges = five_done.clone(), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    entry, spin = torch.full((N,), -1, device=dev), [e.env.qpos.cpu().numpy()]
    for t in range(e.p.pickup_steps + a.spin_steps):
        _, done, _ = e.step(ac.act(e.six_obs(), True))
        spin.append(e.env.qpos.cpu().numpy())
        alive &= ~done
        entry = torch.where((entry < 0) & e.mode & alive, t + 1, entry)
        life += alive & e.mode
        edges += alive & e.sim.contacts()[0]
    good = alive & (life >= a.spin_steps - 1)
    cost = cuts + edges
    m = env.mj_model
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    names = [*TRICKS, "chaplin"]
    for k, x in enumerate(lists):
        w = slice(k * a.worlds, (k + 1) * a.worlds)
        assert good[w].any(), f"no world finished {[names[j] for j in x]}"
        b = k * a.worlds + int((good[w].float() * 1e6 - cost[w]).argmax())
        done = when[b, : len(x)].tolist()
        traj = np.concatenate([np.stack([f[b] for f in way[: done[-1] + 1]]), np.stack([f[b] for f in spin[1 : int(entry[b]) + a.spin_steps]])])
        clip = f"six_{k + 1:02d}"
        pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
        np.savez_compressed(out / f"{clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife, dt=np.float32(env.cfg.control_dt))
        s = {"checkpoint": a.checkpoint, "tricks": [*(names[j] for j in x), "chaplin"], "given_at_step": [0, *done], "finger_in_V_at_step": done[-1] + int(entry[b]),
             "worlds": a.worlds, "finished_five": round(five_done[w].float().mean().item(), 4), "finished_all_and_spinning": round(good[w].float().mean().item(), 4),
             "clip_blade_contact_steps": int(cost[b]), "turns_of_chaplin": round(e.far[b].item(), 1), "steps": len(traj)}
        (out / f"{clip}.json").write_text(json.dumps(s, indent=1))
        print(json.dumps({z: s[z] for z in ("tricks", "finished_five", "finished_all_and_spinning", "clip_blade_contact_steps", "turns_of_chaplin", "steps")}), flush=True)
    print(json.dumps({"all lists, finished": round(good.float().mean().item(), 4)}), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
