"""One PPO-expert rollout of a balisong trick from its own start states, exported for blender_render.py.

Many rollouts run in parallel and the cleanest one is kept: success, knife never dropped, still successful at the
end of the clip, fewest steps with the blade on the hand, then the quickest. (export_blender.py does the same for the
zero-shot agent.)

    MUJOCO_GL=egl python -m scripts.balisong.export_expert --checkpoint runs/.../checkpoint_latest.pt \
        --clip open_rev --out_dir media/blender_rev
    MUJOCO_GL=egl python -m scripts.balisong.export_expert --checkpoint runs/.../checkpoint_latest.pt \
        --clip close_rev --out_dir media/blender_rev --start_bank datasets/balisong_starts/open_rev_expert_partclosed.pt
    MUJOCO_GL=egl python -m scripts.balisong.export_expert --checkpoint runs/.../checkpoint_latest.pt \
        --clip rollover --out_dir media/blender_rev --start_bank datasets/balisong_starts/rollover.pt --min_turns 2
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.export_blender import geom_export, poses, visual_geoms
from scripts.balisong.train_ppo import ActorCritic, PPOConfig


@dataclasses.dataclass
class Args:
    checkpoint: str
    out_dir: str
    clip: str = "open_rev"
    start_bank: str | None = None  # start from this file's states (without its partly-closed ones)
    num_rollouts: int = 1024
    episode_steps: int = 300
    tail_steps: int = 80  # keep this many steps after the first success
    min_turns: int = 1  # rollover only: success needs this many completed full turns
    device: str = "cuda:0"
    seed: int = 3


@torch.no_grad()
def main(a: Args) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location=a.device, weights_only=False)
    task = TASKS[ck["task"]]
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(a.device)
    ac.load_state_dict(ck["model"])
    N, T = a.num_rollouts, a.episode_steps
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=a.device, seed=a.seed, episode_steps=10**6,
                                            reset=dataclasses.replace(task.reset, state_bank_size=4096)))
    env.reward_fn = rf = make_reward_fn(task)
    obs = env.reset()
    if a.start_bank:
        b = torch.load(a.start_bank, map_location=a.device)
        idx = (~b["partial"].bool()).nonzero().squeeze(-1) if "partial" in b else torch.arange(len(b["qpos"]), device=a.device)
        torch.manual_seed(a.seed)
        idx = idx[torch.randperm(len(idx), device=a.device)[:N]]
        obs = env.reset_to(torch.ones(N, dtype=torch.bool, device=a.device), b["qpos"][idx], b["qvel"][idx], b["act"][idx])
        pos, rot, _, _, hinge, _ = env.knife_in_palm()
        rf.on_reset(None, {"pos": pos, "rot": rot, "hinge": hinge})
        fully_open = (hinge > 0.95 * np.pi).all(-1)  # show a clip that starts from an open knife
    qpos, ok, cut, net = [env.qpos.cpu().numpy()], [], [], []
    alive = torch.ones(N, dtype=torch.bool, device=a.device)
    for _ in range(T):
        obs, term, trunc, inf = env.step(ac.act(rf.policy_obs(obs), True))
        qpos.append(inf["final_physics"][:, : env.mj_model.nq].cpu().numpy())
        alive &= ~(term | trunc)
        good_now = task.success(inf["state"]) & alive
        if "turns" in inf["state"]:
            good_now &= inf["state"]["turns"] >= a.min_turns
            net.append(torch.rad2deg(inf["state"]["net_turn"]))
        ok.append(good_now)
        cut.append((inf["state"]["blade_contact"] > 0) & alive)
    ok, cut, qpos = torch.stack(ok), torch.stack(cut), np.stack(qpos)
    ever = ok.any(0)
    first = torch.where(ever, ok.float().argmax(0), T - 1)
    end = (first + a.tail_steps).clamp(max=T - 1)
    t = torch.arange(T, device=a.device)[:, None]
    n_cut = (cut & (t <= end)).sum(0)
    good = ever & alive & ok[end, torch.arange(N, device=a.device)]
    if a.start_bank:
        good &= fully_open
    best = int((good.float() * 1e6 - 1e3 * n_cut - first).argmax())
    stop = int(end[best]) + 1
    m = env.mj_model
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    traj = qpos[: stop + 1, best]
    pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
    np.savez_compressed(out / f"{a.clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife,
                        dt=np.float32(env.cfg.control_dt))
    q = torch.tensor([0.1, 0.5, 0.9], device=a.device)
    s = {"checkpoint": a.checkpoint, "env_steps": ck["env_steps"], "task": ck["task"], "rollouts": N,
         "reached_success": ever.float().mean().item(), "reached_and_not_dropped": (ever & alive).float().mean().item(),
         "success_step_p10_50_90": first[ever].float().quantile(q).tolist(),
         "blade_on_hand_steps_p10_50_90": cut.sum(0).float().quantile(q).tolist(),
         "blade_on_hand_step_fraction": cut.float().mean().item(),
         "blade_free_and_success": (good & (cut.sum(0) == 0)).float().mean().item(),
         "rollout": best, "clip_success_step": int(first[best]), "clip_blade_on_hand_steps": int(n_cut[best]), "frames": len(traj)}
    if net:
        s |= {"min_turns": a.min_turns, "clip_net_turn_deg": net[stop - 1][best].item(),
              "net_turn_deg_not_dropped_p10_50_90": net[-1][alive].quantile(q).tolist()}
    (out / f"{a.clip}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
