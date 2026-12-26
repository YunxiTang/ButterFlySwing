"""Chain an opening and a closing PPO expert into continuous flips: open -> close -> open ...

Control passes to the other expert once the active one's success has held for --switch_after steps; the task memory
(e.g. the signed roll of open_rev / close_rev) restarts at each handover. Prints how far the chains get and where they
break. --bank_out saves the states at every handover to the opener (closed knives as the closer leaves them), in the
start-bank format of train_ppo.py; --out_dir exports the best chain for blender_render.py.

    MUJOCO_GL=egl python -m scripts.balisong.chain_experts --open_checkpoint runs/.../checkpoint_latest.pt \
        --close_checkpoint runs/.../checkpoint_latest.pt [--out_dir media/blender_rev --clip flip_rev]
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.tasks import TASKS
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.train_ppo import ActorCritic, PPOConfig


@dataclasses.dataclass
class Args:
    open_checkpoint: str
    close_checkpoint: str
    switch_after: int = 10
    num_envs: int = 1024
    steps: int = 600
    sampled: bool = False  # sample the experts' actions instead of taking the mean (more varied bank states)
    bank_out: str | None = None
    out_dir: str | None = None
    clip: str = "flip_rev"
    device: str = "cuda:0"
    seed: int = 0


class Expert:
    def __init__(self, path: str, dev):
        ck = torch.load(path, map_location=dev, weights_only=False)
        self.name, self.env_steps, self.task = ck["task"], ck["env_steps"], TASKS[ck["task"]]
        self.ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**ck["ppo"])).to(dev)
        self.ac.load_state_dict(ck["model"])
        self.tracker = self.task.tracker() if self.task.tracker else None

    def reset(self, mask, s) -> None:
        if self.tracker is not None:
            self.tracker.reset(mask, s)

    def act(self, obs, deterministic: bool):
        f = [] if self.tracker is None else [self.tracker.features()]
        return self.ac.act(torch.cat([obs, *f], -1), deterministic)

    def success(self, s):
        s = dict(s)
        if self.tracker is not None:
            self.tracker(s)
        return self.task.success(s)


class CappedExpert(Expert):
    """An expert trained with env.arm_share and env.arm_lead, for simulators without that cap: its actions are changed here to
    those that the cap let through."""

    def __init__(self, path: str, env, share: float, lead: float):
        super().__init__(path, env.device)
        self.env, self.share, self.lead = env, share, lead

    def act(self, obs, deterministic: bool):
        a = super().act(obs, deterministic).clamp(-1, 1)
        return self.env.ctrl_to_action(self.env.cap_base(self.env.action_to_ctrl(a), self.share, self.lead))


@torch.no_grad()
def main(a: Args) -> dict:
    torch.manual_seed(a.seed)
    dev, N = a.device, a.num_envs
    ex = [Expert(a.open_checkpoint, dev), Expert(a.close_checkpoint, dev)]
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=dev, seed=a.seed, episode_steps=10**6,
                                            reset=dataclasses.replace(TASKS["open_rev"].reset, state_bank_size=4096)))
    env.reward_fn = lambda s, act: torch.zeros(len(act), device=dev)
    obs = env.reset()
    for e in ex:
        e.reset(None, env.knife_state())
    skill = torch.zeros(N, dtype=torch.long, device=dev)
    streak, n, cut = (torch.zeros(N, device=dev) for _ in range(3))
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    since, last = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    qpos, bank, dur = [env.qpos.cpu().numpy()], [], ([], [])
    for t in range(a.steps):
        acts = [e.act(obs, not a.sampled) for e in ex]
        ctrl_a = torch.where(skill[:, None] == 0, *acts).clamp(-1, 1)
        obs, term, trunc, info = env.step(ctrl_a)
        s = info["state"]
        alive &= ~term
        qpos.append(np.where(alive.cpu().numpy()[:, None], info["final_physics"][:, : env.mj_model.nq].cpu().numpy(), qpos[-1]))
        cut += (s["blade_contact"] > 0) & alive
        ok = torch.where(skill == 0, *[e.success(s) for e in ex]) & alive
        streak = (streak + 1) * ok
        since += 1
        sw = streak >= a.switch_after
        if sw.any():
            for k in (0, 1):
                dur[k].append(since[sw & (skill == k)])
            to_open = sw & (skill == 1)
            if a.bank_out and to_open.any():
                p = info["final_physics"][to_open]
                nq = env.mj_model.nq
                bank.append((p[:, :nq].clone(), p[:, nq:].clone(), env.action_to_ctrl(ctrl_a)[to_open].clone()))
            n += sw
            last = torch.where(sw, torch.full_like(last, t + 1), last)
            skill = torch.where(sw, 1 - skill, skill)
            streak[sw], since[sw] = 0, 0
            for e in ex:
                e.reset(sw, s)
    med = lambda x: round(torch.cat(x).median().item() / 100, 2) if x and len(torch.cat(x)) else None
    sec = a.steps / 100
    res = {"open": [a.open_checkpoint, ex[0].env_steps], "close": [a.close_checkpoint, ex[1].env_steps], "seconds": sec,
           "switch_after": a.switch_after, "half_flips_mean": round(n.mean().item(), 2), "half_flips_max": int(n.max()),
           "reached_k_half_flips": [round((n >= k).float().mean().item(), 3) for k in range(1, 13)],
           "2_or_more_and_not_dropped": round(((n >= 2) & alive).float().mean().item(), 3),
           "dropped": round((~alive).float().mean().item(), 3),
           "ended_while_opening / dropped": round(((skill == 0) & ~alive).float().mean().item(), 3),
           "stuck_opening (no handover in last 2 s)": round((alive & (skill == 0) & (since > 200)).float().mean().item(), 3),
           "stuck_closing (no handover in last 2 s)": round((alive & (skill == 1) & (since > 200)).float().mean().item(), 3),
           "median_s_open_close": [med(dur[0]), med(dur[1])],
           "blade_on_hand_step_fraction": round((cut / a.steps).mean().item(), 4)}
    print(json.dumps(res, indent=1), flush=True)
    if a.bank_out and bank:
        q, v, c = (torch.cat(x).cpu() for x in zip(*bank))
        torch.save({"qpos": q, "qvel": v, "act": c, "source": a.close_checkpoint}, a.bank_out)
        print(f"{len(q)} closed handover states -> {a.bank_out}")
    if a.out_dir:
        from scripts.balisong.export_blender import geom_export, poses, visual_geoms

        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        best = int((n * 1e3 - cut * 5 + alive * 1e5).argmax())
        m, geoms = env.mj_model, visual_geoms(env.mj_model)
        arrays, geo = geom_export(m, geoms)
        np.savez_compressed(out / "geometry.npz", **arrays)
        (out / "geometry.json").write_text(json.dumps(geo))
        traj = np.stack(qpos)[:, best]
        pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
        np.savez_compressed(out / f"{a.clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife,
                            dt=np.float32(env.cfg.control_dt))
        res["clip"] = {"rollout": best, "half_flips": int(n[best]), "blade_on_hand_steps": int(cut[best]), "frames": len(traj)}
        (out / f"{a.clip}.json").write_text(json.dumps(res, indent=1))
        print(res["clip"], flush=True)
    return res


if __name__ == "__main__":
    main(tyro.cli(Args))
