"""Zero-shot TD-JEPA rollouts of the balisong tricks, exported for rendering in Blender.

For each clip, z is inferred from the task reward alone (as in play_zero_shot.py), many rollouts run in
parallel from the clip's start set, and the best clean one is kept: success, knife never dropped, least
blade-on-hand contact, then highest task reward (most half-flips for flip). The export holds the visual
geoms of the hand and knife (mesh vertices / faces in the geom frame, primitive sizes, materials) and their
world poses per control step, for scripts/balisong/blender_render.py.

    MUJOCO_GL=egl python -m scripts.balisong.export_blender \
        --model checkpoints/balisong/td_jepa_c_bc3/model --data datasets/balisong_c_v3/buffer \
        --out_dir runs/td_jepa_balisong/blender
"""

import dataclasses
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from metamotivo.agents.td_jepa.model import TDJEPAModel
from metamotivo.envs.balisong.rewards import knife_state_from_physics
from metamotivo.envs.balisong.tasks import TASKS
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig
from metamotivo.evaluations.balisong import EVAL_TASKS, knife_phase
from scripts.balisong.play_zero_shot import load_transitions

# clip name -> (eval task, start set)
CLIPS = {
    "hold": ("hold", "rest_closed"),  # knife kept in the hand; the agent mostly opens it first
    "open": ("open", "rest_closed"),  # closed knife resting on the palm -> both handles open
    "catch_open": ("open", "air"),  # knife tossed above the hand -> caught and opened
    "close": ("close", "open_expert"),  # open knife held in the hand -> closed
    "flip": ("flip", "rest_closed"),  # repeated openings / closings
    "flip_long": ("flip", "rest_closed"),  # the same, for a long continuous run (use a larger --episode_steps)
}


@dataclasses.dataclass
class Args:
    model: str = "checkpoints/balisong/td_jepa_c_bc3/model"
    data: str = "datasets/balisong_c_v3/buffer"  # reward-inference transitions (the model's training data)
    out_dir: str = "runs/td_jepa_balisong/blender"
    clips: tuple[str, ...] = tuple(CLIPS)
    num_episodes: int = 600
    num_inference_samples: int = 50_000
    close_bank: str = "datasets/balisong_starts/open_expert_partclosed.pt"
    num_rollouts: int = 256  # candidates per clip
    episode_steps: int = 300
    tail_steps: int = 100  # keep this many steps after success (open / close / catch) so the clip ends on a still pose
    min_success_step: int = 20  # skip rollouts that succeed almost at once (e.g. an air start that is already open)
    device: str = "cuda:0"
    seed: int = 3


def visual_geoms(m: mujoco.MjModel) -> list[int]:
    """Visual-only geoms (group 1, no collisions) of the hand and knife."""
    return [g for g in range(m.ngeom) if m.geom_group[g] == 1 and m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]


def geom_export(m: mujoco.MjModel, geoms: list[int]) -> tuple[dict, list[dict]]:
    arrays, info = {}, []
    for i, g in enumerate(geoms):
        body = m.body(m.geom_bodyid[g]).name
        mat = m.mat(m.geom_matid[g]).name if m.geom_matid[g] >= 0 else ""
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        d = {"name": m.geom(g).name or f"geom{g}", "body": body, "material": mat, "rgba": [float(x) for x in rgba],
             "type": int(m.geom_type[g]), "size": [float(x) for x in m.geom_size[g]]}
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            va, vn = m.mesh_vertadr[k], m.mesh_vertnum[k]
            fa, fn = m.mesh_faceadr[k], m.mesh_facenum[k]
            arrays[f"verts_{i}"] = m.mesh_vert[va : va + vn].astype(np.float32)
            arrays[f"faces_{i}"] = m.mesh_face[fa : fa + fn].astype(np.int32)
        info.append(d)
    return arrays, info


def poses(m: mujoco.MjModel, geoms: list[int], qpos: np.ndarray, palm_body: int) -> tuple[np.ndarray, ...]:
    """World position / quaternion (w, x, y, z) of each geom per frame, and the palm and knife positions."""
    d = mujoco.MjData(m)
    T = len(qpos)
    pos = np.zeros((T, len(geoms), 3), np.float32)
    quat = np.zeros((T, len(geoms), 4), np.float32)
    palm = np.zeros((T, 3), np.float32)
    knife = np.zeros((T, 3), np.float32)
    kb = m.body("knife/balisong").id
    q = np.zeros(4)
    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_kinematics(m, d)
        for i, g in enumerate(geoms):
            pos[t, i] = d.geom_xpos[g]
            mujoco.mju_mat2Quat(q, d.geom_xmat[g])
            quat[t, i] = q
        palm[t], knife[t] = d.xpos[palm_body], d.xpos[kb]
    return pos, quat, palm, knife


@torch.no_grad()
def main(a: Args) -> None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = TDJEPAModel.load(a.model, device="cuda" if a.device.startswith("cuda") else a.device)
    model.eval()
    N, T = a.num_rollouts, a.episode_steps
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=a.device, seed=a.seed, episode_steps=T,
                                            reset=ResetConfig(p_rest_closed=1.0, p_rest_open=0.0, p_air=0.0, state_bank_size=4096)))
    env.reward_fn = lambda s, act: torch.zeros(len(act), device=env.device)
    banks = {"rest_closed": (env.bank_qpos, env.bank_qvel, env.bank_act)}
    env.cfg.reset = dataclasses.replace(TASKS["open"].reset, p_rest_closed=0.0, p_rest_open=0.0, p_air=1.0, state_bank_size=4096)
    env.build_state_bank(4096)
    banks["air"] = (env.bank_qpos, env.bank_qvel, env.bank_act)
    b = torch.load(a.close_bank, map_location=env.device)
    keep = ~b["partial"].bool() if "partial" in b else torch.ones(len(b["qpos"]), dtype=torch.bool, device=env.device)
    banks["open_expert"] = (b["qpos"][keep], b["qvel"][keep], b["act"][keep])

    next_obs, next_phys = load_transitions(dataclasses.replace(a, seed=1))  # same inference set as play_zero_shot
    s_data = knife_state_from_physics(env.mj_model, next_phys)
    m, nq = env.mj_model, env.mj_model.nq
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    print(f"{len(geoms)} visual geoms exported", flush=True)

    summary = {}
    for clip in a.clips:
        name, start = CLIPS[clip]
        task = EVAL_TASKS[name]
        z = model.reward_inference(torch.as_tensor(next_obs), task.reward(s_data).reshape(-1, 1).float()).reshape(1, -1)
        torch.manual_seed(a.seed)
        bq, bv, ba = banks[start]
        j = torch.randint(0, len(bq), (N,), device=env.device)
        env.reset()
        obs = env.reset_to(torch.ones(N, dtype=torch.bool, device=env.device), bq[j], bv[j], ba[j])
        qpos = np.zeros((T + 1, N, nq))
        qpos[0] = env.qpos.cpu().numpy()
        start_closed = env.qpos[:, env.kq + 7 : env.kq + 9].max(-1).values < np.radians(40)
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        ret, n_cut, half = (torch.zeros(N, device=env.device) for _ in range(3))
        last_phase = torch.full((N,), -1, dtype=torch.long, device=env.device)
        first_succ = torch.full((N,), -1, dtype=torch.long, device=env.device)
        dropped = torch.zeros(N, dtype=torch.bool, device=env.device)
        for t in range(1, T + 1):
            act = model.act(obs.to(model.device), z.expand(N, -1), mean=True).to(env.device)
            obs, term, trunc, inf = env.step(act)
            s = inf["state"]
            phase = knife_phase(s)
            half += (alive & (phase >= 0) & (last_phase >= 0) & (phase != last_phase)).float()
            last_phase = torch.where(alive & (phase >= 0), phase, last_phase)
            succ = (half >= task.min_half_flips) if task.min_half_flips > 0 else task.success(s)
            first_succ = torch.where((first_succ < 0) & succ & alive, torch.full_like(first_succ, t), first_succ)
            ret += task.reward(s) * alive
            n_cut += (s["blade_contact"] > 0).float() * alive
            dropped |= term & alive
            k = alive.cpu().numpy()
            qpos[t] = np.where(k[:, None], inf["final_physics"][:, :nq].cpu().numpy(), qpos[t - 1])
            alive &= ~(term | trunc)
        ok = (first_succ >= a.min_success_step) & ~dropped
        if name == "hold":  # held from the first step on
            ok = (first_succ >= 0) & ~dropped
        if start == "air":  # a real catch: the knife starts closed (or nearly) and off the hand
            ok &= start_closed
        # flips: more half-flips first (a blade graze of a step or two does not show), else cleanest then best reward
        score = ok.float() * 1e6 + (half * 1e3 - n_cut * 2e2 if name == "flip" else -n_cut * 1e3) + ret
        best = int(score.argmax())
        end = T if name == "flip" or first_succ[best] < 0 else min(T, int(first_succ[best]) + a.tail_steps)
        traj = qpos[: end + 1, best]
        pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
        np.savez_compressed(out / f"{clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife,
                            dt=np.float32(env.cfg.control_dt))
        summary[clip] = {"task": name, "start": start, "success_rate": float(ok.float().mean()), "rollout": best,
                         "success_step": int(first_succ[best]), "frames": len(traj), "blade_on_hand_steps": int(n_cut[best]),
                         "half_flips": int(half[best]), "reward": float(ret[best])}
        print(f"{clip}: {summary[clip]}", flush=True)
    (out / "clips.json").write_text(json.dumps({"model": a.model, "data": a.data, "clips": summary}, indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
