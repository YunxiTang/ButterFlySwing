"""One list of tricks with chaplins in the middle, exported for blender_render.py: the knife is caught out of the spin by the
opening commanded after it.

The five tricks and the chaplin run in two simulators, so a world changes simulator at every chaplin and after it; many
worlds do the list and one that finishes it is kept, with the fewest steps of blade contact. One six-trick policy
(distill_six.py) does it all; with --experts the catch expert and the practised five-trick policy act after a chaplin.

    MUJOCO_GL=egl python -m scripts.balisong.export_exit --out_dir runs/exit_clips --clip exit_01 \
        --tricks open close chaplin open rollover close chaplin open_rev close_rev
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from scripts.balisong.chain_experts import CappedExpert, Expert
from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.distill_six import ChaplinWorlds, ExitWorlds, five_obs, load_policy
from scripts.balisong.export_blender import geom_export, poses, visual_geoms
from scripts.balisong.export_six import place
from scripts.balisong.trick_sequences import OPENS, TRICKS


@dataclasses.dataclass
class Args:
    out_dir: str
    clip: str = "exit_01"
    tricks: tuple[str, ...] = ("open", "close", "chaplin", "open", "rollover", "close", "chaplin", "open_rev", "close_rev")
    checkpoint: str = "checkpoints/balisong/six_tricks/six_tricks.pt"
    experts: bool = False
    exit_five: str = "checkpoints/balisong/chaplin_exit/five_after_gentle.pt"
    catch_open: str = "checkpoints/balisong/chaplin_exit/catch_open_gentle.pt"
    catch_cap: float = 0.8  # share of the arm's limits that the catch expert was trained to stay within; 0: no cap
    catch_close: str | None = None  # needed for a closing right after a chaplin
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup_gentle.pt"  # only for the environment: the experts do not act
    worlds: int = 1024
    spin_steps: int = 200  # how long each chaplin spins before the next command,
    spin_more: int = 20  # plus up to this (another one in every world): the catch works better at some points of the turn
    after_steps: int = 40  # shown after the last trick, which stays commanded
    seed: int = 6


@torch.no_grad()
def main(a: Args) -> None:
    dev, N, out = "cuda:0", a.worlds, Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    ac = load_policy(a.checkpoint, dev)
    seq, cha = ExitWorlds(N, dev, a.seed, back=0.0), ChaplinWorlds(a.pickup, N, dev, a.seed, 10**9)
    env, usual = seq.env, dataclasses.replace(seq.env.cfg, drop_below=type(seq.env.cfg)().drop_below, drop_distance=type(seq.env.cfg)().drop_distance)
    wide = env.cfg
    if a.experts:
        after, catch = load_policy(a.exit_five, dev), [CappedExpert(p, env, a.catch_cap, 0.03) if a.catch_cap else Expert(p, dev) for p in (a.catch_open, a.catch_close) if p]
    everyone, i = torch.ones(N, dtype=torch.bool, device=dev), torch.arange(N, device=dev)
    alive, cost = everyone.clone(), torch.zeros(N, device=dev)
    q, v, u = env.qpos.clone(), env.qvel.clone(), env.ctrl.clone()
    track = [[env.qpos.cpu().numpy()]]  # per part, frames of all worlds
    starts, given, shares = [torch.zeros(N, dtype=torch.long, device=dev)], [], []  # last frame of each part; command times within it
    parts, x = [], list(a.tricks)
    while x:  # runs of the five tricks between chaplins
        if x[0] == "chaplin":
            parts.append(["chaplin"])
            x = x[1:]
        else:
            n = x.index("chaplin") if "chaplin" in x else len(x)
            parts.append(x[:n])
            x = x[n:]
    for p, part in enumerate(parts):
        frames, end = [], torch.zeros(N, dtype=torch.long, device=dev)
        if part == ["chaplin"]:
            place(cha, q, v, u)
            entry, spin = torch.full((N,), -1, device=dev), a.spin_steps + torch.randint(0, a.spin_more + 1, (N,), device=dev)
            for t in range(cha.p.pickup_steps + a.spin_steps + a.spin_more):
                _, done, _ = cha.step(ac.act(cha.six_obs(), True))
                frames.append(cha.env.qpos.cpu().numpy())
                running = end == 0
                alive &= ~(done & running)
                entry = torch.where((entry < 0) & cha.mode, t + 1, entry)
                cost += running * cha.sim.contacts()[0]
                now = running & (entry > 0) & (t + 1 == entry + spin)
                end[now] = t + 1
                q[now], v[now], u[now] = cha.env.qpos[now], cha.env.qvel[now], cha.env.ctrl[now]
            alive &= end > 0
            given.append(torch.zeros(N, 1, dtype=torch.long, device=dev))
        else:
            K, last, spun = len(part), p == len(parts) - 1, p > 0
            env.cfg = wide if spun else usual
            seq.obs = env.reset_to(everyone, q, v, u)
            seq.state, seq.any_way[:], seq.limit = env.knife_state(), spun, 300
            seq.streak[:], seq.since[:], seq.wrong[:] = 0, 0, 0
            for j in (*seq.judges, *(catch if a.experts else [])):
                j.reset(None, seq.state)
            plan = torch.tensor([TRICKS.index(k) for k in (*part, part[-1])], device=dev)
            n, when = torch.zeros(N, dtype=torch.long, device=dev), torch.zeros((N, K), dtype=torch.long, device=dev)
            seq.cmd = plan[n]
            for t in range(200 * K):
                if not (alive & (end == 0)).any():
                    break
                if not a.experts or not spun:
                    act = ac.act(five_obs(seq), True)
                else:
                    c = catch[0] if part[0] in [TRICKS[k] for k in OPENS] else catch[1]
                    act = torch.where((n == 0)[:, None], c.act(seq.obs, True).clamp(-1, 1), after.act(commanded_obs(seq), True))
                seq.switch_after = torch.where(n < K, 10, 10**6)  # the last trick stays commanded
                o = seq.step(act)
                frames.append(o["final_physics"][:, : env.mj_model.nq].cpu().numpy())
                running = end == 0
                alive &= ~(running & (o["dropped"] | o["late"]))
                cost += running * o["cut"]
                ok = running & o["success"] & alive & (n < K)
                when[i[ok], n[ok]] = t + 1
                n += ok
                now = running & (n == K) & (t + 1 >= when[:, -1] + a.after_steps * last)
                end[now] = t + 1
                q[now], v[now], u[now] = env.qpos[now], env.qvel[now], env.ctrl[now]
                seq.cmd = plan[n]
            alive &= end > 0
            given.append(torch.cat([torch.zeros_like(when[:, :1]), when[:, :-1]], 1))
        track.append(frames)
        starts.append(end)
        shares.append(round(alive.float().mean().item(), 4))
        print("after", part, "still going:", shares[-1], flush=True)
    assert alive.any()
    b = int((alive.float() * 1e6 - cost).argmax())
    traj, times, now = [track[0][0][b]], [], 0
    for k in range(len(parts)):
        e = int(starts[k + 1][b])
        traj += [f[b] for f in track[k + 1][:e]]
        times += [now + int(z) for z in given[k][b]]
        now += e
    m, traj = env.mj_model, np.stack(traj)
    geoms = visual_geoms(m)
    arrays, info = geom_export(m, geoms)
    np.savez_compressed(out / "geometry.npz", **arrays)
    (out / "geometry.json").write_text(json.dumps(info))
    pos, quat, palm, knife = poses(m, geoms, traj, env.palm_id)
    np.savez_compressed(out / f"{a.clip}.npz", qpos=traj.astype(np.float32), pos=pos, quat=quat, palm=palm, knife=knife, dt=np.float32(env.cfg.control_dt))
    s = {"checkpoint": a.checkpoint, "after_the_chaplin": "the same policy" if not a.experts else [a.catch_open, a.catch_close, a.exit_five], "tricks": a.tricks,
         "given_at_step": times, "worlds": N, "still_going_after_each_part": dict(zip((" ".join(f"{k + 1}:{'+'.join(y)}".split()) for k, y in enumerate(parts)), shares)),
         "clip_blade_contact_steps": int(cost[b]), "steps": len(traj), "largest_joint_jump": round(float(np.abs(np.diff(traj[:, :28], axis=0)).max()), 3)}
    (out / f"{a.clip}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
