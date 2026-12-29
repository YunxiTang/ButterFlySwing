"""Can the Sharpa hand keep a chaplin going? A feasibility check with hand-written controllers, no learning of a policy.

Chaplin: the knife orbits the index finger, which sits in the corner of a V made by the blade (folded into the bite
handle, so the finger touches the blunt spine) and the safe handle. The knife starts already spinning on the finger, and
the hand moves in small circles, like a hula hoop. The few controller parameters are tuned by the cross-entropy method.

Controllers (all go through the env's normal position targets, action limits and 100 Hz control rate):
    passive  the hand holds still (control: how long does the initial spin last by itself?)
    open     a circle of fixed size and frequency, no feedback
    locked   a circle that leads the knife's measured orbit angle by a fixed phase, with feedback on spin speed and on
             the knife's position along the finger

    systemd-run --user --scope -p MemoryMax=24G --quiet .venv/bin/python -m scripts.balisong.chaplin_feasibility \
        --sharpa_root ../third_party/sharpa-urdf-usd-xml
"""

import dataclasses
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig, quat_to_mat

# name: (mean, std, low, high) of the initial search distribution
PARAMS = {
    "mcp_fe": (0.1, 0.2, -0.17, 1.0),
    "mcp_aa": (0.0, 0.1, -0.34, 0.34),
    "pip": (0.15, 0.2, 0.0, 1.2),
    "dip": (0.1, 0.15, 0.0, 1.0),
    "s0": (0.0, 0.01, -0.025, 0.02),  # m, knife plane along the distal phalanx, from its joint
    "v_angle": (1.75, 0.2, 1.0, 2.6),  # rad, angle between the blade and the safe handle at the start
    "omega0": (19.0, 3.0, 7.0, 32.0),  # rad/s, initial spin (the video shows about 19)
    "amp": (0.03, 0.015, 0.0, 0.06),  # m, commanded circle radius
    "phase": (1.5, 1.5, -6.3, 6.3),  # rad, lead of the commanded circle over the knife's orbit angle
    "omega_ref": (20.0, 3.0, 10.0, 32.0),  # rad/s, wanted spin (locked) or circle frequency (open)
    "k_omega": (0.002, 0.002, -0.005, 0.01),  # m per rad/s
    "pitch0": (0.0, 0.2, -0.8, 0.8),
    "roll0": (0.0, 0.2, -0.8, 0.8),
    "k_pitch": (0.0, 5.0, -30.0, 30.0),  # rad per m of drift along the finger
    "k_roll": (0.0, 5.0, -30.0, 30.0),
    "amp0": (0.01, 0.01, 0.0, 0.04),  # m, the hand starts already moving on a circle of this radius ...
    "phase0": (0.0, 1.5, -6.3, 6.3),  # rad, ... this far ahead of the knife's orbit angle
    # the index finger circles too (two knuckle joints, each with its own size and lead); it is much quicker than the base
    "amp_fe": (0.1, 0.1, 0.0, 0.5),  # rad
    "phase_fe": (0.0, 1.8, -6.3, 6.3),
    "amp_aa": (0.1, 0.1, 0.0, 0.35),  # rad
    "phase_aa": (0.0, 1.8, -6.3, 6.3),
}
NAMES = list(PARAMS)
CAUSES = ("stalled", "V too open", "V closed", "blade left its handle", "slid along finger", "tilted", "finger left the corner")
# the joints that the parameters mcp_fe, mcp_aa, pip and dip set; the first two also make the finger's circles
JOINTS = {"index": ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"), "thumb": ("thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP", "thumb_CMC_FE")}
TILT = {"index": ("pitch_joint", "roll_joint"), "thumb": ("pitch_joint", "yaw_joint")}  # joints of the base that tilt the finger
MIN_SPIN = 6.0  # rad/s; slower than this (averaged over about 0.2 s) is hanging, not a chaplin
COMBOS = [(spin, side) for spin in (1, -1) for side in (1, -1)]  # orbit direction, which face of the knife is outward


@dataclasses.dataclass
class Args:
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    out: str = "runs/chaplin_feasibility"
    controllers: tuple[str, ...] = ("open", "locked")
    num_envs: int = 4096
    repeats: int = 8  # random starts per candidate
    generations: int = 20
    seconds: float = 3.0
    test_seconds: float = 6.0
    friction: float | None = None  # sliding friction of every hand and knife geom; None keeps the models' values
    finger: str = "index"  # or "thumb": the same trick round the thumb, the core of a thumb rollover
    finger_up: float | None = None  # degrees above horizontal of the fingertip; keeps it within 6 degrees of this
    hinge_friction: float | None = None  # N*m, dry friction of both handle pivots (model: 8e-4); 2 locks them
    device: str = "cuda:0"
    seed: int = 0


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    out = np.zeros((len(R), 4))
    for i, r in enumerate(R.double().cpu().numpy()):
        mujoco.mju_mat2Quat(out[i], r.reshape(-1))
    return torch.as_tensor(out, device=R.device, dtype=R.dtype)


def wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


class Chaplin:
    def __init__(self, a: Args):
        self.a = a
        # the env's own reset bank is not used here, so keep it small
        reset = ResetConfig(p_rest_closed=1.0, p_rest_open=0.0, p_air=0.0, state_bank_size=256)
        self.env = env = BalisongWarpEnv(BalisongEnvConfig(num_envs=a.num_envs, device=a.device, sharpa_root=a.sharpa_root, reset=reset, seed=a.seed))
        m = env.mj_model
        self.dev, self.N, self.dt = env.device, a.num_envs, env.cfg.control_dt
        self.act = {m.actuator(i).name.removeprefix("right_").removesuffix("_ctrl"): i for i in range(m.nu)}
        self.dp = m.body(f"right_{a.finger}_DP").id
        p = env.cfg.knife
        self.p = p
        self.contact_pos = env.wp.to_torch(env.d.contact.pos)
        index = [b for b in range(m.nbody) if f"right_{a.finger}" in m.body(b).name]
        self.other_hand_geom = env.hand_geom & ~torch.as_tensor(np.isin(m.geom_bodyid, index), device=self.dev)
        if a.friction is not None:
            f = env.wp.to_torch(env.m.geom_friction)
            f[..., 0] = a.friction
        if a.hinge_friction is not None:
            f = env.wp.to_torch(env.m.dof_frictionloss)
            f[..., env.kv + 6 : env.kv + 8] = a.hinge_friction

    # ------------------------------------------------------------------------------------------ geometry

    def finger(self):
        """Origin and axis (world) of the distal phalanx, and two world vectors spanning the plane across it."""
        o = self.env.xpos[:, self.dp]
        axis = quat_to_mat(self.env.xquat[:, self.dp])[:, :, 0]
        up = torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand_as(axis)
        b1 = up - (up * axis).sum(-1, keepdim=True) * axis
        b1 = b1 / b1.norm(dim=-1, keepdim=True)
        return o, axis, b1, torch.linalg.cross(axis, b1)

    def com_local(self, hinge: torch.Tensor) -> torch.Tensor:
        p, d = self.p, self.p.pivot_offset
        r = p.handle_length / 2 - p.pivot_inset
        bite, safe = hinge[:, 0], hinge[:, 1]
        x = p.blade_mass * 0.045 + p.handle_mass * r * (bite.cos() + safe.cos())
        y = p.handle_mass * (r * (safe.sin() - bite.sin()) + d - d)
        return torch.stack([x, y, torch.zeros_like(x)], -1) / (p.blade_mass + 2 * p.handle_mass)

    def track(self):
        """Orbit angle, position of the knife along the finger, and whether the finger is inside the V."""
        env = self.env
        o, axis, b1, b2 = self.finger()
        k = env.xpos[:, env.knife_body_id]
        R = quat_to_mat(env.xquat[:, env.knife_body_id])
        hinge = env.qpos[:, env.kq + 7 : env.kq + 9]
        z = R[:, :, 2]
        cos = (z * axis).sum(-1)
        safe_cos = torch.where(cos.abs() < 0.2, torch.full_like(cos, 0.2), cos)
        s = ((k - o) * z).sum(-1) / safe_cos  # where the finger axis crosses the knife plane
        q = (R.transpose(-1, -2) @ (o + s[:, None] * axis - k)[..., None]).squeeze(-1)  # that point in the knife frame
        com = k + (R @ self.com_local(hinge)[..., None]).squeeze(-1) - (o + s[:, None] * axis)
        phi = torch.atan2((com * b2).sum(-1), (com * b1).sum(-1))
        th = hinge[:, 1]
        in_v = (q[:, 1] > 0.005) & (q[:, 0] * th.sin() - (q[:, 1] - self.p.pivot_offset) * th.cos() > 0) & (q[:, :2].norm(dim=-1) < 0.06)
        # why the knife is no longer on the finger, in the order of CAUSES (after "stalled"); several can hold at once
        self.bad = torch.stack([th > 2.97, th < 0.35, hinge[:, 0] > 1.0, (s < -0.045) | (s > 0.032), cos.abs() < 0.5, ~in_v], -1)
        return phi, s, ~self.bad.any(-1) & torch.isfinite(phi)

    def contacts(self):
        """Per world: does the cutting edge or tip touch the hand, does the knife touch anything but the index finger."""
        env = self.env
        n = int(env.nacon[0].item())
        edge, other = (torch.zeros(self.N, device=self.dev) for _ in range(2))
        if n:
            g, w = env.contact_geom[:n].long(), env.contact_world[:n].long()
            near = env.contact_dist[:n] < 0
            cut = near & ((env.blade_geom[g[:, 0]] & env.hand_geom[g[:, 1]]) | (env.hand_geom[g[:, 0]] & env.blade_geom[g[:, 1]]))
            R = quat_to_mat(env.xquat[w, env.knife_body_id])
            q = (R.transpose(-1, -2) @ (self.contact_pos[:n] - env.xpos[w, env.knife_body_id])[..., None]).squeeze(-1)
            sharp = (q[:, 1] < 0) | (q[:, 0] > self.p.blade_length - self.p.tip_length)
            edge.index_add_(0, w, (cut & sharp).float())
            o = near & ((env.knife_geom[g[:, 0]] & self.other_hand_geom[g[:, 1]]) | (self.other_hand_geom[g[:, 0]] & env.knife_geom[g[:, 1]]))
            other.index_add_(0, w, o.float())
        return edge > 0, other > 0

    # ------------------------------------------------------------------------------------------ rollout

    def start(self, x: dict, spin: torch.Tensor, side: torch.Tensor, gen: torch.Generator):
        """Put the knife on the finger at a random orbit angle, spinning about the finger, touching or almost."""
        env, N, dev = self.env, self.N, self.dev
        U = lambda s: s * (2 * torch.rand(N, device=dev, generator=gen) - 1)
        tgt = torch.zeros((N, env.mj_model.nu), device=dev)
        for f in ("middle", "ring", "pinky"):
            tgt[:, self.act[f"{f}_MCP_FE"]], tgt[:, self.act[f"{f}_PIP"]], tgt[:, self.act[f"{f}_DIP"]] = 1.5, 1.6, 0.8
        if self.a.finger == "index":  # thumb tucked as far behind the knife's plane as it goes without touching the hand
            for j, v in (("CMC_FE", -0.17), ("CMC_AA", -0.34), ("MCP_FE", -0.5)):
                tgt[:, self.act[f"thumb_{j}"]] = v
        else:  # a fist, with the thumb away from it
            tgt[:, self.act["index_MCP_FE"]], tgt[:, self.act["index_PIP"]], tgt[:, self.act["index_DIP"]] = 1.5, 1.6, 0.8
            tgt[:, self.act["thumb_CMC_AA"]] = -0.3
        if "fingers" in x:  # another pose for the fingers that do not carry the knife (N, 28; the other columns are not used)
            rest = [i for n, i in self.act.items() if i >= 6 and not n.startswith(self.a.finger)]
            tgt[:, rest] = x["fingers"][:, rest]
        for n, j in zip(("mcp_fe", "mcp_aa", "pip", "dip"), JOINTS[self.a.finger]):
            tgt[:, self.act[j]] = x[n]
        pitch = x["pitch0"]
        if self.a.finger_up is not None and self.a.finger == "index":  # pitch and the flexion joints all raise the fingertip, and simply add up
            pitch = math.radians(self.a.finger_up) + pitch.clamp(-0.1, 0.1) - x["mcp_fe"] - x["pip"] - x["dip"]
        tgt[:, self.act["pitch_joint"]], tgt[:, self.act["roll_joint"]] = pitch, x["roll0"]
        tgt = torch.maximum(torch.minimum(tgt, env.act_hi), env.act_lo)
        q = torch.zeros((N, env.qpos.shape[1]), device=dev)
        q[:, env.act_qposadr] = tgt
        if self.a.finger_up is not None and self.a.finger == "thumb":  # the thumb points sideways: turn the hand until it points up
            i, up = self.act["yaw_joint"], math.sin(math.radians(self.a.finger_up)) + 0.2 * x["roll0"].clamp(-0.5, 0.5)
            grid = torch.linspace(float(env.act_lo[i]), float(env.act_hi[i]), 33, device=dev)
            off, turn = torch.full((N,), 9.0, device=dev), torch.zeros(N, device=dev)
            q[:, env.kq + 2], q[:, env.kq + 3] = 5.0, 1.0
            for v in grid:
                q[:, env.act_qposadr[i]] = v
                env.qpos[:], env.qvel[:] = q, 0
                env._forward_position()
                e = (self.finger()[1][:, 2] - up).abs()
                off, turn = torch.where(e < off, e, off), torch.where(e < off, v, turn)
            tgt[:, i] = turn
            q[:, env.act_qposadr] = tgt
        # the hand starts on its circle; e1 (the blade) is at angle `ang`, the centre of mass half a V further on
        ang = U(math.pi)
        th = (x["v_angle"] + U(0.05)).clamp(1.0, 2.6)
        if "com_angle" in x:  # chosen angle of the centre of mass (pi: hanging straight down) instead of a random one
            ang = x["com_angle"] - side * th / 2
        omega = spin * x["omega0"] * (1 + U(0.1))
        a0 = ang + side * th / 2 + spin * x["phase0"]
        q[:, env.kq + 2], q[:, env.kq + 3] = 5.0, 1.0  # knife far away while the finger is measured
        env.qpos[:], env.qvel[:], env.qacc_warmstart[:] = q, 0, 0
        env._forward_position()
        _, _, b1, b2 = (t.clone() for t in self.finger())
        self.b1, self.b2 = b1, b2  # the circles lie in this plane, across the finger
        disp = x["amp0"][:, None] * (a0.cos()[:, None] * b1 + a0.sin()[:, None] * b2)
        vel = (omega * x["amp0"])[:, None] * (-a0.sin()[:, None] * b1 + a0.cos()[:, None] * b2)
        slides = env.act_qposadr[[self.act[f"{k}_joint"] for k in "xyz"]]
        q[:, slides] = self.to_slides(disp)
        env.qpos[:] = q
        env._forward_position()
        o, axis = (t.clone() for t in self.finger()[:2])

        e3 = side[:, None] * axis
        e1 = ang.cos()[:, None] * b1 + ang.sin()[:, None] * b2
        R = torch.stack([e1, torch.linalg.cross(e3, e1), e3], -1)
        w = self.p.blade_width / 2
        d, hw = self.p.pivot_offset, self.p.handle_width / 2
        quat, s = mat_to_quat(R), x["s0"] + U(0.001)
        best = torch.zeros(N, dtype=torch.bool, device=dev)
        self.fit_radius = torch.zeros(N, device=dev)
        final_q, final_v = q.clone(), torch.zeros_like(env.qvel)
        for r in np.arange(0.005, 0.0181, 0.0005).tolist():  # grow the assumed finger radius until nothing penetrates
            cy = torch.full_like(th, w + r)
            cx = (hw + r + (cy - d) * th.cos()) / th.sin()
            c = torch.stack([cx, cy, torch.zeros_like(cx)], -1)
            k = o + s[:, None] * axis - (R @ c[..., None]).squeeze(-1)
            q[:, env.kq : env.kq + 3], q[:, env.kq + 3 : env.kq + 7] = k, quat
            q[:, env.kq + 7], q[:, env.kq + 8] = 0.0, th
            env.qpos[:], env.qvel[:] = q, 0
            env._forward_position()
            new = ~best & ~self._deep()
            final_q[new] = q[new]
            v = torch.zeros_like(final_v)
            wv = omega[:, None] * axis
            v[:, env.kv : env.kv + 3] = torch.linalg.cross(wv, k - (o + s[:, None] * axis))
            v[:, env.kv : env.kv + 3] += vel  # carried along by the hand
            v[:, slides] = self.to_slides(vel)  # the hand's joints are all 1-dof and come first, so dof address = qpos address
            v[:, env.kv + 3 : env.kv + 6] = (R.transpose(-1, -2) @ wv[..., None]).squeeze(-1)
            final_v[new] = v[new]
            self.fit_radius[new] = r
            best |= new
        env.qpos[:], env.qvel[:], env.qacc_warmstart[:] = final_q, final_v, 0
        env.ctrl[:] = tgt
        env._forward_position()
        return tgt, best

    @staticmethod
    def to_slides(d: torch.Tensor) -> torch.Tensor:
        """World displacement -> the hand's x, y, z slides (which point along world +z, +y and -x)."""
        return torch.stack([d[:, 2], d[:, 1], -d[:, 0]], -1)

    def _deep(self) -> torch.Tensor:
        env = self.env
        n = int(env.nacon[0].item())
        bad = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        if n:
            g = env.contact_geom[:n].long()
            deep = (env.knife_geom[g[:, 0]] | env.knife_geom[g[:, 1]]) & (env.contact_dist[:n] < -2e-4)
            bad[env.contact_world[:n][deep].long()] = True
        return bad

    @torch.no_grad()
    def rollout(self, x: dict, spin, side, mode: str, seconds: float, seed: int, record: int = 0) -> dict:
        env = self.env
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        tgt, placed = self.start(x, spin, side, gen)
        phi, s, on = self.track()
        phi0 = phi.clone()
        hinge0 = env.qpos[:, env.kq + 7 : env.kq + 9].clone()
        moved = torch.zeros(self.N, device=self.dev)  # furthest either hinge gets from its start while on the finger
        alive = placed & on
        T = int(round(seconds / self.dt))
        turns, life, omega = torch.zeros(self.N, device=self.dev), torch.zeros(self.N, device=self.dev), spin * x["omega0"]
        edge, other = torch.zeros_like(alive), torch.zeros_like(alive)
        slow = omega.abs()  # spin averaged over about 0.2 s
        cause = torch.full((self.N,), -1, device=self.dev)
        late = torch.zeros_like(turns)  # turns in the second half
        saved = []
        for t in range(T):
            c = tgt.clone()
            if mode != "passive":
                if mode == "locked":
                    a = phi + spin * x["phase"]
                    r = x["amp"] + x["k_omega"] * (x["omega_ref"] - omega * spin)
                    ds = s - x["s0"]
                    c[:, self.act[TILT[self.a.finger][0]]] += x["k_pitch"] * ds
                    c[:, self.act[TILT[self.a.finger][1]]] += x["k_roll"] * ds
                else:
                    a = phi0 + spin * (x["omega_ref"] * t * self.dt + x["phase"])
                    r = x["amp"]
                r = r.clamp(0, 0.06)
                circle = (r * a.cos())[:, None] * self.b1 + (r * a.sin())[:, None] * self.b2
                c[:, [self.act[f"{k}_joint"] for k in "xyz"]] = self.to_slides(circle)
                c[:, self.act[JOINTS[self.a.finger][0]]] += x["amp_fe"] * (a + spin * x["phase_fe"]).cos()
                c[:, self.act[JOINTS[self.a.finger][1]]] += x["amp_aa"] * (a + spin * x["phase_aa"]).cos()
            env.ctrl[:] = torch.maximum(torch.minimum(torch.nan_to_num(c), env.act_hi), env.act_lo)
            torch.cuda.synchronize(self.dev)
            env.wp.capture_launch(env._step_graph)
            env.wp.synchronize_device(env.cfg.device)
            new, s, on = self.track()
            d = torch.nan_to_num(wrap(new - phi))
            omega = 0.8 * omega + 0.2 * d / self.dt
            slow = 0.95 * slow + 0.05 * d * spin / self.dt
            stalled = slow < MIN_SPIN
            ended = alive & (stalled | ~on | ~torch.isfinite(env.qpos).all(-1))
            why = torch.cat([stalled[:, None], self.bad], -1).float().argmax(-1)
            cause[ended] = why[ended]
            alive &= ~ended
            phi = torch.nan_to_num(new)
            s = torch.nan_to_num(s)
            turns += alive * d * spin / (2 * math.pi)
            late += (alive & (t >= T // 2)) * d * spin / (2 * math.pi)
            life += alive * self.dt
            dh = torch.nan_to_num(env.qpos[:, env.kq + 7 : env.kq + 9] - hinge0).abs().max(-1).values
            moved = torch.where(alive, torch.maximum(moved, dh), moved)
            e, o = self.contacts()
            edge |= e & alive
            other |= o & alive
            if record:
                saved.append(torch.cat([env.qpos[:record], alive[:record, None].float()], -1).cpu())
        self.up = torch.asin(self.finger()[1][:, 2].clamp(-1, 1))
        out = {"life": life, "turns": turns, "late": late, "alive": alive, "placed": placed, "edge": edge, "other": other, "cause": cause, "hinge_moved": moved}
        if record:
            out["qpos"] = torch.stack(saved).numpy()
        return out


def success(r: dict, seconds: float) -> torch.Tensor:
    """Still on the finger at the end, still turning at 1 turn/s or more in the second half, and no edge contact."""
    return r["alive"] & (r["late"] >= seconds / 2) & ~r["edge"]


def main(a: Args) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sim = Chaplin(a)
    dev, N = sim.dev, a.num_envs
    print(f"env ready in {time.time() - t0:.0f}s", flush=True)
    torch.manual_seed(a.seed)
    lo, hi = (torch.tensor([PARAMS[n][i] for n in NAMES], device=dev) for i in (2, 3))
    C, K = len(COMBOS), N // (len(COMBOS) * a.repeats)
    rep = lambda t: t.repeat_interleave(a.repeats, 0)
    combo = torch.arange(C, device=dev).repeat_interleave(K)
    signs = torch.tensor(COMBOS, device=dev, dtype=torch.float32)
    results = {"args": dataclasses.asdict(a), "params": NAMES}

    for mode in a.controllers:
        mu = torch.tensor([PARAMS[n][0] for n in NAMES], device=dev).repeat(C, 1)
        sd = torch.tensor([PARAMS[n][1] for n in NAMES], device=dev).repeat(C, 1)
        sd0 = sd.clone()
        for g in range(a.generations):
            X = mu[combo] + sd[combo] * torch.randn(C * K, len(NAMES), device=dev)
            X[::K] = mu  # keep the current mean in the population
            X = torch.maximum(torch.minimum(X, hi), lo)
            x = dict(zip(NAMES, rep(X).T))
            sg = rep(signs[combo])
            r = sim.rollout(x, sg[:, 0], sg[:, 1], mode, a.seconds, seed=1000 + g)
            # turns are what counts (at most 4 per second); staying on the finger without turning ends the attempt
            f = r["turns"].clamp(0, 4 * a.seconds) / a.seconds + success(r, a.seconds).float() - 0.3 * r["edge"].float()
            f = f.view(C, K, a.repeats).mean(-1)
            top = f.topk(max(K // 8, 4), 1).indices
            E = X.view(C, K, -1).gather(1, top[..., None].expand(-1, -1, len(NAMES)))
            mu = 0.2 * mu + 0.8 * E.mean(1)
            sd = torch.maximum(0.3 * sd + 0.7 * E.std(1), 0.03 * sd0)
            life = r["turns"].view(C, K, -1).mean(-1).max(1).values
            suc = success(r, a.seconds).float().view(C, K, -1).mean(-1).max(1).values
            print(f"[{mode}] gen {g:2d} placed {r['placed'].float().mean():.2f} best turns {[f'{v:.2f}' for v in life.tolist()]} "
                  f"success {[f'{v:.2f}' for v in suc.tolist()]} ({time.time() - t0:.0f}s)", flush=True)

        # re-run the last elites and the mean on new starts, keep the best of each combo ...
        E[:, 0] = mu
        n_e = E.shape[1]
        reps = N // (C * n_e)
        full = lambda t: torch.cat([t, t[-1:].expand(N - len(t), *t.shape[1:])])  # pad to N worlds
        X = full(E.reshape(C * n_e, -1).repeat_interleave(reps, 0))
        sg = full(signs.repeat_interleave(n_e * reps, 0))
        r = sim.rollout(dict(zip(NAMES, X.T)), sg[:, 0], sg[:, 1], mode, a.seconds, seed=55)
        pick = r["turns"][: C * n_e * reps].view(C, n_e, reps).mean(-1).argmax(1)
        mu = E[torch.arange(C, device=dev), pick]
        # ... and test it on other new starts, next to the same starts with the hand still
        X = mu[torch.arange(C, device=dev).repeat_interleave(N // C)]
        sg = signs[torch.arange(C, device=dev).repeat_interleave(N // C)]
        x = dict(zip(NAMES, X.T))
        for m in (mode, "passive"):
            r = sim.rollout(x, sg[:, 0], sg[:, 1], m, a.test_seconds, seed=99)
            rows = []
            for c in range(C):
                i = slice(c * N // C, (c + 1) * N // C)
                rows.append({"spin": COMBOS[c][0], "side": COMBOS[c][1], "n": N // C, "placed": r["placed"][i].float().mean().item(),
                             "success": success(r, a.test_seconds)[i].float().mean().item(), "on_finger_at_end": r["alive"][i].float().mean().item(),
                             "median_life_s": r["life"][i].median().item(), "median_turns": r["turns"][i].median().item(),
                             "edge_contact": r["edge"][i].float().mean().item(), "other_finger_contact": r["other"][i].float().mean().item(),
                             "ended_by": {k: round((r["cause"][i] == j).float().mean().item(), 2) for j, k in enumerate(CAUSES) if (r["cause"][i] == j).any()},
                             "hinge_moved_deg": math.degrees(r["hinge_moved"][i].median().item()),
                             "finger_up_deg": math.degrees(sim.up[i].median().item()), "fit_radius_mm": 1000 * sim.fit_radius[i].median().item()})
                print(f"TEST tuned for {mode}, run as {m}: {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()})}", flush=True)
            results[f"{mode}/{m}"] = rows
        results[f"{mode}/mean"] = mu.tolist()
        torch.save({"mode": mode, "names": NAMES, "combos": COMBOS, "mean": mu.cpu()}, out / f"{mode}.pt")
        (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
