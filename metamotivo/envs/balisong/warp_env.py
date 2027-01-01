"""Batched GPU environment: Sharpa Wave hand + balisong, simulated with MuJoCo Warp.

Everything stays on the GPU as torch tensors that alias the MJWarp arrays (zero copy).

Action (28, in [-1, 1]): position targets for every actuator.
    - 6 float-base dofs (x, y, z, roll, pitch, yaw), relative to the home pose:
      +-base_trans_range metres and +-base_rot_range radians
    - 22 finger joints, mapped onto the full joint range

Observation (105), knife quantities expressed in the palm frame:
    hand_qpos 28 | hand_qvel 28 | knife_pos 3 | knife_rot6d 6 | knife_linvel 3 | knife_angvel 3 |
    hinge sin/cos 4 | hinge_vel 2 | prev_action 28

Physics (73) = [qpos (37), qvel (36)]: the full simulator state, stored with every transition so
rewards for any trick can be recomputed offline (zero-shot reward inference / relabeling).

Episodes end when the knife is dropped (terminated) or after episode_steps (truncated). Finished
or numerically unstable worlds are reset automatically inside step().
"""

from __future__ import annotations

import dataclasses
import math

import mujoco
import numpy as np
import torch

from .knife import BalisongParams
from .scene import KNIFE_PREFIX, build_scene

PALM_BODY = "right_hand_C_MC"
THUMB_BODIES = ("right_thumb_PP", "right_thumb_DP")  # proximal and distal phalanx, both along their own +x
THUMB_TIP = 0.034  # m, from the distal phalanx's origin to the end of the thumb
INDEX_BODIES = ("right_index_PP", "right_index_DP")
INDEX_TIP = 0.030
SPINE_Y = 0.008  # m, knife frame: blade contacts above this are on the (blunt) spine; the blade reaches 0.0125
N_HAND = 28
OBS_LAYOUT = {
    "hand_qpos": 28,
    "hand_qvel": 28,
    "knife_pos": 3,
    "knife_rot6d": 6,
    "knife_linvel": 3,
    "knife_angvel": 3,
    "hinge_sincos": 4,
    "hinge_vel": 2,
    "prev_action": 28,
}
OBS_DIM = sum(OBS_LAYOUT.values())


BLADE_GEOMS = ("blade", "blade_tip")  # knife collision geoms that count as the sharp part (not the tang)


def blade_and_hand_geoms(mjm: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks over geoms: the blade's collision geoms, and every colliding geom of the hand."""
    blade = {mjm.geom(KNIFE_PREFIX + n).id for n in BLADE_GEOMS}
    hand_root = mjm.body(PALM_BODY).rootid
    collides = (mjm.geom_contype != 0) | (mjm.geom_conaffinity != 0)
    is_blade = np.array([g in blade for g in range(mjm.ngeom)])
    is_hand = (mjm.body_rootid[mjm.geom_bodyid] == hand_root) & collides
    return is_blade, is_hand


# what the arm carrying the hand can do: speed (m/s), acceleration (m/s^2), turning speed (rad/s) and its rate (rad/s^2)
ARM_LIMITS = (1.7, 13.0, 2.5, 25.0)
BASE_LAG = (0.11,) * 3 + (0.186,) * 3  # s, damping / stiffness of the base's actuators: targets lead the planned motion by this


def limit_base(x: torch.Tensor, v: torch.Tensor, goal: torch.Tensor, share: float, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of the planned base motion (N, 6) towards its goal within `share` of the arm's speed and acceleration."""
    out = []
    for i in range(2):
        j = slice(3 * i, 3 * i + 3)
        vm, am = ARM_LIMITS[2 * i] * share, ARM_LIMITS[2 * i + 1] * share
        d = goal[:, j] - x[:, j]
        r = d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        want = d / r * torch.minimum((2 * 0.8 * am * r).sqrt(), r / (2 * dt)).clamp(max=vm)
        dv = want - v[:, j]
        out.append(v[:, j] + dv * (am * dt / dv.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1))
    v = torch.cat(out, -1)
    return x + v * dt, v


@dataclasses.dataclass
class ResetConfig:
    # mixture of initial-state families (normalized internally)
    p_rest_closed: float = 0.15  # closed knife lying along the fingers
    p_rest_open: float = 0.15  # open knife lying across the palm
    p_air: float = 0.70  # knife mid-air above the hand, random hinges / spin / velocity
    # hand
    finger_noise: float = 0.35  # fraction of each finger joint range (from straight)
    base_trans_noise: float = 0.01
    base_rot_noise: float = 0.15
    # rest modes
    rest_pos_noise: float = 0.01
    rest_yaw_noise: float = 0.3
    # air mode: knife origin (pivot) sampled in a box in the palm frame
    # (palm frame: +x = palm normal, +z = towards the fingertips; the closed knife rests at z = 0.15).
    # Tightened from z 0..0.15, linvel std 0.3, angvel std 8 (dataset C v3 and earlier): a pivot over the
    # wrist end of the palm (z < 0.06) or a fast tumble is a throw nothing can catch, not a knife in flight
    # during a trick. On the old starts, that subset roughly halves the open expert's drops (32% -> 17%).
    air_lo: tuple[float, float, float] = (0.04, -0.035, 0.06)
    air_hi: tuple[float, float, float] = (0.10, 0.035, 0.15)
    air_linvel_std: float = 0.2
    air_angvel_std: float = 4.0
    hinge_vel_std: float = 8.0
    # initial states with knife penetration deeper than this are resampled
    max_penetration: float = 0.002
    max_resample_iters: int = 10  # worlds still penetrating after this are left out of the bank
    # rest states that penetrate the (randomly curled) fingers are lifted along the palm normal by this
    # much per resample, so the knife starts just above the hand and drops onto it; without the lift,
    # almost no closed-knife rest state is valid
    rest_lift_step: float = 0.004
    # Valid initial states are sampled in bulk into a bank at start-up; reset() copies from it.
    state_bank_size: int = 65536


@dataclasses.dataclass
class BalisongEnvConfig:
    num_envs: int = 4096
    sim_dt: float = 0.001
    control_dt: float = 0.01  # 100 Hz
    episode_steps: int = 300  # 3 s
    base_trans_range: float = 0.06
    base_rot_range: float = 1.0
    # > 0: the hand's base cannot be moved faster than this share of what a robot arm can do (ARM_LIMITS). The base part of
    # an action is then the place to go to, and the simulator plans the motion there
    arm_share: float = 0.0
    # > 0: the plan has no memory but starts anew at every step from what the policy observes (cap_base), so that a policy
    # without the cap can copy the motion. The planned speed is at most `arm_lead` seconds of acceleration ahead of the actual one
    arm_lead: float = 0.0
    # knife counts as dropped when it is this far below the palm or this far away from it
    drop_below: float = 0.06
    drop_distance: float = 0.25
    nconmax_per_env: int = 64
    njmax_per_env: int = 400
    sharpa_root: str | None = None
    knife: BalisongParams = dataclasses.field(default_factory=BalisongParams)
    reset: ResetConfig = dataclasses.field(default_factory=ResetConfig)
    device: str = "cuda:0"
    seed: int = 0


# ---------------------------------------------------------------------------------------------
# quaternion helpers (MuJoCo convention: w, x, y, z)
# ---------------------------------------------------------------------------------------------


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)  # fmt: skip


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return q * torch.tensor([1.0, -1.0, -1.0, -1.0], device=q.device, dtype=q.dtype)


def axis_angle_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    half = angle[..., None] / 2
    return torch.cat([torch.cos(half), axis * torch.sin(half)], -1)


# ---------------------------------------------------------------------------------------------


class BalisongWarpEnv:
    def __init__(self, cfg: BalisongEnvConfig):
        import mujoco_warp as mjw
        import warp as wp

        self.cfg = cfg
        self.mjw, self.wp = mjw, wp
        self.device = torch.device(cfg.device)
        self.num_envs = N = cfg.num_envs
        self.n_substeps = int(round(cfg.control_dt / cfg.sim_dt))
        self.gen = torch.Generator(device=self.device).manual_seed(cfg.seed)

        self.mj_model = mjm = build_scene(knife_params=cfg.knife, sharpa_root=cfg.sharpa_root, timestep=cfg.sim_dt)
        self._index_model(mjm)
        self._rest_poses = self._compute_rest_poses(mjm)

        # Rough size of the largest per-world buffers (contacts, dense constraint rows), as a guard:
        # mis-sized buffers once allocated ~58 GB of host RAM and got the process OOM-killed.
        est_bytes = N * (cfg.nconmax_per_env * 256 + cfg.njmax_per_env * (mjm.nv + 16) * 4 * 4)
        if est_bytes > 32e9:
            raise ValueError(f"MJWarp buffers would need ~{est_bytes / 1e9:.0f} GB; reduce num_envs, nconmax_per_env or njmax_per_env")

        wp.init()
        with wp.ScopedDevice(cfg.device):
            self.m = mjw.put_model(mjm)
            self.m.opt.warn_overflow = 0  # overflow / instability are handled by resetting the world
            # note: nconmax and njmax are both *per world* in MJWarp
            self.d = mjw.put_data(mjm, mujoco.MjData(mjm), nworld=N, nconmax=cfg.nconmax_per_env, njmax=cfg.njmax_per_env)
        t = wp.to_torch
        d = self.d
        self.qpos, self.qvel, self.ctrl = t(d.qpos), t(d.qvel), t(d.ctrl)
        self.xpos, self.xquat = t(d.xpos), t(d.xquat)
        self.qacc_warmstart, self.time = t(d.qacc_warmstart), t(d.time)
        self.contact_dist, self.contact_geom, self.contact_world = t(d.contact.dist), t(d.contact.geom), t(d.contact.worldid)
        self.contact_pos = t(d.contact.pos)
        self.nacon = t(d.nacon)

        self.prev_action = torch.zeros((N, N_HAND), device=self.device)
        self.prev_wrist_vel = torch.zeros((N, 6), device=self.device)
        self.base_x, self.base_v = torch.zeros((N, 6), device=self.device), torch.zeros((N, 6), device=self.device)  # planned (arm_share)
        self.base_lag = torch.tensor(BASE_LAG, device=self.device)
        self.bank_index = torch.zeros(N, dtype=torch.long, device=self.device)  # the bank state each world started from
        self.reward_fn = None  # optional callable(knife_state dict, action) -> (N,) reward, see rewards.py
        self.step_count = torch.zeros(N, dtype=torch.long, device=self.device)

        # warm up the kernels, then capture one control step (n_substeps physics steps) and one
        # position pass (kinematics + collision, used by resets) as CUDA graphs (when on CUDA)
        self._step_graph = None
        self._fwd_graph = None
        with wp.ScopedDevice(cfg.device):
            mjw.step(self.m, self.d)
            mjw.fwd_position(self.m, self.d)
            if self.device.type == "cuda":
                with wp.ScopedCapture() as cap:
                    for _ in range(self.n_substeps):
                        mjw.step(self.m, self.d)
                    mjw.kinematics(self.m, self.d)  # body poses for the final qpos (mj_step leaves them one substep behind)
                self._step_graph = cap.graph
                with wp.ScopedCapture() as cap:
                    mjw.fwd_position(self.m, self.d)
                self._fwd_graph = cap.graph

        bank_size = cfg.reset.state_bank_size if self.device.type == "cuda" else min(cfg.reset.state_bank_size, max(16, 4 * N))
        self.build_state_bank(bank_size)
        self.reset()

    # ----------------------------------------------------------------------------- model indexing

    def _index_model(self, mjm: mujoco.MjModel) -> None:
        dev = self.device
        free = mjm.joint(KNIFE_PREFIX + "balisong_free")
        self.kq, self.kv = int(free.qposadr[0]), int(free.dofadr[0])  # knife qpos (9) / qvel (8) start
        assert self.kq == N_HAND and mjm.nq == N_HAND + 9, "expected hand dofs first, then the knife"
        self.palm_id = mjm.body(PALM_BODY).id
        self.knife_body_id = mjm.body(KNIFE_PREFIX + "balisong").id
        self.hand_root_id = mjm.body(PALM_BODY).rootid
        self.thumb_ids = [mjm.body(THUMB_BODIES[0]).id, mjm.body(THUMB_BODIES[1]).id]
        self.index_ids = [mjm.body(INDEX_BODIES[0]).id, mjm.body(INDEX_BODIES[1]).id]
        self.tip_geom = mjm.geom(KNIFE_PREFIX + "blade_tip").id

        # actuator -> joint qpos address; actions are ordered like the actuators
        jnt = mjm.actuator_trnid[:, 0]
        self.act_qposadr = torch.as_tensor(mjm.jnt_qposadr[jnt], device=dev)
        assert sorted(self.act_qposadr.tolist()) == list(range(N_HAND))
        lo, hi = mjm.jnt_range[jnt, 0].copy(), mjm.jnt_range[jnt, 1].copy()
        is_base = np.arange(mjm.nu) < 6
        span = np.where(np.arange(6) < 3, self.cfg.base_trans_range, self.cfg.base_rot_range)
        lo[is_base], hi[is_base] = -span, span
        self.act_lo = torch.as_tensor(lo, device=dev, dtype=torch.float32)
        self.act_hi = torch.as_tensor(hi, device=dev, dtype=torch.float32)
        self.finger_lo, self.finger_hi = self.act_lo[6:], self.act_hi[6:]

        # knife geoms with collisions, for the penetration check at reset
        knife_bodies = {i for i in range(mjm.nbody) if mjm.body(i).name.startswith(KNIFE_PREFIX)}
        is_knife = np.array([bool(mjm.geom_bodyid[g] in knife_bodies and (mjm.geom_contype[g] or mjm.geom_conaffinity[g])) for g in range(mjm.ngeom)])
        self.knife_geom = torch.as_tensor(is_knife, device=dev)
        assert self.knife_geom.dtype == torch.bool  # an int mask would gather rows 0/1 instead of masking
        is_blade, is_hand = blade_and_hand_geoms(mjm)
        self.blade_geom = torch.as_tensor(is_blade, device=dev)
        self.hand_geom = torch.as_tensor(is_hand, device=dev)
        # per-geom finger-link index (knuckle links and proximal / middle / distal phalanges, not the palm or
        # metacarpals) and handle index (0 bite, 1 safe), -1 elsewhere, for the finger-wedge check. The knuckle
        # links (_MCP_VL) count too: penalised on the phalanges only, the open expert slid its wedge onto them.
        finger_names = ("_MCP_VL", "_PP", "_MP", "_DP")
        fingers = [b for b in range(mjm.nbody) if is_hand[mjm.geom_bodyid == b].any() and mjm.body(b).name.endswith(finger_names)]
        handles = [mjm.body(KNIFE_PREFIX + n).id for n in ("bite_handle", "safe_handle")]
        gb = mjm.geom_bodyid
        finger_idx = np.array([fingers.index(gb[g]) if (gb[g] in fingers and is_hand[g]) else -1 for g in range(mjm.ngeom)])
        handle_idx = np.array([handles.index(gb[g]) if (gb[g] in handles and is_knife[g]) else -1 for g in range(mjm.ngeom)])
        self.n_finger_links = len(fingers)
        self.geom_finger = torch.as_tensor(finger_idx, device=dev, dtype=torch.long)
        self.geom_handle = torch.as_tensor(handle_idx, device=dev, dtype=torch.long)

    def _compute_rest_poses(self, mjm: mujoco.MjModel) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Knife poses (in the palm frame) for the 'rest' resets, from known-good world placements."""
        d = mujoco.MjData(mjm)
        mujoco.mj_forward(mjm, d)
        p_palm, q_palm = d.xpos[self.palm_id].copy(), d.xquat[self.palm_id].copy()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q_palm)
        R = R.reshape(3, 3)
        out = {}
        for name, world_pos in {"closed": (-0.15, 0.155, 0.325), "open": (-0.06, 0.155, 0.335)}.items():
            q_rel = np.zeros(4)
            mujoco.mju_mulQuat(q_rel, np.array([q_palm[0], -q_palm[1], -q_palm[2], -q_palm[3]]), np.array([1.0, 0, 0, 0]))
            p_rel = R.T @ (np.array(world_pos) - p_palm)
            out[name] = (torch.tensor(p_rel, dtype=torch.float32, device=self.device), torch.tensor(q_rel, dtype=torch.float32, device=self.device))
        return out

    # ----------------------------------------------------------------------------- helpers

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, device=self.device, generator=self.gen)

    def _randn(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        return self.act_lo + (action.clamp(-1, 1) + 1) * 0.5 * (self.act_hi - self.act_lo)

    def ctrl_to_action(self, ctrl: torch.Tensor) -> torch.Tensor:
        return (2 * (ctrl - self.act_lo) / (self.act_hi - self.act_lo) - 1).clamp(-1, 1)

    def cap_base(self, ctrl: torch.Tensor, share: float, lead: float) -> torch.Tensor:
        """Actuator targets that move the hand's base towards those of `ctrl` within `share` of the arm's limits, planned from the
        base's position and speed and the last targets."""
        x, v = self.qpos[:, :6], self.qvel[:, :6]
        ahead = (self.ctrl[:, :6] - x) / (self.base_lag - self.cfg.control_dt) - v
        for i, j in ((1, slice(0, 3)), (3, slice(3, 6))):
            far = ahead[:, j].norm(dim=-1, keepdim=True).clamp(min=1e-9)
            ahead[:, j] *= (ARM_LIMITS[i] * share * lead / far).clamp(max=1)
        x, v = limit_base(x, v + ahead, ctrl[:, :6], share, self.cfg.control_dt)
        base = torch.minimum(torch.maximum(x + self.base_lag * v, self.act_lo[:6]), self.act_hi[:6])
        return torch.cat([base, ctrl[:, 6:]], -1)

    def trim_base(self, ctrl: torch.Tensor, share: float, lead: float) -> torch.Tensor:
        """Like cap_base, but targets whose motion stays within `share` of the arm's limits are left as they are. cap_base takes
        them for places to get to, which changes what they do: a policy trained without a cap cannot start from there."""
        x, v, lag = self.qpos[:, :6], self.qvel[:, :6], self.base_lag + self.cfg.control_dt
        ahead = (self.ctrl[:, :6] - x) / (self.base_lag - self.cfg.control_dt) - v
        want, new = (ctrl[:, :6] - x) / lag, []
        for i, j in ((0, slice(0, 3)), (2, slice(3, 6))):
            vm, am = ARM_LIMITS[i] * share, ARM_LIMITS[i + 1] * share
            size = lambda t: t.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            now = v[:, j] + ahead[:, j] * (am * lead / size(ahead[:, j])).clamp(max=1)
            w = want[:, j] * (vm / size(want[:, j])).clamp(max=1)
            new.append(now + (w - now) * (am * self.cfg.control_dt / size(w - now)).clamp(max=1))
        base = torch.minimum(torch.maximum(x + lag * torch.cat(new, -1), self.act_lo[:6]), self.act_hi[:6])
        return torch.cat([base, ctrl[:, 6:]], -1)

    def _forward_position(self) -> None:
        """Kinematics + collision for all worlds (cheap: replays a captured CUDA graph on GPU)."""
        if self._fwd_graph is not None:
            torch.cuda.synchronize(self.device)
            self.wp.capture_launch(self._fwd_graph)
            self.wp.synchronize_device(self.cfg.device)
        else:
            with self.wp.ScopedDevice(self.cfg.device):
                self.mjw.fwd_position(self.m, self.d)

    def _step_physics(self) -> None:
        """Advance n_substeps of physics + final kinematics (CUDA graph on GPU, direct calls on CPU)."""
        if self._step_graph is not None:
            torch.cuda.synchronize(self.device)
            self.wp.capture_launch(self._step_graph)
            self.wp.synchronize_device(self.cfg.device)
        else:
            with self.wp.ScopedDevice(self.cfg.device):
                for _ in range(self.n_substeps):
                    self.mjw.step(self.m, self.d)
                self.mjw.kinematics(self.m, self.d)

    def palm_frame(self):
        p = self.xpos[:, self.palm_id]
        q = self.xquat[:, self.palm_id]
        return p, q, quat_to_mat(q)

    # ----------------------------------------------------------------------------- reset

    def _sample_valid_states(self):
        """Use every world as scratch space to sample one batch of initial states.

        Returns (valid, qpos, qvel, act_targets); invalid states still had the knife inside the hand
        after max_resample_iters attempts. Clobbers the simulation state of all worlds.
        """
        N, dev, rc = self.num_envs, self.device, self.cfg.reset
        # hand: base near home, fingers randomly curled from straight
        base_noise = torch.cat([rc.base_trans_noise * (2 * self._rand(N, 3) - 1), rc.base_rot_noise * (2 * self._rand(N, 3) - 1)], -1)
        f_lo = self.finger_lo.clamp(min=0)
        finger = f_lo + rc.finger_noise * self._rand(N, 22) * (self.finger_hi - f_lo)
        act_targets = torch.cat([base_noise, finger], -1)
        qpos = torch.zeros_like(self.qpos)
        qpos[:, self.act_qposadr] = act_targets
        qpos[:, self.kq : self.kq + 3] = 1.0  # park the knife away while reading the palm pose
        qpos[:, self.kq + 3] = 1.0
        self.qpos[:] = qpos
        self.qvel[:] = 0
        self._forward_position()
        p_palm, q_palm, R_palm = (x.clone() for x in self.palm_frame())

        # knife: mixture of rest / air states, resampled while it penetrates the hand
        probs = torch.tensor([rc.p_rest_closed, rc.p_rest_open, rc.p_air], device=dev)
        need = torch.ones(N, dtype=torch.bool, device=dev)
        knife_q = torch.zeros((N, 9), device=dev)
        knife_v = torch.zeros((N, 8), device=dev)
        # the mode is drawn once per world, so rejections do not shift the mixture towards air states
        modes = torch.multinomial(probs, N, replacement=True, generator=self.gen)
        for it in range(rc.max_resample_iters):
            k = need.nonzero().squeeze(-1)
            mode = modes[k]
            pos_l, quat_l, hinge, v_l, w_l, hv = self._sample_knife_local(mode)
            pos_l[:, 0] += (mode < 2).float() * it * rc.rest_lift_step  # palm normal is +x of the palm frame
            knife_q[k, :3] = p_palm[k] + (R_palm[k] @ pos_l[..., None]).squeeze(-1)
            knife_q[k, 3:7] = quat_mul(q_palm[k], quat_l)
            knife_q[k, 7:9] = hinge
            knife_v[k, :3] = (R_palm[k] @ v_l[..., None]).squeeze(-1)  # free joint: linear velocity in world
            knife_v[k, 3:6] = w_l  # free joint: angular velocity in the knife (local) frame
            knife_v[k, 6:8] = hv
            self.qpos[k, self.kq :] = knife_q[k]
            self._forward_position()
            need &= self._penetrating_worlds()
            if not need.any():
                break
        qvel = torch.zeros_like(self.qvel)
        qvel[:, self.kv :] = knife_v
        return ~need, self.qpos.clone(), qvel, act_targets

    def build_state_bank(self, num_states: int) -> None:
        """Fill the initial-state bank. Clobbers all worlds: call reset() afterwards."""
        qs, vs, acts, total, tries = [], [], [], 0, 0
        while total < num_states:
            valid, q, v, a = self._sample_valid_states()
            qs.append(q[valid]), vs.append(v[valid]), acts.append(a[valid])
            total += int(valid.sum())
            tries += self.num_envs
        self.bank_qpos = torch.cat(qs)[:num_states]
        self.bank_qvel = torch.cat(vs)[:num_states]
        self.bank_act = torch.cat(acts)[:num_states]
        self.bank_acceptance = total / tries

    def reset_to(self, mask: torch.Tensor, qpos: torch.Tensor, qvel: torch.Tensor, act_targets: torch.Tensor) -> torch.Tensor:
        """Set the worlds in mask to the given states (e.g. from a bank or from expert rollouts)."""
        idx = mask.nonzero().squeeze(-1)
        self.qpos[idx] = qpos
        self.qvel[idx] = qvel
        self.prev_wrist_vel[idx] = self.qvel[idx, :6]
        self.base_x[idx], self.base_v[idx] = self.qpos[idx, :6], self.qvel[idx, :6]
        self.qacc_warmstart[idx] = 0
        self.time[idx] = 0
        self.ctrl[idx] = act_targets
        self.prev_action[idx] = self.ctrl_to_action(act_targets)
        self.step_count[idx] = 0
        self._forward_position()
        return self.observe()

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Reset the worlds in mask (all if None) to random states from the bank; returns observations."""
        full = mask is None
        mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if mask is None else mask
        n = int(mask.sum())
        if n == 0:
            return self.observe()
        j = torch.randint(0, len(self.bank_qpos), (n,), device=self.device, generator=self.gen)
        self.bank_index[mask] = j
        obs = self.reset_to(mask, self.bank_qpos[j], self.bank_qvel[j], self.bank_act[j])
        if self.reward_fn is not None and hasattr(self.reward_fn, "on_reset"):  # e.g. clear per-episode memory
            pos, rot, _, angvel, hinge, _ = self.knife_in_palm()
            s = {"pos": pos, "rot": rot, "hinge": hinge, "angvel": angvel, "thumb": self.thumb_in_palm(),
                 "index": self.index_in_palm(), "palm_rot": self.palm_frame()[2]}
            if getattr(self, "bank_net", None) is not None:  # how far each start has already turned (thumb_rollover)
                s["start_net"] = torch.zeros(self.num_envs, 5, device=self.device)
                s["start_net"][mask] = self.bank_net[j]
            self.reward_fn.on_reset(None if full else mask, s)
        return obs

    def _sample_knife_local(self, mode: torch.Tensor):
        """Knife pose / velocity in the palm frame. mode: 0 rest closed, 1 rest open, 2 air."""
        n, dev, rc = len(mode), self.device, self.cfg.reset
        pos = torch.zeros((n, 3), device=dev)
        quat = torch.zeros((n, 4), device=dev)
        hinge = torch.zeros((n, 2), device=dev)
        v, w, hv = torch.zeros((n, 3), device=dev), torch.zeros((n, 3), device=dev), torch.zeros((n, 2), device=dev)
        palm_normal = torch.tensor([1.0, 0.0, 0.0], device=dev)
        for m_id, name in ((0, "closed"), (1, "open")):
            sel = mode == m_id
            ns = int(sel.sum())
            if ns:
                p0, q0 = self._rest_poses[name]
                pos[sel] = p0 + rc.rest_pos_noise * (2 * self._rand(ns, 3) - 1) * torch.tensor([0.2, 1.0, 1.0], device=dev)
                yaw = rc.rest_yaw_noise * (2 * self._rand(ns) - 1)
                quat[sel] = quat_mul(axis_angle_quat(palm_normal.expand(ns, 3), yaw), q0.expand(ns, 4))
                hinge[sel] = 0.0 if name == "closed" else math.pi
        sel = mode == 2
        ns = int(sel.sum())
        if ns:
            lo, hi = torch.tensor(rc.air_lo, device=dev), torch.tensor(rc.air_hi, device=dev)
            pos[sel] = lo + (hi - lo) * self._rand(ns, 3)
            q = self._randn(ns, 4)
            quat[sel] = q / q.norm(dim=-1, keepdim=True)
            hinge[sel] = math.pi * self._rand(ns, 2)
            v[sel] = rc.air_linvel_std * self._randn(ns, 3)
            w[sel] = rc.air_angvel_std * self._randn(ns, 3)
            hv[sel] = rc.hinge_vel_std * self._randn(ns, 2)
        return pos, quat, hinge, v, w, hv

    def _penetrating_worlds(self) -> torch.Tensor:
        n = int(self.nacon[0].item())
        bad = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if n == 0:
            return bad
        g = self.contact_geom[:n].long()
        knife = self.knife_geom[g[:, 0]] | self.knife_geom[g[:, 1]]
        deep = knife & (self.contact_dist[:n] < -self.cfg.reset.max_penetration)
        bad[self.contact_world[:n][deep].long()] = True
        return bad

    def blade_contacts(self) -> torch.Tensor:
        """(N,) number of contacts between the blade (edge / tip) and the hand, for the no-cut penalty."""
        out = torch.zeros(self.num_envs, device=self.device)
        n = int(self.nacon[0].item())
        if n == 0:
            return out
        g = self.contact_geom[:n].long()
        cut = (self.blade_geom[g[:, 0]] & self.hand_geom[g[:, 1]]) | (self.hand_geom[g[:, 0]] & self.blade_geom[g[:, 1]])
        cut &= self.contact_dist[:n] < 0
        return out.index_add_(0, self.contact_world[:n].long(), cut.float())

    def edge_contacts(self) -> torch.Tensor:
        """(N,) like blade_contacts, but without those on the blade's spine, which tricks such as the chaplin rest on."""
        out = torch.zeros(self.num_envs, device=self.device)
        n = int(self.nacon[0].item())
        if n == 0:
            return out
        g, w = self.contact_geom[:n].long(), self.contact_world[:n].long()
        cut = (self.blade_geom[g[:, 0]] & self.hand_geom[g[:, 1]]) | (self.hand_geom[g[:, 0]] & self.blade_geom[g[:, 1]])
        q = self.qpos[w]
        y_axis = quat_to_mat(q[:, self.kq + 3 : self.kq + 7])[:, :, 1]
        y = ((self.contact_pos[:n].reshape(n, 3) - q[:, self.kq : self.kq + 3]) * y_axis).sum(-1)
        spine = (y > SPINE_Y) & (g != self.tip_geom).all(-1)
        return out.index_add_(0, w, (cut & ~spine & (self.contact_dist[:n] < 0)).float())

    def knife_touch(self) -> torch.Tensor:
        """(N,) 1 while any part of the knife touches the hand; 0 in free flight."""
        out = torch.zeros(self.num_envs, device=self.device)
        n = int(self.nacon[0].item())
        if n == 0:
            return out
        g = self.contact_geom[:n].long()
        k = (self.knife_geom[g[:, 0]] & self.hand_geom[g[:, 1]]) | (self.hand_geom[g[:, 0]] & self.knife_geom[g[:, 1]])
        return (out.index_add_(0, self.contact_world[:n].long(), (k & (self.contact_dist[:n] < 0)).float()) > 0).float()

    def finger_wedge(self) -> torch.Tensor:
        """(N,) 1 where one finger link touches both handles at once (e.g. the index finger wedged between
        two nearly open handles, the open expert's main air-start stall)."""
        nf = self.n_finger_links
        touch = torch.zeros(self.num_envs * nf * 2, device=self.device)
        n = int(self.nacon[0].item())
        if n == 0 or nf == 0:
            return touch[: self.num_envs]
        g = self.contact_geom[:n].long()
        w = self.contact_world[:n].long()
        near = self.contact_dist[:n] < 1e-3
        for a, b in ((0, 1), (1, 0)):
            h, f = self.geom_handle[g[:, a]], self.geom_finger[g[:, b]]
            ok = near & (h >= 0) & (f >= 0)
            touch[(w * nf + f.clamp(min=0)) * 2 + h.clamp(min=0)] += ok.float()
        return (touch.view(self.num_envs, nf, 2) > 0).all(-1).any(-1).float()

    # ----------------------------------------------------------------------------- step / observe

    def physics(self) -> torch.Tensor:
        return torch.cat([self.qpos, self.qvel], -1)

    def knife_in_palm(self):
        """Knife position / rotation / velocities in the palm frame, plus hinge state."""
        p_palm, q_palm, R_palm = self.palm_frame()
        Rt = R_palm.transpose(-1, -2)
        k_pos = (Rt @ (self.xpos[:, self.knife_body_id] - p_palm)[..., None]).squeeze(-1)
        R_knife = quat_to_mat(self.xquat[:, self.knife_body_id])
        k_rot = Rt @ R_knife
        v = self.qvel[:, self.kv : self.kv + 3]
        w_world = (R_knife @ self.qvel[:, self.kv + 3 : self.kv + 6, None]).squeeze(-1)
        k_linvel = (Rt @ v[..., None]).squeeze(-1)
        k_angvel = (Rt @ w_world[..., None]).squeeze(-1)
        hinge = self.qpos[:, self.kq + 7 : self.kq + 9]
        hinge_vel = self.qvel[:, self.kv + 6 : self.kv + 8]
        return k_pos, k_rot, k_linvel, k_angvel, hinge, hinge_vel

    def finger_in_palm(self, ids: list[int], tip_len: float) -> torch.Tensor:
        """(N, 2, 3) a finger as one segment, base of the proximal phalanx to the tip, in the palm frame."""
        p, _, R = self.palm_frame()
        base, end = ids
        tip = self.xpos[:, end] + tip_len * quat_to_mat(self.xquat[:, end])[:, :, 0]
        return torch.stack([(R.transpose(-1, -2) @ (x - p)[..., None]).squeeze(-1) for x in (self.xpos[:, base], tip)], 1)

    def thumb_in_palm(self) -> torch.Tensor:
        return self.finger_in_palm(self.thumb_ids, THUMB_TIP)

    def index_in_palm(self) -> torch.Tensor:
        return self.finger_in_palm(self.index_ids, INDEX_TIP)

    def knife_state(self) -> dict[str, torch.Tensor]:
        """Palm-frame knife state in the format of rewards.py (same as knife_state_from_physics)."""
        pos, rot, linvel, angvel, hinge, hinge_vel = self.knife_in_palm()
        return {
            "pos": pos,
            "rot": rot,
            "linvel": linvel,
            "angvel": angvel,
            "hinge": hinge,
            "hinge_vel": hinge_vel,
            "blade_contact": self.blade_contacts(),
            "finger_wedge": self.finger_wedge(),
            "thumb": self.thumb_in_palm(),
            "index": self.index_in_palm(),
            "edge_contact": self.edge_contacts(),
            "touch": self.knife_touch(),
            "palm_rot": self.palm_frame()[2],  # palm frame -> world
        }

    def observe(self) -> torch.Tensor:
        k_pos, k_rot, k_linvel, k_angvel, hinge, hinge_vel = self.knife_in_palm()
        obs = torch.cat(
            [
                self.qpos[:, :N_HAND],
                self.qvel[:, :N_HAND].clamp(-50, 50),
                k_pos,
                k_rot[..., :2].transpose(-1, -2).reshape(-1, 6),  # first two columns
                k_linvel.clamp(-20, 20),
                k_angvel.clamp(-100, 100),
                torch.sin(hinge),
                torch.cos(hinge),
                hinge_vel.clamp(-100, 100),
                self.prev_action,
            ],
            -1,
        )
        return torch.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

    def step(self, action: torch.Tensor):
        """Returns obs, terminated, truncated, info. Done worlds are reset; info holds their final obs/physics."""
        action = action.clamp(-1, 1)
        if self.cfg.arm_share > 0 and self.cfg.arm_lead > 0:
            action = self.ctrl_to_action(self.cap_base(self.action_to_ctrl(action), self.cfg.arm_share, self.cfg.arm_lead))
        self.ctrl[:] = self.action_to_ctrl(action)
        if self.cfg.arm_share > 0 and self.cfg.arm_lead == 0:
            self.base_x, self.base_v = limit_base(self.base_x, self.base_v, self.ctrl[:, :6], self.cfg.arm_share, self.cfg.control_dt)
            self.ctrl[:, :6] = torch.minimum(torch.maximum(self.base_x + self.base_lag * self.base_v, self.act_lo[:6]), self.act_hi[:6])
        self.prev_action[:] = action
        self._step_physics()
        self.step_count += 1

        obs = self.observe()
        physics = self.physics()
        unstable = ~torch.isfinite(physics).all(-1) | (self.qvel.abs() > 1e4).any(-1)
        k_pos = obs[:, 56:59]
        dropped = (k_pos[:, 0] < -self.cfg.drop_below) | (k_pos.norm(dim=-1) > self.cfg.drop_distance)
        terminated = dropped | unstable
        truncated = (self.step_count >= self.cfg.episode_steps) & ~terminated
        done = terminated | truncated
        info = {"final_obs": obs.clone(), "final_physics": physics, "unstable": unstable, "dropped": dropped}
        if self.reward_fn is not None:  # evaluated on the pre-reset state of every world
            state = self.knife_state()
            # the hand's base (x, y, z, roll, pitch, yaw): what a robot arm would have to do
            state["wrist_vel"] = self.qvel[:, :6].clone()
            state["wrist_acc"] = (state["wrist_vel"] - self.prev_wrist_vel) / self.cfg.control_dt
            self.prev_wrist_vel = state["wrist_vel"].clone()
            info["reward"] = torch.nan_to_num(self.reward_fn(state, action), nan=0.0)
            # cloned: hinge entries are views into qpos, which the reset below overwrites; the reward hook
            # may have added keys (e.g. "half_flips")
            info["state"] = {k: v.clone() for k, v in state.items()}
        if done.any():
            obs = self.reset(done)
        return obs, terminated, truncated, info
