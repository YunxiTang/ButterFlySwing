"""Joint PPO co-training for the index-to-thumb chaplin handover.

A closed-loop pass policy (mode 0, all 28 joints) takes a knife spinning on the index finger and brings the thumb into
the V while withdrawing the index finger. Once the thumb carries the knife alone, control passes to the thumb chaplin
expert (mode 1, train_chaplin.py), and BOTH policies are trained together with PPO:
  - the pass policy is rewarded for how well the knife spins on the thumb after the handover (not merely hanging on it);
  - the thumb chaplin expert adapts to the slower speeds and off-nominal hand poses produced by the pass.

If --spins is omitted, index-chaplin start states are generated automatically from checkpoints/balisong/chaplin/.
If --pass_demos (from search_index_to_thumb.py or search_judged_pass.py) is provided, a share of episodes starts along
those CEM pass trajectories with a reverse curriculum (as in train_pickup.py).

GPU training example:
    python -m scripts.balisong.train_index_to_thumb --out runs/index_to_thumb/co1 --minutes 60

Mac CPU dry-run example:
    uv run -m scripts.balisong.train_index_to_thumb --device cpu --num_envs 4 --minutes 0.2 --horizon 8 \
        --critic_iters 0 --min_expert_samples 1 --out runs/index_to_thumb/dry
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import tyro

from metamotivo.envs.balisong.rewards import wrist_excess
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, quat_to_mat
from scripts.balisong.chaplin_feasibility import COMBOS, NAMES
from scripts.balisong.search_index_to_thumb import BASE, FINGERS, Pass
from scripts.balisong.train_chaplin import FREE, MIN_SPIN, ChaplinEnv
from scripts.balisong.train_chaplin import Args as ChaplinArgs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig

C = "checkpoints/balisong"
BIN = 4  # steps per reverse-curriculum cell along pass demos
N_PASS_FEAT = 16  # index & thumb V geometry + handover state


@dataclasses.dataclass
class Args:
    out: str = "runs/index_to_thumb/co1"
    # Optional bank of index-chaplin spins (e.g. runs/six_gentle2/spins90.pt). If None, generated from index_controller.
    spins: str | None = None
    index_controller: str = f"{C}/chaplin/controller.pt"
    # Optional CEM pass.pt (from search_index_to_thumb.py / search_judged_pass.py) for reverse-curriculum demo starts.
    pass_demos: str | None = None
    demo_share: float = 0.5
    # Thumb chaplin expert to co-train (can also point to a slow-start fine-tuned checkpoint).
    thumb_policy: str = f"{C}/thumb_chaplin/thumb_chaplin.pt"
    thumb_controller: str = f"{C}/thumb_chaplin/controller.pt"
    thumb_finger_up: float = 45.0
    # Optional resume checkpoint from an earlier train_index_to_thumb.py run.
    init: str | None = None
    joint: bool = True  # co-train the thumb chaplin expert alongside the pass policy
    clamp_rest: bool = True  # clamp non-thumb fingers in the expert's obs to its trained range (see JudgedPass.look)
    expert_lr: float = 1e-4
    sharpa_root: str = "third_party/sharpa-urdf-usd-xml"
    minutes: float = 60.0
    num_envs: int = 8192
    horizon: int = 32
    pass_steps: int = 80  # 0.8 s to hand the knife from index to thumb
    spin_steps: int = 200  # 2.0 s to sustain the thumb chaplin after handover
    grace: float = 1.2  # s after handover before low spin terminates the episode
    release: float = 0.3  # s to blend hand pose into thumb chaplin pose
    circle_in: float = 0.08  # s to ramp thumb chaplin circles
    centre_in: float = 0.6  # s to shift circle centre from handover pose
    take_prob: float = 0.4  # per-step handover probability once thumb alone carries the knife
    min_take_spin: float = 4.0  # rad/s about thumb axis required to earn full take_bonus
    # Rewards
    shaping: float = 3.0
    both_bonus: float = 0.05  # per step when both index and thumb are aligned in the V
    spin_keep: float = 0.02  # per step in mode 0 proportional to knife angular speed (discourages stalling during pass)
    take_bonus: float = 2.0
    turn_reward: float = 3.0
    end_bonus: float = 20.0  # still spinning on thumb (> 1 turn/s) at the end of spin_steps
    edge_penalty: float = 0.5
    drop_penalty: float = 3.0
    late_penalty: float = 1.5
    wrist_penalty: float = 0.0  # optional arm-limit excess penalty
    # PPO / scheduling
    critic_iters: int = 15
    min_expert_samples: int = 4096
    eval_every: float = 4.0  # minutes
    device: str = "cuda:0"
    seed: int = 0
    ppo: PPOConfig = dataclasses.field(
        default_factory=lambda: PPOConfig(gamma=0.995, init_log_std=-1.4, min_std=0.05, reward_scale=0.1, lr=2e-4)
    )


class IndexToThumbEnv(ChaplinEnv):
    """Mode 0: closed-loop pass policy (28 joints) from index spin to thumb. Mode 1: thumb chaplin expert."""

    def __init__(self, a: Args):
        self.p = a
        super().__init__(
            ChaplinArgs(
                num_envs=a.num_envs,
                seed=a.seed,
                controller=a.thumb_controller,
                combos=(0,),
                finger="thumb",
                finger_up=a.thumb_finger_up,
                hinge_start=FREE,
                grace=a.grace,
                release=a.release,
                circle_in=a.circle_in,
                centre_in=a.centre_in,
                sharpa_root=a.sharpa_root,
                device=a.device,
            )
        )
        # Enable the pass-blending paths in ChaplinEnv.controller() / ramp() / put()
        self.a.passes = "joint"
        self.grace = round(a.grace / self.dt)

        m = self.env.mj_model
        self.dp = {f: m.body(f"right_{f}_DP").id for f in ("index", "thumb")}
        part = lambda f: torch.as_tensor(
            np.isin(m.geom_bodyid, [b for b in range(m.nbody) if f"right_{f}" in m.body(b).name]),
            device=self.dev,
        )
        self.f_geom = {f: part(f) & self.env.hand_geom for f in ("index", "thumb")}

        # Load thumb chaplin expert
        ck = torch.load(a.thumb_policy, map_location=self.dev, weights_only=False)
        self.expert = ActorCritic(ck["obs_dim"], len(self.names), PPOConfig(**ck["ppo"])).to(self.dev)
        self.expert_src = ck
        self.expert_known = False
        if a.init:
            init = torch.load(a.init, map_location=self.dev, weights_only=False)
            if "expert" in init:
                self.expert.load_state_dict(init["expert"])
                self.expert_known = True
            else:
                self.expert.load_state_dict(ck["model"])
        else:
            self.expert.load_state_dict(ck["model"])

        # For clamping unused fingers in the expert's obs (JudgedPass.look)
        rest = torch.tensor([i for i in range(N_HAND) if i not in self.ids.tolist()], device=self.dev)
        q_rest = self.env.act_qposadr[rest]
        self.wobble = torch.cat([q_rest, N_HAND + q_rest])
        self.rest_cmd = OBS_DIM - N_HAND + rest

        # Build start bank of index-chaplin spins (and optional pass demos)
        self.index_bank = self._load_or_build_index_spins()
        self.demo_bank = self._build_pass_demos() if a.pass_demos else None
        self.demo_share = a.demo_share if self.demo_bank is not None else 0.0
        self.take_prob = a.take_prob

        if self.demo_bank is not None:
            cell = self.demo_bank["path"] * 1000 + (self.demo_bank["lead"] - 1) // BIN
            self.cells, self.demo_cell = torch.unique(cell, return_inverse=True)
            self.cell_lead = self.cells % 1000
            self.p_ok = torch.where(self.cell_lead < 2, 0.2, 0.0)
            self.cell_n = torch.zeros(len(self.cells), device=self.dev)
        else:
            self.cells = self.demo_cell = self.cell_lead = self.p_ok = self.cell_n = None

        z = lambda *k: torch.zeros((self.N, *k), device=self.dev)
        self.mode = z().bool()
        self.age = z()
        self.pot = z()
        self.is_demo = z().bool()
        self.edge_seen = z().bool()
        self.src = torch.full((self.N,), -1, device=self.dev)

        k = self.sim.p
        self.corner = k.blade_width / 2 + 0.009
        self.half_handle = k.handle_width / 2 + 0.009
        self.restart(torch.ones(self.N, dtype=torch.bool, device=self.dev))

    # ------------------------------------------------------------------ start banks

    @torch.no_grad()
    def _load_or_build_index_spins(self) -> dict[str, torch.Tensor]:
        if self.p.spins:
            b = {k: v.to(self.dev) for k, v in torch.load(self.p.spins, map_location=self.dev, weights_only=False).items()}
            keep = []
            for i in range(0, len(b["qpos"]), self.N):
                j = torch.arange(i, i + self.N, device=self.dev).clamp(max=len(b["qpos"]) - 1)
                self.env.qpos[:], self.env.qvel[:] = b["qpos"][j], b["qvel"][j]
                self.env._forward_position()
                _, _, on = self.track_finger("index")
                n = min(self.N, len(b["qpos"]) - i)
                keep.append(on[:n].clone())
            ok = torch.cat(keep)
            print(f"loaded index spins from {self.p.spins}: {int(ok.sum())} / {len(ok)}", flush=True)
            return {k: v[ok] for k, v in b.items() if k in ("qpos", "qvel", "act")}

        # Generate index-chaplin spins on the fly from the index controller
        mean = torch.load(self.p.index_controller, map_location=self.dev, weights_only=False)["mean"].to(self.dev)
        saved_finger, saved_up, saved_dp = self.sim.a.finger, self.sim.a.finger_up, self.sim.dp
        self.sim.a.finger, self.sim.a.finger_up, self.sim.dp = "index", 30.0, self.dp["index"]
        qs, vs, acts = [], [], []
        U = lambda s: s * (2 * torch.rand(self.N, device=self.dev, generator=self.gen) - 1)
        idx = NAMES.index
        for k in range(4):
            X = mean[0:1].expand(self.N, -1).clone()
            X[:, idx("v_angle")] += U(0.15)
            X[:, idx("omega0")] *= 1 + U(0.15)
            X[:, idx("amp0")] *= 0.8 + U(0.3)
            X[:, idx("s0")] += U(0.004)
            x = dict(zip(NAMES, X.T))
            sg = torch.tensor(COMBOS[0], device=self.dev, dtype=torch.float32).expand(self.N, -1)
            tgt, ok = self.sim.start(x, sg[:, 0], sg[:, 1], torch.Generator(device=self.dev).manual_seed(self.p.seed + 100 + k))
            ok = ok & self.track_finger("index")[2]
            if ok.any():
                qs.append(self.env.qpos[ok].clone())
                vs.append(self.env.qvel[ok].clone())
                acts.append(tgt[ok].clone())
        self.sim.a.finger, self.sim.a.finger_up, self.sim.dp = saved_finger, saved_up, saved_dp
        assert qs, "failed to synthesize index-chaplin start states"
        bank = {"qpos": torch.cat(qs), "qvel": torch.cat(vs), "act": torch.cat(acts)}
        print(f"synthesized index spins from {self.p.index_controller}: {len(bank['qpos'])}", flush=True)
        return bank

    @torch.no_grad()
    def _build_pass_demos(self) -> dict[str, torch.Tensor] | None:
        """Roll out top CEM pass candidates from --pass_demos to collect reverse-curriculum states leading up to thumb takeover."""
        saved = torch.load(self.p.pass_demos, map_location=self.dev, weights_only=False)
        X_all = saved["X"].to(self.dev)[:, : Pass.DIM]
        if len(X_all) == 0:
            return None
        ids = lambda names: torch.tensor([self.sim.act[n] for n in names], device=self.dev)
        base_ids, fing_ids = ids(BASE), ids(FINGERS)
        n_f = len(FINGERS)
        # Sample starts from index_bank and roll out each candidate
        M = min(len(X_all), 4)
        qs, vs, acts, paths, leads = [], [], [], [], []
        T = round(0.6 / self.dt)
        for p_idx in range(M):
            X = X_all[p_idx : p_idx + 1].expand(self.N, -1)
            j = torch.randint(0, len(self.index_bank["qpos"]), (self.N,), device=self.dev, generator=self.gen)
            q0, v0, u0 = (self.index_bank[k][j] for k in ("qpos", "qvel", "act"))
            self.env.qpos[:], self.env.qvel[:], self.env.qacc_warmstart[:], self.env.ctrl[:] = q0, v0, 0, u0
            self.env._forward_position()
            keys = []
            for i in (3, 3 + n_f + 6):
                k = u0.clone()
                k[:, fing_ids] = X[:, i : i + n_f]
                k[:, base_ids] = u0[:, base_ids] + X[:, i + n_f : i + n_f + 6]
                keys.append(torch.maximum(torch.minimum(k, self.env.act_hi), self.env.act_lo))
            tA, tB = X[:, 1:2], X[:, 2:3]
            traj_q, traj_v, traj_u = [], [], []
            hit_step = torch.full((self.N,), -1, dtype=torch.long, device=self.dev)
            lost = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
            for t in range(T):
                traj_q.append(self.env.qpos.clone())
                traj_v.append(self.env.qvel.clone())
                traj_u.append(self.env.ctrl.clone())
                now = (t + 1) * self.dt
                wA, wB = (now / tA).clamp(0, 1), ((now - tA) / tB).clamp(0, 1)
                c = u0 + (keys[0] - u0) * wA
                self.env.ctrl[:] = c + (keys[1] - c) * wB
                self.env._step_physics()
                _, _, on_i = self.track_finger("index")
                _, _, on_t = self.track_finger("thumb")
                lost |= ~(on_i | on_t)
                alone = on_t & ~on_i & ~lost
                hit_step[(hit_step < 0) & alone] = t
            good_w = (hit_step >= 4).nonzero().squeeze(-1)
            for w_i in good_w[:64].tolist():
                ht = int(hit_step[w_i].item())
                for step_t in range(max(0, ht - 40), ht):
                    qs.append(traj_q[step_t][w_i])
                    vs.append(traj_v[step_t][w_i])
                    acts.append(traj_u[step_t][w_i])
                    paths.append(p_idx)
                    leads.append(ht - step_t)
        if not qs:
            print(f"warning: no valid pass demos extracted from {self.p.pass_demos}; disabling demo_share", flush=True)
            return None
        bank = {
            "qpos": torch.stack(qs),
            "qvel": torch.stack(vs),
            "act": torch.stack(acts),
            "path": torch.tensor(paths, device=self.dev, dtype=torch.long),
            "lead": torch.tensor(leads, device=self.dev, dtype=torch.long),
        }
        print(f"extracted {len(qs)} reverse-curriculum pass demo states from {self.p.pass_demos}", flush=True)
        return bank

    # ------------------------------------------------------------------ geometry & observations

    def track_finger(self, finger: str):
        self.sim.dp = self.dp[finger]
        return self.sim.track()

    def finger_touch(self) -> dict[str, torch.Tensor]:
        env = self.env
        n = int(env.nacon[0].item())
        out = {f: torch.zeros(self.N, dtype=torch.bool, device=self.dev) for f in ("index", "thumb")}
        if n:
            g, w, near = env.contact_geom[:n].long(), env.contact_world[:n].long(), env.contact_dist[:n] < 0.0
            hit = lambda x, y: near & ((x[g[:, 0]] & y[g[:, 1]]) | (y[g[:, 0]] & x[g[:, 1]]))
            for f in ("index", "thumb"):
                out[f][w[hit(env.knife_geom, self.f_geom[f])]] = True
        return out

    def finger_v_geom(self, finger: str) -> dict[str, torch.Tensor]:
        env = self.env
        o = env.xpos[:, self.dp[finger]]
        axis = quat_to_mat(env.xquat[:, self.dp[finger]])[:, :, 0]
        k, R = env.xpos[:, env.knife_body_id], quat_to_mat(env.xquat[:, env.knife_body_id])
        z = R[:, :, 2]
        cos = (z * axis).sum(-1)
        safe = torch.where(cos.abs() < 0.2, torch.where(cos < 0, -0.2, 0.2), cos)
        s = ((k - o) * z).sum(-1) / safe
        q = (R.transpose(-1, -2) @ (o + s[:, None] * axis - k)[..., None]).squeeze(-1)[:, :2]
        w_world = (R @ env.qvel[:, env.kv + 3 : env.kv + 6, None]).squeeze(-1)
        w_axis = torch.nan_to_num((w_world * axis).sum(-1))
        return {"q": q, "s": s, "cos": cos, "axis": axis, "w": w_axis, "hinge": env.qpos[:, env.kq + 7 : env.kq + 9]}

    def thumb_potential(self, gi: dict, gt: dict) -> torch.Tensor:
        """0..1: how close the thumb is to sitting inside the V aligned with the index finger."""
        th = gt["hinge"][:, 1].clamp(0.7, 2.6)
        cx = (self.half_handle + (self.corner - self.sim.p.pivot_offset) * th.cos()) / th.sin()
        d = (gt["q"] - torch.stack([cx, torch.full_like(cx, self.corner)], -1)).norm(dim=-1) + torch.relu(gt["s"].abs() - 0.025)
        align = (gi["axis"] * gt["axis"]).sum(-1).clamp(min=0)
        return torch.nan_to_num((0.6 * torch.exp(-d / 0.04) + 0.4 * torch.exp(-d / 0.12)) * align)

    def pass_obs(self) -> torch.Tensor:
        gi, gt = self.finger_v_geom("index"), self.finger_v_geom("thumb")
        _, _, on_i = self.track_finger("index")
        _, _, on_t = self.track_finger("thumb")
        self.sim.dp = self.dp["thumb"]
        pot = self.thumb_potential(gi, gt)
        align = (gi["axis"] * gt["axis"]).sum(-1)
        f = torch.cat(
            [
                (gi["q"] * 15).clamp(-3, 3),
                (gi["s"] * 20).clamp(-3, 3)[:, None],
                (gi["w"] / 20).clamp(-3, 3)[:, None],
                on_i.float()[:, None],
                (gt["q"] * 15).clamp(-3, 3),
                (gt["s"] * 20).clamp(-3, 3)[:, None],
                gt["cos"][:, None],
                (gt["w"] / 20).clamp(-3, 3)[:, None],
                on_t.float()[:, None],
                align[:, None],
                pot[:, None],
                self.mode.float()[:, None],
                (self.age / 100)[:, None],
                (self.slow / 20)[:, None],
            ],
            -1,
        )
        return torch.nan_to_num(torch.cat([self.env.observe(), f], -1), nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)

    def expert_obs(self) -> torch.Tensor:
        self.sim.dp = self.dp["thumb"]
        o = self.obs()
        if self.p.clamp_rest:
            m, s = self.expert.obs_norm.mean, self.expert.obs_norm.var.sqrt()
            w = self.wobble
            o = o.clone()
            o[:, w] = torch.maximum(torch.minimum(o[:, w], (m + 3 * s)[w]), (m - 3 * s)[w])
            o[:, self.rest_cmd] = m[self.rest_cmd]
        return o

    # ------------------------------------------------------------------ curriculum & reset

    def cell_weight(self) -> torch.Tensor:
        p = self.p_ok
        near = torch.cat([p[:1], p[:-1]])
        near = torch.where(torch.cat([self.cells[:1], self.cells[:-1]]) == self.cells - 1, near, 0.0)
        return 0.004 + torch.maximum(4 * p * (1 - p), near)

    def learn_cells(self, done: torch.Tensor, good: torch.Tensor) -> None:
        if self.demo_bank is None:
            return
        w = done & (self.src >= 0)
        if not w.any():
            return
        n = torch.zeros_like(self.p_ok).index_add_(0, self.src[w], torch.ones_like(self.src[w], dtype=torch.float))
        k = torch.zeros_like(self.p_ok).index_add_(0, self.src[w], good[w].float())
        a = 1 - 0.98**n
        self.p_ok = torch.where(n > 0, self.p_ok + a * (k / n.clamp(min=1) - self.p_ok), self.p_ok)
        self.cell_n += n

    def restart(self, mask: torch.Tensor) -> None:
        i = mask.nonzero().squeeze(-1)
        if not len(i):
            return
        env, n = self.env, len(i)
        demo = (torch.rand(n, device=self.dev) < self.demo_share) if self.demo_bank is not None else torch.zeros(n, dtype=torch.bool, device=self.dev)
        j_idx = torch.randint(0, len(self.index_bank["qpos"]), (n,), device=self.dev)
        q, v, u = (self.index_bank[k][j_idx].clone() for k in ("qpos", "qvel", "act"))
        src = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        if demo.any():
            w = self.cell_weight()[self.demo_cell] / torch.bincount(self.demo_cell)[self.demo_cell]
            j_d = torch.multinomial(w, n, replacement=True)
            qd, vd, ud = (self.demo_bank[k][j_d] for k in ("qpos", "qvel", "act"))
            q, v, u = (torch.where(demo[:, None], d, r) for r, d in zip((q, v, u), (qd, vd, ud)))
            src = torch.where(demo, self.demo_cell[j_d], src)
        self.src[i] = src
        env.qpos[i], env.qvel[i], env.qacc_warmstart[i], env.ctrl[i] = q, v, 0, u
        env.prev_action[i] = env.ctrl_to_action(u)
        self.is_demo[i], self.mode[i], self.age[i], self.edge_seen[i] = demo, False, 0, False
        for t in (self.net, self.far, self.body_turns, self.steps, self.prev, self.slow, self.omega, self.passed):
            t[i] = 0
        env._forward_position()
        gi, gt = self.finger_v_geom("index"), self.finger_v_geom("thumb")
        self.pot[i] = self.thumb_potential(gi, gt)[i]

    def take_over(self, mask: torch.Tensor) -> None:
        """Hand control of these worlds from the pass policy to the thumb chaplin expert."""
        i = mask.nonzero().squeeze(-1)
        if not len(i):
            return
        self.sim.dp = self.dp["thumb"]
        j = torch.randint(0, len(self.bank[0]), (len(i),), device=self.dev, generator=self.gen)
        _, _, tgt, b1, b2, X, sg, speed = (self.bank[k][j] for k in range(8))
        q, v, u = self.env.qpos[i].clone(), self.env.qvel[i].clone(), self.env.ctrl[i].clone()
        self.put(i, [q, v, tgt, b1, b2, X, sg, speed, u, torch.full((len(i),), -1.0, device=self.dev)])
        self.mode[i], self.age[i] = True, 0

    # ------------------------------------------------------------------ step

    def step(self, action: torch.Tensor, x: torch.Tensor | None = None):
        env, p, m = self.env, self.p, self.mode.clone()
        c_pass = env.action_to_ctrl(action.clamp(-1, 1))
        x = (self.expert.act(self.expert_obs(), True) if x is None else x).clamp(-1, 1)
        self.sim.dp = self.dp["thumb"]
        c_exp = self.controller()
        c_exp[:, self.ids] += self.scale * x
        c = torch.where(m[:, None], c_exp, c_pass)
        c = torch.maximum(torch.minimum(torch.nan_to_num(c), env.act_hi), env.act_lo)
        last, v0 = env.prev_action.clone(), env.qvel[:, :6].clone()
        env.ctrl[:] = c
        env.prev_action[:] = env.ctrl_to_action(c)
        env._step_physics()

        _, _, on_i = self.track_finger("index")
        phi_t, s_t, on_t = self.track_finger("thumb")
        self.sim.dp = self.dp["thumb"]
        d = torch.nan_to_num(torch.remainder(phi_t - self.phi + math.pi, 2 * math.pi) - math.pi)
        self.phi, self.s = torch.nan_to_num(phi_t), torch.nan_to_num(s_t)
        self.omega = torch.where(m, 0.8 * self.omega + 0.2 * d / self.dt, self.omega)
        self.slow = torch.where(m, 0.95 * self.slow + 0.05 * d * self.spin / self.dt, self.slow)
        self.steps += 1
        self.age += 1
        self.prev = torch.where(m[:, None], x, self.prev)

        broken = ~torch.isfinite(env.physics()).all(-1) | (env.qvel.abs() > 1e4).any(-1)
        edge, _ = self.sim.contacts()
        touch = self.finger_touch()
        gi, gt = self.finger_v_geom("index"), self.finger_v_geom("thumb")
        pot = self.thumb_potential(gi, gt)
        align = (gi["axis"] * gt["axis"]).sum(-1)

        # Mode 1: thumb chaplin expert
        self.net += torch.where(m & on_t, d * self.spin / (2 * math.pi), 0.0)
        gain = (self.net - self.far).clamp(0, 5 * self.dt)
        self.far = torch.maximum(self.far, self.net)
        lost = m & (~on_t | ((self.slow < MIN_SPIN) & (self.steps > self.grace)))
        won = m & ~lost & ~broken & (self.age >= p.spin_steps)
        good = won & (self.slow > 2 * math.pi)

        # Mode 0: pass policy
        dropped = ~m & ~(on_i | on_t)
        late = ~m & (self.age >= p.pass_steps)
        both = ~m & on_i & on_t & (align > 0.5) & ~broken & ~dropped
        alone = ~m & on_t & ~on_i & ~touch["index"] & ~edge & ~broken & ~dropped
        take = alone & (torch.rand(self.N, device=self.dev) < self.take_prob)
        take_speed = (gt["w"].abs() / max(p.min_take_spin, 1e-3)).clamp(0.0, 1.5)
        self.edge_seen |= edge

        r_mode1 = p.turn_reward * gain + p.end_bonus * good - p.drop_penalty * lost
        r_mode0 = (
            p.shaping * (pot - self.pot)
            + p.both_bonus * both.float()
            + p.spin_keep * (gi["w"].abs() / 20.0).clamp(0.0, 1.5) * (~dropped).float()
            + p.take_bonus * take.float() * take_speed
            - p.drop_penalty * dropped.float()
            - p.late_penalty * late.float()
            - 0.02 * (env.prev_action - last).pow(2).mean(-1)
        )
        v = env.qvel[:, :6].clone()
        excess = wrist_excess({"wrist_vel": v, "wrist_acc": (v - v0) / self.dt})
        r = torch.where(m, r_mode1, r_mode0) - p.edge_penalty * edge.float() - p.wrist_penalty * excess
        self.pot = pot
        self.take_over(take & ~late)
        done = broken | lost | won | dropped | late
        return (
            torch.nan_to_num(r).clamp(-25, 25),
            done,
            {
                "policy": ~m,
                "good": good,
                "take": take,
                "both": both,
                "won": good,
                "clean": good & ~self.edge_seen,
                "lost": lost,
                "dropped": dropped,
                "late": late,
                "demo": self.is_demo.clone(),
            },
        )


@torch.no_grad()
def evaluate(e: IndexToThumbEnv, ac: ActorCritic) -> dict:
    """Deterministic rollout from pure index-chaplin starts."""
    keep = (e.demo_share, e.take_prob)
    e.demo_share, e.take_prob = 0.0, 1.0
    everyone = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    e.restart(everyone)
    alive = everyone.clone()
    out = {k: torch.zeros(e.N, dtype=torch.bool, device=e.dev) for k in ("both", "take", "won", "clean", "dropped", "lost")}
    spin_time = torch.zeros(e.N, device=e.dev)
    speed_sum = torch.zeros((), device=e.dev)
    speed_n = torch.zeros((), device=e.dev)
    for _ in range(e.p.pass_steps + e.p.spin_steps + 2):
        in_spin = e.mode & alive
        _, done, info = e.step(ac.act(e.pass_obs(), True))
        spin_time += in_spin.float() * e.dt
        steady = in_spin & (e.age > 30)
        speed_sum += (e.slow * steady).sum() / (2 * math.pi)
        speed_n += steady.sum()
        for k, v in out.items():
            v |= info[k] & alive
        alive &= ~done
        if not alive.any():
            break
    e.demo_share, e.take_prob = keep
    e.restart(everyone)
    r = {k: round(100 * v.float().mean().item(), 2) for k, v in out.items()}
    r["mean_thumb_s"] = round(spin_time.mean().item(), 2)
    r["turns_per_s"] = round((speed_sum / speed_n.clamp(min=1)).item(), 2)
    return r


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    if a.device.startswith("cuda"):
        torch.cuda.set_device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    log = open(out / "log.jsonl", "w")

    e = IndexToThumbEnv(a)
    P, N, T, dev = a.ppo, a.num_envs, a.horizon, e.dev
    D = OBS_DIM + N_PASS_FEAT
    ac = ActorCritic(D, N_HAND, P).to(dev)
    if a.init:
        src = torch.load(a.init, map_location=dev, weights_only=False)
        ac.load_state_dict(src["model"])

    actor = [*ac.actor.parameters(), ac.log_std]
    opt_a, opt_c = torch.optim.Adam(actor, lr=P.lr), torch.optim.Adam(ac.critic.parameters(), lr=5e-4)
    lr = P.lr

    ex = e.expert
    XP = dataclasses.replace(PPOConfig(**e.expert_src["ppo"]), min_std=0.05)
    X, K = e.expert_src["obs_dim"], len(e.names)
    if not e.expert_known:
        nn.init.zeros_(ex.critic[-1].weight)
        nn.init.zeros_(ex.critic[-1].bias)
    xactor = [*ex.actor.parameters(), ex.log_std]
    opt_xa, opt_xc = torch.optim.Adam(xactor, lr=a.expert_lr), torch.optim.Adam(ex.critic.parameters(), lr=5e-4)
    xlr = a.expert_lr

    def update(net, params, oa, oc, rate, b, ret, adv, use, freeze) -> tuple[float, list, float]:
        kls, vl = [], torch.zeros(())
        min_mb = min(1000, max(1, len(use) // (P.minibatches * 2)))
        for _ in range(P.epochs):
            for i in use[torch.randperm(len(use), device=dev)].chunk(P.minibatches):
                if len(i) == 0:
                    continue
                v = net.value(b["obs"][i])
                vc = b["val"][i] + (v - b["val"][i]).clamp(-P.value_clip, P.value_clip)
                vl = torch.max((v - ret[i]).pow(2), (vc - ret[i]).pow(2)).mean()
                oc.zero_grad(set_to_none=True)
                vl.backward()
                nn.utils.clip_grad_norm_(net.critic.parameters(), P.max_grad_norm)
                oc.step()
                i = i[b["own"][i] > 0]
                if freeze or len(i) < min_mb:
                    continue
                d = net.dist(b["obs"][i])
                logp = d.log_prob(b["act"][i]).sum(-1)
                ratio = (logp - b["logp"][i]).exp()
                pg = -torch.min(ratio * adv[i], ratio.clamp(1 - P.clip, 1 + P.clip) * adv[i]).mean()
                oa.zero_grad(set_to_none=True)
                pg.backward()
                nn.utils.clip_grad_norm_(params, P.max_grad_norm)
                oa.step()
                kl = (ratio - 1 - (logp - b["logp"][i])).mean().item()
                kls.append(kl)
                rate = max(rate / 1.5, P.lr_min) if kl > 2 * P.target_kl else min(rate * 1.5, 1e-3) if kl < P.target_kl / 2 else rate
                for g in oa.param_groups:
                    g["lr"] = rate
        return rate, kls, vl.item()

    def report(tag: str, r: dict) -> None:
        print(tag, json.dumps(r), flush=True)
        log.write(json.dumps({"tag": tag, **r}) + "\n")
        log.flush()

    def save(name: str, **kw) -> None:
        torch.save(
            {
                "model": ac.state_dict(),
                "expert": ex.state_dict(),
                "expert_ppo": dataclasses.asdict(XP),
                "ppo": dataclasses.asdict(P),
                "obs_dim": D,
                "task": "index_to_thumb",
                **kw,
            },
            out / name,
        )

    report("START", evaluate(e, ac))
    buf = {k: torch.zeros((T, N, *s), device=dev) for k, s in (("obs", (D,)), ("act", (N_HAND,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ()), ("own", ()))}
    xbuf = {k: torch.zeros((T, N, *s), device=dev) for k, s in (("obs", (X,)), ("act", (K,)), ("logp", ()), ("val", ()), ("own", ()))}
    t0 = last_eval = time.time()
    it, best = 0, -1.0
    count = torch.zeros(7, device=dev)
    while (el := time.time() - t0) < 60 * a.minutes:
        with torch.no_grad():
            for t in range(T):
                obs = e.pass_obs()
                if (~e.mode).any():
                    ac.obs_norm.update(obs[~e.mode])
                on = ac.obs_norm(obs)
                d = ac.dist(on)
                act = d.sample()
                buf["obs"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = on, act, d.log_prob(act).sum(-1), ac.value(on)
                x = None
                if a.joint:
                    xo = e.expert_obs()
                    if e.mode.any():
                        ex.obs_norm.update(xo[e.mode])
                    xn = ex.obs_norm(xo)
                    dx = ex.dist(xn)
                    x = dx.sample()
                    xbuf["obs"][t], xbuf["act"][t], xbuf["logp"][t], xbuf["val"][t], xbuf["own"][t] = (
                        xn,
                        x,
                        dx.log_prob(x).sum(-1),
                        ex.value(xn),
                        e.mode.float(),
                    )
                r, done, info = e.step(act, x)
                buf["rew"][t], buf["done"][t], buf["own"][t] = r * P.reward_scale, done.float(), info["policy"].float()
                count += torch.stack([v.sum() for v in (done, info["both"], info["take"], info["won"], info["clean"], info["lost"], info["dropped"])])
                e.learn_cells(done, info["good"])
                e.restart(done)

            last = ac.value(ac.obs_norm(e.pass_obs()))
            adv, gae = torch.zeros_like(buf["rew"]), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv, nt = last if t == T - 1 else buf["val"][t + 1], 1 - buf["done"][t]
                lam = torch.where(buf["own"][t] > 0, P.lam, 1.0)
                gae = buf["rew"][t] + P.gamma * nv * nt - buf["val"][t] + P.gamma * lam * nt * gae
                adv[t] = gae
            b = {k: v.reshape(N * T, *v.shape[2:]) for k, v in buf.items()}
            ret, adv, own_ = (adv + buf["val"]).reshape(-1), adv.reshape(-1), b["own"] > 0
            if own_.sum() > 1:
                adv = (adv - adv[own_].mean()) / (adv[own_].std() + 1e-8)

        lr, kls, vl = update(ac, actor, opt_a, opt_c, lr, b, ret, adv, torch.arange(N * T, device=dev), it < a.critic_iters)
        xkls = []
        if a.joint:
            with torch.no_grad():
                last = ex.value(ex.obs_norm(e.expert_obs())) * e.mode
                xadv, gae = torch.zeros_like(buf["rew"]), torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv, nt = last if t == T - 1 else xbuf["val"][t + 1], 1 - buf["done"][t]
                    gae = (buf["rew"][t] + P.gamma * nv * nt - xbuf["val"][t] + P.gamma * P.lam * nt * gae) * xbuf["own"][t]
                    xadv[t] = gae
                xb = {k: v.reshape(N * T, *v.shape[2:]) for k, v in xbuf.items()}
                use = xb["own"].nonzero().squeeze(-1)
                xret, xadv_f = (xadv + xbuf["val"]).reshape(-1), xadv.reshape(-1)
                if len(use) > 1:
                    xadv_f = (xadv_f - xadv_f[use].mean()) / (xadv_f[use].std() + 1e-8)
            if len(use) >= a.min_expert_samples:
                xlr, xkls, _ = update(ex, xactor, opt_xa, opt_xc, xlr, xb, xret, xadv_f, use, it < a.critic_iters)

        it += 1
        if it % 20 == 0 or (el >= 60 * a.minutes):
            n = count[0].clamp(min=1)
            pc = (100 * count[1:] / n).tolist()
            keys = ("both", "taken", "spins", "clean", "lost", "dropped")
            report(
                "train",
                {
                    "it": it,
                    "min": round(el / 60, 2),
                    "Msteps": round(it * N * T / 1e6, 3),
                    **{k: round(v, 2) for k, v in zip(keys, pc)},
                    "std": round(ac.log_std.exp().mean().item(), 3),
                    "kl": round(float(np.mean(kls or [0])), 4),
                    "lr": lr,
                    "vl": round(vl, 3),
                    "expert_kl": round(float(np.mean(xkls or [0])), 4),
                    "policy_share": round(buf["own"].mean().item(), 2),
                },
            )
            count.zero_()
        if time.time() - last_eval > 60 * a.eval_every:
            r = evaluate(e, ac)
            report("EVAL", {"min": round(el / 60, 1), **r})
            save("latest.pt", eval=r)
            if r["won"] > best:
                best = r["won"]
                save("best.pt", eval=r)
            last_eval = time.time()

    r = evaluate(e, ac)
    report("EVAL final", r)
    save("latest.pt", eval=r)
    if r["won"] > best:
        save("best.pt", eval=r)
    print("done", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
