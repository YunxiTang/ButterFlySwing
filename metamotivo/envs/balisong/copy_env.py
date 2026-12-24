"""Env in which the policy corrects a recorded motion instead of making one up.

Each world follows one reference (make_aerial_refs.py): its action is the reference's action at this moment plus
`residual` times the policy's. Once the knife has turned as far as in the search, the expert that caught it there takes the
reference's place (a recorded catch cannot react to where the knife is; played blindly it nearly always fails). Observations get the moment, the reference's next action and how far the knife is from it.
"""

from __future__ import annotations

import torch

from .warp_env import BalisongEnvConfig, BalisongWarpEnv, quat_to_mat


class CopyEnv(BalisongWarpEnv):
    extra_obs = 1 + 28 + 3 + 9 + 2 + 22 + 1

    def __init__(self, cfg: BalisongEnvConfig, path: str, residual: float = 0.25, noise: float = 0.05, from_start: float = 0.5):
        self.ref = None
        super().__init__(cfg)
        r = torch.load(path, map_location=self.device)
        self.residual, self.max_noise, self.from_start = residual, noise, from_start
        self.ref_q, self.ref_v, self.ref_goal, self.ref_ctrl, self.ref_net = r["qpos"], r["qvel"], r["goal"], r["ctrl"], r["net"]
        self.M, self.T = self.ref_goal.shape[:2]  # (refs, steps); states have one more: before each step and at the end
        self.ref_action = self.ctrl_to_action(self.ref_goal)
        self.ref_rot = quat_to_mat(self.ref_q[..., self.kq + 3 : self.kq + 7])
        self.ref_plan, self.ref_take, self.ref_pol, self.open_loop = r["plan"], r["take"], r["pol"], r["open_loop"]
        self.used = sorted(set(self.ref_pol.tolist()))
        from scripts.balisong.chain_experts import Expert  # noqa: PLC0415 (it imports the envs)

        self.catchers = {p: Expert(r["policies"][p], self.device) for p in self.used}
        for c in self.catchers.values():
            if c.tracker is not None:
                c.tracker.credit = 1.0
        self.taken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.old_obs, self.turned = None, torch.zeros(self.num_envs, device=self.device)
        N = self.num_envs
        self.ref = torch.zeros(N, dtype=torch.long, device=self.device)
        self.phase = torch.zeros(N, dtype=torch.long, device=self.device)
        self.noise = torch.zeros(N, 1, device=self.device)
        self.fill_bank()
        self.reset()

    def fill_bank(self) -> None:
        """Starts: `from_start` of them at the grip before the throw, the rest at any moment up to shortly after the catch."""
        n, dev = len(self.bank_qpos), self.device
        g = torch.Generator(device=dev).manual_seed(self.cfg.seed)
        r = torch.randint(0, self.M, (n,), device=dev, generator=g)
        t = torch.randint(1, int(0.6 * self.T), (n,), device=dev, generator=g)
        t = torch.where(torch.rand(n, device=dev, generator=g) < self.from_start, 0, t)
        self.bank_ref, self.bank_phase = r, t
        self.bank_qpos, self.bank_qvel, self.bank_net = self.ref_q[r, t], self.ref_v[r, t], self.ref_net[r, t]
        self.bank_act = self.ref_ctrl[r, t]

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        obs = super().reset(mask)
        if self.ref is None:
            return obs
        m = torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if mask is None else mask
        self.ref[m], self.phase[m] = self.bank_ref[self.bank_index[m]], self.bank_phase[self.bank_index[m]]
        u = torch.rand(int(m.sum()), 2, device=self.device, generator=self.gen)
        self.noise[m] = u[:, :1] * torch.where(u[:, 1:] < 0.5, min(0.02, self.max_noise), self.max_noise)  # half of them small
        plan = self.ref_plan[self.ref[m], self.phase[m]]
        self.base_x[m], self.base_v[m], self.taken[m] = plan[:, :6], plan[:, 6:12], plan[:, 12] > 0
        pos, rot, linvel, angvel, hinge, _ = self.knife_in_palm()
        s = {"pos": pos, "rot": rot, "linvel": linvel, "angvel": angvel, "hinge": hinge, "palm_rot": self.palm_frame()[2],
             "start_net": self.ref_net[self.ref, self.phase.clamp(max=self.T)]}
        self.turned[m] = 0
        for c in self.catchers.values():
            c.reset(None if mask is None else m, s)
        return self.observe()

    def step(self, action: torch.Tensor):
        """action: the policy's correction in [-1, 1]. The noise on the finger targets stays unseen by the policy."""
        a = self.ref_action[self.ref, self.phase.clamp(max=self.T - 1)]
        for p, c in self.catchers.items():
            a = torch.where((self.taken & (self.ref_pol[self.ref] == p))[:, None], c.act(self.old_obs, True), a)
        a = a + self.residual * action.clamp(-1, 1)
        a[:, 6:] += self.noise * self._randn(self.num_envs, 22)
        self.phase += 1
        return super().step(a)

    def target(self):
        t = self.phase.clamp(max=self.T)
        return self.ref_q[self.ref, t], self.ref_rot[self.ref, t]

    def knife_state(self):
        s = super().knife_state()
        if self.ref is None:
            return s
        for c in self.catchers.values():
            if c.tracker is not None:
                t = {k: torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in s.items()}
                c.tracker(t)
                self.turned = torch.maximum(self.turned, t["net_turn"])
        self.taken |= (self.turned >= self.ref_take[self.ref]) | (self.phase >= self.open_loop)
        q, R = self.target()
        k = self.kq
        pos = (self.qpos[:, k : k + 3] - q[:, k : k + 3]).norm(dim=-1)
        rot = quat_to_mat(self.qpos[:, k + 3 : k + 7])
        ang = torch.acos((((rot * R).sum((-1, -2)) - 1) / 2).clamp(-1, 1))
        hinge = (self.qpos[:, k + 7 : k + 9] - q[:, k + 7 : k + 9]).abs().mean(-1)
        hand = (self.qpos[:, 6:28] - q[:, 6:28]).pow(2).mean(-1)
        base = (self.qpos[:, :3] - q[:, :3]).norm(dim=-1) / 0.03 + (self.qpos[:, 3:6] - q[:, 3:6]).norm(dim=-1) / 0.3
        g = lambda x: torch.exp(-x.square())  # noqa: E731
        s["track"] = torch.nan_to_num(0.3 * g(pos / 0.04) + 0.25 * g(ang / 0.6) + 0.1 * g(hinge / 0.6) + 0.2 * torch.exp(-hand / 0.09) + 0.15 * g(base))
        return s

    def observe(self) -> torch.Tensor:
        obs = super().observe()
        if self.ref is None:
            return obs
        self.old_obs = obs.clone()  # as the catching experts know it: the targets really sent to the base
        self.old_obs[:, -28:-22] = (self.ctrl[:, :6] / self.act_hi[:6]).clamp(-1, 1)
        q, R = self.target()
        k = self.kq
        now = quat_to_mat(self.qpos[:, k + 3 : k + 7])
        extra = torch.cat([
            (self.phase[:, None] / self.T).clamp(max=1.2),
            self.ref_action[self.ref, self.phase.clamp(max=self.T - 1)],
            (q[:, k : k + 3] - self.qpos[:, k : k + 3]) * 10,
            (R.transpose(-1, -2) @ now).reshape(-1, 9),
            q[:, k + 7 : k + 9] - self.qpos[:, k + 7 : k + 9],
            q[:, 6:28] - self.qpos[:, 6:28],
            self.taken[:, None].float(),
        ], -1)
        return torch.cat([obs, torch.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10, 10)], -1)
