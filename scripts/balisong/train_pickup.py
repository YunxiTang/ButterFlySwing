"""PPO for the missing part of the chaplin: from a normal grip (closed knife) to the V on the index finger.

The policy starts as the reverse opening expert, which with noise sometimes throws the open V over the index finger
(found by searching dataset D for such moments). As soon as the finger is in the V, the chaplin expert may take over
(train_chaplin.py); the policy is paid for how well the knife spins after that. Part of the episodes start on the way to
such moments, at first mostly just before them: states are drawn from the part of the way where the outcome is still open, so
the starts move back towards the closed knife as the policy gets better. With --joint the chaplin expert, which only knows
its own made-up grips, learns at the same time to deal with what it is handed. The pickup policy moves all 28 joints
directly, like the other tricks' policies.

With --arm_share the hand's base cannot move faster during the spin than this share of what a robot arm can do (ARM_LIMITS). The
cap starts loose, at --arm_share_from, and gets tighter each time enough of the spins that began with a closed knife still last.
--way_share does the same for the pickup policy's part, the way onto the finger, with its own cap:

    ... -m scripts.balisong.train_pickup --init checkpoints/balisong/chaplin_pickup/chaplin_pickup.pt --demo_share 0.2 \
        --take_bonus 0.3 --edge_penalty 1.5 --arm_share 0.8 --spin_steps 300 --wrist_penalty 0.05 --out runs/chaplin_gentle/g1

    systemd-run --user --unit pickup -p MemoryMax=24G ... -m scripts.balisong.train_pickup --out runs/chaplin_pickup/j1
"""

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
from metamotivo.envs.balisong.tasks import DirectedOpening
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, quat_to_mat
from scripts.balisong.train_chaplin import FREE, MIN_SPIN, ChaplinEnv
from scripts.balisong.train_chaplin import Args as ChaplinArgs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig, RunningNorm  # noqa: F401

C = "checkpoints/balisong"
BIN = 8  # steps; the ways to the V are divided into parts of this length
N_V = 9  # inputs about the V and the index finger


@dataclasses.dataclass
class Args:
    out: str = "runs/chaplin_pickup/j1"
    starts: str = f"{C}/chaplin_pickup/starts.pt"  # make_pickup_starts.py: closed grips, and states on the way to the V
    demo_share: float = 0.8
    joint: bool = True  # train the chaplin expert, too
    expert_lr: float = 1e-4
    init: str = f"{C}/ppo_experts/open_rev_chain.pt"
    chaplin: str = f"{C}/chaplin_release/chaplin_release.pt"
    sharpa_root: str = "third_party/sharpa-urdf-usd-xml"
    minutes: float = 40.0
    num_envs: int = 16384
    pickup_steps: int = 150  # time to get the V onto the finger
    spin_steps: int = 150  # how long the chaplin expert is watched after that
    take_prob: float = 0.3  # per step with the finger in the V, in training: not always the first, often bad, moment
    shaping: float = 4.0
    take_bonus: float = 1.0
    turn_reward: float = 2.0
    end_bonus: float = 15.0  # still on the finger and turning at the end
    edge_penalty: float = 0.2  # per step
    drop_penalty: float = 2.0
    late_penalty: float = 1.0  # otherwise keeping still is the safe choice
    arm_share: float = 0.0  # > 0: cap on the hand's base in the chaplin expert's part, see above
    arm_share_from: float = 3.0
    arm_lead: float = 0.03  # s, see BalisongEnvConfig.arm_lead and BalisongWarpEnv.trim_base
    arm_factor: float = 0.93  # the cap is multiplied by this ...
    arm_keep: float = 85.0  # ... when this many percent of the training episodes from closed grips end well
    arm_every: int = 15  # updates between two such checks
    wrist_penalty: float = 0.0  # per step of the spin, * how far the base really moves beyond the arm's limits
    way_share: float = 0.0  # > 0: cap on the hand's base in the pickup policy's part, tightened in the same way
    way_share_from: float = 6.0
    way_penalty: float = 0.0  # like wrist_penalty, on the way onto the finger
    critic_iters: int = 15
    eval_every: float = 4.0  # minutes
    device: str = "cuda:0"
    seed: int = 0
    ppo: PPOConfig = dataclasses.field(default_factory=lambda: PPOConfig(gamma=0.995, init_log_std=-1.3, min_std=0.05, reward_scale=0.1, lr=1e-4))


class PickupEnv(ChaplinEnv):
    """ChaplinEnv whose worlds are first driven by the pickup policy (mode 0), then by the chaplin expert (mode 1)."""

    def __init__(self, a: Args):
        self.p = a
        cfg = json.loads((Path(a.chaplin).parent / "config.json").read_text())
        self.ready = False
        super().__init__(ChaplinArgs(num_envs=a.num_envs, seed=a.seed, controller=f"{C}/chaplin/controller.pt", combos=(0,), entry=True, grace=cfg["grace"],
                                     hinge_start=FREE, grips=cfg["grips"], sharpa_root=a.sharpa_root))
        ck = torch.load(a.chaplin, map_location=self.dev, weights_only=False)
        self.expert = ActorCritic(ck["obs_dim"], len(self.names), PPOConfig(**ck["ppo"])).to(self.dev)
        init = torch.load(a.init, map_location=self.dev, weights_only=False)
        own = init.get("expert")
        self.arm_share, self.arm_lead = init.get("arm_share", 0.0), init.get("arm_lead", a.arm_lead)  # the cap this expert knows
        self.way_share = init.get("way_share", 0.0)  # the same for the pickup policy
        self.expert.load_state_dict(own or ck["model"])
        self.expert_src, self.expert_known = ck, own is not None
        s = torch.load(a.starts, map_location=self.dev)
        self.rest, self.demo = s["closed"], s["demo"]
        z = lambda *k: torch.zeros((self.N, *k), device=self.dev)
        self.mode, self.age, self.pot, self.is_demo, self.edge_seen = z().bool(), z(), z(), z().bool(), z().bool()
        self.demo_share, self.take_prob = a.demo_share, a.take_prob
        cell = self.demo["path"] * 1000 + (self.demo["lead"] - 1) // BIN
        self.cells, self.demo_cell = torch.unique(cell, return_inverse=True)  # parts of ways, in order: nearest the V first
        self.cell_lead = self.cells % 1000
        self.p_ok = torch.where(self.cell_lead < 2, 0.2, 0.0)  # success from each part, running mean; the first guess is that it works near the V
        self.cell_n = torch.zeros(len(self.cells), device=self.dev)
        self.src = torch.full((self.N,), -1, device=self.dev)
        self.roll = DirectedOpening(-1.0, from_start=True)  # same task memory as the reverse opening expert
        k = self.sim.p
        self.ready = True
        self.corner = k.blade_width / 2 + 0.009
        self.half_handle = k.handle_width / 2 + 0.009
        self.asked = z(len(self.names))  # with free: what the expert would have done
        self.free = False  # True: `action` moves all worlds, also those in mode 1 (one policy for both parts, distill_six.py)
        self.roll.reset(None, self.roll_state())
        self.restart(torch.ones(self.N, dtype=torch.bool, device=self.dev))

    def roll_state(self) -> dict:
        return {k: v.clone() for k, v in self.env.knife_state().items()}

    def geometry(self) -> dict[str, torch.Tensor]:
        """Where the index finger's axis crosses the knife (knife frame), and what else decides whether it is in the V."""
        env = self.env
        o, axis, _, _ = self.sim.finger()
        k, R = env.xpos[:, env.knife_body_id], quat_to_mat(env.xquat[:, env.knife_body_id])
        cos = (R[:, :, 2] * axis).sum(-1)
        safe = torch.where(cos.abs() < 0.2, torch.where(cos < 0, -0.2, 0.2), cos)
        s = ((k - o) * R[:, :, 2]).sum(-1) / safe
        q = (R.transpose(-1, -2) @ (o + s[:, None] * axis - k)[..., None]).squeeze(-1)
        return {"q": q[:, :2], "s": s, "cos": cos, "hinge": env.qpos[:, env.kq + 7 : env.kq + 9]}

    def potential(self, g: dict) -> torch.Tensor:
        """0..1: how close the finger is to the corner of the V, with the right face outward and the knife half open."""
        bite, safe = g["hinge"].T
        th = safe.clamp(0.7, 2.6)
        cx = (self.half_handle + (self.corner - self.sim.p.pivot_offset) * th.cos()) / th.sin()
        d = (g["q"] - torch.stack([cx, torch.full_like(cx, self.corner)], -1)).norm(dim=-1) + torch.relu(g["s"].abs() - 0.02)
        return torch.nan_to_num((0.6 * torch.exp(-d / 0.04) + 0.4 * torch.exp(-d / 0.12)) * g["cos"].clamp(min=0) * torch.exp(-bite.clamp(min=0) / 0.6) * torch.exp(-((safe - 1.6) / 0.9) ** 2))

    def policy_obs(self) -> torch.Tensor:
        g = self.geometry()
        f = torch.cat([(g["q"] * 15).clamp(-3, 3), (g["s"] * 20).clamp(-3, 3)[:, None], g["cos"][:, None], self.potential(g)[:, None],
                       (self.sim.track()[2]).float()[:, None], self.mode.float()[:, None], (self.age / 100)[:, None], (self.slow / 20)[:, None]], -1)
        return torch.nan_to_num(torch.cat([self.env.observe(), self.roll.features(), f], -1), nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)

    def cell_weight(self) -> torch.Tensor:
        """Parts of the ways from which it sometimes works, and the ones just before parts from which it does."""
        p = self.p_ok
        near = torch.cat([p[:1], p[:-1]])
        near = torch.where(torch.cat([self.cells[:1], self.cells[:-1]]) == self.cells - 1, near, 0.0)
        return 0.004 + torch.maximum(4 * p * (1 - p), near)

    def learn_cells(self, done: torch.Tensor, good: torch.Tensor) -> None:
        w = done & (self.src >= 0)
        n = torch.zeros_like(self.p_ok).index_add_(0, self.src[w], torch.ones_like(self.src[w], dtype=torch.float))
        k = torch.zeros_like(self.p_ok).index_add_(0, self.src[w], good[w].float())
        a = 1 - 0.98**n
        self.p_ok = torch.where(n > 0, self.p_ok + a * (k / n.clamp(min=1) - self.p_ok), self.p_ok)
        self.cell_n += n

    def progress(self) -> dict:
        """Mean success from starts at different distances (steps) from the V."""
        out = {}
        for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 15)):
            w = (self.cell_lead >= lo) & (self.cell_lead < hi)
            out[f"from_{lo * BIN}-{hi * BIN}"] = round(100 * self.p_ok[w].mean().item(), 1)
        return out | {"ways_over_half": int((self.p_ok[self.cell_lead == 0] > 0.5).sum())}

    def restart(self, mask: torch.Tensor) -> None:
        i = mask.nonzero().squeeze(-1)
        if not len(i):
            return
        env, n = self.env, len(i)
        demo = torch.rand(n, device=self.dev) < self.demo_share
        rows = []
        weight = self.cell_weight()[self.demo_cell] / torch.bincount(self.demo_cell)[self.demo_cell]
        for bank in (self.rest, self.demo):
            j = torch.randint(0, len(bank["qpos"]), (n,), device=self.dev) if bank is self.rest else torch.multinomial(weight, n, replacement=True)
            rows.append([bank[k][j] for k in ("qpos", "qvel", "act")])
        q, v, u = (torch.where(demo[:, None], d, r) for r, d in zip(*rows))
        self.src[i] = torch.where(demo, self.demo_cell[j], -1)
        env.qpos[i], env.qvel[i], env.qacc_warmstart[i], env.ctrl[i] = q, v, 0, u
        env.prev_action[i] = env.ctrl_to_action(u)
        self.is_demo[i], self.mode[i], self.age[i], self.edge_seen[i] = demo, False, 0, False
        for t in (self.net, self.far, self.body_turns, self.steps, self.prev, self.slow, self.omega):
            t[i] = 0
        env._forward_position()
        self.roll.reset(mask, self.roll_state())
        self.pot[i] = self.potential(self.geometry())[i]

    def take_over(self, mask: torch.Tensor) -> None:
        """The chaplin expert drives these worlds from now on (its pose and circles come from its own hanging starts)."""
        i = mask.nonzero().squeeze(-1)
        if not len(i):
            return
        j = torch.randint(0, len(self.hang_bank[0]), (len(i),), device=self.dev)
        self.tgt[i], self.b1[i], self.b2[i], self.X[i] = (self.hang_bank[k][j] for k in (2, 3, 4, 5))
        sg = self.hang_bank[6][j]
        self.spin[i], self.side[i], self.tgt0[i], self.grip[i] = sg[:, 0], sg[:, 1], self.env.ctrl[i].clone(), 1.0
        for t in (self.net, self.far, self.body_turns, self.steps, self.prev, self.slow, self.omega):
            t[i] = 0
        phi, s, _ = self.sim.track()
        self.phi[i], self.s[i] = phi[i], s[i]
        self.mode[i], self.age[i] = True, 0

    def expert_ctrl(self, x: torch.Tensor) -> torch.Tensor:
        c = self.controller()
        c[:, self.ids] += self.scale * x
        c = torch.maximum(torch.minimum(torch.nan_to_num(c), self.env.act_hi), self.env.act_lo)
        return self.env.trim_base(c, self.arm_share, self.arm_lead) if self.arm_share else c

    def pickup_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        c = self.env.action_to_ctrl(action.clamp(-1, 1))
        return self.env.trim_base(c, self.way_share, self.arm_lead) if self.way_share else c

    def step(self, action: torch.Tensor, x: torch.Tensor | None = None):
        """action: 28 joint targets in [-1, 1], used in the worlds the policy drives; x: the chaplin expert's action, for the
        others (default: without noise). The caller restarts finished worlds."""
        env, p, m = self.env, self.p, self.mode.clone()
        c = env.action_to_ctrl(action.clamp(-1, 1)) if self.free else self.pickup_ctrl(action)
        if self.free:
            x = self.asked  # its last output is an input of the expert; one derived from c differs at the joint limits
        else:
            x = (self.expert.act(self.obs(), True) if x is None else x).clamp(-1, 1)
            c = torch.where(m[:, None], self.expert_ctrl(x), c)
        c = torch.maximum(torch.minimum(c, env.act_hi), env.act_lo)
        last, v0 = env.prev_action.clone(), env.qvel[:, :6].clone()
        env.ctrl[:] = c
        env.prev_action[:] = env.ctrl_to_action(c)
        torch.cuda.synchronize(self.dev)
        env.wp.capture_launch(env._step_graph)
        env.wp.synchronize_device(env.cfg.device)
        phi, s, on = self.sim.track()
        d = torch.nan_to_num(torch.remainder(phi - self.phi + math.pi, 2 * math.pi) - math.pi)
        self.phi, self.s = torch.nan_to_num(phi), torch.nan_to_num(s)
        self.omega = 0.8 * self.omega + 0.2 * d / self.dt
        self.slow = torch.where(m, 0.95 * self.slow + 0.05 * d * self.spin / self.dt, self.slow)
        self.steps += 1
        self.age += 1
        self.prev = torch.where(m[:, None], x, self.prev)
        broken = ~torch.isfinite(env.physics()).all(-1) | (env.qvel.abs() > 1e4).any(-1)
        edge, _ = self.sim.contacts()
        # expert's part
        self.net += torch.where(m & on, d * self.spin / (2 * math.pi), 0.0)
        gain = (self.net - self.far).clamp(0, 5 * self.dt)
        self.far = torch.maximum(self.far, self.net)
        lost = m & (~on | ((self.slow < MIN_SPIN) & (self.steps > self.grace)))
        won = m & ~lost & ~broken & (self.age >= p.spin_steps)
        good = won & (self.slow > 2 * math.pi)
        # policy's part
        self.roll(self.roll_state())
        g = self.geometry()
        pot = self.potential(g)
        pos = env.knife_in_palm()[0]
        dropped = ~m & ((pos[:, 0] < -0.1) | (pos.norm(dim=-1) > 0.35))
        late = ~m & (self.age >= p.pickup_steps)
        in_v = ~m & on & (g["cos"] > 0) & ~edge & ~broken & ~dropped
        take = in_v & (torch.rand(self.N, device=self.dev) < self.take_prob)
        self.edge_seen |= edge
        r = torch.where(m, p.turn_reward * gain + p.end_bonus * good - p.drop_penalty * lost,
                        p.shaping * (pot - self.pot) + p.take_bonus * take - p.drop_penalty * dropped - p.late_penalty * late - 0.02 * (env.prev_action - last).pow(2).mean(-1))
        v = env.qvel[:, :6].clone()
        excess = wrist_excess({"wrist_vel": v, "wrist_acc": (v - v0) / self.dt})
        r = r - p.edge_penalty * edge - excess * torch.where(m, p.wrist_penalty, p.way_penalty)
        self.pot = pot
        self.take_over(take & ~late)
        done = broken | lost | won | dropped | late
        return torch.nan_to_num(r).clamp(-25, 25), done, {"policy": ~m, "good": good, "take": take, "won": good, "clean": good & ~self.edge_seen, "lost": lost,
                                                          "dropped": dropped, "late": late, "in_v": in_v, "demo": self.is_demo.clone(), "over": excess > 0}


@torch.no_grad()
def evaluate(e: PickupEnv, ac: ActorCritic, take_prob: float = 0.3, spin: int | None = None) -> dict:
    """One episode per world without noise, from closed grips only; `spin`: another time (steps) to watch the spin for.
    over_*: percent of the steps in which the hand's base moves beyond the arm's limits (steady: from 0.3 s into the spin)."""
    keep, spin_steps = (e.demo_share, e.take_prob), e.p.spin_steps
    e.p.spin_steps = spin or spin_steps
    e.demo_share, e.take_prob = 0.0, take_prob
    everyone = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    e.restart(everyone)
    alive, out = everyone.clone(), {k: torch.zeros(e.N, dtype=torch.bool, device=e.dev) for k in ("take", "won", "clean", "dropped", "in_v")}
    n, over, speed = torch.zeros(3, device=e.dev), torch.zeros(3, device=e.dev), torch.zeros((), device=e.dev)
    for _ in range(e.p.pickup_steps + e.p.spin_steps + 2):
        part = torch.stack([~e.mode, e.mode, e.mode & (e.age > 30)]) & alive
        _, done, info = e.step(ac.act(e.policy_obs(), True))
        n, over = n + part.sum(-1), over + (part & info["over"]).sum(-1)
        speed += (e.slow * (part[2] & e.mode)).sum() / (2 * math.pi)
        for k, v in out.items():
            v |= info[k] & alive
        alive &= ~done
        if not alive.any():
            break
    (e.demo_share, e.take_prob), e.p.spin_steps = keep, spin_steps
    e.restart(everyone)
    r = {k: round(100 * v.float().mean().item(), 2) for k, v in out.items()}
    r |= {f"over_{k}": round(v, 1) for k, v in zip(("way_in", "spin", "steady"), (100 * over / n.clamp(min=1)).tolist())}
    return r | {"turns_per_s": round((speed / n[2].clamp(min=1)).item(), 2), "arm_share": round(e.arm_share, 3), "way_share": round(e.way_share, 3), "way_in_s": round((n[0] / e.N * e.dt).item(), 2)}


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    torch.cuda.set_device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    log = open(out / "log.jsonl", "w")
    e = PickupEnv(a)
    P, N, T, dev, D = a.ppo, a.num_envs, a.ppo.horizon, e.dev, OBS_DIM + 2 + N_V
    ac = ActorCritic(D, N_HAND, P).to(dev)
    src = torch.load(a.init, map_location=dev, weights_only=False)
    own = ac.state_dict()
    with torch.no_grad():
        for k, v in src["model"].items():
            t = own[k]
            if k == "log_std" and t.shape == v.shape and D != v.shape[0]:
                if src.get("obs_dim") == D:
                    t.copy_(v)
            elif t.shape == v.shape:
                t.copy_(v)
            else:  # further inputs: ignored by the network at first
                n = v.shape[-1]
                if t.dim() == 2:
                    t.zero_()
                t[..., :n] = v
        if src.get("obs_dim") != D:  # the critic knew another reward
            nn.init.zeros_(ac.critic[-1].weight)
            nn.init.zeros_(ac.critic[-1].bias)
            own["obs_norm.count"].fill_(5e7)
    actor = [*ac.actor.parameters(), ac.log_std]
    opt_a, opt_c = torch.optim.Adam(actor, lr=P.lr), torch.optim.Adam(ac.critic.parameters(), lr=5e-4)
    lr = P.lr
    ex, XP = e.expert, dataclasses.replace(PPOConfig(**e.expert_src["ppo"]), min_std=0.05)
    X, K = e.expert_src["obs_dim"], len(e.names)
    if not e.expert_known:  # another reward than in its own training
        nn.init.zeros_(ex.critic[-1].weight)
        nn.init.zeros_(ex.critic[-1].bias)
    xactor = [*ex.actor.parameters(), ex.log_std]
    opt_xa, opt_xc = torch.optim.Adam(xactor, lr=a.expert_lr), torch.optim.Adam(ex.critic.parameters(), lr=5e-4)
    xlr = a.expert_lr

    def update(net, params, oa, oc, rate, b, ret, adv, use, freeze) -> tuple[float, list, float]:
        """PPO epochs on the samples in use (indices); returns the new learning rate, the KLs and the last value loss."""
        kls, vl = [], torch.zeros(())
        for _ in range(P.epochs):
            for i in use[torch.randperm(len(use), device=dev)].chunk(P.minibatches):
                v = net.value(b["obs"][i])
                vc = b["val"][i] + (v - b["val"][i]).clamp(-P.value_clip, P.value_clip)
                vl = torch.max((v - ret[i]).pow(2), (vc - ret[i]).pow(2)).mean()
                oc.zero_grad(set_to_none=True)
                vl.backward()
                nn.utils.clip_grad_norm_(net.critic.parameters(), P.max_grad_norm)
                oc.step()
                i = i[b["own"][i] > 0]
                if freeze or len(i) < 1000:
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
        torch.save({"model": ac.state_dict(), "expert": ex.state_dict(), "expert_ppo": dataclasses.asdict(XP), "ppo": dataclasses.asdict(P), "obs_dim": D, "task": "chaplin_pickup", "arm_share": e.arm_share, "arm_lead": e.arm_lead, "way_share": e.way_share, **kw}, out / name)

    report("START", evaluate(e, ac))
    if a.arm_share or a.way_share:
        assert a.arm_share, "the cap of the way in needs one in the spin"
        e.arm_share, e.arm_lead = a.arm_share_from, a.arm_lead
        e.way_share = a.way_share_from if a.way_share else 0.0
        report("START with the first cap", evaluate(e, ac))
    ends = torch.zeros(2, device=dev)  # training episodes from closed grips since the last look at the cap: ended, ended well
    buf = {k: torch.zeros((T, N, *s), device=dev) for k, s in (("obs", (D,)), ("act", (N_HAND,)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ()), ("own", ()))}
    xbuf = {k: torch.zeros((T, N, *s), device=dev) for k, s in (("obs", (X,)), ("act", (K,)), ("logp", ()), ("val", ()), ("own", ()))}
    t0 = last_eval = time.time()
    it, best, count = 0, -1.0, torch.zeros(2, 7, device=dev)
    while (el := time.time() - t0) < 60 * a.minutes:
        with torch.no_grad():
            for t in range(T):
                obs = e.policy_obs()
                ac.obs_norm.update(obs[~e.mode])
                on = ac.obs_norm(obs)
                d = ac.dist(on)
                act = d.sample()
                buf["obs"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = on, act, d.log_prob(act).sum(-1), ac.value(on)
                x = None
                if a.joint:
                    xo = e.obs()
                    ex.obs_norm.update(xo[e.mode]) if e.mode.any() else None
                    xn = ex.obs_norm(xo)
                    d = ex.dist(xn)
                    x = d.sample()
                    xbuf["obs"][t], xbuf["act"][t], xbuf["logp"][t], xbuf["val"][t], xbuf["own"][t] = xn, x, d.log_prob(x).sum(-1), ex.value(xn), e.mode.float()
                r, done, info = e.step(act, x)
                buf["rew"][t], buf["done"][t], buf["own"][t] = r * P.reward_scale, done.float(), info["policy"].float()
                for i in (0, 1):
                    w = info["demo"] == bool(i)
                    count[i] += torch.stack([(x & w).sum() for x in (done, info["take"], info["won"], info["clean"], info["lost"], info["dropped"], info["late"])])
                w = done & ~info["demo"]
                ends += torch.stack([w.sum(), (w & info["good"]).sum()])
                e.learn_cells(done, info["good"])
                e.restart(done)
            last = ac.value(ac.obs_norm(e.policy_obs()))
            adv, gae = torch.zeros_like(buf["rew"]), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv, nt = last if t == T - 1 else buf["val"][t + 1], 1 - buf["done"][t]
                lam = torch.where(buf["own"][t] > 0, P.lam, 1.0)  # the expert's part is an outcome, not a choice
                gae = buf["rew"][t] + P.gamma * nv * nt - buf["val"][t] + P.gamma * lam * nt * gae
                adv[t] = gae
            b = {k: v.reshape(N * T, *v.shape[2:]) for k, v in buf.items()}
            ret, adv, own_ = (adv + buf["val"]).reshape(-1), adv.reshape(-1), b["own"] > 0
            adv = (adv - adv[own_].mean()) / (adv[own_].std() + 1e-8)
        lr, kls, vl = update(ac, actor, opt_a, opt_c, lr, b, ret, adv, torch.arange(N * T, device=dev), it < a.critic_iters)
        xkls = []
        if a.joint:
            with torch.no_grad():
                last = ex.value(ex.obs_norm(e.obs())) * e.mode
                xadv, gae = torch.zeros_like(buf["rew"]), torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv, nt = last if t == T - 1 else xbuf["val"][t + 1], 1 - buf["done"][t]
                    gae = (buf["rew"][t] + P.gamma * nv * nt - xbuf["val"][t] + P.gamma * P.lam * nt * gae) * xbuf["own"][t]
                    xadv[t] = gae
                b = {k: v.reshape(N * T, *v.shape[2:]) for k, v in xbuf.items()}
                use = b["own"].nonzero().squeeze(-1)
                ret, adv = (xadv + xbuf["val"]).reshape(-1), xadv.reshape(-1)
                adv = (adv - adv[use].mean()) / (adv[use].std() + 1e-8) if len(use) > 1 else adv
            if len(use) > 8000:
                xlr, xkls, _ = update(ex, xactor, opt_xa, opt_xc, xlr, b, ret, adv, use, it < a.critic_iters)
        it += 1
        if a.arm_share and it > a.critic_iters and it % a.arm_every == 0:
            if ends[1] >= a.arm_keep / 100 * ends[0] and (e.arm_share > a.arm_share or e.way_share > a.way_share) and ends[0] > 1000:
                save("last_kept.pt")  # with the tightest cap that it is known to cope with
                e.arm_share = max(a.arm_share, e.arm_share * a.arm_factor)
                e.way_share = max(a.way_share, e.way_share * a.arm_factor)
                best = -1.0  # what counts is the result with the tightest cap
            ends.zero_()
        if it % 20 == 0:
            n = count[:, :1].clamp(min=1)
            pc = (100 * count[:, 1:] / n).tolist()
            keys = ("taken", "spins", "clean", "lost", "dropped", "late")
            report("train", {"min": round(el / 60, 1), "Msteps": round(it * N * T / 1e6), **{f"{w}_{k}": round(v, 2) for w, row in zip(("closed", "demo"), pc) for k, v in zip(keys, row)},
                             "std": round(ac.log_std.exp().mean().item(), 3), "kl": round(float(np.mean(kls or [0])), 4), "lr": lr, "value_loss": round(vl, 3), "expert_std": round(ex.log_std.exp().mean().item(), 3), "expert_kl": round(float(np.mean(xkls or [0])), 4), "policy_share": round(buf["own"].mean().item(), 2), "arm_share": round(e.arm_share, 3), "way_share": round(e.way_share, 3), **e.progress()})
            count.zero_()
        if time.time() - last_eval > 60 * a.eval_every:
            r = evaluate(e, ac)
            report("EVAL from closed grips", {"min": round(el / 60, 1), **r})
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
