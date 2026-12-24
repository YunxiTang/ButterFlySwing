"""PPO trial for the chaplin (the knife orbiting the index finger), with a time limit.

The policy corrects the hand-written circling controller of chaplin_feasibility.py (hand base and index finger only; the
other fingers keep their pose). Episodes start with the knife already spinning on a finger pointing 30 degrees up.
Curriculum: the handle pivots start stiff, where circling alone works, and get looser each time the policy averages
`advance_turns` turns per episode. What counts is the regular test on the normal, free pivots ("EVAL free").

With --entry the policy also learns to start the spin: the knife starts slower and slower, down to hanging still over the
finger, and has `grace` seconds to get going. The test then starts from hanging still:

    ... -m scripts.balisong.train_chaplin --entry --init checkpoints/balisong/chaplin/chaplin.pt \
        --controller checkpoints/balisong/chaplin/controller.pt --combos 0 --hinge_start 8e-4 --out runs/chaplin_entry

    systemd-run --user --scope -p MemoryMax=24G --quiet .venv/bin/python -m scripts.balisong.train_chaplin \
        --controller runs/chaplin_feasibility/up30_stiff/locked.pt --minutes 60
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

from metamotivo.envs.balisong.warp_env import OBS_DIM, quat_to_mat
from scripts.balisong.chaplin_feasibility import CAUSES, COMBOS, MIN_SPIN, NAMES, Chaplin, wrap
from scripts.balisong.chaplin_feasibility import Args as SimArgs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig

ACT = ["x_joint", "y_joint", "z_joint", "roll_joint", "pitch_joint", "yaw_joint", "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"]
SCALE = [0.05, 0.05, 0.05, 0.4, 0.4, 0.2, 0.5, 0.35, 0.5, 0.5]  # m / rad per unit of action
N_FEAT = 11 + len(ACT)
FREE = 8e-4  # N*m, the knife model's own pivot friction


@dataclasses.dataclass
class Args:
    controller: str = "runs/chaplin_feasibility/up30_stiff/locked.pt"
    combos: tuple[int, ...] = (0, 1)  # one spin direction, either face of the knife outward
    out: str = "runs/chaplin_ppo"
    minutes: float = 60.0
    free_from: float = 0.75  # share of the time after which training is on free pivots, whatever level was reached
    eval_every: float = 5.0  # minutes
    num_envs: int = 8192
    horizon: int = 24
    episode_steps: int = 300
    eval_steps: int = 600
    finger_up: float = 30.0
    hinge_start: float = 2.0
    hinge_factor: float = 0.7
    advance_turns: float = 4.0
    init: str | None = None  # checkpoint to continue from
    entry: bool = False  # learn to start the spin, see above
    grace: float = 1.5  # s, with --entry: time before a knife that does not turn ends the episode
    speed_step: float = 0.1  # with --entry: the slowest start (share of the usual spin) goes down by this ...
    advance_share: float = 0.7  # ... each time this share of the slowest starts last the whole episode
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    seed: int = 0
    ppo: PPOConfig = dataclasses.field(default_factory=lambda: PPOConfig(init_log_std=-1.4, min_std=0.08, minibatches=4, epochs=5))


class ChaplinEnv:
    def __init__(self, a: Args):
        self.a = a
        self.sim = Chaplin(SimArgs(num_envs=a.num_envs, sharpa_root=a.sharpa_root, finger_up=a.finger_up, seed=a.seed))
        self.env, self.dev, self.N, self.dt = self.sim.env, self.sim.dev, a.num_envs, self.sim.dt
        self.ids = torch.tensor([self.sim.act[n] for n in ACT], device=self.dev)
        self.scale = torch.tensor(SCALE, device=self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(a.seed)
        self.grace = round(a.grace / self.dt) if a.entry else 0
        self.lo = 1.0  # slowest start in the bank
        self.eval_bank = self.build_bank(0.0, 0.0) if a.entry else None
        self.bank = self.build_bank(1.0, 1.0)
        self.set_hinge(a.hinge_start)
        z = lambda *s: torch.zeros((self.N, *s), device=self.dev)
        self.tgt, self.b1, self.b2, self.X, self.spin, self.side = z(28), z(3), z(3), z(len(NAMES)), z(), z()
        self.phi, self.s, self.omega, self.slow, self.net, self.far, self.body_turns = (z() for _ in range(7))
        self.steps, self.prev, self.speed = z(), z(len(ACT)), z()
        self.reset(torch.ones(self.N, dtype=torch.bool, device=self.dev))

    def set_hinge(self, h: float) -> None:
        self.hinge = h
        f = self.env.wp.to_torch(self.env.m.dof_frictionloss)
        f[..., self.env.kv + 6 : self.env.kv + 8] = h

    def build_bank(self, lo: float, hi: float) -> list[torch.Tensor]:
        """Start states with lo to hi times the usual spin. Clobbers all worlds: call reset() afterwards."""
        mean = torch.load(self.a.controller)["mean"].to(self.dev)
        rows = []
        U = lambda s: s * (2 * torch.rand(self.N, device=self.dev, generator=self.gen) - 1)
        for k in range(4):
            c = torch.tensor(self.a.combos, device=self.dev)[torch.arange(self.N, device=self.dev) % len(self.a.combos)]
            X = mean[c].clone()
            i = NAMES.index
            X[:, i("v_angle")] += U(0.15)
            X[:, i("omega0")] *= 1 + U(0.1)
            X[:, i("amp0")] *= 0.8 + U(0.3)
            X[:, i("s0")] += U(0.004)
            speed = lo + (hi - lo) * torch.rand(self.N, device=self.dev, generator=self.gen)
            X[:, i("omega0")] *= speed
            x = dict(zip(NAMES, X.T))
            if lo < 1:  # a slow knife only stays on the finger when it hangs from it, so start it near the bottom
                x["com_angle"] = math.pi + U(math.pi) * torch.where(speed > 0.85, torch.ones_like(speed), 0.05 + 0.6 * speed)
            sg = torch.tensor(COMBOS, device=self.dev, dtype=torch.float32)[c]
            tgt, ok = self.sim.start(x, sg[:, 0], sg[:, 1], torch.Generator(device=self.dev).manual_seed(self.a.seed + 10 + k))
            ok = ok & self.sim.track()[2]
            rows.append([t[ok].clone() for t in (self.env.qpos, self.env.qvel, tgt, self.sim.b1, self.sim.b2, X, sg, speed)])
        bank = [torch.cat(t) for t in zip(*rows)]
        print(f"start bank, speed {lo:.2f} to {hi:.2f}: {len(bank[0])} of {4 * self.N}", flush=True)
        return bank

    def reset(self, mask: torch.Tensor) -> None:
        idx = mask.nonzero().squeeze(-1)
        if not len(idx):
            return
        env = self.env
        j = torch.randint(0, len(self.bank[0]), (len(idx),), device=self.dev, generator=self.gen)
        q, v, tgt, b1, b2, X, sg, self.speed[idx] = (t[j] for t in self.bank)
        env.qpos[idx], env.qvel[idx], env.qacc_warmstart[idx], env.ctrl[idx] = q, v, 0, tgt
        env.prev_action[idx] = env.ctrl_to_action(tgt)
        self.tgt[idx], self.b1[idx], self.b2[idx], self.X[idx], self.spin[idx], self.side[idx] = tgt, b1, b2, X, sg[:, 0], sg[:, 1]
        env._forward_position()
        phi, s, _ = self.sim.track()
        self.phi[idx], self.s[idx] = phi[idx], s[idx]
        self.omega[idx] = sg[:, 0] * X[:, NAMES.index("omega0")]
        self.slow[idx] = X[:, NAMES.index("omega0")]
        for t in (self.net, self.far, self.body_turns, self.steps, self.prev):
            t[idx] = 0

    def elevation(self) -> torch.Tensor:
        return torch.asin(self.sim.finger()[1][:, 2].clamp(-1, 1))

    def obs(self) -> torch.Tensor:
        f = torch.stack([self.phi.sin(), self.phi.cos(), 20 * self.s, self.omega / 20, self.slow / 20, self.side, self.elevation(),
                         self.spin, (self.far - self.net).clamp(0, 1), self.env.qpos[:, self.env.kq + 7], self.env.qpos[:, self.env.kq + 8]], -1)
        return torch.nan_to_num(torch.cat([self.env.observe(), f, self.prev], -1), nan=0.0, posinf=0.0, neginf=0.0).clamp(-100, 100)

    def controller(self) -> torch.Tensor:
        x = dict(zip(NAMES, self.X.T))
        a = self.phi + self.spin * x["phase"]
        r = (x["amp"] + x["k_omega"] * (x["omega_ref"] - self.omega * self.spin)).clamp(0, 0.06)
        c, act = self.tgt.clone(), self.sim.act
        c[:, act["pitch_joint"]] += x["k_pitch"] * (self.s - x["s0"])
        c[:, act["roll_joint"]] += x["k_roll"] * (self.s - x["s0"])
        circle = (r * a.cos())[:, None] * self.b1 + (r * a.sin())[:, None] * self.b2
        c[:, [act[f"{k}_joint"] for k in "xyz"]] = self.sim.to_slides(circle)
        c[:, act["index_MCP_FE"]] += x["amp_fe"] * (a + self.spin * x["phase_fe"]).cos()
        c[:, act["index_MCP_AA"]] += x["amp_aa"] * (a + self.spin * x["phase_aa"]).cos()
        return torch.maximum(torch.minimum(c, self.env.act_hi), self.env.act_lo)

    def step(self, action: torch.Tensor):
        """Returns reward, terminated, truncated, info; the caller resets."""
        env, action = self.env, action.clamp(-1, 1)
        c = self.controller()
        c[:, self.ids] += self.scale * action
        c = torch.maximum(torch.minimum(torch.nan_to_num(c), env.act_hi), env.act_lo)
        env.ctrl[:] = c
        env.prev_action[:] = env.ctrl_to_action(c)
        torch.cuda.synchronize(self.dev)
        env.wp.capture_launch(env._step_graph)
        env.wp.synchronize_device(env.cfg.device)
        phi, s, on = self.sim.track()
        d = torch.nan_to_num(wrap(phi - self.phi))
        self.phi, self.s = torch.nan_to_num(phi), torch.nan_to_num(s)
        self.omega = 0.8 * self.omega + 0.2 * d / self.dt
        self.slow = 0.95 * self.slow + 0.05 * d * self.spin / self.dt
        self.steps += 1
        stalled = (self.slow < MIN_SPIN) & (self.steps > self.grace)
        term = stalled | ~on | ~torch.isfinite(env.physics()).all(-1) | (env.qvel.abs() > 1e4).any(-1)
        cause = torch.cat([stalled[:, None], self.sim.bad], -1).float().argmax(-1)
        # a second, independent count: the blade's own rotation about the finger
        axis = self.sim.finger()[1]
        R = quat_to_mat(env.xquat[:, env.knife_body_id])
        w = (R @ env.qvel[:, env.kv + 3 : env.kv + 6, None]).squeeze(-1)
        self.body_turns += torch.nan_to_num((w * axis).sum(-1) * self.spin * self.dt / (2 * math.pi)) * ~term
        # new ground only, at most 5 turns/s
        self.net += d * self.spin / (2 * math.pi) * ~term
        gain = (self.net - self.far).clamp(0, 5 * self.dt)
        self.far = torch.maximum(self.far, self.net)
        edge, other = self.sim.contacts()
        hinge = env.qpos[:, env.kq + 7 : env.kq + 9]
        off = torch.relu((self.elevation() - math.radians(self.a.finger_up)).abs() - math.radians(15))
        r = 20 * gain - 1.0 * edge.float() - 0.2 * other.float() - 0.02 * (action - self.prev).pow(2).mean(-1) - 2.0 * off
        r = r - 0.1 * hinge[:, 0].clamp(0, 1.5) - 0.2 * torch.relu((hinge[:, 1] - 1.8).abs() - 0.4) - 5.0 * term.float()
        self.prev = action.clone()
        trunc = (self.steps >= self.a.episode_steps) & ~term
        return torch.nan_to_num(r).clamp(-10, 10), term, trunc, {"cause": cause, "edge": edge, "other": other}


@torch.no_grad()
def evaluate(e: ChaplinEnv, ac: ActorCritic | None, hinge: float, steps: int, record: int = 0, bank: list | None = None) -> dict:
    """Noise-free policy (or the bare controller if ac is None) from fresh starts, each world followed until its first failure."""
    before, train_bank = e.hinge, e.bank
    e.bank = bank or e.eval_bank or e.bank
    e.set_hinge(hinge)
    gen = e.gen.get_state()
    e.gen.manual_seed(12345)  # the same starts every time
    e.reset(torch.ones(e.N, dtype=torch.bool, device=e.dev))
    e.gen.set_state(gen)
    alive = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    turns, body, half, life = (torch.zeros(e.N, device=e.dev) for _ in range(4))
    edge = torch.zeros_like(alive)
    cause, side, qpos = torch.full((e.N,), -1, device=e.dev), e.side.clone(), []
    for t in range(steps):
        a = torch.zeros((e.N, len(ACT)), device=e.dev) if ac is None else ac.act(e.obs(), deterministic=True)
        _, term, _, info = e.step(a)
        cause = torch.where(alive & term, info["cause"], cause)
        alive &= ~term
        turns, body = torch.where(alive, e.net, turns), torch.where(alive, e.body_turns, body)
        life += alive * e.dt
        edge |= info["edge"] & alive
        if t == steps // 2:
            half = turns.clone()
        if record:
            qpos.append(e.env.qpos[:record].cpu())
    ok = alive & (turns - half >= steps * e.dt / 2) & ~edge  # as in chaplin_feasibility: 1 turn/s or more in the second half
    out = {"hinge": hinge, "success": ok.float().mean().item(), "median_turns": turns.median().item(), "mean_turns": turns.mean().item(),
           "median_body_turns": body.median().item(), "p90_turns": turns.quantile(0.9).item(), "median_life_s": life.median().item(),
           "alive_at_end": alive.float().mean().item(), "edge": edge.float().mean().item(),
           "turns_by_side": [round(turns[side == v].median().item(), 2) if (side == v).any() else None for v in (1, -1)],
           "ended_by": {k: round((cause == i).float().mean().item(), 2) for i, k in enumerate(CAUSES) if (cause == i).any()}}
    if record:
        out |= {"qpos": torch.stack(qpos).numpy(), "turns": turns[:record].cpu().numpy(), "life": life[:record].cpu().numpy()}
    e.set_hinge(before)
    e.bank = train_bank
    e.reset(torch.ones(e.N, dtype=torch.bool, device=e.dev))
    return out


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    e = ChaplinEnv(a)
    P, N, T, dev, D = a.ppo, a.num_envs, a.horizon, e.dev, OBS_DIM + N_FEAT
    ac = ActorCritic(D, len(ACT), P).to(dev)
    if a.init:
        ac.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
    opt = torch.optim.Adam(ac.parameters(), lr=P.lr)
    lr = P.lr
    log = open(out / "log.jsonl", "w")

    def report(tag: str, r: dict) -> None:
        r = {k: round(v, 3) if isinstance(v, float) and k != "hinge" else v for k, v in r.items()}
        print(tag, json.dumps(r), flush=True)
        log.write(json.dumps({"tag": tag, **r}) + "\n")
        log.flush()

    report("BASE controller only, free", evaluate(e, None, FREE, a.eval_steps))
    report("BASE controller only, stiff", evaluate(e, None, a.hinge_start, a.eval_steps))
    save = lambda name, **kw: torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(P), "obs_dim": D, "hinge": e.hinge, **kw}, out / name)

    buf = {k: torch.zeros((T, N, *s), device=dev) for k, s in (("obs", (D,)), ("act", (len(ACT),)), ("logp", ()), ("rew", ()), ("done", ()), ("val", ()))}
    t0 = last_eval = time.time()
    it, best, ep_turns, ep_len, ep_slowest, forced = 0, -1.0, [], [], [], False
    obs = e.obs()
    while (el := time.time() - t0) < 60 * a.minutes:
        with torch.no_grad():
            for t in range(T):
                ac.obs_norm.update(obs)
                on = ac.obs_norm(obs)
                d = ac.dist(on)
                act = d.sample()
                buf["obs"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = on, act, d.log_prob(act).sum(-1), ac.value(on)
                r, term, trunc, _ = e.step(act)
                if trunc.any():
                    r = r + P.gamma * trunc.float() * ac.value(ac.obs_norm(e.obs()))
                done = term | trunc
                buf["rew"][t], buf["done"][t] = r, done.float()
                if done.any():
                    ep_turns.append(e.net[done].clone())
                    ep_len.append(e.steps[done].clone())
                    ep_slowest.append(trunc[done & (e.speed <= e.lo + 0.1)].float())
                    e.reset(done)
                obs = e.obs()
            last = ac.value(ac.obs_norm(obs))
            adv, gae = torch.zeros_like(buf["rew"]), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv, nt = last if t == T - 1 else buf["val"][t + 1], 1 - buf["done"][t]
                gae = buf["rew"][t] + P.gamma * nv * nt - buf["val"][t] + P.gamma * P.lam * nt * gae
                adv[t] = gae
            b = {k: v.reshape(N * T, *v.shape[2:]) for k, v in buf.items()}
            ret = (adv + buf["val"]).reshape(-1)
            adv = adv.reshape(-1)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(P.epochs):
            for i in torch.randperm(N * T, device=dev).chunk(P.minibatches):
                d = ac.dist(b["obs"][i])
                logp = d.log_prob(b["act"][i]).sum(-1)
                ratio = (logp - b["logp"][i]).exp()
                pg = -torch.min(ratio * adv[i], ratio.clamp(1 - P.clip, 1 + P.clip) * adv[i]).mean()
                v = ac.value(b["obs"][i])
                vc = b["val"][i] + (v - b["val"][i]).clamp(-P.value_clip, P.value_clip)
                loss = pg + P.value_coef * torch.max((v - ret[i]).pow(2), (vc - ret[i]).pow(2)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), P.max_grad_norm)
                opt.step()
                kl = (b["logp"][i] - logp).mean().item()
                lr = max(lr / 1.5, P.lr_min) if kl > 2 * P.target_kl else min(lr * 1.5, 1e-3) if kl < P.target_kl / 2 else lr
                for g in opt.param_groups:
                    g["lr"] = lr
        it += 1
        if it % 20 == 0 and ep_turns:
            tr, ln = torch.cat(ep_turns), torch.cat(ep_len)
            report("train", {"min": el / 60, "iter": it, "Msteps": it * N * T / 1e6, "hinge": e.hinge, "episode_turns": tr.mean().item(),
                             "episode_s": ln.mean().item() * e.dt, "full_episodes": (ln >= a.episode_steps).float().mean().item(),
                             "std": ac.log_std.clamp(min=ac.min_log_std).exp().mean().item(), "lr": lr})
            if tr.mean() >= a.advance_turns and e.hinge > FREE:
                e.set_hinge(max(FREE, e.hinge * a.hinge_factor))
            if a.entry:
                share = torch.cat(ep_slowest)
                share = share.mean().item() if len(share) else 0.0
                report("entry", {"slowest_start": e.lo, "share_kept": share})
                if share >= a.advance_share and e.lo > 0:
                    e.lo = max(0.0, round(e.lo - a.speed_step, 3))
                    e.bank = e.build_bank(e.lo, 1.0)
                    e.reset(torch.ones(N, dtype=torch.bool, device=dev))
                    obs = e.obs()
            ep_turns, ep_len, ep_slowest = [], [], []
        if not forced and el > 60 * a.minutes * a.free_from:
            forced = True
            if e.hinge > FREE:
                save("before_free.pt")
                print(f"time is running out: from pivot friction {e.hinge:.2g} straight to free", flush=True)
                e.set_hinge(FREE)
        if time.time() - last_eval > 60 * a.eval_every:
            r = evaluate(e, ac, FREE, a.eval_steps)
            report("EVAL free", {"min": el / 60, **r})
            if e.hinge > FREE:
                report("EVAL current", {"min": el / 60, **evaluate(e, ac, e.hinge, a.eval_steps)})
            if r["mean_turns"] > best:
                best = r["mean_turns"]
                save("best_free.pt", eval=r)
            save("latest.pt")
            obs, last_eval = e.obs(), time.time()

    r = evaluate(e, ac, FREE, a.eval_steps)
    report("EVAL free, final", r)
    if r["mean_turns"] > best:
        save("best_free.pt", eval=r)
    save("latest.pt")
    ac.load_state_dict(torch.load(out / "best_free.pt", weights_only=False)["model"])
    r = evaluate(e, ac, FREE, a.eval_steps, record=256)
    np.savez_compressed(out / "rollouts_free.npz", qpos=r.pop("qpos"), turns=r.pop("turns"), life=r.pop("life"))
    report("BEST on free pivots", r)
    print("done", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
