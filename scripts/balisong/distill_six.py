"""One policy for all six tricks: the five of distill_commanded.py / ppo_commanded.py and the chaplin.

It starts as the five-trick policy, with further inputs: the chaplin command and what the chaplin needs to know (where the
index finger is relative to the V, how the knife turns about it). Two sets of worlds teach it in the simulator (DAgger, the
policy itself drives): random trick sequences, where the five-trick policy is the teacher, and chaplins from the closed
knife, where the pickup policy and then the chaplin expert are (train_pickup.py). It moves all 28 joints itself, without
the controller below the chaplin expert.

    MUJOCO_GL=egl python -m scripts.balisong.distill_six --run_dir runs/six/d1
    MUJOCO_GL=egl python -m scripts.balisong.distill_six --eval checkpoints/balisong/six_tricks/six_tricks.pt
"""

import dataclasses
import json
import math
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND
from scripts.balisong import train_pickup as tp
from scripts.balisong.distill_commanded import COMMANDED_DIM, commanded_obs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import TRICKS, Score, TrickSequences, show

SIX = (*TRICKS, "chaplin")
N_CHAPLIN = 1 + 2 + tp.N_V + 6
SIX_DIM = COMMANDED_DIM + N_CHAPLIN


class ChaplinWorlds(tp.PickupEnv):
    """Closed knife -> V on the finger -> chaplin, driven by one policy; the experts only say what they would do."""

    def __init__(self, pickup: str, num_envs: int, device: str, seed: int, spin_steps: int):
        super().__init__(tp.Args(num_envs=num_envs, init=pickup, device=device, seed=seed, spin_steps=spin_steps))
        ck = torch.load(pickup, map_location=self.dev, weights_only=False)
        self.pick = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(self.dev)
        self.pick.load_state_dict(ck["model"])
        self.hang_bank = [t[:1] for t in self.hang_bank]  # one pose and one kind of circle to go to: the policy cannot see which
        self.free, self.demo_share = True, 0.0
        self.restart(torch.ones(self.N, dtype=torch.bool, device=self.dev))

    @torch.no_grad()
    def label(self) -> torch.Tensor:
        """What the experts would do; call it once before every step."""
        self.asked = self.expert.act(self.obs(), True).clamp(-1, 1)
        c = self.expert_ctrl(self.asked)
        return torch.where(self.mode[:, None], self.env.ctrl_to_action(c), self.pick.act(self.policy_obs(), True)).clamp(-1, 1)

    @torch.no_grad()
    def six_obs(self) -> torch.Tensor:
        o = self.policy_obs()
        n = o.shape[1] - tp.N_V - 2
        o[:, -2].clamp_(max=1.5)  # time since the command, or since the finger is in the V
        f = torch.stack([self.phi.sin(), self.phi.cos(), 20 * self.s, self.omega / 20, self.elevation(), (self.far - self.net).clamp(0, 1)], -1)
        f = torch.nan_to_num(f).clamp(-5, 5) * self.mode[:, None]
        return torch.cat([o[:, :n], torch.zeros(self.N, COMMANDED_DIM - n, device=self.dev), torch.ones(self.N, 1, device=self.dev), o[:, n:], f], -1)


class OwnGrips:
    """Closed grips the policy itself gets into, by the trick before (or at rest after a reset): starts for chaplins."""

    SOURCES = {TRICKS.index("close"): "close", TRICKS.index("close_rev"): "close_rev", len(TRICKS): "rest"}

    def __init__(self, seq: TrickSequences, size: int = 6000):
        self.seq, self.size = seq, size
        self.rows = {k: [] for k in self.SOURCES}

    def add(self, out: dict) -> None:
        e = self.seq.env
        for k in self.SOURCES:
            w = out["new"] & (self.seq.prev == k)
            i = w.nonzero().squeeze(-1)[:200]
            if len(i):
                self.rows[k] = (self.rows[k] + [(e.qpos[i].clone(), e.qvel[i].clone(), e.ctrl[i].clone())])[-200:]

    def bank(self, k: int) -> dict | None:
        if not self.rows[k]:
            return None
        q, v, u = (torch.cat(t)[-self.size :] for t in zip(*self.rows[k]))
        return {"qpos": q, "qvel": v, "act": u}


def five_obs(seq: TrickSequences) -> torch.Tensor:
    return torch.cat([commanded_obs(seq), torch.zeros(seq.N, N_CHAPLIN, device=seq.dev)], -1)


@dataclasses.dataclass
class Args:
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup.pt"
    five: str = "checkpoints/balisong/five_tricks/five_tricks.pt"
    run_dir: str = "runs/six/d1"
    init: str | None = None  # continue from this six-trick checkpoint
    eval: str | None = None
    num_envs: int = 8192  # of each kind
    minutes: float = 40.0
    horizon: int = 32
    buffer: int = 4_000_000  # of each kind
    updates: int = 48
    batch: int = 16384  # half of each kind
    lr: float = 5e-4
    lr_end: float = 3e-5
    teacher_share: float = 0.15  # of the time: the experts drive the chaplin worlds at first (all of the time at the start)
    noise: float = 0.08  # on half of the worlds
    spin_steps: int = 300
    eval_every: float = 8.0  # minutes
    seed: int = 0


@torch.no_grad()
def test_chaplin(act, e: ChaplinWorlds, spin: int = 500) -> dict:
    """From closed grips, one try per world; `act` returns the actions of all worlds."""
    keep, e.p.spin_steps = e.p.spin_steps, 10**9
    everyone = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    e.restart(everyone)  # (the experts' memory plays no part when the policy drives)
    alive, z = everyone.clone(), lambda: torch.zeros(e.N, device=e.dev)
    life, before, during, dropped = z(), z(), z(), z()
    for _ in range(e.p.pickup_steps + spin):
        m = e.mode.clone()
        _, done, info = e.step(act())
        edge, _ = e.sim.contacts()
        alive &= ~done
        life += alive & m
        before += edge & alive & ~m
        during += edge & alive & m
        dropped += info["dropped"] & (life == 0)
    e.p.spin_steps = keep
    full = life >= spin - 1
    r = {"n": e.N, "reached_V": (life > 0), "spun_1.5s": life >= 150, "spun_5s": full, "spun_5s_no_edge": full & (before + during == 0), "dropped_before": dropped > 0}
    r = {k: v if isinstance(v, int) else round(100 * v.float().mean().item(), 1) for k, v in r.items()}
    r["turns_per_s"] = round((e.far[full].mean() / (spin / 100)).item(), 2) if full.any() else 0.0
    r["edge_steps_way_in"] = round(before[full].mean().item(), 2) if full.any() else 0.0
    e.restart(everyone)
    return r


@torch.no_grad()
def test_five(ac: ActorCritic, seq: TrickSequences, steps: int = 700) -> dict:
    everyone = torch.ones(seq.N, dtype=torch.bool, device=seq.dev)
    seq.restart(everyone)
    score = Score(seq, steps - seq.limit)
    for _ in range(steps):
        score.add(seq.step(ac.act(five_obs(seq), True)))
    return score.result()


@torch.no_grad()
def test_after(ac: ActorCritic, seq: TrickSequences, cha: ChaplinWorlds) -> dict:
    """Chaplins right after the policy's own closing tricks, and from the closed knife at rest."""
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    own, keep, r = OwnGrips(seq), cha.rest, {}
    for _ in range(400):
        own.add(seq.step(ac.act(five_obs(seq), True)))
    i = torch.arange(min(seq.N, own.size), device=seq.dev)  # resets are rare: take the states at rest directly
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    own.rows[len(TRICKS)] = [(seq.env.qpos[i].clone(), seq.env.qvel[i].clone(), seq.env.ctrl[i].clone())]
    for k, name in own.SOURCES.items():
        cha.rest = own.bank(k)
        r[f"{name} -> chaplin"] = test_chaplin(lambda: ac.act(cha.six_obs(), True), cha)
    cha.rest = keep
    return r


@torch.no_grad()
def widen(ac: ActorCritic, src: dict[str, torch.Tensor]) -> None:
    """The five-trick policy with inputs it ignores at first."""
    for k, t in ac.state_dict().items():
        v = src.get(k)
        if v is None or k.startswith("critic"):
            continue
        if t.shape == v.shape:
            t.copy_(v)
        elif k.startswith("obs_norm"):
            t[: len(v)] = v
            t[len(v) :] = 0.0 if "mean" in k else 1.0
        else:
            t.zero_()
            t[:, : v.shape[1]] = v


def main(a: Args) -> None:
    dev = "cuda:0"  # choose the GPU with CUDA_VISIBLE_DEVICES
    torch.manual_seed(a.seed)
    seq = TrickSequences(a.num_envs, dev, a.seed + (1000 if a.eval else 0))
    cha = ChaplinWorlds(a.pickup, a.num_envs, dev, a.seed + (1000 if a.eval else 0), a.spin_steps)
    ck = torch.load(a.five, map_location=dev, weights_only=False)
    cfg = PPOConfig(**ck["ppo"])
    five = ActorCritic(ck["obs_dim"], N_HAND, cfg).to(dev)
    five.load_state_dict(ck["model"])
    ac = ActorCritic(SIX_DIM, N_HAND, cfg).to(dev)
    widen(ac, ck["model"])
    if a.eval or a.init:
        ac.load_state_dict(torch.load(a.eval or a.init, map_location=dev, weights_only=False)["model"])
    if a.eval:
        r = {"chaplin": test_chaplin(lambda: ac.act(cha.six_obs(), True), cha), **test_after(ac, seq, cha), **test_five(ac, seq)}
        show(r)
        Path(a.eval).with_suffix(".eval.json").write_text(json.dumps(r, indent=1))
        return
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    show({"teachers, chaplin": test_chaplin(cha.label, cha)})
    opt = torch.optim.Adam(ac.actor.parameters(), lr=a.lr)
    size = a.buffer // a.num_envs * a.num_envs
    X, Y = torch.zeros((2, size, SIX_DIM), device=dev), torch.zeros((2, size, N_HAND), device=dev)
    own, recorded = OwnGrips(seq), cha.rest
    head = filled = it = 0
    noisy = (torch.arange(a.num_envs, device=dev) % 2 == 0).float()[:, None]
    loss_sum, stats = torch.zeros(2, device=dev), torch.zeros(4, device=dev)
    t0 = last_eval = time.time()
    while (el := (time.time() - t0) / 60) < a.minutes:
        frac = el / a.minutes
        for g in opt.param_groups:
            g["lr"] = a.lr_end + 0.5 * (a.lr - a.lr_end) * (1 + math.cos(math.pi * frac))
        p_teacher = max(0.0, 1 - frac / a.teacher_share)
        with torch.no_grad():
            by_teacher = torch.rand(a.num_envs, 1, device=dev) < p_teacher
            for _ in range(a.horizon):
                x5, y5 = five_obs(seq), five.act(commanded_obs(seq), True)
                x6, y6 = cha.six_obs(), cha.label()
                X[0, head : head + a.num_envs], Y[0, head : head + a.num_envs] = x5, y5
                X[1, head : head + a.num_envs], Y[1, head : head + a.num_envs] = x6, y6
                head, filled = (head + a.num_envs) % size, min(filled + a.num_envs, size)
                o = seq.step(ac.act(x5, True) + a.noise * noisy * torch.randn_like(y5))
                own.add(o)
                _, done, info = cha.step(torch.where(by_teacher, y6, ac.act(x6, True)) + a.noise * noisy * torch.randn_like(y6))
                stats += torch.stack([(k & done).sum() for k in (done, info["won"], info["lost"], info["dropped"])])
                cha.restart(done)
        for _ in range(a.updates):
            i = torch.randint(0, filled, (2, a.batch // 2), device=dev)
            e = torch.stack([(ac.actor(ac.obs_norm(X[k][i[k]])) - Y[k][i[k]]).pow(2).mean() for k in (0, 1)])
            opt.zero_grad(set_to_none=True)
            e.mean().backward()
            torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            opt.step()
            loss_sum += e.detach()
        it += 1
        if it % 10 == 0:  # half recorded grips, half its own
            b = [x for k in own.SOURCES if (x := own.bank(k)) is not None]
            j = torch.randint(0, len(recorded["qpos"]), (sum(len(x["qpos"]) for x in b),), device=dev)
            cha.rest = {k: torch.cat([recorded[k][j], *(x[k] for x in b)]) for k in recorded}
        if it % 20 == 0:
            m, n = (loss_sum / 20 / a.updates).tolist(), stats[0].clamp(min=1)
            print(json.dumps({"min": round(el, 1), "iter": it, "teacher": round(p_teacher, 2), "mse_five": round(m[0], 5), "mse_chaplin": round(m[1], 5),
                              **{f"train_{k}": round(100 * (v / n).item(), 1) for k, v in zip(("spun", "lost", "dropped"), stats[1:])}}), flush=True)
            loss_sum.zero_()
            stats.zero_()
        if time.time() - last_eval > 60 * a.eval_every or (time.time() - t0) / 60 >= a.minutes:
            r = {"chaplin": test_chaplin(lambda: ac.act(cha.six_obs(), True), cha), **test_after(ac, seq, cha), **test_five(ac, seq)}
            torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(cfg), "task": "six", "tricks": SIX, "obs_dim": SIX_DIM}, out / "latest.pt")
            (out / f"eval_{round(el):03d}.json").write_text(json.dumps(r, indent=1))
            print(f"== the policy alone after {el:.0f} min")
            show({k: v for k, v in r.items() if "chaplin" in k or k == "all"})
            last_eval = time.time()
    show(r)
    print("done", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
