"""One policy for all six tricks: the five of distill_commanded.py / ppo_commanded.py and the chaplin.

It starts as the five-trick policy, with further inputs: the chaplin command and what the chaplin needs to know (where the
index finger is relative to the V, how the knife turns about it). Two sets of worlds teach it in the simulator (DAgger, the
policy itself drives): random trick sequences, where the five-trick policy is the teacher, and chaplins from the closed
knife, where the pickup policy and then the chaplin expert are (train_pickup.py). It moves all 28 joints itself, without
the controller below the chaplin expert.

A third set of worlds (not with --no-exits) starts in a chaplin of the policy itself with an opening commanded, the one trick that can
follow it. A catch expert teaches it to bring the knife back into the palm, open, and a five-trick policy that has practised
from those grips (ppo_commanded.py --caught) teaches the tricks after that.

Some finished tricks stay commanded for a while (--p_hold), or are commanded again (--p_again), so that the policy learns to
keep the knife while it waits for the next command. The five-trick policy loses the knife itself after some of them, see
WaitTeacher.

With --mixture (and --init) the policy goes on as a mixture of small networks (train_ppo.Mixture): one per trick, and two for the
catch out of the chaplin. The published one was made like that, see checkpoints/balisong/six_tricks/README.md.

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

from metamotivo.envs.balisong.tasks import DirectedClosing
from metamotivo.envs.balisong.warp_env import ARM_LIMITS, N_HAND
from scripts.balisong import train_pickup as tp
from scripts.balisong.chain_experts import CappedExpert, Expert
from scripts.balisong.chaplin_feasibility import NAMES
from scripts.balisong.distill_commanded import COMMANDED_DIM, MEMORY_DIM, commanded_obs
from scripts.balisong.train_ppo import ActorCritic, Mixture, PPOConfig
from scripts.balisong.trick_sequences import OPENS, TRICKS, Score, TrickSequences, show

SIX = (*TRICKS, "chaplin")
N_CHAPLIN = 1 + 2 + tp.N_V + 6
SIX_DIM = COMMANDED_DIM + N_CHAPLIN
N_OWN = N_HAND + 27  # after these: the memory of a train_ppo.TwoPartChaplin, which other policies do not look at
SETTLED = 10  # steps of success after which a trick counts as finished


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
        way = self.pick.act(self.policy_obs(), True).clamp(-1, 1)
        if self.way_share:
            way = self.env.ctrl_to_action(self.pickup_ctrl(way))
        return torch.where(self.mode[:, None], self.env.ctrl_to_action(c), way).clamp(-1, 1)

    @torch.no_grad()
    def six_obs(self) -> torch.Tensor:
        o = self.policy_obs()
        n = o.shape[1] - tp.N_V - 2
        o[:, -2].clamp_(max=1.5)  # time since the command, or since the finger is in the V
        f = torch.stack([self.phi.sin(), self.phi.cos(), 20 * self.s, self.omega / 20, self.elevation(), (self.far - self.net).clamp(0, 1)], -1)
        f = torch.cat([torch.nan_to_num(f).clamp(-5, 5), self.env.ctrl_to_action(self.tgt0), self.prev], -1) * self.mode[:, None]
        return torch.cat([o[:, :n], torch.zeros(self.N, COMMANDED_DIM - n, device=self.dev), torch.ones(self.N, 1, device=self.dev), o[:, n:], f], -1)


    def drive(self, ac: ActorCritic) -> torch.Tensor:
        """What the policy does; keeps the memory that a two-part chaplin has of itself."""
        y, parts = ac.act(self.six_obs(), True), getattr(ac.actor, "parts", None)
        if parts is not None:
            self.asked = parts.last
        return y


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
            if "caught" in out:  # only after a proper closing trick
                w &= out["success"] & ~out["caught"] & ~self.seq.any_way
            i = w.nonzero().squeeze(-1)[:200]
            if len(i):
                self.rows[k] = (self.rows[k] + [(e.qpos[i].clone(), e.qvel[i].clone(), e.ctrl[i].clone())])[-200:]

    def bank(self, k: int) -> dict | None:
        if not self.rows[k]:
            return None
        q, v, u = (torch.cat(t)[-self.size :] for t in zip(*self.rows[k]))
        return {"qpos": q, "qvel": v, "act": u}


class WaitTeacher:
    """The five-trick policy, made to keep the knife when a finished trick stays commanded. Left alone it loses most knives
    3-5 s after a close, but not if the close is commanded again and again: so its memory of the turn restarts all the time
    then. After a reverse opening that stays commanded or is commanded again, `hold` (the five-trick policy of checkpoints/)
    keeps the open knife as if after an opening."""

    def __init__(self, five: ActorCritic, hold: ActorCritic, seq: TrickSequences):
        self.five, self.hold, self.seq = five, hold, seq
        self.k_open, self.k_rev, self.k_close = (TRICKS.index(k) for k in ("open", "open_rev", "close"))
        self.again = DirectedClosing(-1.0)
        self.restart()

    def restart(self) -> None:
        self.settled = torch.zeros(self.seq.N, dtype=torch.bool, device=self.seq.dev)
        self.again.reset(None, self.seq.state)

    def act(self) -> torch.Tensor:
        x, cmd = commanded_obs(self.seq), self.seq.cmd
        w = self.settled & (cmd == self.k_close)
        x[w, -MEMORY_DIM : -MEMORY_DIM + 3] = self.again.features()[w]
        y = self.five.act(x, True)
        w = (self.settled | (self.seq.prev == self.k_rev)) & (cmd == self.k_rev)  # left standing, or sent again
        f = self.seq.judges[self.k_open].features()
        x[w, -MEMORY_DIM - len(TRICKS) :] = 0
        x[w, -MEMORY_DIM - len(TRICKS) + self.k_open] = 1
        x[w, -MEMORY_DIM : -MEMORY_DIM + f.shape[1]] = torch.cat([f[:, :1].abs(), f[:, 1:]], -1)[w]
        return torch.where(w[:, None], self.hold.act(x, True), y)

    def observe(self, o: dict) -> None:
        """After every step."""
        s, new = self.seq.state, o["new"]
        self.again(dict(o["state"]))
        self.settled = (self.settled | (self.seq.streak >= SETTLED)) & ~new
        now = {k: torch.where(new.view(-1, *[1] * (v.dim() - 1)), s[k], v) for k, v in o["state"].items() if k in s}
        self.again.reset(new | (self.settled & (self.seq.since % SETTLED == 0)), now)


class ExitWorlds(TrickSequences):
    """Trick sequences that start in a chaplin. The first command is an opening (either one: a caught knife has no turn to
    count), done once the knife is open in the palm; ordinary tricks follow, and after some of them the world goes back to a
    spin. (Catching it closed also works, but a quarter of those grips are no use to the next trick.)"""

    def __init__(self, num_envs: int, device: str, seed: int, back: float = 0.3):
        super().__init__(num_envs, device, seed)
        self.back, self.spins, self.own = back, [], False
        self.env.cfg = dataclasses.replace(self.env.cfg, drop_below=0.2, drop_distance=0.35)  # the spin is far from the palm

    def add_spins(self, cha: ChaplinWorlds, p: float = 0.02) -> None:
        """Collect starts from chaplins that are under way."""
        w = (cha.mode & (cha.age > 30) & (torch.rand(cha.N, device=self.dev) < p)).nonzero().squeeze(-1)[:400]
        x = tuple(v[w].clone() for v in (cha.env.qpos, cha.env.qvel, cha.env.ctrl))
        good = torch.isfinite(x[0]).all(-1) & torch.isfinite(x[1]).all(-1)
        if good.any():
            self.spins = (self.spins + [tuple(v[good] for v in x)])[-200:]

    def use_spins(self) -> None:
        self.env.bank_qpos, self.env.bank_qvel, self.env.bank_act = (torch.cat(x) for x in zip(*self.spins))

    def _spin(self, w: torch.Tensor) -> None:
        self.any_way |= w
        self.cmd = torch.where(w, OPENS[0] + (OPENS[1] - OPENS[0]) * torch.randint(0, 2, (self.N,), device=self.dev, generator=self.gen), self.cmd)

    def restart(self, mask: torch.Tensor) -> None:
        super().restart(mask)
        self._spin(mask)

    def step(self, action: torch.Tensor) -> dict:
        o = super().step(action)
        o["caught"] = o["success"] & self.any_way
        o["was_catch"] = self.any_way.clone()
        self.any_way = self.any_way & ~o["new"]
        self._spin(o["new"] & ~o["success"])  # dropped or late: the simulator has put it back into a spin
        if self.back:
            again = o["success"] & ~o["caught"] & (torch.rand(self.N, device=self.dev) < self.back)
            if again.any():
                self.restart(again)
        return o


class ExitTeacher:
    """The catch expert until the knife is caught, the five-trick policy that knows its grips afterwards."""

    def __init__(self, seq: ExitWorlds, five: ActorCritic, hold: ActorCritic, catch: Expert):
        self.seq, self.after, self.catch = seq, WaitTeacher(five, hold, seq), catch

    def restart(self) -> None:
        self.after.restart()
        self.catch.reset(None, self.seq.state)

    def act(self) -> torch.Tensor:
        return torch.where(self.seq.any_way[:, None], self.catch.act(self.seq.obs, True).clamp(-1, 1), self.after.act())


def five_obs(seq: TrickSequences) -> torch.Tensor:
    return torch.cat([commanded_obs(seq), torch.zeros(seq.N, N_CHAPLIN + N_OWN, device=seq.dev)], -1)


TESTS = {  # of a policy, by name; each needs nothing from the others
    "chaplin": lambda ac, seq, cha, out: {"chaplin": test_chaplin(lambda: cha.drive(ac), cha)},
    "after": lambda ac, seq, cha, out: test_after(ac, seq, cha),
    "five": lambda ac, seq, cha, out: test_five(ac, seq),
    "wait": lambda ac, seq, cha, out: test_wait(ac, seq),
    "exit": lambda ac, seq, cha, out: test_exit(ac, out, cha),
    "exit_wait": lambda ac, seq, cha, out: test_exit(ac, out, cha, 200),
}


@dataclasses.dataclass
class Args:
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup_gentle.pt"
    five: str = "checkpoints/balisong/chaplin_exit/five_after_gentle.pt"
    run_dir: str = "runs/six/d1"
    hold_five: str = "checkpoints/balisong/five_tricks/five_tricks.pt"  # see WaitTeacher
    init: str | None = None  # continue from this six-trick checkpoint; in a mixture, those copied from a teacher are copied again
    hidden: tuple[int, ...] | None = None  # layer sizes, at least those of `init` or `five`; default: the same
    mixture: bool = False  # with --init: one network per trick and two for the catch, see train_ppo.Mixture
    copies: bool = True  # with --mixture: False trains all of its networks, instead of copying those that are all of a teacher
    two_part: bool = False  # with --init: replace the chaplin's network by the two experts themselves, save that and stop
    eval: str | None = None  # test this checkpoint, nothing else
    parts: tuple[str, ...] = tuple(TESTS)  # with --eval: only these tests, so that several processes can share them
    tests: bool = True  # False: no tests during the training or after it
    num_envs: int = 8192  # of each kind
    minutes: float = 40.0
    iters: int = 0  # > 0: train for this many iterations instead, to compare networks of different speed
    horizon: int = 32
    buffer: int = 4_000_000  # of each kind
    updates: int = 48
    batch: int = 16384  # half of each kind
    lr: float = 5e-4
    lr_end: float = 3e-5
    teacher_share: float = 0.15  # of the time: the experts drive the chaplin worlds at first (all of the time at the start)
    noise: float = 0.08  # on half of the worlds
    spin_steps: int = 300
    p_hold: float = 0.35  # share of commands that go on after the trick is finished, for a time drawn from `hold` (steps)
    hold: tuple[int, int] = (20, 400)
    p_again: float = 0.1  # share of finished tricks that are commanded again at once
    exits: bool = True  # also learn the way out of the chaplin
    exit_five: str = "checkpoints/balisong/chaplin_exit/five_after_gentle.pt"
    catch: str = "checkpoints/balisong/chaplin_exit/catch_open_gentle.pt"
    catch_cap: float = 0.8  # share of the arm's limits that the catch expert was trained to stay within (chaplin_exit.py)
    catch_lead: float = 0.03
    base_weight: float = 1.0  # of the hand's base in the loss after a chaplin: small errors there make large accelerations
    chaplin_base_weight: float = 1.0  # the same for the chaplin and the way into it
    way_weight: float = 1.0  # of the samples on the way onto the finger: a small part of all, and the base must be moved smoothly there
    start_weight: float = 1.0  # of the samples in the first 0.5 s of the spin, in which it is won or lost
    rest_share: float = 0.0  # > 0: this share of the chaplins starts from the closed knife at rest; default: as many as after a closing
    catch_weight: float = 1.0  # of the states during a catch in that loss: there are few of them, and small errors lose the knife
    exit_back: float = 0.3  # share of the later tricks after which the exit worlds go back to a spin
    eval_every: float = 8.0  # minutes
    seed: int = 0


@torch.no_grad()
def test_chaplin(act, e: ChaplinWorlds, spin: int = 500) -> dict:
    """From closed grips, one try per world; `act` returns the actions of all worlds."""
    keep, e.p.spin_steps = e.p.spin_steps, 10**9
    everyone = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    e.restart(everyone)  # (the experts' memory plays no part when the policy drives)
    alive, z = everyone.clone(), lambda: torch.zeros(e.N, device=e.dev)
    life, before, during, dropped, over, over_way, way = z(), z(), z(), z(), z(), z(), z()
    for _ in range(e.p.pickup_steps + spin):
        m = e.mode.clone()
        _, done, info = e.step(act())
        edge, _ = e.sim.contacts()
        alive &= ~done
        life += alive & m
        before += edge & alive & ~m
        during += edge & alive & m
        over += info["over"] & alive & m
        over_way += info["over"] & alive & ~m
        way += alive & ~m
        dropped += info["dropped"] & (life == 0)
    e.p.spin_steps = keep
    full = life >= spin - 1
    r = {"n": e.N, "reached_V": (life > 0), "spun_1.5s": life >= 150, "spun_5s": full, "spun_5s_no_edge": full & (before + during == 0), "dropped_before": dropped > 0}
    r = {k: v if isinstance(v, int) else round(100 * v.float().mean().item(), 1) for k, v in r.items()}
    r["turns_per_s"] = round((e.far[full].mean() / (spin / 100)).item(), 2) if full.any() else 0.0
    r["wrist_over_steps_spin"] = round(100 * (over[full].sum() / life[full].sum()).item(), 1) if full.any() else 0.0
    r["wrist_over_steps_way_in"] = round(100 * (over_way[full].sum() / way[full].sum()).item(), 1) if full.any() else 0.0
    r["way_in_s"] = round(way[full].mean().item() / 100, 2) if full.any() else 0.0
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
        r[f"{name} -> chaplin"] = test_chaplin(lambda: cha.drive(ac), cha)
    cha.rest = keep
    return r


@torch.no_grad()
def test_wait(ac: ActorCritic, seq: TrickSequences, steps: int = 800) -> dict:
    """How often the knife is still in the hand when a finished trick stays commanded, or is commanded again and again."""
    lists = {"open": ["open"], "open_rev": ["open_rev"], "close": ["open", "close"], "close_rev": ["open_rev", "close_rev"], "rollover": ["open", "rollover"]}
    keep, seq.limit, r = (seq.switch_after, seq.limit), 10**9, {}
    for again in (False, True):
        for name, x in lists.items():
            K, plan = len(x), torch.tensor([TRICKS.index(k) for k in (*x, x[-1])], device=seq.dev)
            seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
            n, bad = torch.zeros(seq.N, dtype=torch.long, device=seq.dev), torch.zeros(seq.N, dtype=torch.bool, device=seq.dev)
            waited, lost = torch.zeros(seq.N, device=seq.dev), torch.full((seq.N,), 1e9, device=seq.dev)
            seq.cmd = plan[n]
            for _ in range(steps):
                seq.switch_after = SETTLED if again else torch.where(n >= K - 1, 10**6, SETTLED)
                o, done = seq.step(ac.act(five_obs(seq), True)), n >= K
                waited += done
                bad |= o["dropped"] & ~done
                lost = torch.where(o["dropped"] & done & (lost > 1e8), waited, lost)
                n += (o["success"] | ((n == K - 1) & (seq.streak >= SETTLED))) & ~done & ~bad
                seq.cmd = plan[n]
            ok = (n >= K) & ~bad
            r[f"{name}, {'again' if again else 'wait'}"] = {f"kept_{s}s": round(100 * (lost[ok] > 100 * s).float().mean().item(), 1) for s in (0.5, 1, 2, 3, 5)}
    seq.switch_after, seq.limit = keep
    seq.restart(torch.ones(seq.N, dtype=torch.bool, device=seq.dev))
    return r


@torch.no_grad()
def test_exit(ac: ActorCritic, seq: ExitWorlds, cha: ChaplinWorlds, hold: int = 0, steps: int = 1100) -> dict:
    """Spin -> opening -> two more tricks, all by the policy, in fresh spins of its own. The first one stays
    commanded for `hold` steps after it is done."""
    everyone, r = torch.ones(seq.N, dtype=torch.bool, device=seq.dev), {}
    keep, seq.spins, spin = (seq.spins, seq.back, seq.limit, seq.switch_after, cha.p.spin_steps), [], 10**9
    cha.p.spin_steps, seq.back, seq.limit = spin, 0.0, 10**9
    cha.restart(everyone)
    for _ in range(400):
        _, done, _ = cha.step(cha.drive(ac))
        cha.restart(done)
        seq.add_spins(cha)
    lists = (("open", "close", "open"), ("open", "close_rev", "open_rev"), ("open", "rollover", "close"), ("open_rev", "rollover", "close_rev"),
             ("open_rev", "close", "open_rev"))
    if seq.spins:
        seq.use_spins()
    for x in lists if seq.spins else ():  # a policy without a single spin has nothing to leave
        plan = torch.tensor([TRICKS.index(k) for k in (*x, x[-1])], device=seq.dev)
        seq.restart(everyone)
        n, dead, first = torch.zeros(seq.N, dtype=torch.long, device=seq.dev), ~everyone, torch.zeros(seq.N, device=seq.dev)
        cut, edge, over, on_steps = (torch.zeros(seq.N, device=seq.dev) for _ in range(4))
        seq.cmd = plan[n]
        for t in range(steps + hold):
            seq.switch_after = torch.where(n == 0, SETTLED + hold, SETTLED)
            on = (n == 0) & ~dead & (seq.streak == 0)
            o = seq.step(ac.act(five_obs(seq), True))
            cut, over, on_steps = cut + (o["cut"] & on), over + ((o["wrist"] > 1).any(-1) & on), on_steps + on
            edge += (o["state"]["edge_contact"] > 0) & on  # without the blunt spine, which the spin rests on
            dead |= o["dropped"] & (n < 3)
            won = o["success"] & ~dead & (n < 3)
            first += won * (n == 0) * (t + 1 - hold)
            n += won
            seq.cmd = plan[n]
        p = lambda q: round(100 * q.float().mean().item(), 1)  # noqa: E731
        r[f"chaplin -> {' -> '.join(x)}" + (f", {hold / 100:.0f} s wait" if hold else "")] = {
            "n": seq.N, "caught": p(n >= 1), "then_1": p(n >= 2), "then_2": p(n >= 3), "dropped": p(dead), "catch_median_s": round(first[n >= 1].median().item() / 100, 2) if (n >= 1).any() else 0.0,
            "blade_contact_steps_catch": round(100 * (cut.sum() / on_steps.sum()).item(), 1),
            "edge_contact_steps_catch": round(100 * (edge.sum() / on_steps.sum()).item(), 2), "catches_with_edge_contact": p(edge > 0), "wrist_over_steps_catch": round(100 * (over.sum() / on_steps.sum()).item(), 1)}
    seq.spins, seq.back, seq.limit, seq.switch_after, cha.p.spin_steps = keep
    if seq.spins:
        seq.use_spins()
    cha.restart(everyone)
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


@torch.no_grad()
def grow(ac: ActorCritic, src: dict[str, torch.Tensor]) -> None:
    """A policy with wider layers that computes the same as `src` at first: the added units do not feed the old ones yet."""
    for k, t in ac.state_dict().items():
        v = src[k]
        if t.shape == v.shape:
            t.copy_(v)
        elif t.dim() == 2:
            t[: v.shape[0], v.shape[1] :] = 0.0
            t[: v.shape[0], : v.shape[1]] = v
        else:
            t[: len(v)] = v


@torch.no_grad()
def copy_net(net: torch.nn.Sequential, src: torch.nn.Sequential) -> None:
    """Make `net` compute what `src` does; `net` may have further inputs, which it ignores at first, and only the first outputs."""
    for m, s in zip(net, src):
        if isinstance(m, torch.nn.Linear):
            m.weight.zero_()
            m.weight[:, : s.in_features] = s.weight[: m.out_features]
            m.bias.copy_(s.bias[: m.out_features])


EXACT = ("open", "close_rev", "rollover")  # the teacher of these is one network without anything added to it


@torch.no_grad()
def copy_teachers(ac: ActorCritic, five: ActorCritic, catch: ActorCritic) -> None:
    """Put the networks that are all of a teacher into a train_ppo.Mixture. They are right from the start and stay as they are."""
    m, n = ac.actor, len(five.obs_norm.mean)
    assert torch.allclose(five.obs_norm.mean, ac.obs_norm.mean[:n]) and torch.allclose(five.obs_norm.var, ac.obs_norm.var[:n])
    for name, net in zip(SIX, m.tricks):
        if name in EXACT:
            copy_net(net, five.actor)
        net.requires_grad_(name not in EXACT)
    m.exact.copy_(torch.tensor([name in EXACT for name in SIX[: len(m.tricks)]]))
    if m.parts is not None:
        m.parts.requires_grad_(False)
    copy_net(m.catch, catch.actor)
    n, own = len(catch.obs_norm.mean), torch.sqrt(catch.obs_norm.var + 1e-8)
    m.catch_scale[:n] = torch.sqrt(ac.obs_norm.var[:n] + 1e-8) / own
    m.catch_shift[:n] = (ac.obs_norm.mean[:n] - catch.obs_norm.mean) / own
    m.catch.requires_grad_(False)


@torch.no_grad()
def to_mixture(ac: ActorCritic, src: ActorCritic, five: ActorCritic, catch: ActorCritic, copies: bool = True) -> None:
    """Start a train_ppo.Mixture from the single network `src`, or, with `copies`, from a teacher where one network is all of it."""
    m, at = ac.actor, list(ac.actor.commands)
    ac.obs_norm.load_state_dict(src.obs_norm.state_dict())
    m.threshold.copy_((0.5 - ac.obs_norm.mean[at]) / torch.sqrt(ac.obs_norm.var[at] + 1e-8))
    for net in m.tricks:
        copy_net(net, src.actor)
    copy_net(m.base, src.actor)
    if copies:
        copy_teachers(ac, five, catch)
    else:
        copy_net(m.catch, src.actor)


@torch.no_grad()
def two_part(src: ActorCritic, cfg: PPOConfig, cha: ChaplinWorlds) -> tuple[ActorCritic, PPOConfig]:
    """The mixture `src` with its chaplin network replaced by the two experts behind `cha`, see train_ppo.TwoPartChaplin."""
    sizes = lambda net: tuple(m.out_features for m in net if isinstance(m, torch.nn.Linear))[:-1]  # noqa: E731
    cfg = dataclasses.replace(cfg, chaplin_parts=sizes(cha.pick.actor))
    ac = ActorCritic(SIX_DIM, N_HAND, cfg).to(cha.dev)
    own, k = ac.state_dict(), len(ac.actor.tricks)
    for name, v in src.state_dict().items():
        if name in own:
            own[name].copy_(v[:k] if name == "actor.exact" else v)
    p, x, act = ac.actor.parts, dict(zip(NAMES, cha.hang_bank[5][0])), cha.sim.act
    for net, norm, e in ((p.way, p.way_norm, cha.pick), (p.spin, p.spin_norm, cha.expert)):
        assert sizes(net) == sizes(e.actor)
        net.load_state_dict(e.actor.state_dict())
        norm.load_state_dict(e.obs_norm.state_dict())
    assert cha.way_share == cha.arm_share > 0 and [act[f"{k}_joint"] for k in "xyz"] == [0, 1, 2]
    p.ids.copy_(cha.ids), p.scale.copy_(cha.scale), p.tgt.copy_(cha.hang_bank[2][0]), p.b1.copy_(cha.hang_bank[3][0]), p.b2.copy_(cha.hang_bank[4][0])
    names = ("amp", "k_omega", "omega_ref", "phase", "s0", "k_pitch", "k_roll", "amp_fe", "phase_fe", "amp_aa", "phase_aa")
    p.param[: len(names)] = torch.stack([x[k] for k in names])
    p.sign.copy_(cha.hang_bank[6][0]), p.lo.copy_(cha.env.act_lo), p.hi.copy_(cha.env.act_hi), p.lag.copy_(cha.env.base_lag)
    p.joints.copy_(torch.tensor([act[k] for k in ("roll_joint", "pitch_joint", "index_MCP_FE", "index_MCP_AA")]))
    p.limits.copy_(torch.tensor([*(v * cha.arm_share for v in ARM_LIMITS), cha.arm_lead]))
    p.times.copy_(torch.tensor([cha.dt, cha.a.release]))
    return ac, cfg


def load_policy(path: str, dev) -> ActorCritic:
    ck = torch.load(path, map_location=dev, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(dev)
    ac.load_state_dict(ck["model"])
    return ac


def main(a: Args) -> None:
    dev = "cuda:0"  # choose the GPU with CUDA_VISIBLE_DEVICES
    torch.manual_seed(a.seed)
    seq = TrickSequences(a.num_envs, dev, a.seed + (1000 if a.eval else 0))
    cha = ChaplinWorlds(a.pickup, a.num_envs, dev, a.seed + (1000 if a.eval else 0), a.spin_steps)
    ck = torch.load(a.five, map_location=dev, weights_only=False)
    cfg = PPOConfig(**ck["ppo"])
    five = ActorCritic(ck["obs_dim"], N_HAND, cfg).to(dev)
    five.load_state_dict(ck["model"])
    if a.eval or a.init:
        ac, cfg = load_policy(a.eval or a.init, dev), PPOConfig(**torch.load(a.eval or a.init, map_location="cpu", weights_only=False)["ppo"])
    else:
        ac = ActorCritic(SIX_DIM, N_HAND, cfg).to(dev)
        widen(ac, ck["model"])
    if a.hidden and not a.eval:
        small, cfg = ac, dataclasses.replace(cfg, hidden=a.hidden)
        ac = ActorCritic(SIX_DIM, N_HAND, cfg).to(dev)
        grow(ac, small.state_dict())
    mixed = isinstance(ac.actor, Mixture)
    if (a.mixture or mixed) and not a.eval:
        assert a.five == a.exit_five, "one network per trick needs one teacher per trick"
        catch_net = Expert(a.catch, dev).ac
        if mixed and a.copies:  # the teachers may be newer than those that it was made with
            copy_teachers(ac, five, catch_net)
        elif not mixed:
            ck = torch.load(a.catch, map_location="cpu", weights_only=False)
            small, cfg = ac, dataclasses.replace(cfg, hidden_catch=tuple(ck["ppo"]["hidden"]) if a.copies else cfg.hidden, hidden_base=cfg.hidden)
            ac = ActorCritic(SIX_DIM, N_HAND, cfg).to(dev)
            to_mixture(ac, small, five, catch_net, a.copies)
    if a.two_part:
        ac, cfg = two_part(ac, cfg, cha)
        gap = 0.0
        for _ in range(400):  # the same as the experts?
            y = cha.label()
            asked = cha.asked
            gap = max(gap, (cha.drive(ac) - y).abs().max().item(), (cha.asked - asked)[cha.mode].abs().max().item() if cha.mode.any() else 0.0)
            _, done, _ = cha.step(y)
            cha.restart(done)
        out = Path(a.run_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(cfg), "task": "six", "tricks": SIX, "obs_dim": SIX_DIM}, out / "latest.pt")
        print(f"largest difference from the experts' actions: {gap:.5f}; {sum(p.numel() for p in ac.actor.parameters())} weights")
        return
    out_seq = ExitWorlds(a.num_envs, dev, a.seed + (2000 if a.eval else 1), a.exit_back) if a.exits else None
    if a.eval:
        r = {}
        for k in a.parts:
            if out_seq or "exit" not in k:
                r |= TESTS[k](ac, seq, cha, out_seq)
        show(r)
        name = ".eval.json" if len(a.parts) == len(TESTS) else f".eval_{'_'.join(a.parts)}.json"
        Path(a.eval).with_suffix(name).write_text(json.dumps(r, indent=1))
        return
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    show({"teachers, chaplin": test_chaplin(cha.label, cha)})
    opt = torch.optim.Adam([p for p in ac.actor.parameters() if p.requires_grad], lr=a.lr)
    size = a.buffer // a.num_envs * a.num_envs
    kinds = 3 if a.exits else 2
    X, Y = torch.zeros((kinds, size, SIX_DIM), device=dev), torch.zeros((kinds, size, N_HAND), device=dev)
    catching = torch.ones(size, device=dev)  # weight of each sample of the third kind
    in_catch = torch.zeros(size, device=dev)  # whether it is of a catch
    on_way = torch.ones(size, device=dev)  # weight of each sample of the second kind
    own, recorded = OwnGrips(seq), cha.rest
    head = filled = it = 0
    noisy = (torch.arange(a.num_envs, device=dev) % 2 == 0).float()[:, None]
    loss_sum, stats = torch.zeros(kinds, device=dev), torch.zeros(4, device=dev)
    weight = torch.ones(kinds, N_HAND, device=dev)
    weight[1, :6], weight[2:, :6] = a.chaplin_base_weight, a.base_weight
    hold = load_policy(a.hold_five, dev)
    teacher = WaitTeacher(five, hold, seq)
    out_stats = torch.zeros(4, device=dev)  # catches ended, done; later tricks ended, done
    if a.exits:
        out_own = OwnGrips(out_seq, 3000)
        catch = CappedExpert(a.catch, out_seq.env, a.catch_cap, a.catch_lead) if a.catch_cap else Expert(a.catch, dev)
        out_teacher = ExitTeacher(out_seq, load_policy(a.exit_five, dev), hold, catch)
        with torch.no_grad():
            for _ in range(200):  # the first spins; the policy may not know this kind yet
                _, done, _ = cha.step(cha.label())
                cha.restart(done)
                out_seq.add_spins(cha)

    def draw_hold() -> torch.Tensor:
        u = torch.rand(a.num_envs, device=dev)
        return SETTLED + torch.randint(a.hold[0], a.hold[1] + 1, (a.num_envs,), device=dev) * (u < a.p_hold)

    def training(on: bool) -> None:
        """The sequences with waits, or as in the tests: a new command at once."""
        seq.switch_after, seq.limit = (draw_hold(), 300 + a.hold[1]) if on else (SETTLED, 300)
        seq.restart(torch.ones(seq.N, dtype=torch.bool, device=dev))
        teacher.restart()
        if a.exits and on:
            out_seq.switch_after, out_seq.limit = draw_hold(), 300 + a.hold[1]
            out_seq.use_spins()
            out_seq.restart(torch.ones(seq.N, dtype=torch.bool, device=dev))
            out_teacher.restart()

    fixed = getattr(ac.actor, "parts", None) is not None  # the chaplin's networks are the experts: what follows is learned, the chaplin is not
    training(True)
    t0 = last_eval = time.time()
    while True:
        el = (time.time() - t0) / 60
        frac = it / a.iters if a.iters else el / a.minutes
        if frac >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr_end + 0.5 * (a.lr - a.lr_end) * (1 + math.cos(math.pi * frac))
        p_teacher = max(0.0, 1 - frac / a.teacher_share)
        with torch.no_grad():
            by_teacher = torch.rand(a.num_envs, 1, device=dev) < p_teacher
            for _ in range(a.horizon):
                x5, y5 = five_obs(seq)[:, :SIX_DIM], teacher.act()
                x6, y6 = cha.six_obs()[:, :SIX_DIM], cha.label()
                X[0, head : head + a.num_envs], Y[0, head : head + a.num_envs] = x5, y5
                X[1, head : head + a.num_envs], Y[1, head : head + a.num_envs] = x6, y6
                on_way[head : head + a.num_envs] = torch.where(cha.mode, torch.where(cha.age < 50, a.start_weight, 1.0), a.way_weight)
                if a.exits:
                    x7, y7 = five_obs(out_seq)[:, :SIX_DIM], out_teacher.act()
                    X[2, head : head + a.num_envs], Y[2, head : head + a.num_envs] = x7, y7
                    in_catch[head : head + a.num_envs] = out_seq.any_way.float()
                    catching[head : head + a.num_envs] = 1 + (a.catch_weight - 1) * out_seq.any_way
                    o = out_seq.step(ac.act(x7, True) + a.noise * noisy * torch.randn_like(y7))
                    out_teacher.after.observe(o)
                    c = o["was_catch"]
                    out_stats += torch.stack([(k & o["new"]).sum() for k in (c, c & o["success"], ~c, ~c & o["success"])])
                    if o["new"].any():
                        out_seq.switch_after = torch.where(o["new"], draw_hold(), out_seq.switch_after)
                    out_seq.add_spins(cha, 0.002)
                    out_own.add(o)
                head, filled = (head + a.num_envs) % size, min(filled + a.num_envs, size)
                o = seq.step(ac.act(x5, True) + a.noise * noisy * torch.randn_like(y5))
                own.add(o)
                teacher.observe(o)
                if o["new"].any():
                    seq.switch_after = torch.where(o["new"], draw_hold(), seq.switch_after)
                    seq.cmd = torch.where(o["success"] & (torch.rand(a.num_envs, device=dev) < a.p_again), o["cmd"], seq.cmd)
                _, done, info = cha.step((y6 if fixed else torch.where(by_teacher, y6, ac.act(x6, True))) + a.noise * noisy * torch.randn_like(y6))
                stats += torch.stack([(k & done).sum() for k in (done, info["won"], info["lost"], info["dropped"])])
                cha.restart(done)
        for _ in range(a.updates):
            i = torch.randint(0, filled, (kinds, a.batch // 2), device=dev)
            e, when = [], 0.0
            for k in range(kinds):
                x = ac.obs_norm(X[k][i[k]])
                if isinstance(ac.actor, Mixture):
                    y, logit = ac.actor.with_logit(x)
                    is_catch = in_catch[i[k]] if k == 2 else torch.zeros_like(logit)
                    when = when + torch.nn.functional.binary_cross_entropy_with_logits(logit, is_catch)
                else:
                    y = ac.actor(x)
                e.append(torch.zeros_like(y[:, 0]) if fixed and k == 1 else (y - Y[k][i[k]]).pow(2) @ weight[k] / N_HAND)
            e = torch.stack([(x * (catching[i[2]] if k == 2 else on_way[i[1]] if k == 1 else 1.0)).mean() for k, x in enumerate(e)])
            opt.zero_grad(set_to_none=True)
            (e.mean() + 0.01 * when).backward()
            torch.nn.utils.clip_grad_norm_(ac.actor.parameters(), 1.0)
            opt.step()
            loss_sum += e.detach()
        it += 1
        if it % 10 == 0:  # half recorded grips, half its own
            b = [x for w in ([own, out_own] if a.exits else [own]) for k in w.SOURCES if (x := w.bank(k)) is not None]
            j = torch.randint(0, len(recorded["qpos"]), (sum(len(x["qpos"]) for x in b),), device=dev)
            cha.rest = {k: torch.cat([recorded[k][j], *(x[k] for x in b)]) for k in recorded}
            still = own.bank(len(TRICKS))
            if a.rest_share and still is not None:
                j = torch.randint(0, len(still["qpos"]), (int(len(cha.rest["qpos"]) * a.rest_share / (1 - a.rest_share)),), device=dev)
                cha.rest = {k: torch.cat([v, still[k][j]]) for k, v in cha.rest.items()}
            if a.exits:
                out_seq.use_spins()
        if it % 20 == 0:
            m, n = (loss_sum / 20 / a.updates).tolist(), stats[0].clamp(min=1)
            print(json.dumps({"min": round(el, 1), "iter": it, "teacher": round(p_teacher, 2), "mse_five": round(m[0], 5), "mse_chaplin": round(m[1], 5),
                              **{f"train_{k}": round(100 * (v / n).item(), 1) for k, v in zip(("spun", "lost", "dropped"), stats[1:])},
                              **({"mse_exit": round(m[2], 5), "train_caught": round(100 * (out_stats[1] / out_stats[0].clamp(min=1)).item(), 1),
                                  "train_after": round(100 * (out_stats[3] / out_stats[2].clamp(min=1)).item(), 1)} if a.exits else {})}), flush=True)
            out_stats.zero_()
            loss_sum.zero_()
            stats.zero_()
        last = it >= a.iters if a.iters else (time.time() - t0) / 60 >= a.minutes
        if time.time() - last_eval > 60 * a.eval_every or last:
            torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(cfg), "task": "six", "tricks": SIX, "obs_dim": SIX_DIM}, out / "latest.pt")
            last_eval = time.time()
            if not a.tests:
                continue
            training(False)
            r = {"chaplin": test_chaplin(lambda: cha.drive(ac), cha), **test_after(ac, seq, cha), **test_five(ac, seq), **test_wait(ac, seq)}
            if a.exits:
                r |= test_exit(ac, out_seq, cha)
            training(True)
            (out / f"eval_{round(el):03d}.json").write_text(json.dumps(r, indent=1))
            print(f"== the policy alone after {el:.0f} min")
            show({k: v for k, v in r.items() if "chaplin" in k or k == "all" or "kept_1s" in v})
            last_eval = time.time()
    if a.tests:
        show(r)
    print("done", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
