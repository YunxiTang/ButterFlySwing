"""Random trick sequences in the simulator: every world is told one trick at a time and gets the next command once the
current trick has succeeded for a few steps. Used to test how well the experts follow each other, and to train one
commanded policy (distill_commanded.py).

    MUJOCO_GL=egl python -m scripts.balisong.trick_sequences --out runs/handover/experts.json
"""

import dataclasses
import json
import math
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.rewards import held, r_open, wrist_load
from metamotivo.envs.balisong.tasks import TASKS, DirectedClosing, DirectedOpening, RolloverTracker, close_success, open_success
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv
from scripts.balisong.chain_experts import Expert

TRICKS = ("open", "close", "open_rev", "close_rev", "rollover")
REST = len(TRICKS)  # "previous trick" of a world that has just been reset to the closed knife at rest
OPENS, CLOSES, ROLLS = (0, 2), (1, 3), (4,)
EXPERTS = {
    "open": "checkpoints/balisong/ppo_experts/open.pt",
    "close": "checkpoints/balisong/ppo_experts/close.pt",
    "open_rev": "checkpoints/balisong/ppo_experts/open_rev_chain.pt",
    "close_rev": "checkpoints/balisong/ppo_experts/close_rev_chain.pt",
    "rollover": "checkpoints/balisong/ppo_experts/rollover.pt",
}


class TrickSequences:
    """The environment plus one command per world. A trick has succeeded once its end state, with the knife turned the
    commanded way, has held for `switch_after` steps (rollover: after `roll_turns` full turns). A world restarts from
    the closed knife at rest when the knife drops or the command is not done within `limit` steps."""

    def __init__(self, num_envs: int, device: str, seed: int, switch_after: int = 10, roll_turns: int = 2, limit: int = 300):
        self.N, self.dev, self.switch_after, self.roll_turns, self.limit = num_envs, torch.device(device), switch_after, roll_turns, limit
        self.env = BalisongWarpEnv(BalisongEnvConfig(num_envs=num_envs, device=device, seed=seed, episode_steps=10**6,
                                                     reset=dataclasses.replace(TASKS["open_rev"].reset, state_bank_size=4096)))
        self.env.reward_fn = lambda s, a: torch.zeros(len(a), device=self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        # one judge per trick, all running on every world; only the commanded one counts
        self.judges = [DirectedOpening(+1.0, from_start=True), DirectedClosing(-1.0), DirectedOpening(-1.0, from_start=True),
                       DirectedClosing(+1.0), RolloverTracker()]
        # how likely each trick is after each previous one (row REST: after a reset); 0 where it cannot follow
        self.allowed = torch.zeros(REST + 1, REST, device=self.dev)
        for prev in range(REST + 1):
            for k in OPENS if prev in (REST, *CLOSES) else (*CLOSES, *ROLLS):
                self.allowed[prev, k] = float(prev not in ROLLS or k not in ROLLS)  # not two rollovers in a row
        self.weights = self.allowed.clone()
        self.any_way = torch.zeros(num_envs, dtype=torch.bool, device=self.dev)  # worlds where the turn does not matter (ExitWorlds)
        self.stop_wrong = False  # also end a trick as failed once it was finished turning the wrong way
        self.obs = self.env.reset()
        self.cmd = self._draw(torch.full((num_envs,), REST, device=self.dev))
        self.prev = torch.full((num_envs,), REST, device=self.dev)
        self.streak, self.since, self.wrong = (torch.zeros(num_envs, device=self.dev) for _ in range(3))
        s = self.env.knife_state()
        for j in self.judges:
            j.reset(None, s)
        self.state = s

    def _draw(self, prev: torch.Tensor) -> torch.Tensor:
        """A random trick that can follow prev, drawn with self.weights."""
        return torch.multinomial(self.weights[prev], 1, generator=self.gen).squeeze(-1)

    def restart(self, mask: torch.Tensor) -> None:
        """Put these worlds back at the closed knife at rest, with a new command."""
        self.obs = self.env.reset(mask)
        self.prev = torch.where(mask, torch.full_like(self.prev, REST), self.prev)
        self.cmd = torch.where(mask, self._draw(self.prev), self.cmd)
        self.streak[mask], self.since[mask], self.wrong[mask] = 0, 0, 0
        self.state = self.env.knife_state()
        for j in self.judges:
            j.reset(mask, self.state)

    def start_from(self, mask: torch.Tensor, bank: dict[str, torch.Tensor]) -> None:
        """Put these worlds in random states of the bank (qpos, qvel, act), which trick bank["prev"] ended in, with a new command."""
        j = torch.randint(0, len(bank["qpos"]), (int(mask.sum()),), device=self.dev, generator=self.gen)
        if len(j) == 0:
            return
        self.obs = self.env.reset_to(mask, *(bank[k][j] for k in ("qpos", "qvel", "act")))
        self.prev[mask] = bank["prev"][j]
        self.cmd = torch.where(mask, self._draw(self.prev), self.cmd)
        self.streak[mask], self.since[mask], self.wrong[mask] = 0, 0, 0
        self.state = self.env.knife_state()
        for k in self.judges:
            k.reset(mask, self.state)

    def practise_alone(self, bank: dict[str, torch.Tensor], single: bool) -> None:
        """Prepare start_alone(): tricks from recorded grips (handover_test.py) instead of in sequences. single: every trick from its
        standard start only, the closed knife at rest or the grip after one opening from there; else also after every other trick."""
        self.pairs = self.allowed.clone()
        keep = torch.ones_like(bank["prev"], dtype=torch.bool)
        if single:
            self.pairs[[k for k in range(REST) if k != OPENS[0]]] = 0
            keep = (bank["prev"] == OPENS[0]) & (bank["before"] == REST)
        order = torch.argsort(bank["prev"][keep])
        self.grips = {k: v[keep][order] for k, v in bank.items()}
        self.grip_n = torch.bincount(self.grips["prev"], minlength=REST + 1)
        self.grip_at = self.grip_n.cumsum(0) - self.grip_n
        self.pair_weights = self.pairs.clone()

    def start_alone(self, mask: torch.Tensor) -> None:
        """Put these worlds at the start of a random trick, drawn with self.pair_weights: in a grip that the trick before it left."""
        n = int(mask.sum())
        if n == 0:
            return
        key = torch.multinomial(self.pair_weights.flatten(), n, replacement=True, generator=self.gen)
        prev, self.cmd[mask] = key // REST, key % REST
        self.prev[mask] = prev
        self.obs = self.env.reset(mask)
        held = prev != REST
        if held.any():
            p = prev[held]
            j = self.grip_at[p] + (torch.rand(len(p), device=self.dev, generator=self.gen) * self.grip_n[p]).long()
            w = torch.zeros_like(mask)
            w[mask.nonzero().squeeze(-1)[held]] = True
            self.obs = self.env.reset_to(w, *(self.grips[k][j] for k in ("qpos", "qvel", "act")))
        self.streak[mask], self.since[mask], self.wrong[mask] = 0, 0, 0
        self.state = self.env.knife_state()
        for k in self.judges:
            k.reset(mask, self.state)

    def potential(self, s: dict) -> torch.Tensor:
        """Progress of every world's commanded trick, about 0 at the start of the command and 10-15 when it is done."""
        p = []
        for k, j in enumerate(self.judges):
            if k in ROLLS:
                p.append(5.0 * (j.far / (2 * math.pi)).clamp(max=self.roll_turns))
            elif k in CLOSES:
                j.state = s
                p.append(j._phi())  # roll the commanded way (5) and both handles closing (10)
            else:
                p.append(j._phi() + 5.0 * j._gate() * r_open(s))
        return torch.stack(p)[self.cmd, torch.arange(self.N, device=self.dev)]

    def step(self, action: torch.Tensor) -> dict:
        """Returns what happened to each world's command this step; `new` marks worlds whose command (re)started, and
        self.cmd / self.prev already hold the new command."""
        self.obs, term, _, info = self.env.step(action)
        s = info["state"]
        ends = [open_success(s), close_success(s)]
        done, lax, turned = [], [], []
        for k, j in enumerate(self.judges):
            q = dict(s)
            j(q)
            end = ends[1] if k in CLOSES else ends[0]
            lax.append(end)
            turned.append((q["turns"] >= self.roll_turns) if k in ROLLS else q["dir_ok"])
            done.append(end & turned[-1])
        pick = lambda x: torch.stack(x)[self.cmd, torch.arange(self.N, device=self.dev)]  # noqa: E731
        ok = torch.where(self.any_way, pick(lax), pick(done)) & ~term
        self.streak = (self.streak + 1) * ok
        self.since += 1
        success = self.streak >= self.switch_after
        late = ~term & ~success & (self.since >= self.limit)
        if self.stop_wrong:
            finished = pick([j.opened if k not in ROLLS else torch.zeros_like(term) for k, j in enumerate(self.judges)])
            self.wrong = (self.wrong + 1) * (finished & ~pick(turned) & ~success)
            late |= ~term & (self.wrong >= self.switch_after)
        out = {"cmd": self.cmd.clone(), "prev": self.prev.clone(), "steps": self.since.clone(), "success": success, "dropped": term,
               "late": late, "potential": self.potential(s), "held": held(s), "wrong_way": late & pick(lax), "cut": s["blade_contact"] > 0, "wrist": wrist_load(s), "state": s, "final_physics": info["final_physics"], "info": info}
        if late.any():
            self.obs = self.env.reset(late)
        new = term | late | success
        out["new"] = new
        if new.any():
            self.prev = torch.where(success, self.cmd, torch.where(new, torch.full_like(self.cmd, REST), self.prev))
            self.cmd = torch.where(new, self._draw(self.prev), self.cmd)
            self.streak[new], self.since[new], self.wrong[new] = 0, 0, 0
            self.state = self.env.knife_state()  # after the resets
            for j in self.judges:
                j.reset(new, self.state)
        return out


class Teachers:
    """The experts, each acting on the worlds commanded to do its trick; their task memory restarts with the command."""

    def __init__(self, seq: TrickSequences, paths: dict[str, str]):
        self.seq = seq
        self.ex = [Expert(paths[t], seq.dev) for t in TRICKS]
        for e in self.ex:
            e.reset(None, seq.env.knife_state())

    def act(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        acts = torch.stack([e.act(obs, deterministic) for e in self.ex])
        return acts[self.seq.cmd, torch.arange(len(obs), device=obs.device)]

    def observe(self, out: dict) -> None:
        for e in self.ex:
            if e.tracker is not None:
                e.tracker(dict(out["state"]))
            if out["new"].any():
                e.reset(out["new"], self.seq.state)


class Score:
    """Per (previous trick, trick): share succeeded / dropped / timed out, for commands given before step `until`."""

    def __init__(self, seq: TrickSequences, until: int):
        self.seq, self.until, self.t = seq, until, 0
        n, d = (REST + 1) * REST, seq.dev
        self.wrist = torch.zeros(4, 400, device=d)  # histograms of the base motion, in 1/20 of the arm's limits
        self.over = torch.zeros(n, device=d)
        self.n, self.ok, self.drop, self.late, self.wrong, self.time, self.cut, self.steps = (torch.zeros(n, device=d) for _ in range(8))

    def add(self, out: dict) -> None:
        self.t += 1
        key = out["prev"] * REST + out["cmd"]
        counted = (self.t - out["steps"]) < self.until
        for acc, x in ((self.n, out["new"]), (self.ok, out["success"]), (self.drop, out["dropped"]), (self.late, out["late"]),
                       (self.wrong, out["wrong_way"]), (self.time, out["success"] * out["steps"]), (self.cut, out["cut"]),
                       (self.over, (out["wrist"] > 1).any(-1)), (self.steps, torch.ones_like(out["steps"]))):
            acc.index_add_(0, key, x.float() * counted)

        for i in range(4):
            self.wrist[i] += torch.bincount((out["wrist"][:, i] * 20).long().clamp(0, 399), minlength=400)

    def result(self) -> dict:
        names = [*TRICKS, "rest"]
        r = {}
        for k in range(len(self.n)):
            n = self.n[k].item()
            if n:
                p = lambda x: round(100 * x[k].item() / n, 1)  # noqa: B023, E731
                r[f"{names[k // REST]} -> {names[k % REST]}"] = {
                    "n": int(n), "success": p(self.ok), "dropped": p(self.drop), "timed_out": p(self.late), "ended_wrong_way": p(self.wrong),
                    "mean_s": round(self.time[k].item() / max(self.ok[k].item(), 1) / 100, 2),
                    "blade_contact_steps": round(100 * (self.cut[k] / self.steps[k]).item(), 1),
                    "wrist_over_steps": round(100 * (self.over[k] / self.steps[k]).item(), 1)}
        r["all"] = {"n": int(self.n.sum()), "success": round(100 * (self.ok.sum() / self.n.sum()).item(), 1),
                    "dropped": round(100 * (self.drop.sum() / self.n.sum()).item(), 1),
                    "blade_contact_steps": round(100 * (self.cut.sum() / self.steps.sum()).item(), 2),
                    "wrist_over_steps": round(100 * (self.over.sum() / self.steps.sum()).item(), 1)}
        c = self.wrist.cumsum(-1) / self.wrist.sum(-1, keepdim=True)
        for i, name in enumerate(("speed", "acc", "turn_speed", "turn_acc")):  # times the limit
            r["all"][f"wrist_{name}_p50_95_99"] = "/".join(f"{((c[i] < q).sum().item() + 1) / 20:.2f}" for q in (0.5, 0.95, 0.99))
        return r


def show(r: dict) -> None:
    for k, v in r.items():
        print(f"{k:24s} " + "  ".join(f"{a} {b}" for a, b in v.items()), flush=True)


@dataclasses.dataclass
class Args:
    out: str = "runs/handover/experts.json"
    num_envs: int = 8192
    steps: int = 900
    device: str = "cuda:1"
    seed: int = 21


@torch.no_grad()
def main(a: Args) -> None:
    seq = TrickSequences(a.num_envs, a.device, a.seed)
    teach, score = Teachers(seq, EXPERTS), Score(seq, a.steps - seq.limit)
    for _ in range(a.steps):
        out = seq.step(teach.act(seq.obs))
        teach.observe(out)
        score.add(out)
    r = score.result()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=1))
    show(r)


if __name__ == "__main__":
    main(tyro.cli(Args))
