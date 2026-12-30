"""Search again for a pass from the index finger to the thumb, now judged by whether a thumb chaplin policy can keep the knife.

search_index_to_thumb.py was content with a thumb that holds the knife for 0.3 s; it found passes that leave the knife too slow
and the hand too far from the thumb chaplin to save. Here every try goes on: shortly after the thumb first carries the knife
alone, a policy of train_chaplin.py takes over, and the score is how long it keeps the knife and how fast it spins. When the
policy takes over and how fast the hand blends into its pose are searched as well.

    systemd-run --user --scope -p MemoryMax=20G --quiet .venv/bin/python -m scripts.balisong.search_judged_pass \
        --policy runs/thumb_spin/slow1/best_free.pt --out runs/index_to_thumb/s2
"""

import dataclasses
import json
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.warp_env import OBS_DIM
from scripts.balisong.search_index_to_thumb import Args as PassArgs
from scripts.balisong.search_index_to_thumb import Pass
from scripts.balisong.train_chaplin import FREE, ActorCritic, ChaplinEnv, PPOConfig
from scripts.balisong.train_chaplin import Args as TrainArgs


@dataclasses.dataclass
class Args(PassArgs):
    out: str = "runs/index_to_thumb/s2"
    policy: str = "runs/thumb_spin/slow1/best_free.pt"
    found: str | None = "runs/index_to_thumb/s1/pass.pt"  # half of the populations start from the passes of this search
    seconds: float = 0.6  # for the pass
    judge: float = 1.5  # s that the policy then has
    test_judge: float = 3.0  # the same in the final test


class JudgedPass(Pass):
    DIM = Pass.DIM + 4  # and: delay of the takeover, times to blend the pose, the circles and their centre into the chaplin's (s)
    LO, HI = (0.0, 0.05, 0.02, 0.05), (0.12, 0.8, 0.5, 1.5)

    def __init__(self, a: Args):
        ck = torch.load(a.policy, weights_only=False)
        cfg = json.loads((Path(a.policy).parent / "config.json").read_text())
        self.e = e = ChaplinEnv(TrainArgs(num_envs=a.num_envs, seed=a.seed, controller=cfg["controller"], combos=tuple(cfg["combos"]), finger="thumb",
                                          finger_up=cfg["finger_up"], sharpa_root=a.sharpa_root))
        e.set_hinge(FREE)
        e.a.passes, e.grace = "judge", round(1.5 / e.dt)  # blend from where the pass ends, and give a slow knife time
        self.ac = ActorCritic(ck["obs_dim"], len(e.names), PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])})).to(e.dev)
        self.ac.load_state_dict(ck["model"])
        # the policy has only ever seen one pose of the fingers that it does not move. It needs their wobble (which tells it how the
        # hand accelerates: without it, its usual spin fails), but far from that pose they are shown at the limit of what it knows
        rest = torch.tensor([i for i in range(28) if i not in e.ids.tolist()], device=e.dev)
        q = e.env.act_qposadr[rest]
        self.wobble, self.command = torch.cat([q, 28 + q]), OBS_DIM - 28 + rest
        super().__init__(a, sim=e.sim)
        self.sim.dp = self.dp["thumb"]
        self.T2 = round(a.judge / self.dt)

    def look(self) -> torch.Tensor:
        o = self.e.obs()
        m, s, w = self.ac.obs_norm.mean, self.ac.obs_norm.var.sqrt(), self.wobble
        o[:, w] = torch.maximum(torch.minimum(o[:, w], (m + 3 * s)[w]), (m - 3 * s)[w])
        o[:, self.command] = m[self.command]
        return o

    def bounds(self):
        lo, hi = super().bounds()
        hi[1:3] = 0.3
        return torch.cat([lo, torch.tensor(self.LO, device=self.dev)]), torch.cat([hi, torch.tensor(self.HI, device=self.dev)])

    def begin(self, poses: torch.Tensor):
        mu, sd = super().begin(poses)
        if self.a.found:
            f = torch.load(self.a.found)
            best = torch.tensor(f["log"][-1]["fit"]).argsort(descending=True)[: len(mu) // 2]
            mu[: len(best)] = f["mu"][best].to(self.dev)
        n = len(mu)
        return (torch.cat([mu, torch.tensor([0.03, 0.3, 0.1, 0.5], device=self.dev).expand(n, -1)], 1),
                torch.cat([sd, torch.tensor([0.03, 0.15, 0.08, 0.3], device=self.dev).expand(n, -1)], 1))

    def before_test(self) -> None:
        self.T2 = round(self.a.test_judge / self.dt)

    @torch.no_grad()
    def rollout(self, X: torch.Tensor, bank: dict, seed: int, record: int = 0, watch=None) -> dict:
        """As Pass.rollout, but "held" is the time under the policy, "ok" that it keeps the knife spinning to the end, "kept_spin" that it does at 3 turns/s."""
        e, env, N = self.e, self.env, self.N
        since, got, at = torch.full((N,), -1, device=self.dev), torch.zeros(N, dtype=torch.bool, device=self.dev), torch.zeros(N, dtype=torch.long, device=self.dev)
        delay, film, s = (X[:, Pass.DIM] / self.dt).round().long(), [], []

        def see(t, alone, on_thumb, edge):
            if not s:
                s.extend(v.clone() for v in (env.qpos, env.qvel, env.ctrl))
            since[(since < 0) & alone] = t
            k = ~got & (since >= 0) & (t == since + delay) & on_thumb & torch.isfinite(env.physics()).all(-1)
            for to, v in zip(s, (env.qpos, env.qvel, env.ctrl)):
                to[k] = v[k]
            at[k], got[k] = t, True
            if record:
                film.append(env.qpos[:record].clone())

        r = super().rollout(X[:, : Pass.DIM], bank, seed, watch=see)
        self.sim.dp = self.dp["thumb"]
        s = [torch.nan_to_num(v) for v in s]
        g = torch.Generator(device=self.dev).manual_seed(seed + 1)
        _, _, tgt, b1, b2, C, sg, speed = (v[torch.randint(0, len(e.bank[0]), (N,), device=self.dev, generator=g)] for v in e.bank[:8])
        e.a.release, e.a.circle_in, e.a.centre_in = X[:, Pass.DIM + 1], X[:, Pass.DIM + 2], X[:, Pass.DIM + 3]
        e.put(torch.arange(N, device=self.dev), [s[0], s[1], tgt, b1, b2, C, sg, speed, s[2], torch.full((N,), -1.0, device=self.dev)])
        alive, edge = got.clone(), r["edge"] & ~got  # touching the edge after the takeover counts as well
        life, turns, half, after = torch.zeros(N, device=self.dev), torch.zeros(N, device=self.dev), None, []
        for t in range(self.T2):
            _, term, _, info = e.step(self.ac.act(self.look(), deterministic=True))
            alive &= ~term
            life += alive * self.dt
            turns = torch.where(alive, e.net, turns)
            edge |= info["edge"] & alive
            if t == self.T2 // 2:
                half = turns.clone()
            if record:
                after.append(env.qpos[:record].clone())
        rate = (turns - half) / ((self.T2 - 1 - self.T2 // 2) * self.dt)
        ok = alive & (rate >= 1) & ~edge
        out = {"near": r["near"], "both": r["both"], "got": got, "held": life, "spin": rate * 6.2832, "edge": edge, "ok": ok, "kept_spin": ok & (rate >= 3)}
        if record:
            a, b, k = torch.stack(film), torch.stack(after), torch.arange(record, device=self.dev)
            i = torch.arange(len(a) + len(b), device=self.dev)[:, None] - at[:record] - 1  # frame after the takeover
            first = a[(i + at[:record] + 1).clamp(max=len(a) - 1), k]
            q = torch.where(((i < 0) | ~got[:record])[..., None], first, b[i.clamp(0, len(b) - 1), k])
            out |= {"qpos": torch.cat([q, (i < 0)[..., None].float()], -1).cpu().numpy(), "at": at}
        return out

    def fitness(self, r: dict) -> torch.Tensor:
        h = r["held"] / (self.T2 * self.dt)
        return 0.5 * torch.exp(-r["near"] / 0.02) + 0.5 * r["both"].float() + 0.5 * r["got"].float() + 2 * h + h * (r["spin"] / 27).clamp(0, 1) - 0.3 * r["edge"].float()


def main(a: Args) -> None:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    t0 = time.time()
    p = JudgedPass(a)
    # does limiting what the policy sees of the fingers cost it anything in its usual spin?
    e, p.e.a.passes = p.e, None
    e.reset(torch.ones(e.N, dtype=torch.bool, device=e.dev))
    alive = torch.ones(e.N, dtype=torch.bool, device=e.dev)
    with torch.no_grad():
        for _ in range(200):
            alive &= ~e.step(p.ac.act(p.look(), deterministic=True))[1]
    e.a.passes = "judge"
    print(f"usual thumb spin kept for 2 s: {alive.float().mean().item():.3f}", flush=True)
    r = p.reach()
    p.search(r["poses"])
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
