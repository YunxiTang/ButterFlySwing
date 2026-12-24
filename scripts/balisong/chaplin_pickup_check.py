"""Can the hand get from a normal grip to the position the chaplin's release starts from? Feasibility checks, no training.

That position (make_chaplin_grips.py) has the bite handle on the blade, the safe handle swung out by some 75 to 145 degrees
and held by the other fingers, and the index finger in the V between them. Two routes, each tried with random movements:

    tricks   the opening and closing experts pass through such a half-open shape: stop there, move only the index finger
    closed   start from the grips themselves with the knife folded (nearly) shut and the index finger moved away: let the
             blade and the bite handle swing down, then put the finger back

"Finger in the V" is not enough: knives wedged against the hand count, too. What counts is whether the release policy can
go on from there, which `finish` tests:

    R="systemd-run --user --scope -p MemoryMax=24G --quiet .venv/bin/python -m"
    $R scripts.balisong.chaplin_pickup_check --route tricks --out runs/chaplin_pickup/tricks.pt
    $R scripts.balisong.make_chaplin_releases --grips runs/chaplin_pickup/tricks.pt --out runs/chaplin_pickup/tricks_releases.pt
    $R scripts.balisong.chaplin_pickup_check --route finish --states runs/chaplin_pickup/tricks_releases.pt

    # the grips behind releases.pt; if they come out different, make new releases from them and pass those as --releases
    $R scripts.balisong.make_chaplin_grips --finger_up 0 --first_rounds 8 --rounds 5 --out runs/chaplin_grips/level.pt
    $R scripts.balisong.chaplin_pickup_check --route closed --start_angle 30 --out runs/chaplin_pickup/closed.pt
    $R scripts.balisong.chaplin_pickup_check --route finish --states runs/chaplin_pickup/closed.pt
"""

import dataclasses
import json
import math
from pathlib import Path
from typing import Literal

import torch
import tyro

from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, quat_to_mat
from scripts.balisong.chaplin_feasibility import Args as SimArgs
from scripts.balisong.chaplin_feasibility import Chaplin, mat_to_quat
from scripts.balisong.train_chaplin import FREE, ChaplinEnv, evaluate
from scripts.balisong.train_chaplin import Args as TrainArgs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig

EXPERTS = "checkpoints/balisong/ppo_experts"
HALF_OPEN = (math.radians(45), math.radians(65), math.radians(150))  # bite handle below, safe handle between


@dataclasses.dataclass
class Args:
    route: Literal["tricks", "closed", "finish"] = "tricks"
    out: str = "runs/chaplin_pickup/states.pt"
    num_envs: int = 4096
    rounds: int = 6
    start_angle: float = 30.0  # degrees, closed: how far the safe handle is swung out at the start
    tilt: float = 0.5  # rad, closed: the hand turns by up to this much to help the knife open
    grips: str = "runs/chaplin_grips/level.pt"  # closed: from make_chaplin_grips.py
    releases: str = "checkpoints/balisong/chaplin_release/releases.pt"  # closed: made from these grips
    states: str = "runs/chaplin_pickup/states.pt"  # finish: gripped states with a way to let go
    checkpoint: str = "checkpoints/balisong/chaplin_release/chaplin_release.pt"
    controller: str = "checkpoints/balisong/chaplin/controller.pt"
    sharpa_root: str = "../third_party/sharpa-urdf-usd-xml"
    seed: int = 0


def load_actor(path: str, dev: torch.device) -> tuple[ActorCritic, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    n_act = ck["model"]["log_std"].shape[0]
    ac = ActorCritic(ck.get("obs_dim", OBS_DIM), n_act, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
    ac.load_state_dict(ck["model"])
    return ac.to(dev), ck


class Check:
    def __init__(self, a: Args):
        self.a = a
        self.sim = Chaplin(SimArgs(num_envs=a.num_envs, sharpa_root=a.sharpa_root, seed=a.seed))
        self.env, self.dev, self.N = self.sim.env, self.sim.dev, a.num_envs
        self.gen = torch.Generator(device=self.dev).manual_seed(a.seed)
        self.body = torch.as_tensor(self.env.mj_model.geom_bodyid, device=self.dev)
        self.index = [self.sim.act[f"index_{j}"] for j in ("MCP_FE", "MCP_AA", "PIP", "DIP")]
        self.lo, self.hi = self.env.act_lo[self.index], self.env.act_hi[self.index]

    def rand(self, *shape: int) -> torch.Tensor:
        return torch.rand((self.N, *shape), device=self.dev, generator=self.gen)

    def finger_pose(self) -> torch.Tensor:
        return self.lo + (self.hi - self.lo) * self.rand(4)

    def run(self, target: torch.Tensor) -> None:
        """One control step (10 ms) with these joint targets."""
        env = self.env
        env.ctrl[:] = torch.maximum(torch.minimum(target, env.act_hi), env.act_lo)
        torch.cuda.synchronize(self.dev)
        env.wp.capture_launch(env._step_graph)
        env.wp.synchronize_device(env.cfg.device)

    def gripped(self) -> torch.Tensor:
        """Number of hand links other than the index finger's that touch the safe handle."""
        env = self.env
        n = int(env.nacon[0].item())
        g, w, near = env.contact_geom[:n].long(), env.contact_world[:n].long(), env.contact_dist[:n] < 1e-4
        touch = torch.zeros((self.N, env.mj_model.nbody), device=self.dev)
        for i, j in ((0, 1), (1, 0)):
            k = near & (env.geom_handle[g[:, i]] == 1) & self.sim.other_hand_geom[g[:, j]]
            touch[w[k], self.body[g[k, j]]] = 1
        return touch.sum(-1)

    def held(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Finger in the V; and with that the handle gripped, the knife still, no edge contact, the right face outward."""
        env = self.env
        env._forward_position()
        on = self.sim.track()[2]
        still = env.qvel[:, env.kv : env.kv + 3].norm(dim=-1) < 0.15
        face = (quat_to_mat(env.xquat[:, env.knife_body_id])[:, :, 2] * self.sim.finger()[1]).sum(-1) > 0
        ok = on & (self.gripped() >= 2) & ~self.sim.contacts()[0] & still & face
        return on, ok & torch.isfinite(env.physics()).all(-1)

    # ------------------------------------------------------------------------------------------ route 1: the tricks

    def expert(self, name: str, start: list[torch.Tensor] | None, steps: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Roll out an expert (from rest, closed, or from given states). Returns one random half-open moment with the safe
        handle touched from each world that has one, and the final states."""
        env = self.env
        ac, ck = load_actor(f"{EXPERTS}/{name}.pt", self.dev)
        assert ck["model"]["log_std"].shape[0] == N_HAND
        env.reward_fn = make_reward_fn(TASKS[ck["task"]])
        if start is None:
            obs = env.reset()
        else:
            j = torch.randint(0, len(start[0]), (self.N,), device=self.dev, generator=self.gen)
            obs = env.reset_to(torch.ones(self.N, dtype=torch.bool, device=self.dev), *(t[j] for t in start))
            env.reward_fn.on_reset(None, env.knife_state())
        obs = env.reward_fn.policy_obs(obs)
        bad = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        seen, count = bad.clone(), torch.zeros(self.N, device=self.dev)
        pick = [t.clone() for t in (env.qpos, env.qvel, env.ctrl)]
        for _ in range(steps):
            obs, dropped, _, _ = env.step(ac.act(obs, deterministic=True))
            obs = env.reward_fn.policy_obs(obs)
            bad |= dropped
            bite, safe = env.qpos[:, env.kq + 7], env.qpos[:, env.kq + 8]
            half = ~bad & (bite < HALF_OPEN[0]) & (safe > HALF_OPEN[1]) & (safe < HALF_OPEN[2])
            seen |= half
            now = half & (self.gripped() >= 1)
            count += now
            take = now & (self.rand() < 1 / count.clamp(min=1))
            for t, s in zip(pick, (env.qpos, env.qvel, env.ctrl)):
                t[take] = s[take]
        env.reward_fn = None
        k = count > 0
        print(f"{name}: half-open in {seen.float().mean():.3f} of the runs, with the safe handle touched in {k.float().mean():.3f}", flush=True)
        return [t[k] for t in pick], [t[~bad].clone() for t in (env.qpos, env.qvel, env.ctrl)]

    def tricks(self) -> list[torch.Tensor]:
        env = self.env
        _, end = self.expert("open", None, 200)
        opened = (end[0][:, -2:] > 2.79).all(-1)  # open and still held after 2 s
        end = [t[opened] for t in end]
        keep, first = [], 0
        for name, start in (("close", end), ("close_rev", end), ("open", None), ("open_rev", None)):
            moments, _ = self.expert(name, start, 150)
            if not len(moments[0]):
                continue
            n = torch.zeros(3)
            works = set()
            for _ in range(self.a.rounds):
                j = torch.randint(0, len(moments[0]), (self.N,), device=self.dev, generator=self.gen)
                q, v, u = (t[j] for t in moments)
                env.qpos[:], env.qvel[:], env.qacc_warmstart[:] = q, v, 0
                a, b = u.clone(), u.clone()  # the index finger goes to one random pose, then to another
                a[:, self.index], b[:, self.index] = self.finger_pose(), self.finger_pose()
                for t in range(150):
                    self.run(a + (b - a) * min(max((t - 9) / 10, 0.0), 1.0))
                on, ok = self.held()
                n += torch.tensor([self.N, on.sum().item(), ok.sum().item()])
                works |= set(j[ok].tolist())
                keep.append([t[ok].clone() for t in (env.qpos, env.qvel, b)] + [first + j[ok]])
            first += len(moments[0])
            print(f"  finger moved at random: {int(n[0])} tries, in the V {int(n[1])}, held properly {int(n[2])}, "
                  f"from {len(works)} of {len(moments[0])} moments", flush=True)  # fmt: skip
        return [torch.cat(t) for t in zip(*keep)]

    # ------------------------------------------------------------------------------------------ route 2: the closed knife

    def fold(self, q: torch.Tensor, angle: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The same hand and safe handle, with the knife folded to this angle; and whether that fits into the hand."""
        env, q = self.env, q.clone()
        safe = int(self.body[(env.geom_handle == 1).nonzero()[0]])

        def place(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            env.qpos[:], env.qvel[:] = state, 0
            env._forward_position()
            return env.xpos[:, safe].clone(), quat_to_mat(env.xquat[:, safe])

        p1, R1 = place(q)
        q[:, env.kq + 7], q[:, env.kq + 8] = 0.0, angle
        p2, R2 = place(q)
        turn = R1 @ R2.transpose(-1, -2)  # moves the whole knife so that its safe handle is back where it was
        q[:, env.kq : env.kq + 3] = p1 + (turn @ (env.xpos[:, env.knife_body_id] - p2)[..., None]).squeeze(-1)
        q[:, env.kq + 3 : env.kq + 7] = mat_to_quat(turn @ quat_to_mat(env.xquat[:, env.knife_body_id]))
        p3, _ = place(q)
        assert (p3 - p1).norm(dim=-1).max() < 1e-4
        return q, ~env._penetrating_worlds()

    def closed(self) -> list[torch.Tensor]:
        env, a = self.env, self.a
        rel, grips = torch.load(a.releases), torch.load(a.grips)
        k = rel["delay"] > 0
        q0, opened, family = (rel[n][k].to(self.dev) for n in ("qpos", "act", "family"))
        dist, j = torch.cdist(q0.double(), grips["qpos"].to(self.dev).double()).min(1)
        assert dist.max() < 1e-4, "the releases were not made from these grips"
        grip = grips["act"].to(self.dev)[j]
        share = 1.0 / torch.bincount(family)[family]
        keep, n = [], torch.zeros(4)
        for _ in range(a.rounds):
            c = torch.multinomial(share, self.N, replacement=True, generator=self.gen)
            away = self.finger_pose()
            q = q0[c].clone()
            q[:, env.act_qposadr[self.index]] = away
            q, fits = self.fold(q, math.radians(a.start_angle))
            env.qpos[:], env.qvel[:], env.qacc_warmstart[:] = q, 0, 0
            home = grip[c][:, self.index]
            via = home + 0.6 * (2 * self.rand(4) - 1)
            goal = torch.maximum(torch.minimum(home + 0.1 * (2 * self.rand(4) - 1), self.hi), self.lo)
            wait = (20 + 80 * self.rand()).round()  # steps in which the knife swings open
            turn = torch.zeros_like(grip[c])
            turn[:, 3:6] = a.tilt * (2 * self.rand(3) - 1) * (self.rand(1) < 0.7)
            for t in range(200):
                s1, s2 = (((t - wait - d) / T).clamp(0, 1)[:, None] for d, T in ((0, 8), (8, 10)))
                u = grip[c] + turn * min(1.0, t / 15) * (1 - s1)
                u[:, self.index] = (away + (via - away) * s1) * (1 - s2) + goal * s2
                self.run(u)
                if t == 19:
                    early = fits & (self.gripped() >= 2)
            on, ok = self.held()
            ok &= fits
            n += torch.tensor([x.sum().item() for x in (fits, early, on & fits, ok)])
            release = opened[c].clone()
            release[:, self.index] = goal
            keep.append([t[ok].clone() for t in (env.qpos, env.qvel, release, family[c])])
        print(f"closed, from {a.start_angle:g} degrees: {self.N * a.rounds} tries, knife fits {int(n[0])}, still gripped at 0.2 s {int(n[1])}, "
              f"finger in the V {int(n[2])}, held properly {int(n[3])}", flush=True)  # fmt: skip
        return [torch.cat(t) for t in zip(*keep)]


def finish(a: Args) -> None:
    """Let go and spin with the release policy, from the states of a file in the format of make_chaplin_releases.py."""
    cfg = json.loads((Path(a.checkpoint).parent / "config.json").read_text())
    e = ChaplinEnv(TrainArgs(num_envs=a.num_envs, seed=a.seed, controller=a.controller, combos=(0,), entry=True, settle=cfg["settle"],
                             grace=cfg["grace"], hinge_start=FREE, grips=a.releases, sharpa_root=a.sharpa_root))  # fmt: skip
    e.a.grips, e.a.test_families = a.states, 1.0  # all of them are for testing
    bank = e.grip_bank(e.hang_bank, test=True)
    ac, _ = load_actor(a.checkpoint, e.dev)
    r = evaluate(e, ac, FREE, 600, bank=bank)
    print("release policy from these states:", json.dumps({k: r[k] for k in ("success", "median_turns", "median_life_s", "edge", "ended_by")}))


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    if a.route == "finish":
        return finish(a)
    c = Check(a)
    q, v, act, family = c.tricks() if a.route == "tricks" else c.closed()
    if not len(q):
        return print("nothing to save")
    family = torch.unique(family, return_inverse=True)[1]
    out = {"qpos": q, "qvel": v, "act": act, "family": family}
    if a.route == "closed":  # act is the pose with the fingers opened, as in make_chaplin_releases.py; else the grip
        out["delay"] = torch.full((len(q),), 0.4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: t.cpu() for k, t in out.items()} | {"side": 1.0}, a.out)
    print(f"saved {len(q)} states from {int(family.max()) + 1} families -> {a.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
