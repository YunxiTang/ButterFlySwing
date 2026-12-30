"""Can the hand pass a knife that spins on the index finger (chaplin) to the thumb? A search, no learning of a policy.

1. Reach: in recorded chaplins, with the knife carried along by the index finger, which poses of the two fingers bring the
   thumb into the V as well, next to the index finger, without going through anything?
2. Pass: from such spins, two key poses of the index finger, the thumb and the hand's base (the thumb goes in; the index finger
   goes out), with their times and the orbit angle at which to start, are tuned by the cross-entropy method, in several
   independent populations that start from different poses of step 1.

    systemd-run --user --scope -p MemoryMax=24G --quiet .venv/bin/python -m scripts.balisong.search_index_to_thumb \
        --spins runs/six_gentle2/spins90.pt --test_spins runs/six_gentle2/spins92.pt --sharpa_root third_party/sharpa-urdf-usd-xml
"""

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.envs.balisong.warp_env import quat_to_mat
from scripts.balisong.chaplin_feasibility import Args as SimArgs
from scripts.balisong.chaplin_feasibility import Chaplin, mat_to_quat, wrap

BASE = ["x_joint", "y_joint", "z_joint", "roll_joint", "pitch_joint", "yaw_joint"]
INDEX = ["index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"]
THUMB = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"]
FINGERS = INDEX + THUMB


@dataclasses.dataclass
class Args:
    spins: str = "runs/six_gentle2/spins90.pt"
    test_spins: str = "runs/six_gentle2/spins92.pt"
    out: str = "runs/index_to_thumb"
    sharpa_root: str = "third_party/sharpa-urdf-usd-xml"
    num_envs: int = 16384
    reach_rounds: int = 40  # step 1: this many times num_envs random poses
    islands: int = 16
    repeats: int = 4  # spins per candidate
    generations: int = 40
    seconds: float = 0.9
    hold: float = 0.3  # s on the thumb alone that count as a pass
    seed: int = 0
    device: str = "cuda:0"


class Pass:
    def __init__(self, a: Args, sim: Chaplin | None = None):
        self.a = a
        self.sim = sim or Chaplin(SimArgs(num_envs=a.num_envs, sharpa_root=a.sharpa_root, seed=a.seed, device=a.device))
        env = self.env = self.sim.env
        m = env.mj_model
        self.dev, self.N, self.dt = env.device, a.num_envs, env.cfg.control_dt
        ids = lambda names: torch.tensor([self.sim.act[n] for n in names], device=self.dev)
        self.base, self.fing, self.index = ids(BASE), ids(FINGERS), ids(INDEX)
        self.dp = {f: m.body(f"right_{f}_DP").id for f in ("index", "thumb")}
        part = lambda f: torch.as_tensor(np.isin(m.geom_bodyid, [b for b in range(m.nbody) if f"right_{f}" in m.body(b).name]), device=self.dev)
        self.geom = {f: part(f) & env.hand_geom for f in ("index", "thumb")}
        self.lo, self.hi = env.act_lo, env.act_hi
        self.spins = self.load(a.spins)
        self.tests = self.load(a.test_spins)

    def load(self, path: str) -> dict:
        """Recorded spins sorted by orbit angle; only those with the finger still in the V."""
        b = {k: v.to(self.dev) for k, v in torch.load(path).items()}
        phi, ok = [], []
        for i in range(0, len(b["qpos"]), self.N):
            j = torch.arange(i, i + self.N, device=self.dev).clamp(max=len(b["qpos"]) - 1)
            self.env.qpos[:], self.env.qvel[:] = b["qpos"][j], b["qvel"][j]
            self.env._forward_position()
            p, _, on = self.at("index")
            n = min(self.N, len(b["qpos"]) - i)
            phi.append(p[:n].clone()), ok.append(on[:n].clone())
        phi, ok = torch.cat(phi), torch.cat(ok)
        o = phi[ok].argsort()
        print(f"{path}: {int(ok.sum())} of {len(ok)} spins with the finger in the V", flush=True)
        return {"phi": phi[ok][o], **{k: v[ok][o] for k, v in b.items()}}

    def at(self, finger: str):
        """Chaplin.track() for either finger: orbit angle, position along the finger, finger properly in the V."""
        self.sim.dp = self.dp[finger]
        return self.sim.track()

    def in_v(self, finger: str):
        """Where the finger's axis crosses the knife's plane, as a distance (m) from a good place in the V, and how well it is aligned."""
        env, p = self.env, self.sim.p
        o, axis = env.xpos[:, self.dp[finger]], quat_to_mat(env.xquat[:, self.dp[finger]])[:, :, 0]
        k, R = env.xpos[:, env.knife_body_id], quat_to_mat(env.xquat[:, env.knife_body_id])
        z = R[:, :, 2]
        cos = (z * axis).sum(-1)
        s = ((k - o) * z).sum(-1) / torch.where(cos.abs() < 0.2, torch.full_like(cos, 0.2), cos)
        q = (R.transpose(-1, -2) @ (o + s[:, None] * axis - k)[..., None]).squeeze(-1)[:, :2]
        th = env.qpos[:, env.kq + 8]
        mid = torch.stack([(th / 2).cos(), (th / 2).sin()], -1) * 0.022 + torch.tensor([0.0, p.pivot_offset], device=self.dev)
        off = torch.relu(q - mid).norm(dim=-1) + torch.relu(mid - q).norm(dim=-1)
        off = off + torch.relu(-0.03 - s) + torch.relu(s - 0.025) + 0.05 * torch.relu(0.7 - cos.abs())
        return torch.nan_to_num(off, nan=1.0), axis

    def touch(self, deep: float = 0.0) -> dict:
        """Per world: contacts deeper than `deep` of the knife with either finger, and of the thumb with the rest of the hand."""
        env = self.env
        n = int(env.nacon[0].item())
        out = {k: torch.zeros(self.N, dtype=torch.bool, device=self.dev) for k in ("index", "thumb", "hand")}
        if n:
            g, w, near = env.contact_geom[:n].long(), env.contact_world[:n].long(), env.contact_dist[:n] < -deep
            hit = lambda x, y: near & ((x[g[:, 0]] & y[g[:, 1]]) | (y[g[:, 0]] & x[g[:, 1]]))
            for f in ("index", "thumb"):
                out[f][w[hit(env.knife_geom, self.geom[f])]] = True
            out["hand"][w[hit(self.geom["thumb"], env.hand_geom & ~self.geom["thumb"])]] = True
        return out

    # ------------------------------------------------------------------------------------------ 1. reach

    @torch.no_grad()
    def reach(self) -> dict:
        env, N, b = self.env, self.N, self.spins
        gen = torch.Generator(device=self.dev).manual_seed(self.a.seed)
        rand = lambda *s: torch.rand(*s, device=self.dev, generator=gen)
        adr = env.act_qposadr
        found, closest = [], 1.0
        counts = torch.zeros(4)
        for _ in range(self.a.reach_rounds):
            j = torch.randint(0, len(b["phi"]), (N,), device=self.dev, generator=gen)
            q = b["qpos"][j].clone()
            env.qpos[:], env.qvel[:] = q, 0
            env._forward_position()
            d = self.dp["index"]
            R0, p0 = quat_to_mat(env.xquat[:, d]).clone(), env.xpos[:, d].clone()
            Rk, pk = quat_to_mat(env.xquat[:, env.knife_body_id]).clone(), env.xpos[:, env.knife_body_id].clone()
            pose = self.lo[self.fing] + (self.hi - self.lo)[self.fing] * rand(N, len(FINGERS))
            pose[:, :4] = q[:, adr[self.index]] + 0.35 * (2 * rand(N, 4) - 1)  # the index finger near where it is
            pose = torch.maximum(torch.minimum(pose, self.hi[self.fing]), self.lo[self.fing])
            q[:, adr[self.fing]] = pose
            env.qpos[:] = q
            env._forward_position()
            R = quat_to_mat(env.xquat[:, d]) @ R0.transpose(-1, -2)  # the knife moves with the fingertip
            q[:, env.kq : env.kq + 3] = env.xpos[:, d] + (R @ (pk - p0)[..., None]).squeeze(-1)
            q[:, env.kq + 3 : env.kq + 7] = mat_to_quat(R @ Rk)
            env.qpos[:] = q
            env._forward_position()
            off, axis_t = self.in_v("thumb")
            _, _, on_i = self.at("index")
            axis_i = quat_to_mat(env.xquat[:, d])[:, :, 0]
            _, _, on_t = self.at("thumb")
            t = self.touch(1e-3)
            free = ~t["thumb"] & ~t["hand"] & ~t["index"]
            same = (axis_i * axis_t).sum(-1) > 0.5  # both fingers point through the knife the same way
            ok = on_i & on_t & same & free
            counts += torch.tensor([on_t.float().mean(), (on_t & same).float().mean(), (on_t & same & on_i).float().mean(), ok.float().mean()]) / self.a.reach_rounds
            closest = min(closest, off[free & on_i].min().item())
            found.append(torch.cat([b["phi"][j][ok, None], pose[ok], off[ok, None], (axis_i * axis_t).sum(-1)[ok, None]], -1))
        f = torch.cat(found)
        r = {"tried": N * self.a.reach_rounds, "thumb_in_V": 100 * counts[0].item(), "and_pointing_the_same_way": 100 * counts[1].item(),
             "and_index_in_V": 100 * counts[2].item(), "and_nothing_in_the_way": 100 * counts[3].item(), "found": len(f), "closest_mm": 1000 * closest}
        print("REACH (shares in %)", json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
        return {"summary": r, "poses": f}

    # ------------------------------------------------------------------------------------------ 2. pass

    # one candidate: orbit angle at the start, times of both key poses, then for each key pose 9 finger joints and 6 base offsets
    DIM = 3 + 2 * (len(FINGERS) + len(BASE))

    def bounds(self):
        b = torch.tensor([0.06, 0.06, 0.06, 1.0, 1.0, 1.0], device=self.dev)
        lo = torch.cat([torch.tensor([-20.0, 0.04, 0.04], device=self.dev), *[torch.cat([self.lo[self.fing], -b])] * 2])
        hi = torch.cat([torch.tensor([20.0, 0.4, 0.4], device=self.dev), *[torch.cat([self.hi[self.fing], b])] * 2])
        return lo, hi

    @torch.no_grad()
    def rollout(self, X: torch.Tensor, bank: dict, seed: int, record: int = 0, watch=None) -> dict:
        env, N = self.env, self.N
        gen = torch.Generator(device=self.dev).manual_seed(seed)
        want = wrap(X[:, 0] + 0.15 * (2 * torch.rand(N, device=self.dev, generator=gen) - 1))
        j = torch.searchsorted(bank["phi"].contiguous(), want.contiguous()).clamp(max=len(bank["phi"]) - 1)
        q, v, u0 = (bank[k][j] for k in ("qpos", "qvel", "act"))
        env.qpos[:], env.qvel[:], env.qacc_warmstart[:], env.ctrl[:] = q, v, 0, u0
        env._forward_position()
        n = len(FINGERS)
        keys = []
        for i in (3, 3 + n + 6):
            k = u0.clone()
            k[:, self.fing] = X[:, i : i + n]
            k[:, self.base] = u0[:, self.base] + X[:, i + n : i + n + 6]
            keys.append(torch.maximum(torch.minimum(k, self.hi), self.lo))
        tA, tB = X[:, 1:2], X[:, 2:3]
        z = lambda: torch.zeros(N, device=self.dev)
        near, held, best, spin, both, edge = z() + 1.0, z(), z(), z(), torch.zeros(N, dtype=torch.bool, device=self.dev), torch.zeros(N, dtype=torch.bool, device=self.dev)
        lost, saved = torch.zeros_like(both), []
        T = round(self.a.seconds / self.dt)
        first = torch.full((N,), -1, device=self.dev)
        for t in range(T):
            now = (t + 1) * self.dt
            wA, wB = (now / tA).clamp(0, 1), ((now - tA) / tB).clamp(0, 1)
            c = u0 + (keys[0] - u0) * wA
            env.ctrl[:] = c + (keys[1] - c) * wB
            torch.cuda.synchronize(self.dev)
            env.wp.capture_launch(env._step_graph)
            env.wp.synchronize_device(env.cfg.device)
            _, _, on_i = self.at("index")
            _, _, on_t = self.at("thumb")
            off, axis = self.in_v("thumb")
            cut, _ = self.sim.contacts()
            hit = self.touch()
            R = quat_to_mat(env.xquat[:, env.knife_body_id])
            w = torch.nan_to_num(((R @ env.qvel[:, env.kv + 3 : env.kv + 6, None]).squeeze(-1) * axis).sum(-1))
            lost |= ~(on_i | on_t)
            near = torch.where(lost, near, torch.minimum(near, off))
            both |= on_i & on_t & ~lost
            alone = on_t & ~on_i & ~hit["index"] & ~lost
            edge |= cut & ~lost
            if watch is not None:  # sees the state after each step, and where the thumb alone carries the knife
                watch(t, alone, on_t & ~lost, edge)
            held = torch.where(alone, held + self.dt, torch.zeros_like(held))
            better = held > best
            first = torch.where(better & (first < 0), t, first)
            best = torch.where(better, held, best)
            spin = torch.where(alone, 0.9 * spin + 0.1 * w, spin)
            if record:
                saved.append(torch.cat([env.qpos[:record], (~lost[:record, None]).float()], -1).cpu())
        out = {"near": near, "both": both, "held": best, "spin": spin, "edge": edge, "ok": best >= self.a.hold, "first": first,
               "kept_spin": (best >= self.a.hold) & (spin > 6)}
        if record:
            out["qpos"] = torch.stack(saved).numpy()
        return out

    def fitness(self, r: dict) -> torch.Tensor:
        h = r["held"].clamp(max=self.a.hold) / self.a.hold
        return 0.5 * torch.exp(-r["near"] / 0.02) + 0.5 * r["both"].float() + 2 * h + h * (r["spin"] / 20).clamp(0, 1) - 0.3 * r["edge"].float()

    def begin(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean and spread that each population starts from."""
        dev, C, n = self.dev, self.a.islands, len(FINGERS)
        fist = torch.tensor([1.4, 0.0, 1.5, 0.8], device=dev)
        mu, sd = torch.zeros(C, Pass.DIM, device=dev), torch.zeros(C, Pass.DIM, device=dev)
        for c in range(C):  # each population starts from one of the poses with both fingers in the V, the best placed of a few
            if len(poses):
                k = poses[torch.randint(0, len(poses), (16,), device=dev)]
                k = k[(k[:, -2] - 0.01 * k[:, -1]).argmin()]
                phi, f = k[0], k[1 : 1 + n]
            else:
                phi, f = torch.rand((), device=dev) * 6.28, (self.lo + (self.hi - self.lo) * torch.rand(28, device=dev))[self.fing]
            mu[c, 0], mu[c, 1:3] = phi - 1.5, 0.15
            mu[c, 3 : 3 + n], mu[c, 3 + n + 6 : 3 + 2 * n + 6] = f, f
            mu[c, 3 + n + 6 : 3 + n + 10] = fist
        b = torch.tensor([0.02] * 3 + [0.25] * 3, device=dev)
        sd[:] = torch.cat([torch.tensor([1.5, 0.06, 0.06], device=dev), torch.full((n,), 0.2, device=dev), b, torch.full((n,), 0.3, device=dev), b])
        return mu, sd

    def before_test(self) -> None:
        pass

    @torch.no_grad()
    def search(self, poses: torch.Tensor) -> None:
        a, dev, C = self.a, self.dev, self.a.islands
        torch.manual_seed(a.seed)
        K = self.N // (C * a.repeats)
        lo, hi = self.bounds()
        mu, sd = self.begin(poses)
        sd0, t0, log = sd.clone(), time.time(), []
        rep = lambda x: x.repeat_interleave(a.repeats, 0)
        isl = torch.arange(C, device=dev).repeat_interleave(K)
        full = lambda x: torch.cat([x, x[-1:].expand(self.N - len(x), -1)])
        for g in range(a.generations):
            X = mu[isl] + sd[isl] * torch.randn(C * K, self.DIM, device=dev)
            X[::K] = mu
            X = torch.maximum(torch.minimum(X, hi), lo)
            r = self.rollout(full(rep(X)), self.spins, seed=1000 + g)
            view = lambda x: x[: C * K * a.repeats].float().view(C, K, a.repeats).mean(-1)
            f = view(self.fitness(r))
            top = f.topk(max(K // 10, 6), 1).indices
            E = X.view(C, K, -1).gather(1, top[..., None].expand(-1, -1, self.DIM))
            mu, sd = 0.2 * mu + 0.8 * E.mean(1), torch.maximum(0.3 * sd + 0.7 * E.std(1), 0.04 * sd0)
            row = {"gen": g, "s": round(time.time() - t0), "fit": f.max(1).values, "both": view(r["both"]).mean(1), "passed": view(r["ok"]).max(1).values, "spinning": view(r["kept_spin"]).max(1).values}
            row = {k: [round(x, 2) for x in v.tolist()] if torch.is_tensor(v) else v for k, v in row.items()}
            log.append(row)
            print(json.dumps(row), flush=True)
        # the mean and the best of each population, on other spins
        E[:, 0] = mu
        m = min(E.shape[1], 16)
        X = full(E[:, :m].reshape(C * m, -1).repeat_interleave(self.N // (C * m), 0))
        r = self.rollout(X, self.spins, seed=55)
        s = lambda x: x[: C * m * (self.N // (C * m))].float().view(C * m, -1).mean(-1)
        pick = s(self.fitness(r)).topk(min(8, C * m)).indices
        X = E[:, :m].reshape(C * m, -1)[pick]
        self.before_test()
        r = self.rollout(full(X.repeat_interleave(self.N // len(X), 0)), self.tests, seed=99)
        s = lambda x: x[: len(X) * (self.N // len(X))].float().view(len(X), -1).mean(-1).tolist()
        for i, c in enumerate(pick.tolist()):
            row = {"population": c // m, "runs": self.N // len(X), "both_in_V": s(r["both"])[i], "passed": s(r["ok"])[i], "passed_and_spinning": s(r["kept_spin"])[i],
                   "edge": s(r["edge"])[i], "mean_hold_s": s(r["held"])[i], "start_angle": X[i, 0].item(), "times": X[i, 1:3].tolist()}
            print("TEST", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
        torch.save({"X": X.cpu(), "mu": mu.cpu(), "log": log, "names": FINGERS + BASE}, Path(a.out) / "pass.pt")
        r = self.rollout(full(X[:1].expand(self.N, -1)), self.tests, seed=101, record=256)
        np.savez_compressed(Path(a.out) / "rollouts.npz", qpos=r["qpos"], held=r["held"][:256].cpu().numpy(), spin=r["spin"][:256].cpu().numpy())


def main(a: Args) -> None:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "config.json").write_text(json.dumps(dataclasses.asdict(a), indent=1))
    t0 = time.time()
    p = Pass(a)
    r = p.reach()
    torch.save({"summary": r["summary"], "poses": r["poses"].cpu()}, Path(a.out) / "reach.pt")
    print(f"reach done after {time.time() - t0:.0f} s", flush=True)
    if a.generations:
        p.search(r["poses"])
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
