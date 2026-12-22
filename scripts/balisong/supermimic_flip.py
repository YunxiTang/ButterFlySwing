"""SuperMimic-style prototype on balisong: a reference-tracking flip policy trained by backpropagating
through short rollouts of the learned world model (scripts/balisong/wm_knife_check.py), evaluated in the real
MJWarp sim.

References: the "chain" episodes of dataset C (open expert -> close expert -> open ... handovers, i.e. repeated
flips), split into train / held-out exactly as the world model was (so the evaluation references are unseen by
both). The policy sees the env observation plus the reference state 1/2/4/8/16 steps ahead (relative to the
current state): hand joints, knife position / orientation, hinge angles.

Three policies are compared, all from the start state of each held-out reference:
    replay  the reference's own actions, open loop (how far the sim diverges without feedback)
    bc      behaviour cloning of the reference actions, same inputs and network (no world model)
    bptt    bc, then trained by BPTT through H-step world-model rollouts on a tracking loss (+ a small bc term
            to stay where the model is accurate), as SuperMimic does (without its critic)
Reported: half-flips per episode (vs the reference's), success (>= 2 half-flips, not dropped), drop rate, and
knife-position / hinge tracking error. For bptt, the world model is also scored open loop on the policy's own
real rollouts (its distribution, not the data's) and on the last 32 steps before each real drop.

    PYTHONPATH=. .venv/bin/python -m scripts.balisong.supermimic_flip --device cuda:1 --out runs/supermimic_flip
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scripts.balisong.wm_knife_check import HG, HGV, KP, KR, A_DIM, S_DIM, WorldModel, episode_state, metrics

OFFSETS = (1, 2, 4, 8, 16)
F_DIM = 28 + 3 + 6 + 2 + 4  # per offset: d hand qpos, d knife pos, d rot6d, d hinge, ref hinge sin / cos
OBS_DIM = 105
CLOSED, OPEN = np.radians(20.0), np.radians(160.0)
PALM_CENTER, HOLD_RADIUS = torch.tensor([0.03, 0.0, 0.06]), 0.08


# ------------------------------------------------------------------------------------------------ data
def split_files(data: str, seed: int = 0):
    """Same split as wm_knife_check: shuffle all episode files, the first 5% are held out."""
    files = sorted(glob.glob(f"{data}/*.npz"))
    random.Random(seed).shuffle(files)
    n_val = max(50, len(files) // 20)
    return files[n_val:], files[:n_val]


def load_chain(files, min_len):
    eps = []
    for p in files:
        if "chain" not in Path(p).name:
            continue
        d = np.load(p)
        o, a, ph, disc = d["observation"], d["action"], d["physics"], d["discount"]
        dropped = float(disc[-1, 0]) == 0.0
        eps.append({"state": episode_state(o, ph), "prev_a": o[:, 77:105].astype(np.float32),
                    "act": a[1:].astype(np.float32), "phys0": ph[0].astype(np.float64), "dropped": dropped})
    return [e for e in eps if len(e["act"]) >= min_len]


class Bank:
    """Episodes concatenated on the GPU; samples windows of H transitions with their references."""

    def __init__(self, eps, dev, cut_drop=50):
        S, P, A, starts, lens = [], [], [], [], []
        n = 0
        for e in eps:
            L = len(e["act"]) - (cut_drop if e["dropped"] else 0)  # do not learn to track into a drop
            if L < 20:
                continue
            S.append(e["state"][: L + 1]); P.append(e["prev_a"][: L + 1]); A.append(np.concatenate([e["act"][:L], e["act"][L - 1 : L]]))
            starts.append(n); lens.append(L); n += L + 1
        self.S = torch.from_numpy(np.concatenate(S)).to(dev)
        self.P = torch.from_numpy(np.concatenate(P)).to(dev)
        self.A = torch.from_numpy(np.concatenate(A)).to(dev)
        self.starts = torch.tensor(starts, device=dev)
        self.lens = torch.tensor(lens, device=dev)
        self.dev = dev
        self.off = torch.tensor(OFFSETS, device=dev)

    def sample(self, B, H, gen):
        ok = self.lens >= H
        w = (self.lens - H + 1).clamp(min=0).float() * ok
        e = torch.multinomial(w, B, replacement=True, generator=gen)
        t = (torch.rand(B, device=self.dev, generator=gen) * (self.lens[e] - H + 1)).long()
        base, last = self.starts[e], self.starts[e] + self.lens[e]
        h = torch.arange(H + 1, device=self.dev)
        idx = base[:, None] + t[:, None] + h[None]  # states t .. t+H
        ref_idx = torch.minimum(idx[:, :H, None] + self.off[None, None], last[:, None, None])  # (B, H, K)
        return {"s": self.S[idx], "prev_a": self.P[idx[:, 0]], "act": self.A[idx[:, :H]], "ref": self.S[ref_idx]}


# ------------------------------------------------------------------------------------------------ policy
def obs_from_state(s, prev_a):
    return torch.cat([s[:, :28], s[:, 28:56].clamp(-50, 50), s[:, 56:65], s[:, 65:68].clamp(-20, 20), s[:, 68:71].clamp(-100, 100),
                      torch.sin(s[:, HG]), torch.cos(s[:, HG]), s[:, HGV].clamp(-100, 100), prev_a], -1)


def ref_features(s, ref):
    """s (B, S), ref (B, K, S) -> (B, K * F_DIM)."""
    d = ref - s[:, None]
    f = torch.cat([d[..., :28], d[..., KP], d[..., KR], d[..., HG], torch.sin(ref[..., HG]), torch.cos(ref[..., HG])], -1)
    return f.flatten(1)


class Policy(nn.Module):
    def __init__(self, in_mu, in_sd, width=512, depth=3):
        super().__init__()
        self.register_buffer("in_mu", in_mu)
        self.register_buffer("in_sd", in_sd)
        layers, d = [], len(in_mu)
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.SiLU()]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, A_DIM))

    def forward(self, obs, s, ref):
        x = torch.cat([obs, ref_features(s, ref)], -1)
        return torch.tanh(self.net((x - self.in_mu) / self.in_sd))


def pseudo_huber(x):
    return torch.sqrt(1 + x * x) - 1


def track_loss(s, r):
    """Per-sample tracking error of state s against reference r, (B,), in units of a tolerable error."""
    e_p = (s[:, KP] - r[:, KP]).norm(dim=-1) / 0.01  # 1 cm
    e_r = (s[:, KR] - r[:, KR]).norm(dim=-1) / 0.2  # ~10 deg
    e_h = (s[:, HG] - r[:, HG]).abs().sum(-1) / 0.2  # ~11 deg
    e_f = (s[:, 6:28] - r[:, 6:28]).abs().mean(-1) / 0.05  # finger joints, ~3 deg
    e_b = (s[:, :6] - r[:, :6]).abs().mean(-1) / 0.02  # float base
    return pseudo_huber(e_p) + 0.5 * pseudo_huber(e_r) + pseudo_huber(e_h) + 0.3 * pseudo_huber(e_f) + 0.3 * pseudo_huber(e_b)


# ------------------------------------------------------------------------------------------------ evaluation
def phase(pos, hinge):
    """0 closed and held, 1 open and held, -1 otherwise (as evaluations/balisong.knife_phase)."""
    dist = (pos - PALM_CENTER.to(pos.device)).norm(dim=-1)
    held = torch.exp(-torch.relu(dist - HOLD_RADIUS) / 0.02) > 0.5
    p = torch.full_like(hinge[:, 0], -1, dtype=torch.long)
    p[held & (hinge.max(-1).values < CLOSED)] = 0
    p[held & (hinge.min(-1).values > OPEN)] = 1
    return p


def count_half_flips(states):
    """states (T, N, S) -> (N,) completed half-flips."""
    last = torch.full(states.shape[1:2], -1, dtype=torch.long, device=states.device)
    n = torch.zeros(states.shape[1], device=states.device)
    for t in range(len(states)):
        ph = phase(states[t, :, KP], states[t, :, HG])
        n += ((ph >= 0) & (last >= 0) & (ph != last)).float()
        last = torch.where(ph >= 0, ph, last)
    return n


class RealEval:
    def __init__(self, refs, device, seed=0):
        from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv

        self.refs = refs
        self.N = N = len(refs)
        self.T = T = min(len(e["act"]) for e in refs)
        self.env = env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=device, seed=seed, episode_steps=T + 10))
        env.reward_fn = lambda s, a: torch.zeros(len(a), device=env.device)
        dev = env.device
        self.ref_S = torch.from_numpy(np.stack([e["state"][: T + 1] for e in refs], 1)).to(dev)  # (T+1, N, S)
        self.ref_A = torch.from_numpy(np.stack([e["act"][:T] for e in refs], 1)).to(dev)
        phys0 = torch.from_numpy(np.stack([e["phys0"] for e in refs])).float().to(dev)
        prev0 = torch.from_numpy(np.stack([e["prev_a"][0] for e in refs])).to(dev)
        nq = env.mj_model.nq
        self.q0, self.v0, self.c0 = phys0[:, :nq], phys0[:, nq:], env.action_to_ctrl(prev0)
        self.off = torch.tensor(OFFSETS, device=dev)
        self.ref_half = count_half_flips(self.ref_S[1:]).cpu().numpy()

    def state(self, obs):
        k = self.env.kq
        return torch.cat([obs[:, :71], self.env.qpos[:, k + 7 : k + 9], obs[:, 75:77]], -1)

    @torch.no_grad()
    def run(self, policy=None):
        env, N, T = self.env, self.N, self.T
        env.reset()
        obs = env.reset_to(torch.ones(N, dtype=torch.bool, device=env.device), self.q0, self.v0, self.c0)
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        dropped = torch.zeros_like(alive)
        S = torch.zeros(T + 1, N, S_DIM, device=env.device)
        A = torch.zeros(T, N, A_DIM, device=env.device)
        Alive = torch.zeros(T + 1, N, dtype=torch.bool, device=env.device)
        S[0], Alive[0] = self.state(obs), True
        for t in range(T):
            s = self.state(obs)
            if policy is None:
                act = self.ref_A[t]
            else:
                ridx = torch.clamp(t + self.off, max=T)
                act = policy(obs, s, self.ref_S[ridx].transpose(0, 1))
            obs, term, trunc, info = env.step(act)
            st = info["state"]
            s_next = torch.cat([info["final_obs"][:, :71], st["hinge"], info["final_obs"][:, 75:77]], -1)
            A[t] = act
            S[t + 1] = torch.where(alive[:, None], s_next, S[t])
            dropped |= term & alive
            alive &= ~(term | trunc)
            Alive[t + 1] = alive
        valid = Alive[1:]
        m = metrics(S[1:].transpose(0, 1), self.ref_S[1:].transpose(0, 1))  # (N, T) each
        vt = valid.transpose(0, 1).float()
        mean_alive = lambda x: float(((x * vt).sum() / vt.sum().clamp(min=1)))  # noqa: E731
        half = count_half_flips(torch.where(valid[..., None], S[1:], torch.zeros_like(S[1:]) + 9.0))
        res = {
            "half_flips": float(half.mean()),
            "ref_half_flips": float(self.ref_half.mean()),
            "half_flip_ratio": float(half.sum() / max(self.ref_half.sum(), 1)),
            "success": float(((half >= 2) & ~dropped).float().mean()),
            "dropped": float(dropped.float().mean()),
            "steps_alive": float(valid.float().sum(0).mean()),
            "knife_pos_err_mm": mean_alive(m["knife_pos_mm"]),
            "hinge_err_deg": mean_alive(m["hinge_deg"]),
            "knife_rot_err_deg": mean_alive(m["knife_rot_deg"]),
        }
        return res, {"S": S, "A": A, "alive": Alive, "dropped": dropped}


@torch.no_grad()
def wm_on_rollouts(wm, roll, H=32, n=4096, seed=0):
    """World-model open-loop error on windows of real rollouts (alive throughout), and on the last H steps before drops."""
    S, A, alive = roll["S"], roll["A"], roll["alive"]
    T, N = A.shape[:2]
    g = torch.Generator(device=S.device).manual_seed(seed)
    out = {}
    n_alive = alive.float().sum(0).long()
    life = n_alive - 1  # last state index reached while alive (for a dropped env, the drop state is index n_alive)
    okN = (life >= H).nonzero().squeeze(-1)
    if len(okN):
        e = okN[torch.randint(0, len(okN), (n,), device=S.device, generator=g)]
        t = (torch.rand(n, device=S.device, generator=g) * (life[e] - H + 1)).long()
        h = torch.arange(H, device=S.device)
        s0 = S[t, e]
        acts = A[t[:, None] + h, e[:, None]]
        y = S[t[:, None] + 1 + h, e[:, None]]
        pred = wm.rollout(s0, acts)
        m = metrics(pred, y)
        fast = y[..., HGV].abs().amax(dim=(1, 2)) > 10.0
        for name, mask in (("all", torch.ones_like(fast)), ("fast_hinge", fast)):
            for hh in (1, 8, 16, 32):
                out[f"{name}/h{hh}"] = {k: float(v[mask, hh - 1].median()) for k, v in m.items()}
                out[f"{name}/h{hh}"].update({k + "_p90": float(v[mask, hh - 1].quantile(0.9)) for k, v in m.items()})
    d = (roll["dropped"] & (n_alive >= H)).nonzero().squeeze(-1)
    if len(d):
        t = n_alive[d] - H
        h = torch.arange(H, device=S.device)
        pred = wm.rollout(S[t, d], A[t[:, None] + h, d[:, None]])
        y_end = S[n_alive[d], d]
        out["drops"] = {"n": int(len(d)),
                        "knife_beyond_15cm_true": float((y_end[:, KP].norm(dim=-1) > 0.15).float().mean()),
                        "knife_beyond_15cm_model": float((pred[:, -1, KP].norm(dim=-1) > 0.15).float().mean()),
                        "knife_pos_err_mm_at_drop": float(((pred[:, -1, KP] - y_end[:, KP]).norm(dim=-1) * 1000).median())}
    return out


@torch.no_grad()
def wm_on_dataset_drops(wm, eps, dev, H=32):
    """World-model open loop over the last H transitions of held-out episodes that end in a drop."""
    d = [e for e in eps if e["dropped"] and len(e["act"]) >= H]
    if not d:
        return {}
    s0 = torch.from_numpy(np.stack([e["state"][-H - 1] for e in d])).to(dev)
    acts = torch.from_numpy(np.stack([e["act"][-H:] for e in d])).to(dev)
    y_end = torch.from_numpy(np.stack([e["state"][-1] for e in d])).to(dev)
    pred = wm.rollout(s0, acts)
    far = lambda x: float((x[:, KP].norm(dim=-1) > 0.15).float().mean())  # noqa: E731
    return {"n": len(d), "knife_beyond_15cm_true": far(y_end), "knife_beyond_15cm_model": far(pred[:, -1]),
            "knife_pos_err_mm_at_drop": float(((pred[:, -1, KP] - y_end[:, KP]).norm(dim=-1) * 1000).median())}


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/balisong_c/buffer")
    p.add_argument("--wm", default="runs/wm_check/world_model.pt")
    p.add_argument("--out", default="runs/supermimic_flip")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--bc_steps", type=int, default=30000)
    p.add_argument("--bptt_steps", type=int, default=30000)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--bc_batch", type=int, default=2048)
    p.add_argument("--lr_bc", type=float, default=3e-4)
    p.add_argument("--lr_bptt", type=float, default=1e-4)
    p.add_argument("--w_bc", type=float, default=0.5)
    p.add_argument("--w_rate", type=float, default=0.05)
    p.add_argument("--eval_every", type=int, default=10000)
    p.add_argument("--max_refs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    log_f = open(out / "train.log", "w")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    t0 = time.time()
    train_files, val_files = split_files(a.data)
    train_eps, val_eps = load_chain(train_files, 20), load_chain(val_files, 20)
    refs = [e for e in val_eps if not e["dropped"] and len(e["act"]) >= 300][: a.max_refs]
    log(f"chain episodes: {len(train_eps)} train / {len(val_eps)} held-out ({len(refs)} clean held-out references) in {time.time() - t0:.0f}s")
    bank = Bank(train_eps, dev)

    ck = torch.load(a.wm, map_location=dev)
    wargs = ck["args"]
    zeros = {k: np.zeros(S_DIM, np.float32) for k in ("s_mu", "s_sd", "d_mu", "d_sd")}
    wm = WorldModel(zeros, wargs["width"], wargs["depth"]).to(dev)
    wm.load_state_dict(ck["model"])
    wm.eval().requires_grad_(False)

    # input normalisation from data
    b = bank.sample(8192, 1, gen)
    x = torch.cat([obs_from_state(b["s"][:, 0], b["prev_a"]), ref_features(b["s"][:, 0], b["ref"][:, 0])], -1)
    policy = Policy(x.mean(0), x.std(0) + 1e-3).to(dev)

    ev = RealEval(refs, a.device, seed=a.seed)
    results = {}

    def evaluate(name, pol):
        res, roll = ev.run(pol)
        results[name] = res
        log(f"[eval] {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in res.items()))
        return roll

    evaluate("replay", None)

    # ---- behaviour cloning
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr_bc, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.bc_steps, eta_min=a.lr_bc * 0.1)
    t0 = time.time()
    for it in range(1, a.bc_steps + 1):
        b = bank.sample(a.bc_batch, 1, gen)
        s = b["s"][:, 0]
        act = policy(obs_from_state(s, b["prev_a"]), s, b["ref"][:, 0])
        loss = ((act - b["act"][:, 0]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 2000 == 0:
            log(f"bc it {it} mse {loss.item():.4f} ({(time.time() - t0) / it * 1000:.1f} ms/it)")
    torch.save(policy.state_dict(), out / "bc.pt")
    policy.eval()
    evaluate("bc", policy)

    # ---- BPTT through the world model
    bc_policy = copy.deepcopy(policy)
    policy.train()
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr_bptt, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.bptt_steps, eta_min=a.lr_bptt * 0.1)
    H = a.horizon
    t0 = time.time()
    for it in range(1, a.bptt_steps + 1):
        b = bank.sample(a.batch, H, gen)
        s, prev_a = b["s"][:, 0], b["prev_a"]
        l_track = l_bc = l_rate = 0.0
        e_pos = e_hinge = 0.0
        for h in range(H):
            act = policy(obs_from_state(s, prev_a), s, b["ref"][:, h])
            s = wm.step(s, act)
            r = b["s"][:, h + 1]
            l_track = l_track + track_loss(s, r).mean()
            l_bc = l_bc + ((act - b["act"][:, h]) ** 2).mean()
            l_rate = l_rate + ((act - prev_a) ** 2).mean()
            prev_a = act
            with torch.no_grad():
                e_pos = e_pos + (s[:, KP] - r[:, KP]).norm(dim=-1).mean() * 1000 / H
                e_hinge = e_hinge + torch.rad2deg((s[:, HG] - r[:, HG]).abs().max(-1).values).mean() / H
        loss = (l_track + a.w_bc * l_bc + a.w_rate * l_rate) / H
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0:
            log(f"bptt it {it} loss {loss.item():.3f} track {l_track.item() / H:.3f} bc {l_bc.item() / H:.4f} "
                f"imagined knife {e_pos.item():.1f} mm hinge {e_hinge.item():.1f} deg | grad {gn.item():.2f} "
                f"({(time.time() - t0) / it * 1000:.0f} ms/it)")
        if it % a.eval_every == 0 or it == a.bptt_steps:
            torch.save(policy.state_dict(), out / f"bptt_{it}.pt")
            policy.eval()
            roll = evaluate(f"bptt_{it}", policy)
            policy.train()
    policy.eval()

    # imagined tracking of bc vs bptt on held-out references (what the world model believes)
    log("world model on the bptt policy's own real rollouts:")
    results["wm_on_bptt_rollouts"] = wm_on_rollouts(wm, roll)
    for k, v in results["wm_on_bptt_rollouts"].items():
        log(f"  {k}: " + ", ".join(f"{kk} {vv:.2f}" for kk, vv in v.items()))
    _, roll_bc = ev.run(bc_policy)
    results["wm_on_bc_rollouts"] = wm_on_rollouts(wm, roll_bc)
    results["wm_on_dataset_drops"] = wm_on_dataset_drops(wm, val_eps, dev)
    log(f"world model on held-out dataset drops: {results['wm_on_dataset_drops']}")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    log("done")


if __name__ == "__main__":
    main()
