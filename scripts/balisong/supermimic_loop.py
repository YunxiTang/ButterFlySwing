"""Closed-loop version of scripts/balisong/supermimic_flip.py: the world model and the reference-tracking flip
policy are refined in turns on the policy's own real-sim rollouts.

Each round:
    1. collect   run the policy (+ exploration noise) in the real MJWarp sim from random points of the training
                 references, keeping drops; score the world model on this fresh data before training on it
    2. model     fine-tune the world model, half dataset windows and half windows of all rollouts so far
    3. policy    BPTT through the world model; half the imagined rollouts start in dataset states (with a bc term),
                 half in states the policy itself reached. Noise on the policy's state input
    4. evaluate  noise-free, real sim, held-out references (same ones as supermimic_flip)

Starts from the world model fitted on dataset C and a policy cloned with noise on its state input. The noise-free
clone (supermimic_flip/bc.pt) reads the recorded action off the future hand joints and ignores the knife, i.e. it
replays open loop; noise on the joints takes that shortcut away.

    PYTHONPATH=. .venv/bin/python -m scripts.balisong.supermimic_loop --device cuda:1 --out runs/supermimic_loop
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scripts.balisong.supermimic_flip import (F_DIM, OBS_DIM, OFFSETS, Bank, Policy, RealEval, load_chain, obs_from_state, ref_features,
                                              split_files, track_loss, wm_on_dataset_drops)
from scripts.balisong.wm_knife_check import HG, HGV, KP, KR, A_DIM, S_DIM, WorldModel, episode_state, metrics

# sd of the noise on the policy's state input: joints, joint velocities, knife pos / rot6d / linvel / angvel, hinge, hinge vel
NOISE = [0.01] * 28 + [0.2] * 28 + [0.002] * 3 + [0.03] * 6 + [0.03] * 3 + [0.5] * 3 + [0.05] * 2 + [0.5] * 2


class RefBank(Bank):
    """Bank that also keeps the full physics state of every reference step, to start the sim anywhere."""

    def __init__(self, eps, dev, cut_drop=50):
        super().__init__(eps, dev, cut_drop)
        ph = []
        for e in eps:
            L = len(e["act"]) - (cut_drop if e["dropped"] else 0)
            if L >= 20:
                ph.append(e["phys"][: L + 1])
        self.phys = torch.from_numpy(np.concatenate(ph)).to(dev)
        assert len(self.phys) == len(self.S)


def load_chain_phys(files, min_len):
    eps = []
    for p in files:
        if "chain" not in Path(p).name:
            continue
        d = np.load(p)
        o, a, ph, disc = d["observation"], d["action"], d["physics"], d["discount"]
        if len(a) - 1 < min_len:
            continue
        eps.append({"state": episode_state(o, ph), "prev_a": o[:, 77:105].astype(np.float32), "act": a[1:].astype(np.float32),
                    "phys": ph.astype(np.float32), "dropped": float(disc[-1, 0]) == 0.0})
    return eps


# ------------------------------------------------------------------------------------------------ real rollouts
class Collector:
    def __init__(self, bank, n_envs, device, seed):
        from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv

        self.bank, self.N = bank, n_envs
        self.env = BalisongWarpEnv(BalisongEnvConfig(num_envs=n_envs, device=device, seed=seed, episode_steps=10**9))
        self.off = torch.tensor(OFFSETS, device=self.env.device)
        self.gen = torch.Generator(device=self.env.device).manual_seed(seed)

    def _restart(self, mask):
        """Put the masked worlds at random points of random references."""
        b, env, n = self.bank, self.env, int(mask.sum())
        e = torch.multinomial(b.lens.float(), n, replacement=True, generator=self.gen)
        t = (torch.rand(n, device=env.device, generator=self.gen) * (b.lens[e] - 16).clamp(min=1)).long()
        i, nq = b.starts[e] + t, env.mj_model.nq
        self.ref[mask], self.last[mask] = i, b.starts[e] + b.lens[e]
        return env.reset_to(mask, b.phys[i, :nq], b.phys[i, nq:], env.action_to_ctrl(b.P[i]))

    def state(self, obs):
        k = self.env.kq
        return torch.cat([obs[:, :71], self.env.qpos[:, k + 7 : k + 9], obs[:, 75:77]], -1)

    @torch.no_grad()
    def collect(self, policy, T, noise):
        env, b, N, dev = self.env, self.bank, self.N, self.env.device
        self.ref = torch.zeros(N, dtype=torch.long, device=dev)
        self.last = torch.zeros(N, dtype=torch.long, device=dev)
        env.reset()
        obs = self._restart(torch.ones(N, dtype=torch.bool, device=dev))
        # exploration noise differs per world, a quarter of them have none
        sd = noise * torch.rand(N, 1, device=dev, generator=self.gen) * (torch.rand(N, 1, device=dev, generator=self.gen) > 0.25)
        S, SN = torch.zeros(T, N, S_DIM, device=dev), torch.zeros(T, N, S_DIM, device=dev)
        P, A = torch.zeros(T, N, A_DIM, device=dev), torch.zeros(T, N, A_DIM, device=dev)
        R, Last = torch.zeros(T, N, dtype=torch.long, device=dev), torch.zeros(T, N, dtype=torch.long, device=dev)
        end = torch.zeros(T, N, dtype=torch.bool, device=dev)
        bad, drop = torch.zeros_like(end), torch.zeros_like(end)
        for t in range(T):
            s = self.state(obs)
            ref = b.S[torch.minimum(self.ref[:, None] + self.off, self.last[:, None])]
            act = policy(obs, s, ref)
            act = (act + sd * torch.randn(act.shape, device=dev, generator=self.gen)).clamp(-1, 1)
            S[t], P[t], A[t], R[t], Last[t] = s, obs[:, 77:105], act, self.ref, self.last
            obs, term, trunc, info = env.step(act)
            f = info["final_obs"]
            sn = torch.cat([f[:, :71], info["final_physics"][:, 35:37], f[:, 75:77]], -1)
            bad[t] = info["unstable"] | ~torch.isfinite(sn).all(-1)
            drop[t] = info["dropped"] & ~bad[t]
            SN[t] = torch.nan_to_num(sn)
            self.ref += 1
            r = b.S[torch.minimum(self.ref, self.last)]
            off_track = ((sn[:, KP] - r[:, KP]).norm(dim=-1) > 0.05) | ((sn[:, HG] - r[:, HG]).abs().amax(-1) > 2.1)
            # off-track worlds go on for ~25 steps on average: some drops are wanted, hours of aimless waving are not
            give_up = off_track & (torch.rand(N, device=dev, generator=self.gen) < 0.04)
            end[t] = term | trunc | bad[t] | give_up | (self.ref >= self.last)
            if end[t].any():
                obs = self._restart(end[t])
        # rem[t]: transitions from t on (inclusive) that stay inside the segment and are usable
        rem = torch.zeros(T + 1, N, dtype=torch.long, device=dev)
        for t in reversed(range(T)):
            rem[t] = torch.where(bad[t], 0, torch.where(end[t], 1, 1 + rem[t + 1]))
        r = b.S[torch.minimum(R, Last)]
        # states to start imagined rollouts from: not yet hopelessly far from the reference, enough reference left
        start_ok = ((S[..., KP] - r[..., KP]).norm(dim=-1) < 0.04) & ((S[..., HG] - r[..., HG]).abs().amax(-1) < 1.5) \
            & (Last - R > 16) & (rem[:T] > 0)
        flat = lambda x: x.transpose(0, 1).flatten(0, 1).cpu()  # noqa: E731  (N, T) order: a segment is contiguous
        data = {"S": flat(S), "SN": flat(SN), "P": flat(P), "A": flat(A), "R": flat(R), "Last": flat(Last),
                "rem": flat(rem[:T]), "ok": flat(start_ok), "drop": flat(drop)}
        n_end = float(end.sum())
        stats = {"transitions": T * N, "segments": n_end, "drop_frac": float(drop.sum()) / max(n_end, 1),
                 "mean_segment": T * N / max(n_end, 1), "unstable": int(bad.sum()), "start_ok_frac": float(start_ok.float().mean())}
        return data, stats


class Replay:
    """All rollouts so far on the GPU, the oldest round is dropped when there are too many."""

    def __init__(self, dev, max_rounds, H):
        self.dev, self.max_rounds, self.H, self.rounds = dev, max_rounds, H, []

    def add(self, data):
        self.rounds.append({k: v.to(self.dev) for k, v in data.items()})
        self.rounds = self.rounds[-self.max_rounds :]
        self.d = {k: torch.cat([r[k] for r in self.rounds]) for k in data}
        self.win = (self.d["rem"] >= self.H).nonzero().squeeze(-1)  # starts of usable H-step windows
        self.starts = self.d["ok"].nonzero().squeeze(-1)
        n_new = len(self.rounds[-1]["ok"])
        self.new_starts = self.starts[self.starts >= len(self.d["ok"]) - n_new]

    def windows(self, B, gen):
        i = self.win[torch.randint(0, len(self.win), (B,), device=self.dev, generator=gen)]
        w = i[:, None] + torch.arange(self.H, device=self.dev)
        return self.d["S"][i], self.d["A"][w], self.d["SN"][w]

    def policy_starts(self, B, H, bank, gen):
        """Half from the newest round, half from all rounds."""
        k = B // 2
        pick = lambda s, n: s[torch.randint(0, len(s), (n,), device=self.dev, generator=gen)]  # noqa: E731
        i = torch.cat([pick(self.new_starts, k), pick(self.starts, B - k)])
        h = torch.arange(H + 1, device=self.dev)
        idx = torch.minimum(self.d["R"][i][:, None] + h, self.d["Last"][i][:, None])  # reference states t .. t+H
        ref = torch.minimum(idx[:, :H, None] + bank.off, self.d["Last"][i][:, None, None])
        return self.d["S"][i], self.d["P"][i], bank.S[idx], bank.S[ref]


@torch.no_grad()
def score_model(wm, d, dev, gen, n=4096, H=32):
    """Open-loop world-model error on one round's rollouts, and whether it sees that round's drops coming."""
    d = {k: d[k].to(dev) for k in ("S", "SN", "A", "rem", "drop")}
    out = {}
    idx = (d["rem"] >= H).nonzero().squeeze(-1)
    if len(idx):
        i = idx[torch.randint(0, len(idx), (n,), device=dev, generator=gen)]
        w = i[:, None] + torch.arange(H, device=dev)
        y = d["SN"][w]
        m = metrics(wm.rollout(d["S"][i], d["A"][w]), y)
        fast = y[..., HGV].abs().amax(dim=(1, 2)) > 10.0
        for name, mask in (("all", torch.ones_like(fast)), ("fast", fast)):
            for hh in (16, 32):
                for k in ("knife_pos_mm", "hinge_deg"):
                    out[f"{name}_h{hh}_{k}"] = float(m[k][mask, hh - 1].median())
    # windows of 16 and 32 steps that end in a drop
    e = d["drop"].nonzero().squeeze(-1)
    for hh in (16, 32):
        s = e - hh + 1
        s = s[s >= 0]
        s = s[d["rem"][s] == hh][:4096]  # same segment, all the way to the drop
        if len(s):
            w = s[:, None] + torch.arange(hh, device=dev)
            far = lambda x: float((x[:, KP].norm(dim=-1) > 0.15).float().mean())  # noqa: E731
            out[f"drops_h{hh}_n"] = len(s)
            out[f"drops_h{hh}_true_far"] = far(d["SN"][w[:, -1]])
            out[f"drops_h{hh}_model_far"] = far(wm.rollout(d["S"][s], d["A"][w])[:, -1])
    return out


def clone_with_noise(bank, noise_sd, steps, gen, log, batch=2048, lr=3e-4):
    def inputs(b, noise):
        s = b["s"][:, 0]
        s = s + noise * noise_sd * torch.randn_like(s)
        return obs_from_state(s, b["prev_a"]), s, b["ref"][:, 0]

    o, s, ref = inputs(bank.sample(8192, 1, gen), 1.0)
    x = torch.cat([o, ref_features(s, ref)], -1)
    policy = Policy(x.mean(0), x.std(0) + 1e-3).to(bank.dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)
    for it in range(1, steps + 1):
        b = bank.sample(batch, 1, gen)
        loss = ((policy(*inputs(b, 1.0)) - b["act"][:, 0]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % max(steps // 5, 1) == 0:
            log(f"clone it {it} mse {loss.item():.4f}")
    return policy.eval()


@torch.no_grad()
def sensitivity(policy, bank, gen):
    """How much the action moves when only the hand, or only the knife, part of the state input is perturbed."""
    b = bank.sample(8192, 1, gen)
    s, sd = b["s"][:, 0], torch.tensor(NOISE, device=bank.dev)
    f = lambda x: policy(obs_from_state(x, b["prev_a"]), x, b["ref"][:, 0])  # noqa: E731
    out = {}
    for name, sl in (("hand", slice(0, 56)), ("knife", slice(56, 75))):
        m = torch.zeros_like(sd)
        m[sl] = 1
        out[name] = float(((f(s + m * sd * torch.randn_like(s)) - f(s)) ** 2).mean())
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/balisong_c/buffer")
    p.add_argument("--wm", default="runs/wm_check/world_model.pt")
    p.add_argument("--policy", default="", help="start from this policy instead of cloning one with input noise")
    p.add_argument("--bc_steps", type=int, default=30000)
    p.add_argument("--noise", type=float, default=1.0, help="scale of the policy's state-input noise")
    p.add_argument("--out", default="runs/supermimic_loop")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--collect_steps", type=int, default=300)
    p.add_argument("--explore", type=float, default=0.1)
    p.add_argument("--wm_steps", type=int, default=4000)
    p.add_argument("--wm_batch", type=int, default=512)
    p.add_argument("--lr_wm", type=float, default=1e-4)
    p.add_argument("--pi_steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--lr_pi", type=float, default=1e-4)
    p.add_argument("--w_bc", type=float, default=0.5)
    p.add_argument("--w_rate", type=float, default=0.05)
    p.add_argument("--max_rounds_kept", type=int, default=12)
    p.add_argument("--max_refs", type=int, default=1024)
    p.add_argument("--max_files", type=int, default=0)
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

    fmt = lambda d: ", ".join(f"{k} {v:.3g}" for k, v in d.items())  # noqa: E731
    train_files, val_files = split_files(a.data)
    if a.max_files:
        train_files = train_files[: a.max_files]
    val_eps = load_chain(val_files, 20)
    refs = [e for e in val_eps if not e["dropped"] and len(e["act"]) >= 300][: a.max_refs]
    train_eps = load_chain_phys(train_files, 20)
    bank = RefBank(train_eps, dev)  # references: cut before drops
    full = Bank(train_eps, dev, cut_drop=0)  # world-model data: drops included
    log(f"{len(train_eps)} training references, {len(refs)} held-out")
    del train_eps

    ck = torch.load(a.wm, map_location=dev)
    zeros = {k: np.zeros(S_DIM, np.float32) for k in ("s_mu", "s_sd", "d_mu", "d_sd")}
    wm = WorldModel(zeros, ck["args"]["width"], ck["args"]["depth"]).to(dev)
    wm.load_state_dict(ck["model"])
    in_dim = OBS_DIM + F_DIM * len(OFFSETS)
    noise_sd = a.noise * torch.tensor(NOISE, device=dev)
    if a.policy:
        policy = Policy(torch.zeros(in_dim), torch.ones(in_dim)).to(dev)
        policy.load_state_dict(torch.load(a.policy, map_location=dev))
    else:
        policy = clone_with_noise(bank, noise_sd, a.bc_steps, gen, log)
        torch.save(policy.state_dict(), out / "policy_0.pt")
    log(f"action change (mse) under input noise: {fmt(sensitivity(policy, bank, gen))}")

    ev = RealEval(refs, a.device, seed=a.seed)
    col = Collector(bank, a.envs, a.device, a.seed + 1)
    replay = Replay(dev, a.max_rounds_kept, a.horizon)
    history = []
    opt_wm = torch.optim.AdamW(wm.parameters(), lr=a.lr_wm, weight_decay=1e-5)
    opt_pi = torch.optim.AdamW(policy.parameters(), lr=a.lr_pi, weight_decay=1e-5)

    res, _ = ev.run(policy)
    history.append({"round": 0, "eval": res})
    log(f"[eval] round 0 (start policy): {fmt(res)}")

    for rnd in range(1, a.rounds + 1):
        rec, t0 = {"round": rnd}, time.time()
        # ---- 1. collect
        policy.eval()
        data, rec["collect"] = col.collect(policy, a.collect_steps, a.explore)
        rec["model_before"] = score_model(wm, data, dev, gen)
        replay.add(data)
        t1 = time.time()
        log(f"round {rnd} collect: {fmt(rec['collect'])} ({t1 - t0:.0f}s)")
        log(f"  model on fresh rollouts, before fitting: {fmt(rec['model_before'])}")

        # ---- 2. world model
        wm.train().requires_grad_(True)
        k, tot = a.wm_batch // 2, 0.0
        for opt, lr in ((opt_pi, a.lr_pi), (opt_wm, a.lr_wm)):  # decay over the rounds
            opt.param_groups[0]["lr"] = lr * (1 - 0.8 * (rnd - 1) / max(a.rounds - 1, 1))
        for it in range(1, a.wm_steps + 1):
            b = full.sample(a.wm_batch - k, a.horizon, gen)
            s0, acts, y = replay.windows(k, gen)
            s0, acts, y = torch.cat([b["s"][:, 0], s0]), torch.cat([b["act"], acts]), torch.cat([b["s"][:, 1:], y])
            # huber: states around a drop have huge velocities, which must not dominate the fit
            loss = nn.functional.smooth_l1_loss(wm.rollout(s0, acts) / wm.s_sd, y / wm.s_sd)
            opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt_wm.step()
            tot += loss.detach()
        wm.eval().requires_grad_(False)
        rec["model_after"] = score_model(wm, data, dev, gen)
        rec["model_dataset_drops"] = wm_on_dataset_drops(wm, val_eps, dev)
        t2 = time.time()
        log(f"  model after fitting (same rollouts, now seen), loss {float(tot) / a.wm_steps:.4f}: {fmt(rec['model_after'])} ({t2 - t1:.0f}s)")

        # ---- 3. policy
        policy.train()
        H, k = a.horizon, a.batch // 2
        acc = torch.zeros(4, device=dev)
        for it in range(1, a.pi_steps + 1):
            b = bank.sample(a.batch - k, H, gen)
            s_r, p_r, tgt_r, ref_r = replay.policy_starts(k, H, bank, gen)
            s, prev_a = torch.cat([b["s"][:, 0], s_r]), torch.cat([b["prev_a"], p_r])
            tgt, ref = torch.cat([b["s"], tgt_r]), torch.cat([b["ref"], ref_r])
            n_d = a.batch - k
            l_track = l_bc = l_rate = 0.0
            for h in range(H):
                s_in = s + noise_sd * torch.randn_like(s)
                act = policy(obs_from_state(s_in, prev_a), s_in, ref[:, h])
                s = wm.step(s, act)
                l_track = l_track + track_loss(s, tgt[:, h + 1]).mean()
                l_bc = l_bc + ((act[:n_d] - b["act"][:, h]) ** 2).mean()
                l_rate = l_rate + ((act - prev_a) ** 2).mean()
                prev_a = act
            loss = (l_track + a.w_bc * l_bc + a.w_rate * l_rate) / H
            opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            if torch.isfinite(gn):
                opt_pi.step()
            with torch.no_grad():
                e = (s[:, KP] - tgt[:, H, KP]).norm(dim=-1) * 1000
                acc += torch.stack([l_track.detach() / H, l_bc.detach() / H, e[:n_d].mean(), e[n_d:].mean()])
        acc = (acc / a.pi_steps).tolist()
        rec["policy"] = dict(zip(("track", "bc", "imagined_end_mm_dataset_starts", "imagined_end_mm_own_starts"), acc))
        t3 = time.time()
        log(f"  policy: {fmt(rec['policy'])} ({t3 - t2:.0f}s)")

        # ---- 4. evaluate
        policy.eval()
        rec["eval"], _ = ev.run(policy)
        history.append(rec)
        rec["sensitivity"] = sensitivity(policy, bank, gen)
        log(f"  action change (mse) under input noise: {fmt(rec['sensitivity'])}")
        log(f"[eval] round {rnd}: {fmt(rec['eval'])} ({time.time() - t3:.0f}s)")
        torch.save(policy.state_dict(), out / f"policy_{rnd}.pt")
        torch.save({"model": wm.state_dict(), "args": ck["args"]}, out / "world_model.pt")
        (out / "results.json").write_text(json.dumps({"args": vars(a), "rounds": history}, indent=1))
    log("done")


if __name__ == "__main__":
    main()
