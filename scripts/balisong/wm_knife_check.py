"""Go / no-go check for SuperMimic-style training on balisong: can one learned dynamics model predict the knife?

SuperMimic (arXiv 2610.28480) trains a tracking policy by backpropagating through short (16-32 step) rollouts
of a learned world model. That only helps if the model predicts the state over that horizon, so this script
fits such a model on dataset C and measures open-loop rollout error on held-out episodes.

State (palm frame, what the policy sees, no prev_action): hand_qpos 28 | hand_qvel 28 | knife_pos 3 |
knife_rot6d 6 | knife_linvel 3 | knife_angvel 3 | hinge angle 2 (from physics) | hinge_vel 2   = 75
Model: residual MLP, input (normalised state, action), output normalised state delta; rot6d is
re-orthonormalised after each step. Trained with a multi-step (H_train) rollout loss, as SuperMimic does.

Reported at horizons 1/4/8/16/32 (10 ms per step), split into all windows / windows where a hinge swings fast,
next to two baselines (state held still; constant velocity):
    knife position error (mm), knife orientation error (deg), hinge angle error (deg), hand joint error (deg)
plus how often a drop within the window (knife leaves the palm) is predicted.

    PYTHONPATH=. python -m scripts.balisong.wm_knife_check --data datasets/balisong_c/buffer --out runs/wm_check
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DT = 0.01
# state slices
HQ, HV, KP, KR, KL, KA, HG, HGV = (slice(0, 28), slice(28, 56), slice(56, 59), slice(59, 65), slice(65, 68),
                                   slice(68, 71), slice(71, 73), slice(73, 75))
S_DIM, A_DIM = 75, 28


def episode_state(obs: np.ndarray, phys: np.ndarray) -> np.ndarray:
    hinge = phys[:, 35:37]
    return np.concatenate([obs[:, :71], hinge, obs[:, 75:77]], -1).astype(np.float32)


def load(paths, min_len):
    eps = []
    for p in paths:
        d = np.load(p)
        o, a, ph, disc = d["observation"], d["action"], d["physics"], d["discount"]
        if len(o) < min_len + 1:
            continue
        # transition t: state[t], action[t+1] -> state[t+1]
        eps.append((episode_state(o, ph), a[1:].astype(np.float32), float(disc[-1, 0]) == 0.0))
    return eps


def gram_schmidt(r6: torch.Tensor) -> torch.Tensor:
    a, b = r6[..., :3], r6[..., 3:]
    a = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    b = b - (a * b).sum(-1, keepdim=True) * a
    b = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat([a, b], -1)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))

    def forward(self, x):
        return x + self.net(x)


class WorldModel(nn.Module):
    def __init__(self, stats, width=1024, depth=4):
        super().__init__()
        for k, v in stats.items():
            self.register_buffer(k, torch.as_tensor(v))
        self.inp = nn.Linear(S_DIM + A_DIM, width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, S_DIM))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def step(self, s, a):
        x = torch.cat([(s - self.s_mu) / self.s_sd, a], -1)
        d = self.out(self.blocks(self.inp(x))) * self.d_sd + self.d_mu
        s2 = s + d
        return torch.cat([s2[..., :59], gram_schmidt(s2[..., KR]), s2[..., 65:]], -1)

    def rollout(self, s0, acts):  # acts (B, H, A) -> states (B, H, S)
        out, s = [], s0
        for h in range(acts.shape[1]):
            s = self.step(s, acts[:, h])
            out.append(s)
        return torch.stack(out, 1)


def windows(eps, H, n, rng):
    """n random windows of H transitions: s0 (n,S), acts (n,H,A), target (n,H,S), drop flag (n,)."""
    lens = np.array([len(e[1]) for e in eps])
    ok = np.nonzero(lens >= H)[0]
    w = lens[ok] - H + 1
    pick = rng.choice(ok, size=n, p=w / w.sum())
    S0, A, Y, D = [], [], [], []
    for i in pick:
        s, a, term = eps[i]
        t = rng.integers(0, len(a) - H + 1)
        S0.append(s[t])
        A.append(a[t:t + H])
        Y.append(s[t + 1:t + H + 1])
        D.append(term and t + H == len(a))
    return (torch.from_numpy(np.stack(S0)), torch.from_numpy(np.stack(A)), torch.from_numpy(np.stack(Y)),
            torch.from_numpy(np.array(D)))


def rot_err_deg(r6a, r6b):
    def mat(r6):
        a, b = gram_schmidt(r6)[..., :3], gram_schmidt(r6)[..., 3:]
        return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)
    Ra, Rb = mat(r6a), mat(r6b)
    tr = (Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.rad2deg(torch.acos(((tr - 1) / 2).clamp(-1, 1)))


def metrics(pred, y):
    """pred/y (B,H,S) -> dict of (B,H) error tensors."""
    return {
        "knife_pos_mm": (pred[..., KP] - y[..., KP]).norm(dim=-1) * 1000,
        "knife_rot_deg": rot_err_deg(pred[..., KR], y[..., KR]),
        "hinge_deg": torch.rad2deg((pred[..., HG] - y[..., HG]).abs().max(-1).values),
        "hand_deg": torch.rad2deg((pred[..., 6:28] - y[..., 6:28]).abs().mean(-1)),
    }


def baseline(s0, H, kind):
    s = s0[:, None].repeat(1, H, 1)
    if kind == "const_vel":
        k = torch.arange(1, H + 1, dtype=s0.dtype)[None, :, None] * DT
        s[..., HQ] = s[..., HQ] + k * s0[:, None, HV]
        s[..., KP] = s[..., KP] + k * s0[:, None, KL]
        s[..., HG] = s[..., HG] + k * s0[:, None, HGV]
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/balisong_c/buffer")
    p.add_argument("--out", default="runs/wm_check")
    p.add_argument("--max_files", type=int, default=0)
    p.add_argument("--h_train", type=int, default=16)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--eval_n", type=int, default=8192)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    files = sorted(glob.glob(f"{a.data}/*.npz"))
    random.Random(a.seed).shuffle(files)
    if a.max_files:
        files = files[: a.max_files]
    n_val = max(50, len(files) // 20)
    t0 = time.time()
    val, train = load(files[:n_val], 33), load(files[n_val:], 17)
    print(f"loaded {len(train)} train / {len(val)} val episodes in {time.time() - t0:.0f}s", flush=True)

    S = np.concatenate([e[0][:-1] for e in train])
    D = np.concatenate([e[0][1:] - e[0][:-1] for e in train])
    stats = {"s_mu": S.mean(0), "s_sd": S.std(0) + 1e-3, "d_mu": D.mean(0), "d_sd": D.std(0) + 1e-5}
    del S, D
    model = WorldModel(stats, a.width, a.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    sd = model.s_sd

    log = open(out / "train.log", "w")
    t0 = time.time()
    for it in range(1, a.steps + 1):
        # curriculum: 1-step for the first 10%, then the full multi-step horizon
        H = 1 if it < a.steps // 10 else a.h_train
        s0, acts, y, _ = windows(train, H, a.batch, rng)
        s0, acts, y = s0.to(dev), acts.to(dev), y.to(dev)
        pred = model.rollout(s0, acts)
        loss = (((pred - y) / sd) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 1000 == 0:
            msg = f"it {it} H {H} loss {loss.item():.4f} ({(time.time() - t0) / it * 1000:.0f} ms/it)"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    torch.save({"model": model.state_dict(), "args": vars(a)}, out / "world_model.pt")

    # ---------------------------------------------------------------- evaluation on held-out episodes
    model.eval()
    erng = np.random.default_rng(123)
    s0, acts, y, drop = windows(val, 32, a.eval_n, erng)
    with torch.no_grad():
        preds = []
        for i in range(0, len(s0), 1024):
            preds.append(model.rollout(s0[i:i + 1024].to(dev), acts[i:i + 1024].to(dev)).cpu())
        pred = torch.cat(preds)
    fast = (y[..., HGV].abs().amax(dim=(1, 2)) > 10.0)  # a hinge swings > 10 rad/s somewhere in the window
    res = {"n_windows": int(len(s0)), "frac_fast": float(fast.float().mean()), "n_drop_windows": int(drop.sum())}
    sources = {"model": pred, "hold": baseline(s0, 32, "hold"), "const_vel": baseline(s0, 32, "const_vel")}
    lines = []
    for name, pr in sources.items():
        m = metrics(pr, y)
        for subset, mask in (("all", torch.ones_like(fast)), ("fast_hinge", fast)):
            for h in (1, 4, 8, 16, 32):
                row = {k: float(v[mask, h - 1].median()) for k, v in m.items()}
                row90 = {k + "_p90": float(v[mask, h - 1].quantile(0.9)) for k, v in m.items()}
                res[f"{name}/{subset}/h{h}"] = {**row, **row90}
                lines.append(f"{name:9s} {subset:10s} h={h:2d}  " + "  ".join(f"{k} {row[k]:7.2f} (p90 {row90[k + '_p90']:7.2f})" for k in row))
    # drops: does the model put the knife out of the palm (> 0.25 m or below the drop plane) by the window end?
    if drop.any():
        far_pred = (pred[drop, -1, KP].norm(dim=-1) > 0.15).float().mean()
        far_true = (y[drop, -1, KP].norm(dim=-1) > 0.15).float().mean()
        res["drop_windows_knife_beyond_15cm"] = {"model": float(far_pred), "true": float(far_true)}
        lines.append(f"drop windows: knife > 15 cm from palm at window end: model {far_pred:.2f}, true {far_true:.2f}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (out / "results.txt").write_text(txt + "\n")
    (out / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
