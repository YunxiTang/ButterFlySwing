"""PPO on random trick sequences for the commanded policy of distill_commanded.py.

The distilled policy copies its experts, including where they fail: a trick right after one that turned the knife the
other way. Here it practises whole sequences, and
  * the reward is the same for every trick and paid once: progress of the commanded trick (undone progress is charged
    back), a bonus when it is completed, a penalty for a drop, a timeout or finishing it turned the wrong way. Nothing
    is paid per step for a pose, which earlier experts farmed by holding the knife still
  * a completed trick does not end the episode, so a grip that suits the next trick is worth something
  * pairs of tricks that fail more often are commanded more often (weights updated from the running success rates)
  * on pairs where the experts do well, a decaying term keeps the policy near them
The critic also sees the time since the command, which the policy does not.

    MUJOCO_GL=egl python -m scripts.balisong.ppo_commanded --init_from runs/commanded/dagger1/checkpoint_latest.pt \
        --run_dir runs/commanded/ppo1
"""

import csv
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Literal

import torch
import tyro

from metamotivo.envs.balisong.warp_env import N_HAND
from scripts.balisong.distill_commanded import COMMANDED_DIM, commanded_obs, evaluate
from scripts.balisong.train_ppo import ActorCritic, PPOConfig, mlp
from scripts.balisong.trick_sequences import EXPERTS, REST, TRICKS, Score, Teachers, TrickSequences, show


@dataclasses.dataclass
class Args:
    init_from: str = "runs/commanded/dagger1/checkpoint_latest.pt"
    run_dir: str = "runs/commanded/ppo1"
    num_envs: int = 16384
    total_steps: int = 1_000_000_000
    horizon: int = 32
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-4  # adapted to target_kl, between the two below
    lr_min: float = 1e-5
    lr_max: float = 5e-4
    critic_lr: float = 5e-4
    target_kl: float = 0.016
    init_std: float = 0.3
    critic_iters: int = 25  # only the critic learns at first
    done_bonus: float = 10.0
    drop_penalty: float = 10.0
    fail_penalty: float = 5.0  # timeout, or finished turned the wrong way
    step_cost: float = 0.02
    cut_penalty: float = 0.2
    action_rate_penalty: float = 0.02
    wrist_penalty: float = 0.0  # * how far the hand's base moves beyond what an arm can do (rewards.wrist_excess)
    wrist_ramp: float = 0.25  # it grows to its full size over this share of the run
    reward_scale: float = 0.1
    restart_share: float = 0.0  # share of worlds put back at rest after every rollout; a good policy hardly ever fails,
    # so without this it stops practising the start from rest
    caught: str | None = None  # grips after a catch out of the chaplin (chaplin_exit.py): starts of some of these worlds
    caught_share: float = 0.6
    # for the comparison in handover_test.py. sequences: as above. The others start every trick in a recorded grip (`grips`) and end the
    # episode with it. previous: grips left by every trick that it can follow; single: only the trick's standard start
    practice: Literal["sequences", "previous", "single"] = "sequences"
    grips: str = "runs/handover/grips_train.pt"
    teacher_coef: float = 1.0  # squared distance to the expert's action, falls to 0 over `teacher_decay` of the run
    teacher_decay: float = 0.5
    good_pair: float = 0.85  # pairs on which the experts succeed at least this often are kept near them
    log_every: int = 10
    eval_every: int = 200
    eval_steps: int = 600
    device: str = "cuda:0"
    seed: int = 1


# success of the experts per (previous trick, trick), from trick_sequences.py; row order as in TRICKS, then rest
EXPERT_SUCCESS = {(0, 1): 0.919, (0, 3): 0.516, (0, 4): 0.994, (1, 0): 0.961, (1, 2): 0.662, (2, 1): 0.239, (2, 3): 0.933, (2, 4): 0.972,
                  (3, 0): 0.629, (3, 2): 0.871, (4, 1): 0.952, (4, 3): 0.188, (5, 0): 0.994, (5, 2): 0.997}


def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    dev, N, T = a.device, a.num_envs, a.horizon
    out = Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**dataclasses.asdict(a), "experts": EXPERTS}, indent=1))
    seq = TrickSequences(N, dev, a.seed)
    seq.stop_wrong = True
    teach = Teachers(seq, EXPERTS)
    ck = torch.load(a.init_from, map_location=dev, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(dev)
    ac.load_state_dict(ck["model"])
    ac.log_std.data.fill_(math.log(a.init_std))
    critic = mlp(COMMANDED_DIM + 1, 1, (1024, 512, 256)).to(dev)
    if "critic" in ck:
        critic.load_state_dict(ck["critic"])
        ac.log_std.data.copy_(ck["model"]["log_std"])
    actor_params = [*ac.actor.parameters(), ac.log_std]
    opt, copt = torch.optim.Adam(actor_params, lr=a.lr), torch.optim.Adam(critic.parameters(), lr=a.critic_lr)
    lr = a.lr
    good = torch.zeros(REST + 1, REST, dtype=torch.bool, device=dev)
    rate = torch.ones(REST + 1, REST, device=dev)
    for (p, k), v in EXPERT_SUCCESS.items():
        good[p, k], rate[p, k] = v >= a.good_pair, v

    alone = a.practice != "sequences"
    if alone:
        seq.practise_alone({k: v.to(dev) for k, v in torch.load(a.grips).items()}, a.practice == "single")

    def set_weights() -> None:  # failing pairs up to ~5 times as often as solved ones
        seq.weights = seq.allowed * (0.2 + 1 - rate)
        if alone:
            seq.pair_weights = seq.pairs * (0.2 + 1 - rate)

    set_weights()
    if alone:
        everyone = torch.ones(N, dtype=torch.bool, device=dev)
        seq.start_alone(everyone)
        for x in teach.ex:
            x.reset(None, seq.state)
    caught = {k: v.to(dev) for k, v in torch.load(a.caught).items()} if a.caught else None
    buf = {k: torch.zeros((T, N, *d), device=dev) for k, d in dict(x=(COMMANDED_DIM + 1,), a=(N_HAND,), y=(N_HAND,), keep=(), logp=(),
                                                                 r=(), done=(), v=()).items()}
    value_in = lambda: torch.cat([ac.obs_norm(commanded_obs(seq)), (seq.since / seq.limit)[:, None]], -1)  # noqa: E731
    pot, prev_a, fresh = seq.potential(seq.state), torch.zeros(N, N_HAND, device=dev), torch.ones(N, dtype=torch.bool, device=dev)
    iters = a.total_steps // (N * T)
    score, t0, writer = Score(seq, 10**12), time.time(), None
    log_f = open(out / "log.csv", "w", newline="")
    sums: dict[str, list] = {k: [] for k in ("reward", "kl", "value_loss", "teacher_mse")}
    for it in range(iters):
        with torch.no_grad():
            wrist_w = a.wrist_penalty * min(1.0, it / max(1.0, a.wrist_ramp * iters))
            for t in range(T):
                x = value_in()
                d = ac.dist(x[:, :-1])
                act = d.sample()
                buf["x"][t], buf["a"][t], buf["logp"][t], buf["v"][t] = x, act, d.log_prob(act).sum(-1), critic(x).squeeze(-1)
                buf["y"][t], buf["keep"][t] = teach.act(seq.obs), good[seq.prev, seq.cmd].float()
                o = seq.step(act)
                if alone:
                    seq.start_alone(o["new"])
                teach.observe(o)
                score.add(o)
                fail = o["late"].float()
                r = (o["potential"] - pot + a.done_bonus * o["success"] - a.drop_penalty * o["dropped"] - a.fail_penalty * fail
                     - a.step_cost - a.cut_penalty * o["cut"] - wrist_w * torch.relu(o["wrist"] - 1).clamp(max=10).sum(-1)
                     - a.action_rate_penalty * (act.clamp(-1, 1) - prev_a).pow(2).mean(-1) * ~fresh)
                buf["r"][t] = torch.nan_to_num(r) * a.reward_scale
                over = o["new"] if alone else o["dropped"] | o["late"]
                buf["done"][t] = over.float()
                pot = torch.where(o["new"], seq.potential(seq.state), o["potential"])
                prev_a, fresh = act.clamp(-1, 1), over
            nxt = critic(value_in()).squeeze(-1)
            if a.restart_share > 0:  # after the bootstrap value, so it counts as a cut, not as a failure
                back = torch.rand(N, device=dev) < a.restart_share
                seq.restart(back)
                if caught:
                    seq.start_from(back & (torch.rand(N, device=dev) < a.caught_share), caught)
                for x in teach.ex:
                    x.reset(back, seq.state)
                pot, fresh = torch.where(back, seq.potential(seq.state), pot), fresh | back
            adv, g = torch.zeros_like(buf["r"]), 0.0
            for t in reversed(range(T)):
                live = 1 - buf["done"][t]
                g = buf["r"][t] + a.gamma * nxt * live - buf["v"][t] + a.gamma * a.lam * live * g
                adv[t], nxt = g, buf["v"][t]
            ret = (adv + buf["v"]).reshape(-1)
        b = {k: v.reshape(N * T, *v.shape[2:]) for k, v in buf.items()}
        badv = adv.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        coef = a.teacher_coef * max(0.0, 1 - it / (a.teacher_decay * iters))
        mb = N * T // a.minibatches
        for _ in range(a.epochs):
            perm = torch.randperm(N * T, device=dev)
            for k in range(a.minibatches):
                i = perm[k * mb : (k + 1) * mb]
                vl = (critic(b["x"][i]).squeeze(-1) - ret[i]).pow(2).mean()
                copt.zero_grad(set_to_none=True)
                vl.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                copt.step()
                sums["value_loss"].append(vl.detach())
                if it < a.critic_iters:
                    continue
                d = ac.dist(b["x"][i][:, :-1])
                logp = d.log_prob(b["a"][i]).sum(-1)
                ratio = (logp - b["logp"][i]).exp()
                pg = -torch.min(ratio * badv[i], ratio.clamp(1 - a.clip, 1 + a.clip) * badv[i]).mean()
                near = ((d.mean - b["y"][i]).pow(2).mean(-1) * b["keep"][i]).mean()
                opt.zero_grad(set_to_none=True)
                (pg + coef * near).backward()
                torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
                opt.step()
                with torch.no_grad():
                    lrat = logp - b["logp"][i]
                    kl = (lrat.exp() - 1 - lrat).mean().item()
                sums["kl"].append(kl), sums["teacher_mse"].append(near.detach())
                lr = max(lr / 1.5, a.lr_min) if kl > 2 * a.target_kl else min(lr * 1.5, a.lr_max) if kl < a.target_kl / 2 else lr
                for g_ in opt.param_groups:
                    g_["lr"] = lr
        sums["reward"].append(buf["r"].mean() / a.reward_scale)
        steps = (it + 1) * N * T
        if (it + 1) % a.log_every == 0:
            res = score.result()["all"]
            now = (score.ok / score.n.clamp(min=1)).view(REST + 1, REST)
            seen = score.n.view(REST + 1, REST) >= 50
            rate = torch.where(seen, 0.7 * rate + 0.3 * now, rate)
            set_weights()
            m = lambda x: float(sum(x) / len(x)) if x else 0.0  # noqa: E731
            row = {"iter": it + 1, "env_steps": steps, "sps": int(steps / (time.time() - t0)), **{k: round(m(v), 5) for k, v in sums.items()},
                   "std": round(ac.log_std.exp().mean().item(), 4), "lr": lr, "teacher_coef": round(coef, 3), **res,
                   **{f"{TRICKS[p] if p < REST else 'rest'}>{TRICKS[k]}": round(100 * rate[p, k].item(), 1) for p, k in EXPERT_SUCCESS}}
            print(row, flush=True)
            if writer is None:
                writer = csv.DictWriter(log_f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log_f.flush()
            score, sums = Score(seq, 10**12), {k: [] for k in sums}
        if (it + 1) % a.eval_every == 0 or it == iters - 1:
            ckpt = {"model": ac.state_dict(), "critic": critic.state_dict(), "ppo": ck["ppo"], "task": "commanded", "tricks": TRICKS,
                    "env_steps": steps, "obs_dim": COMMANDED_DIM}
            torch.save(ckpt, out / "checkpoint_latest.pt")
            torch.save(ckpt, out / f"checkpoint_{steps // 10**6}M.pt")
            with torch.no_grad():
                seq.weights = seq.allowed.clone()  # every pair equally often, as in the experts' test
                seq.wrong[:] = 0
                r = evaluate(ac, seq, a.eval_steps)
                (out / f"eval_{steps // 10**6:05d}M.json").write_text(json.dumps(r, indent=1))
                print(f"== the policy alone after {steps / 1e6:.0f}M steps")
                show(r)
                set_weights()
                if alone:
                    seq.start_alone(everyone)
                seq.state = seq.env.knife_state()
                for x in (*teach.ex, *seq.judges):
                    x.reset(None, seq.state)
                seq.since[:], seq.streak[:], seq.wrong[:] = 0, 0, 0
                pot, fresh = seq.potential(seq.state), torch.ones_like(fresh)
            score = Score(seq, 10**12)
    log_f.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
