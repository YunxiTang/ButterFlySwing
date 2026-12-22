"""PPO experts for balisong tricks on the MuJoCo Warp environment (dataset C).

    python -m scripts.balisong.train_ppo --task open --total_steps 100_000_000
    python -m scripts.balisong.train_ppo --task flip --env.device cuda:1

Checkpoints (policy, value, observation normalizer) go to <run_dir>/<task>/checkpoint_*.pt and are
what generate_dataset_c rolls out (with noise) to produce expert data.
"""

import csv
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import tyro

from metamotivo.envs.balisong.tasks import TASKS, make_reward_fn
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, BalisongEnvConfig, BalisongWarpEnv


@dataclasses.dataclass
class PPOConfig:
    horizon: int = 32  # env steps per iteration (x num_envs samples)
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99  # 100 Hz control: ~1 s horizon
    lam: float = 0.95
    clip: float = 0.2
    value_clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.0
    lr: float = 3e-4
    target_kl: float = 0.016  # adaptive learning rate
    lr_min: float = 1e-5  # floor of the adaptive learning rate
    max_grad_norm: float = 1.0
    init_log_std: float = -0.7
    min_std: float = 0.0  # floor on the exploration noise (keeps exploring tasks whose key skill is rare)
    hidden: tuple[int, ...] = (512, 256, 128)


@dataclasses.dataclass
class Args:
    task: str = "open"
    total_steps: int = 100_000_000
    run_dir: str = "runs/balisong_ppo"
    save_every_iters: int = 100
    log_every_iters: int = 10
    use_wandb: bool = False
    seed: int = 0
    # warm start from another checkpoint (e.g. flip from open): copies the networks and the observation
    # normalizer for the env-observation inputs only; weights for task-memory inputs start at zero (the
    # source's task memory may mean something else) unless the checkpoint's task has the same kind of memory; exploration noise
    # starts fresh
    init_from: str | None = None
    # initial states from a file (qpos / qvel / act, e.g. scripts/balisong/make_start_bank.py) replacing
    # this fraction of the env's state bank; the rest stays the task's reset mixture
    start_bank: str | None = None
    start_bank_frac: float = 0.8
    env: BalisongEnvConfig = dataclasses.field(default_factory=BalisongEnvConfig)
    ppo: PPOConfig = dataclasses.field(default_factory=PPOConfig)


class RunningNorm(nn.Module):
    def __init__(self, dim: int, clip: float = 5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, tot = b_mean - self.mean, self.count + b_n
        self.mean += delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def mlp(inp: int, out: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, act_dim, cfg.hidden)
        self.critic = mlp(obs_dim, 1, cfg.hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), cfg.init_log_std))
        self.min_log_std = math.log(cfg.min_std) if cfg.min_std > 0 else -20.0
        nn.init.uniform_(self.actor[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs_n: torch.Tensor) -> torch.distributions.Normal:
        std = self.log_std.clamp(min=self.min_log_std).exp()
        return torch.distributions.Normal(self.actor(obs_n), std.expand(obs_n.shape[0], -1))

    def value(self, obs_n: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_n).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Policy for deployment / data collection: raw observation in, action in [-1, 1] out."""
        d = self.dist(self.obs_norm(obs))
        return (d.mean if deterministic else d.sample()).clamp(-1, 1)


@torch.no_grad()
def warm_start(ac: ActorCritic, src: dict[str, torch.Tensor], same_task: bool = False) -> None:
    own = ac.state_dict()
    for k, v in src.items():
        if k == "log_std" or k not in own:
            continue
        t = own[k]
        if same_task and t.shape == v.shape:
            t.copy_(v)
        elif k.startswith("obs_norm") and t.dim() == 1:  # mean / var of the task-memory inputs keep 0 / 1
            t[:OBS_DIM] = v[:OBS_DIM]
        elif k in ("actor.0.weight", "critic.0.weight"):  # first layer: zero weights for task-memory inputs
            t.zero_()
            t[:, :OBS_DIM] = v[:, :OBS_DIM]
        elif t.shape == v.shape:
            t.copy_(v)
        else:
            raise ValueError(f"cannot warm start {k}: {tuple(v.shape)} -> {tuple(t.shape)}")


def same_memory(a: str | None, b: str) -> bool:
    """Whether two tasks feed the policy the same task-memory inputs."""
    kinds = [type(TASKS[t].tracker()) if TASKS[t].tracker else None for t in (a, b) if t in TASKS]
    return a == b or (len(kinds) == 2 and kinds[0] is kinds[1])


def load_start_bank(env: BalisongWarpEnv, path: str, frac: float, seed: int) -> None:
    """Replace a fraction of env's initial-state bank with states from a file."""
    bank = torch.load(path, map_location=env.device)
    n_env = len(env.bank_qpos)
    k = int(round(frac * n_env))
    g = torch.Generator(device=env.device).manual_seed(seed)
    j = torch.randint(0, len(bank["qpos"]), (k,), device=env.device, generator=g)
    env.bank_qpos = torch.cat([bank["qpos"][j], env.bank_qpos[k:]])
    env.bank_qvel = torch.cat([bank["qvel"][j], env.bank_qvel[k:]])
    env.bank_act = torch.cat([bank["act"][j], env.bank_act[k:]])
    print(f"start bank: {k}/{n_env} initial states from {path} ({len(bank['qpos'])} available)", flush=True)


def main(args: Args) -> None:
    torch.manual_seed(args.seed)
    task = TASKS[args.task]
    env_cfg = dataclasses.replace(args.env, reset=task.reset, seed=args.seed)
    env = BalisongWarpEnv(env_cfg)
    env.reward_fn = rf = make_reward_fn(task)
    if args.start_bank:
        load_start_bank(env, args.start_bank, args.start_bank_frac, args.seed)
    dev, N, T, P = env.device, env.num_envs, args.ppo.horizon, args.ppo
    obs_dim = OBS_DIM + task.extra_obs_dim  # env observation + task memory (e.g. half-flip tracker)

    out = Path(args.run_dir) / args.task
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dataclasses.asdict(args), indent=2, default=str))
    if args.use_wandb:
        import wandb

        wandb.init(project="balisong_ppo", name=args.task, config=dataclasses.asdict(args))

    ac = ActorCritic(obs_dim, N_HAND, P).to(dev)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        warm_start(ac, ck["model"], same_task=same_memory(ck.get("task"), args.task))
        print(f"warm start from {args.init_from}", flush=True)
    opt = torch.optim.Adam(ac.parameters(), lr=P.lr)
    lr = P.lr

    obs_buf = torch.zeros((T, N, obs_dim), device=dev)
    act_buf = torch.zeros((T, N, N_HAND), device=dev)
    logp_buf = torch.zeros((T, N), device=dev)
    rew_buf = torch.zeros((T, N), device=dev)
    done_buf = torch.zeros((T, N), device=dev)
    val_buf = torch.zeros((T, N), device=dev)

    obs = rf.policy_obs(env.reset())
    ep_ret = torch.zeros(N, device=dev)
    ep_len = torch.zeros(N, device=dev)
    stats = {"return": [], "length": [], "dropped": [], "success_frac": [], "cut_steps": [], "cut_episode": [], "half_flips": []}
    ep_success = torch.zeros(N, device=dev)
    ep_cut = torch.zeros(N, device=dev)  # steps with the blade touching the hand
    iters = args.total_steps // (N * T)
    t_start = time.time()
    log_f = open(out / "log.csv", "w", newline="")
    log_w = None

    for it in range(iters):
        # ---------------------------------------------------------------- rollout
        with torch.no_grad():
            for t in range(T):
                ac.obs_norm.update(obs)
                obs_n = ac.obs_norm(obs)
                d = ac.dist(obs_n)
                a = d.sample()
                # store the observation normalized exactly as the policy saw it, so the PPO ratio starts at 1
                obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs_n, a, d.log_prob(a).sum(-1), ac.value(obs_n)
                obs, terminated, truncated, info = env.step(a)
                obs = rf.policy_obs(obs)
                r = info["reward"] - TASKS[args.task].drop_penalty * info["dropped"].float()
                # time-limit truncation: bootstrap with the value of the final (pre-reset) observation
                if truncated.any():
                    r = r + P.gamma * truncated.float() * ac.value(ac.obs_norm(rf.policy_obs(info["final_obs"], final=True)))
                rew_buf[t] = r
                done = terminated | truncated
                done_buf[t] = done.float()
                ep_ret += info["reward"] - TASKS[args.task].drop_penalty * info["dropped"].float()
                ep_len += 1
                ep_success = torch.maximum(ep_success, TASKS[args.task].success(info["state"]).float())
                ep_cut += (info["state"]["blade_contact"] > 0).float()
                if done.any():
                    stats["return"] += ep_ret[done].tolist()
                    stats["length"] += ep_len[done].tolist()
                    stats["dropped"] += info["dropped"][done].float().tolist()
                    # success only counts if the episode did not end with the knife dropped
                    stats["success_frac"] += (ep_success[done] * (~info["dropped"][done]).float()).tolist()
                    stats["cut_steps"] += (ep_cut[done] / ep_len[done]).tolist()
                    stats["cut_episode"] += (ep_cut[done] > 0).float().tolist()
                    if "half_flips" in info["state"]:
                        stats["half_flips"] += info["state"]["half_flips"][done].tolist()
                    ep_ret[done], ep_len[done], ep_success[done], ep_cut[done] = 0, 0, 0, 0
            last_val = ac.value(ac.obs_norm(obs))

        # ---------------------------------------------------------------- GAE
        adv = torch.zeros_like(rew_buf)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            next_val = last_val if t == T - 1 else val_buf[t + 1]
            nonterminal = 1.0 - done_buf[t]
            delta = rew_buf[t] + P.gamma * next_val * nonterminal - val_buf[t]
            gae = delta + P.gamma * P.lam * nonterminal * gae
            adv[t] = gae
        ret = adv + val_buf

        # ---------------------------------------------------------------- update
        b_obs, b_act, b_logp = obs_buf.reshape(-1, obs_dim), act_buf.reshape(-1, N_HAND), logp_buf.reshape(-1)
        b_adv, b_ret, b_val = adv.reshape(-1), ret.reshape(-1), val_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_obs_n = b_obs  # already normalized at collection time
        mb = b_obs.shape[0] // P.minibatches
        kls, pls, vls = [], [], []
        for _ in range(P.epochs):
            perm = torch.randperm(b_obs.shape[0], device=dev)
            for k in range(P.minibatches):
                i = perm[k * mb : (k + 1) * mb]
                d = ac.dist(b_obs_n[i])
                logp = d.log_prob(b_act[i]).sum(-1)
                ratio = (logp - b_logp[i]).exp()
                pg = -torch.min(ratio * b_adv[i], ratio.clamp(1 - P.clip, 1 + P.clip) * b_adv[i]).mean()
                v = ac.value(b_obs_n[i])
                v_clipped = b_val[i] + (v - b_val[i]).clamp(-P.value_clip, P.value_clip)
                vl = torch.max((v - b_ret[i]).pow(2), (v_clipped - b_ret[i]).pow(2)).mean()
                loss = pg + P.value_coef * vl - P.entropy_coef * d.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), P.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = (b_logp[i] - logp).mean().item()
                kls.append(kl), pls.append(pg.item()), vls.append(vl.item())
                # adaptive learning rate on the approximate KL
                if kl > 2 * P.target_kl:
                    lr = max(lr / 1.5, P.lr_min)
                elif kl < P.target_kl / 2:
                    lr = min(lr * 1.5, 1e-3)
                for g in opt.param_groups:
                    g["lr"] = lr

        # ---------------------------------------------------------------- logging / checkpoints
        steps = (it + 1) * N * T
        if (it + 1) % args.log_every_iters == 0:
            mean = lambda x: sum(x) / max(1, len(x))  # noqa: E731
            row = {
                "iter": it + 1,
                "env_steps": steps,
                "sps": int(steps / (time.time() - t_start)),
                "reward_per_step": rew_buf.mean().item(),
                "episode_return": mean(stats["return"]),
                "episode_length": mean(stats["length"]),
                "drop_rate": mean(stats["dropped"]),
                "success_rate": mean(stats["success_frac"]),
                "cut_step_frac": mean(stats["cut_steps"]),
                "cut_episode_frac": mean(stats["cut_episode"]),
                "half_flips_per_episode": mean(stats["half_flips"]),
                "episodes": len(stats["return"]),
                "kl": mean(kls),
                "policy_loss": mean(pls),
                "value_loss": mean(vls),
                "lr": lr,
                "action_std": ac.log_std.clamp(min=ac.min_log_std).exp().mean().item(),
            }
            print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
            if log_w is None:
                log_w = csv.DictWriter(log_f, fieldnames=list(row))
                log_w.writeheader()
            log_w.writerow(row)
            log_f.flush()
            if args.use_wandb:
                wandb.log(row, step=steps)
            stats = {k: [] for k in stats}
        if (it + 1) % args.save_every_iters == 0 or it == iters - 1:
            torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(P), "task": args.task, "env_steps": steps, "obs_dim": obs_dim}, out / "checkpoint_latest.pt")
    log_f.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
