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
from metamotivo.envs.balisong.copy_env import CopyEnv
from metamotivo.envs.balisong.rewards import wrist_excess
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
    # six-trick policy only (distill_six.py): one actor of the sizes above per trick, one of `hidden_catch` for the catch out of
    # the chaplin and one of `hidden_base` for the hand's base during it; empty: a single actor
    hidden_catch: tuple[int, ...] = ()
    hidden_base: tuple[int, ...] = (1024, 512, 256)
    chaplin_parts: tuple[int, ...] = ()  # sizes of the two networks of a TwoPartChaplin; empty: one network, as for the other tricks
    # the three below are for tasks with large, rare rewards: there the critic's gradient swamped the actor's in the
    # shared clipping and the noisy KL estimate drove the learning rate to its floor (first thumb_rollover run)
    reward_scale: float = 1.0
    split_clip: bool = False  # clip actor and critic gradients separately, and use the low-variance KL estimate
    critic_iters: int = 0  # iterations at the start in which only the critic learns (warm starts)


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
    credit: float = 0.0  # thumb_rollover: share of a pass that on-thumb starts may get for free (see its tracker)
    # copy a recorded motion (make_aerial_refs.py): the policy's action, times `residual`, is added to the reference's
    reference: str | None = None
    residual: float = 0.25
    ref_noise: float = 0.05  # largest noise on the finger targets (actions in [-1, 1]); each episode draws its own level
    wrist_penalty: float | None = None  # replaces the task's (TaskSpec.wrist_penalty)
    cut_penalty: float | None = None  # replaces the task's (TaskSpec.cut_penalty)
    penalty_ramp: float = 0.0  # both grow to these sizes (the wrist's from 0, the blade's from the task's) over this share of the run
    # with env.arm_share > 0: the cap on the hand's base starts at this share of the arm's limits and tightens to env.arm_share
    # (by equal factors) over `arm_ramp` of the run
    arm_share_from: float | None = None
    arm_ramp: float = 0.4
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


class TwoPartChaplin(nn.Module):
    """The chaplin as its two experts do it (train_pickup.py): `way` brings the V onto the finger, then `spin` corrects a fixed
    circling motion of the hand; both within a share of the arm's limits. An input says which part it is. Two more are the
    policy's own memory: its targets when the spin began, from which the fingers move to the pose of the spin, and its last
    correction (`last`). Takes raw observations: those of distill_six.py, then this memory. distill_six.py --two_part fills it."""

    N_ROW = OBS_DIM + 12  # where the chaplin's command is; its other inputs follow
    N_SIX = N_ROW + 1 + 11 + 6

    def __init__(self, act_dim: int, hidden: tuple[int, ...], n_spin: int = 27, n_param: int = 32):
        super().__init__()
        self.way, self.spin = mlp(OBS_DIM + 11, act_dim, hidden), mlp(OBS_DIM + 11 + n_spin, n_spin, hidden)
        self.way_norm, self.spin_norm = RunningNorm(OBS_DIM + 11), RunningNorm(OBS_DIM + 11 + n_spin)
        for k, v in {"ids": torch.zeros(n_spin, dtype=torch.long), "scale": torch.zeros(n_spin), "tgt": torch.zeros(act_dim), "b1": torch.zeros(3),
                     "b2": torch.zeros(3), "param": torch.zeros(n_param), "sign": torch.ones(2), "joints": torch.zeros(4, dtype=torch.long), "lo": torch.zeros(act_dim),
                     "hi": torch.zeros(act_dim), "lag": torch.zeros(6), "limits": torch.zeros(5), "times": torch.zeros(2)}.items():
            self.register_buffer(k, v)
        self.last = None

    def act_of(self, ctrl: torch.Tensor) -> torch.Tensor:
        return (2 * (ctrl - self.lo) / (self.hi - self.lo) - 1).clamp(-1, 1)

    def ctrl_of(self, action: torch.Tensor) -> torch.Tensor:
        return self.lo + (action.clamp(-1, 1) + 1) * 0.5 * (self.hi - self.lo)

    def circling(self, tgt0, sin, cos, s, omega, steps) -> torch.Tensor:
        """ChaplinEnv.controller() for a spin that began with the targets `tgt0`."""
        amp, k_omega, omega_ref, phase, s0, k_pitch, k_roll, amp_fe, phase_fe, amp_aa, phase_aa = self.param[:11]
        (spin, _), (roll, pitch, fe, aa) = self.sign, self.joints.tolist()
        a = torch.atan2(sin, cos) + spin * phase
        w = (steps * self.times[0] / self.times[1]).clamp(0, 1)
        r = (amp + k_omega * (omega_ref - omega * spin)).clamp(0, 0.06) * w
        c = tgt0 + (self.tgt - tgt0) * w[:, None]
        c[:, pitch] += k_pitch * (s - s0)
        c[:, roll] += k_roll * (s - s0)
        d = (r * a.cos())[:, None] * self.b1 + (r * a.sin())[:, None] * self.b2
        c[:, :3] = torch.stack([d[:, 2], d[:, 1], -d[:, 0]], -1)
        c[:, fe] += amp_fe * w * (a + spin * phase_fe).cos()
        c[:, aa] += amp_aa * w * (a + spin * phase_aa).cos()
        return torch.maximum(torch.minimum(c, self.hi), self.lo)

    def trim(self, ctrl: torch.Tensor, x: torch.Tensor, v: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """BalisongWarpEnv.trim_base."""
        dt, lead, lag = self.times[0], self.limits[4], self.lag + self.times[0]
        ahead, want, new = (last - x) / (self.lag - dt) - v, (ctrl[:, :6] - x) / lag, []
        size = lambda t: t.norm(dim=-1, keepdim=True).clamp(min=1e-9)  # noqa: E731
        for i, j in ((0, slice(0, 3)), (2, slice(3, 6))):
            vm, am = self.limits[i], self.limits[i + 1]
            now = v[:, j] + ahead[:, j] * (am * lead / size(ahead[:, j])).clamp(max=1)
            w = want[:, j] * (vm / size(want[:, j])).clamp(max=1)
            new.append(now + (w - now) * (am * dt / size(w - now)).clamp(max=1))
        base = torch.minimum(torch.maximum(x + lag * torch.cat(new, -1), self.lo[:6]), self.hi[:6])
        return torch.cat([base, ctrl[:, 6:]], -1)

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        o, own = raw[:, :OBS_DIM], raw[:, self.N_SIX :]
        f, g = raw[:, self.N_ROW + 1 : self.N_ROW + 12], raw[:, self.N_ROW + 12 : self.N_SIX]
        spinning, steps, slow = f[:, -3] > 0.5, (100 * f[:, -2]).round(), f[:, -1]
        n = len(self.lo)
        way = self.ctrl_of(self.way(self.way_norm(torch.cat([o, f], -1))))
        i = OBS_DIM - n - 6  # sine and cosine of the knife's two joints
        hinge = torch.atan2(o[:, i : i + 2], o[:, i + 2 : i + 4])
        turn, side = (v.expand(len(o)) for v in self.sign)
        y = torch.cat([o, torch.stack([*g[:, :4].T, slow, side, g[:, 4], turn, g[:, 5], *hinge.T], -1), own[:, n:]], -1)
        x = self.spin(self.spin_norm(torch.nan_to_num(y).clamp(-100, 100))).clamp(-1, 1)
        self.last = torch.where(spinning[:, None], x, 0.0).detach()
        c = self.circling(self.ctrl_of(own[:, :n]), g[:, 0], g[:, 1], g[:, 2] / 20, g[:, 3] * 20, steps)
        c[:, self.ids] += self.scale * x
        c = torch.maximum(torch.minimum(torch.nan_to_num(c), self.hi), self.lo)
        c = self.trim(torch.where(spinning[:, None], c, way), o[:, :6], o[:, n : n + 6], self.ctrl_of(o[:, -n:])[:, :6])
        return torch.nan_to_num(self.act_of(c))


class Mixture(nn.Module):
    """An actor for the six-trick policy: one network per commanded trick, and two for the catch out of the chaplin.

    The command picks the network. The catch has the same command as an ordinary opening, so a small net (`when`), taught
    with labels, says whether it is one. `catch` moves the fingers then; `base` moves the hand's base, and also sees what
    `catch` would do with it. Works on normalized observations; `threshold` is what a command of 0.5 is there.
    """

    N_BASE = 6

    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig, commands: tuple[int, ...]):
        super().__init__()
        self.commands = commands  # where the observation holds the commands, one input per trick
        self.parts = TwoPartChaplin(act_dim, cfg.chaplin_parts) if cfg.chaplin_parts else None  # in place of the last trick's network
        n = len(commands) - bool(cfg.chaplin_parts)
        self.tricks = nn.ModuleList(mlp(obs_dim, act_dim, cfg.hidden) for _ in range(n))
        self.catch = mlp(obs_dim, act_dim, cfg.hidden_catch)
        self.base = mlp(obs_dim + self.N_BASE, self.N_BASE, cfg.hidden_base)
        self.when = mlp(obs_dim, 1, (256, 128))
        self.register_buffer("threshold", torch.full((len(commands),), 0.5))
        # tricks whose network is a copy of an expert and is not trained: such outputs go far outside the range of actions
        self.register_buffer("exact", torch.zeros(n, dtype=torch.bool))
        # `catch` was trained with an observation normalizer of its own: from ours to that one
        self.register_buffer("catch_scale", torch.ones(obs_dim))
        self.register_buffer("catch_shift", torch.zeros(obs_dim))
        nn.init.constant_(self.when[-1].bias, -4.0)
        self.linear = tuple(i for i, m in enumerate(self.tricks[0]) if isinstance(m, nn.Linear))

    def with_logit(self, x: torch.Tensor, raw: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Actions, and the logit of being in a catch. A two-part chaplin needs the raw observations, too, with its memory; without
        them its actions are zero."""
        h = x.expand(len(self.tricks), *x.shape)
        for i in self.linear:  # all networks at once
            w, b = torch.stack([m[i].weight for m in self.tricks]), torch.stack([m[i].bias for m in self.tricks])
            h = torch.baddbmm(b[:, None], h, w.transpose(1, 2))
            if i != self.linear[-1]:
                h = nn.functional.elu(h)
        on = (x[:, list(self.commands)] > self.threshold).to(x.dtype)
        c = self.catch((x * self.catch_scale + self.catch_shift).clamp(-5, 5)).clamp(-1, 1)
        c = torch.cat([self.base(torch.cat([x, c[:, : self.N_BASE]], -1)), c[:, self.N_BASE :]], -1)
        logit = self.when(x)[:, 0]
        p = logit.sigmoid()[:, None]
        h = torch.where(self.exact[:, None, None], h.clamp(-1, 1), h)
        if self.parts is not None:
            h = torch.cat([h, torch.zeros_like(h[:1]) if raw is None else self.parts(raw)[None]])
        return (1 - p) * torch.einsum("bk,kbd->bd", on, h) + p * c, logit

    def forward(self, x: torch.Tensor, raw: torch.Tensor | None = None) -> torch.Tensor:
        return self.with_logit(x, raw)[0]


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: PPOConfig):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        if cfg.hidden_catch:  # the layout of distill_six.py: the commands of five tricks, their memory (7), the chaplin's
            self.actor = Mixture(obs_dim, act_dim, cfg, (*range(OBS_DIM, OBS_DIM + 5), OBS_DIM + 12))
        else:
            self.actor = mlp(obs_dim, act_dim, cfg.hidden)
        self.critic = mlp(obs_dim, 1, cfg.hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), cfg.init_log_std))
        self.min_log_std = math.log(cfg.min_std) if cfg.min_std > 0 else -20.0
        for net in [*self.actor.tricks, self.actor.catch, self.actor.base] if cfg.hidden_catch else [self.actor]:
            nn.init.uniform_(net[-1].weight, -1e-3, 1e-3)
            nn.init.zeros_(net[-1].bias)

    def dist(self, obs_n: torch.Tensor) -> torch.distributions.Normal:
        std = self.log_std.clamp(min=self.min_log_std).exp()
        return torch.distributions.Normal(self.actor(obs_n), std.expand(obs_n.shape[0], -1))

    def value(self, obs_n: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_n).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """Policy for deployment / data collection: raw observation in, action in [-1, 1] out."""
        raw, obs = obs, obs[:, : len(self.obs_norm.mean)]  # what follows is memory that only a two-part chaplin has
        if getattr(self.actor, "parts", None) is not None:
            assert deterministic, "a two-part chaplin is not trained"
            if raw.shape[1] == obs.shape[1]:
                assert not (obs[:, TwoPartChaplin.N_ROW] > 0.5).any(), "a two-part chaplin needs its memory"
                raw = None
            return self.actor(self.obs_norm(obs), raw).clamp(-1, 1)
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
    if "net" in bank:
        env.bank_net = torch.cat([bank["net"][j], torch.zeros(n_env - k, 5, device=env.device)])
    print(f"start bank: {k}/{n_env} initial states from {path} ({len(bank['qpos'])} available)", flush=True)


def main(args: Args) -> None:
    torch.manual_seed(args.seed)
    task = TASKS[args.task]
    cut0 = task.cut_penalty
    if args.wrist_penalty is not None:
        task = dataclasses.replace(task, wrist_penalty=args.wrist_penalty)
    if args.cut_penalty is not None:
        task = dataclasses.replace(task, cut_penalty=args.cut_penalty)
    env_cfg = dataclasses.replace(args.env, reset=task.reset, seed=args.seed)
    env = CopyEnv(env_cfg, args.reference, args.residual, args.ref_noise) if args.reference else BalisongWarpEnv(env_cfg)
    env.reward_fn = rf = make_reward_fn(task)
    if args.credit > 0:
        rf.tracker.credit = args.credit
    if args.start_bank:
        load_start_bank(env, args.start_bank, args.start_bank_frac, args.seed)
    dev, N, T, P = env.device, env.num_envs, args.ppo.horizon, args.ppo
    obs_dim = OBS_DIM + getattr(env, "extra_obs", 0) + task.extra_obs_dim  # env observation + task memory (e.g. half-flip tracker)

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
    stats = {"return": [], "length": [], "dropped": [], "success_frac": [], "cut_steps": [], "cut_episode": [], "half_flips": [], "wrist_over": [], "earned": []}
    ep_success = torch.zeros(N, device=dev)
    ep_cut = torch.zeros(N, device=dev)  # steps with the blade touching the hand
    iters = args.total_steps // (N * T)
    t_start = time.time()
    log_f = open(out / "log.csv", "w", newline="")
    log_w = None

    for it in range(iters):
        if args.penalty_ramp > 0:
            x = min(1.0, it / (args.penalty_ramp * iters))
            rf.task = dataclasses.replace(task, wrist_penalty=x * task.wrist_penalty, cut_penalty=cut0 + x * (task.cut_penalty - cut0))
        if args.arm_share_from is not None:
            x = min(1.0, it / (args.arm_ramp * iters))
            env.cfg.arm_share = args.arm_share_from * (args.env.arm_share / args.arm_share_from) ** x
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
                    r = r + P.gamma / P.reward_scale * truncated.float() * ac.value(ac.obs_norm(rf.policy_obs(info["final_obs"], final=True)))
                rew_buf[t] = r * P.reward_scale
                done = terminated | truncated
                done_buf[t] = done.float()
                ep_ret += info["reward"] - TASKS[args.task].drop_penalty * info["dropped"].float()
                ep_len += 1
                stats["wrist_over"].append((wrist_excess(info["state"], task.wrist_limits) > 0).float().mean().item())
                ep_success = torch.maximum(ep_success, TASKS[args.task].success(info["state"]).float())
                ep_cut += (info["state"]["edge_contact" if task.spine_ok else "blade_contact"] > 0).float()
                if done.any():
                    stats["return"] += ep_ret[done].tolist()
                    stats["length"] += ep_len[done].tolist()
                    stats["dropped"] += info["dropped"][done].float().tolist()
                    # success only counts if the episode did not end with the knife dropped
                    stats["success_frac"] += (ep_success[done] * (~info["dropped"][done]).float()).tolist()
                    stats["cut_steps"] += (ep_cut[done] / ep_len[done]).tolist()
                    stats["cut_episode"] += (ep_cut[done] > 0).float().tolist()
                    if "earned" in info["state"]:
                        stats["earned"] += ((info["state"]["earned"][done] > 0) & ~info["dropped"][done]).float().tolist()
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
                loss = P.value_coef * vl
                if it >= P.critic_iters:
                    loss = loss + pg - P.entropy_coef * d.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if P.split_clip:
                    nn.utils.clip_grad_norm_(ac.critic.parameters(), P.max_grad_norm)
                    nn.utils.clip_grad_norm_([*ac.actor.parameters(), ac.log_std], P.max_grad_norm)
                else:
                    nn.utils.clip_grad_norm_(ac.parameters(), P.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1 - (logp - b_logp[i])) if P.split_clip else (b_logp[i] - logp)).mean().item()
                kls.append(kl), pls.append(pg.item()), vls.append(vl.item())
                # adaptive learning rate on the approximate KL
                if it < P.critic_iters:
                    pass
                elif kl > 2 * P.target_kl:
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
                "earned_frac": mean(stats["earned"]),  # finished a trick without a head start (thumb_rollover)
                "wrist_over_frac": mean(stats["wrist_over"]),
                "arm_share": env.cfg.arm_share,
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
            torch.save({"model": ac.state_dict(), "ppo": dataclasses.asdict(P), "task": args.task, "env_steps": steps, "obs_dim": obs_dim, "arm_share": env.cfg.arm_share, "reference": args.reference, "residual": args.residual}, out / "checkpoint_latest.pt")
    log_f.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
