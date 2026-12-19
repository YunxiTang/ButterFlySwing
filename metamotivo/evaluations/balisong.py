"""Zero-shot evaluation of a TD-JEPA (or any z-conditioned) model on balisong tricks.

For each task: label next-state physics sampled from the replay buffer with the task's state-only reward
(CPU forward kinematics + collision, rewards.knife_state_from_physics), infer z by least squares
(model.reward_inference), then roll the policy out in the batched MJWarp env from the task's start states
and report the task reward, success rate (success seen in the episode and knife not dropped), drop rate
and blade-on-hand rate.

Tasks that start from the open task's reset mixture (closed knife resting in the hand, or thrown mid-air above
it) are scored on the two start families separately, as "<task>@hand" and "<task>@air" (split_open_reset):
the air starts are a catch, often physically impossible, and would otherwise hide how well the trick itself
works from a held knife. The printed "mix" line weights them as the open reset does (p_rest_closed : p_air).
Likewise close (split_close_bank) is scored separately from the open-expert states in its bank ("close@open")
and from their synthetic partly-closed versions ("close@partial", see make_start_bank.py --partial_frac).
"""


import dataclasses
import typing as tp

import numpy as np
import torch

from metamotivo.base import BaseConfig
from metamotivo.envs.balisong.rewards import cut, held, knife_state_from_physics, r_flip, r_open
from metamotivo.envs.balisong.tasks import CLOSED_ANGLE, OPEN_ANGLE, TASKS, close_success, open_success, r_close_both
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig
from metamotivo.evaluations.base import extract_model
from metamotivo.nn_models import eval_mode

State = dict[str, torch.Tensor]


@dataclasses.dataclass
class EvalTask:
    reward: tp.Callable[[State], torch.Tensor]
    success: tp.Callable[[State], torch.Tensor]
    start: str  # "open_reset" (closed on the palm / mid-air), "rest" (closed or open on the palm), "close_bank"
    min_half_flips: int = 0  # if > 0, success also needs this many held closed <-> open transitions in the episode


EVAL_TASKS: dict[str, EvalTask] = {
    "hold": EvalTask(
        reward=lambda s: held(s) - cut(s),
        success=lambda s: held(s) > 0.5,
        start="rest",
    ),
    "open": EvalTask(
        reward=lambda s: r_open(s) + open_success(s).float() + 0.2 * held(s) - cut(s),
        success=open_success,
        start="open_reset",
    ),
    "close": EvalTask(
        reward=lambda s: r_close_both(s) + close_success(s).float() + 0.2 * held(s) - cut(s),
        success=close_success,
        start="close_bank",
    ),
    # The reward is a state-only proxy (handle speed while held); success counts real open <-> closed transitions,
    # which the reward cannot see. Starts closed, so 2 half-flips = one basic opening + closing.
    "flip": EvalTask(
        reward=lambda s: r_flip(s) + 0.2 * held(s) - cut(s),
        success=lambda s: torch.zeros_like(s["blade_contact"], dtype=torch.bool),
        start="open_reset",
        min_half_flips=2,
    ),
}


def knife_phase(s: State) -> torch.Tensor:
    """0 = closed and held, 1 = both handles open and held, -1 = in between / not held."""
    h, ok = s["hinge"], held(s) > 0.5
    phase = torch.full_like(h[:, 0], -1, dtype=torch.long)
    phase[ok & (h.max(-1).values < CLOSED_ANGLE)] = 0
    phase[ok & (h.min(-1).values > OPEN_ANGLE)] = 1
    return phase


class BalisongRewardEvalConfig(BaseConfig):
    name: tp.Literal["balisong_reward_eval"] = "balisong_reward_eval"
    name_in_logs: str = "reward"
    tasks: list[str] = ["hold", "open", "close", "flip"]
    num_envs: int = 1024  # one episode per env and task
    episode_steps: int = 300
    num_inference_samples: int = 50_000
    close_bank: str = "datasets/balisong_starts/open_expert_partclosed.pt"
    split_open_reset: bool = True  # score "open_reset" tasks on in-hand and air starts separately
    split_close_bank: bool = True  # score "close_bank" tasks on open-expert and partly-closed starts separately
    device: str = "cuda:0"  # for the MJWarp env
    seed: int = 0

    def build(self):
        return BalisongRewardEvaluation(self)


class BalisongRewardEvaluation:
    def __init__(self, cfg: BalisongRewardEvalConfig):
        self.cfg = cfg
        self.env: BalisongWarpEnv | None = None
        self.banks: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _setup(self) -> None:
        c = self.cfg
        self.env = env = BalisongWarpEnv(BalisongEnvConfig(num_envs=c.num_envs, device=c.device, seed=c.seed,
                                                           episode_steps=c.episode_steps, reset=TASKS["open"].reset))
        env.reward_fn = lambda s, a: torch.zeros(len(a), device=env.device)  # to get info["state"]
        self.banks["open_reset"] = (env.bank_qpos, env.bank_qvel, env.bank_act)
        for key, mix in (("rest", (0.5, 0.5, 0.0)), ("hand", (1.0, 0.0, 0.0)), ("air", (0.0, 0.0, 1.0))):
            env.cfg.reset = ResetConfig(p_rest_closed=mix[0], p_rest_open=mix[1], p_air=mix[2])
            env.build_state_bank(4 * c.num_envs)
            self.banks[key] = (env.bank_qpos, env.bank_qvel, env.bank_act)
        b = torch.load(c.close_bank, map_location=env.device)
        self.banks["close_bank"] = (b["qpos"], b["qvel"], b["act"])
        self.p_partial = None
        if "partial" in b:
            part = b["partial"].to(env.device).bool()
            self.p_partial = part.float().mean().item()
            self.banks["close_open"] = (b["qpos"][~part], b["qvel"][~part], b["act"][~part])
            self.banks["close_partial"] = (b["qpos"][part], b["qvel"][part], b["act"][part])

    def _infer_z(self, model, task: EvalTask, replay_buffer) -> tuple[torch.Tensor, dict]:
        batch = replay_buffer["train"].sample(self.cfg.num_inference_samples)
        s = knife_state_from_physics(self.env.mj_model, batch["next"]["physics"].cpu().numpy().astype(np.float64))
        r = task.reward(s).reshape(-1, 1).float()
        z = model.reward_inference(next_obs=batch["next"]["observation"].to(model.device), reward=r.to(model.device))
        return z.reshape(1, -1), {"relabel_reward#mean": r.mean().item(), "relabel_reward#std": r.std().item()}

    @torch.no_grad()
    def _rollout(self, model, task: EvalTask, z: torch.Tensor, start: str) -> dict[str, np.ndarray]:
        env, N = self.env, self.cfg.num_envs
        env.bank_qpos, env.bank_qvel, env.bank_act = self.banks[start]
        obs = env.reset()
        alive = torch.ones(N, dtype=torch.bool, device=env.device)
        ret = torch.zeros(N, device=env.device)
        success = torch.zeros(N, dtype=torch.bool, device=env.device)
        cut_steps = torch.zeros(N, device=env.device)
        dropped = torch.zeros(N, dtype=torch.bool, device=env.device)
        length = torch.zeros(N, device=env.device)
        last_phase = torch.full((N,), -1, dtype=torch.long, device=env.device)
        half_flips = torch.zeros(N, device=env.device)
        zz = z.to(model.device).expand(N, -1)
        for _ in range(self.cfg.episode_steps):
            action = model.act(obs.to(model.device), zz, mean=True).to(env.device)
            obs, term, trunc, info = env.step(action)
            s = info["state"]
            ret += task.reward(s) * alive
            success |= task.success(s) & alive
            phase = knife_phase(s)
            changed = alive & (phase >= 0) & (last_phase >= 0) & (phase != last_phase)
            half_flips += changed.float()
            last_phase = torch.where(alive & (phase >= 0), phase, last_phase)
            cut_steps += (s["blade_contact"] > 0).float() * alive
            length += alive.float()
            dropped |= info["dropped"] & alive
            alive &= ~(term | trunc)
            if not alive.any():
                break
        if task.min_half_flips > 0:
            success |= half_flips >= task.min_half_flips
        return {
            "reward": ret.cpu().numpy(),
            "success": (success & ~dropped).float().cpu().numpy(),
            "dropped": dropped.float().cpu().numpy(),
            "cut_frac": (cut_steps / length.clamp(min=1)).cpu().numpy(),
            "length": length.cpu().numpy(),
            "half_flips": half_flips.cpu().numpy(),
        }

    def run(self, *, timestep, agent_or_model, replay_buffer, logger, **kwargs):
        if self.env is None:
            self._setup()
        model = extract_model(agent_or_model)
        eval_metrics, wandb_dict = {}, {}
        p_hand = TASKS["open"].reset.p_rest_closed / (TASKS["open"].reset.p_rest_closed + TASKS["open"].reset.p_air)
        for name in self.cfg.tasks:
            task = EVAL_TASKS[name]
            if task.start == "open_reset" and self.cfg.split_open_reset:
                starts = {f"{name}@hand": "hand", f"{name}@air": "air"}
                weights = (p_hand, 1 - p_hand)
            elif task.start == "close_bank" and self.cfg.split_close_bank and self.p_partial is not None:
                starts = {f"{name}@open": "close_open", f"{name}@partial": "close_partial"}
                weights = (1 - self.p_partial, self.p_partial)
            else:
                starts = {name: task.start}
            with torch.no_grad(), eval_mode(model):
                z, relabel_metrics = self._infer_z(model, task, replay_buffer)
                results = {key: self._rollout(model, task, z, start) for key, start in starts.items()}
            summaries = {}
            for key, st in results.items():
                summaries[key] = summary = {k: float(np.mean(v)) for k, v in st.items()}
                print(f"[balisong eval t={timestep}] {key}: " + ", ".join(f"{k} {v:.3f}" for k, v in summary.items())
                      + f" | relabel mean {relabel_metrics['relabel_reward#mean']:.3f}", flush=True)
                eval_metrics[key] = st
                wandb_dict.update({f"{key}/{k}": v for k, v in summary.items()})
                wandb_dict.update({f"{key}/{k}": v for k, v in relabel_metrics.items()})
            if len(results) == 2:
                h, a = summaries.values()
                mix = {k: weights[0] * h[k] + weights[1] * a[k] for k in h}
                print(f"[balisong eval t={timestep}] {name}@mix: " + ", ".join(f"{k} {v:.3f}" for k, v in mix.items()), flush=True)
                wandb_dict.update({f"{name}@mix/{k}": v for k, v in mix.items()})
        if logger is not None:
            for name, st in eval_metrics.items():
                n = len(st["reward"])
                logger.log({"task": [name] * n, "timestep": [timestep] * n, **{k: v.tolist() for k, v in st.items()}})
        return eval_metrics, wandb_dict
