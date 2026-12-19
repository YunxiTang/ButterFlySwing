"""Score saved TD-JEPA checkpoints with the balisong zero-shot evaluation (evaluations/balisong.py), outside training.

z is inferred from transitions sampled from the dataset episodes (as play_zero_shot.py does), then each task is
rolled out from its eval start states; open / flip are scored on in-hand and air starts separately.

    MUJOCO_GL=egl python -m scripts.balisong.eval_zero_shot \\
        --models checkpoints/balisong/td_jepa_c_bc3/model runs/td_jepa_balisong/c_bc1/0/checkpoint/model
"""

import dataclasses
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import tyro

from metamotivo.agents.td_jepa.model import TDJEPAModel
from metamotivo.evaluations.balisong import BalisongRewardEvalConfig


@dataclasses.dataclass
class Args:
    models: tuple[str, ...] = ("checkpoints/balisong/td_jepa_c_bc3/model",)
    data: tuple[str, ...] = ("datasets/balisong_c/buffer",)  # dataset dirs for reward inference
    num_episodes: int = 3000  # episodes to draw the inference transitions from
    num_inference_samples: int = 50_000
    num_envs: int = 1024  # episodes per task and start family
    tasks: tuple[str, ...] = ("hold", "open", "close", "flip")
    out: str = ""  # optional JSON with the mean metrics per model and task
    device: str = "cuda:0"  # pick the GPU with CUDA_VISIBLE_DEVICES
    seed: int = 0


class TransitionSampler:
    """The replay_buffer["train"].sample() interface the evaluation needs, over transitions loaded from .npz episodes."""

    def __init__(self, a: Args):
        rng = random.Random(a.seed)
        files = sorted(f for d in a.data for f in glob.glob(f"{d}/*.npz"))
        files = rng.sample(files, min(a.num_episodes, len(files)))
        obs, phys = [], []
        for f in files:
            ep = np.load(f)
            obs.append(ep["observation"][1:]), phys.append(ep["physics"][1:])
        self.obs = torch.as_tensor(np.concatenate(obs), dtype=torch.float32)
        self.phys = torch.as_tensor(np.concatenate(phys), dtype=torch.float64)
        self.gen = torch.Generator().manual_seed(a.seed)
        print(f"{len(files)} episodes, {len(self.obs):,} transitions for reward inference", flush=True)

    def sample(self, n: int) -> dict:
        i = torch.randperm(len(self.obs), generator=self.gen)[:n]
        return {"next": {"observation": self.obs[i], "physics": self.phys[i]}}


def main(a: Args) -> None:
    buffer = {"train": TransitionSampler(a)}
    ev = BalisongRewardEvalConfig(tasks=list(a.tasks), num_envs=a.num_envs, num_inference_samples=a.num_inference_samples,
                                  device=a.device, seed=a.seed).build()
    results = {}
    for path in a.models:
        print(f"===== {path}", flush=True)
        model = TDJEPAModel.load(path, device="cuda" if a.device.startswith("cuda") else a.device)
        torch.manual_seed(a.seed)
        metrics, _ = ev.run(timestep=path, agent_or_model=model, replay_buffer=buffer, logger=None)
        results[path] = {task: {k: float(np.mean(v)) for k, v in st.items()} for task, st in metrics.items()}
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))
        print(f"saved {a.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
