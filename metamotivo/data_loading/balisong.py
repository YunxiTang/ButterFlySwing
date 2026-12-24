"""Balisong offline datasets (B: reward-free exploration, C: expert rollouts), see scripts/balisong.

Each dataset lives in <dataset_root>/<name>/buffer/*.npz (one episode per file, recorder.py layout; the
file name ends in _<num transitions>.npz). Several datasets are loaded into one DictBuffer, in chunks so
host memory stays at about one chunk (the full B+C buffer is ~11M transitions, ~14 GB on the device).
Dataset D also labels every transition with its trick; the "open" and "close" episodes of C get theirs from the file
name, everything else is -1. Only the next-state physics is kept (for reward inference in evaluations/balisong.py).
"""


import typing as tp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from metamotivo.buffers.transition import DictBuffer
from metamotivo.data_loading.base import BaseDataConfig
from metamotivo.envs.balisong.trick_rewards import TRICKS, trick_rewards, unpack_knife


def _episode_len(f: Path) -> int:
    return int(f.stem.rsplit("_", 1)[1])


def _trick_fields(f: Path, d) -> tuple[dict, dict]:
    """Fields for the trick-matched task vectors (agents/td_jepa): (per transition, next state)."""
    n = len(d["action"]) - 1
    if "trick" in d:
        r = trick_rewards(unpack_knife(torch.from_numpy(d["knife"][1:]))).numpy()
        return ({"trick": d["trick"][1:].astype(np.int64), "bc_action": d["clean_action"][1:].astype(np.float32)},
                {"trick_reward": r.astype(np.float32)})
    tag = f.stem.split("_")[1]
    trick = np.full((n, 1), TRICKS.index(tag) if tag in TRICKS else -1, dtype=np.int64)
    return {"trick": trick, "bc_action": d["action"][1:].astype(np.float32)}, {"trick_reward": np.full((n, len(TRICKS)), np.nan, dtype=np.float32)}


def _load_episode(f: Path) -> dict:
    d = np.load(f)
    now, after = _trick_fields(f, d)
    return {
        **now,
        "observation": d["observation"][:-1].astype(np.float32),
        "action": d["action"][1:].astype(np.float32),
        "next": {
            "observation": d["observation"][1:].astype(np.float32),
            "terminated": (1 - d["discount"][1:]).astype(bool),
            "physics": d["physics"][1:].astype(np.float32),
            **after,
        },
    }


def _concat(eps: list[dict]) -> dict:
    out = {k: np.concatenate([e[k] for e in eps]) for k in eps[0] if k != "next"}
    out["next"] = {k: np.concatenate([e["next"][k] for e in eps]) for k in eps[0]["next"]}
    return out


class BalisongDataConfig(BaseDataConfig):
    name: tp.Literal["balisong"] = "balisong"
    domain: tp.Literal["balisong"] = "balisong"
    datasets: list[str] = ["balisong_b", "balisong_c"]
    load_n_episodes: int = 1_000_000_000  # per dataset
    chunk_transitions: int = 1_000_000

    def build(self, buffer_device, batch_size, frame_stack, relabel_fn=None) -> tp.Dict:
        if relabel_fn is not None:
            raise NotImplementedError("balisong rewards are inferred at evaluation time (evaluations/balisong.py)")
        if self.buffer_type != "dict" or self.obs_type != "state":
            raise NotImplementedError("balisong data: only the dict buffer with state observations")
        files = []
        for name in self.datasets:
            fs = sorted(Path(self.dataset_root, name, "buffer").glob("*.npz"))
            if not fs:
                raise FileNotFoundError(f"no episodes in {Path(self.dataset_root, name, 'buffer')}")
            files += fs[: self.load_n_episodes]
            print(f"{name}: {min(len(fs), self.load_n_episodes)} episodes")
        total = sum(_episode_len(f) for f in files)
        print(f"Loading {total:,} transitions from {len(files):,} episodes")
        buffer = DictBuffer(capacity=total, device=buffer_device)
        chunk, n_chunk = [], 0
        with ThreadPoolExecutor(16) as pool:
            for i in range(0, len(files), 2000):
                for ep in pool.map(_load_episode, files[i : i + 2000]):
                    chunk.append(ep)
                    n_chunk += len(ep["action"])
                if n_chunk >= self.chunk_transitions or i + 2000 >= len(files):
                    buffer.extend(_concat(chunk))
                    chunk, n_chunk = [], 0
        assert len(buffer) == total, (len(buffer), total)
        return {"train": buffer}
