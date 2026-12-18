"""Balisong offline datasets (B: reward-free exploration, C: expert rollouts), see scripts/balisong.

Each dataset lives in <dataset_root>/<name>/buffer/*.npz (one episode per file, recorder.py layout; the
file name ends in _<num transitions>.npz). Several datasets are loaded into one DictBuffer, in chunks so
host memory stays at about one chunk (the full B+C buffer is ~11M transitions, ~14 GB on the device).
Only the next-state physics is kept (for reward inference in evaluations/balisong.py).
"""


import typing as tp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from metamotivo.buffers.transition import DictBuffer
from metamotivo.data_loading.base import BaseDataConfig


def _episode_len(f: Path) -> int:
    return int(f.stem.rsplit("_", 1)[1])


def _load_episode(f: Path) -> dict:
    d = np.load(f)
    return {
        "observation": d["observation"][:-1].astype(np.float32),
        "action": d["action"][1:].astype(np.float32),
        "next": {
            "observation": d["observation"][1:].astype(np.float32),
            "terminated": (1 - d["discount"][1:]).astype(bool),
            "physics": d["physics"][1:].astype(np.float32),
        },
    }


def _concat(eps: list[dict]) -> dict:
    out = {k: np.concatenate([e[k] for e in eps]) for k in ("observation", "action")}
    out["next"] = {k: np.concatenate([e["next"][k] for e in eps]) for k in ("observation", "terminated", "physics")}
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
