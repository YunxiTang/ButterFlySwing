"""Write batched rollouts as one .npz file per episode, in the layout the repo's loaders expect.

Per episode with L transitions (see metamotivo/data_loading/base.py:load_transitions):
    observation (L+1, obs_dim)    observation[t]
    action      (L+1, act_dim)    action[t+1] is the action taken in observation[t]; action[0] = 0
    discount    (L+1, 1)          discount[t+1] = 0 if the transition into t+1 terminated (knife dropped)
    physics     (L+1, 73)         [qpos, qvel] matching observation[t], used to relabel rewards
Transitions into a numerically unstable state are discarded (the episode ends one step earlier).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


class EpisodeRecorder:
    def __init__(self, num_envs: int, obs_dim: int, act_dim: int, phys_dim: int, max_len: int, out_dir: str | Path,
                 device: torch.device, prefix: str = "episode", min_len: int = 5,
                 tags: list[str] | None = None, extra: dict[str, int] | None = None):  # fmt: skip
        self.N, self.max_len, self.min_len = num_envs, max_len, min_len
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        # optional per-env episode tag (e.g. which expert drove it), written into the file name
        self.tags = tags
        self.tag = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.tag_counts = {t: 0 for t in tags} if tags else {}
        T = max_len + 1
        self.obs = torch.zeros((num_envs, T, obs_dim), device=device)
        self.act = torch.zeros((num_envs, T, act_dim), device=device)
        self.phys = torch.zeros((num_envs, T, phys_dim), device=device)
        self.disc = torch.ones((num_envs, T, 1), device=device)
        # further arrays {name: width}, aligned like the action: [t+1] belongs to the transition into t+1, [0] = 0
        self.extra = {k: torch.zeros((num_envs, T, d), device=device) for k, d in (extra or {}).items()}
        self.limit = torch.full((num_envs,), max_len, device=device)  # length at which each world's current episode is cut
        self.t = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ar = torch.arange(num_envs, device=device)
        self.n_episodes = 0
        self.n_transitions = 0
        self.n_terminated = 0
        self._pool = ThreadPoolExecutor(max_workers=8)
        self._pending = []

    def start(self, obs: torch.Tensor, physics: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        idx = self.ar if mask is None else mask.nonzero().squeeze(-1)
        self.obs[idx, 0] = obs[idx]
        self.phys[idx, 0] = physics[idx]
        self.act[idx, 0] = 0
        self.disc[idx] = 1
        self.t[idx] = 0

    def record(self, action, next_obs, next_physics, terminated, truncated, info, extra=None, on_done=None) -> None:
        """Call after env.step(action). next_obs/next_physics are the post-reset values step() returned.
        on_done(mask) is called between saving the finished episodes and starting the next ones."""
        unstable = info["unstable"]
        t = self.t + 1
        ok = ~unstable
        i, ti = self.ar[ok], t[ok]
        self.obs[i, ti] = info["final_obs"][ok]
        self.phys[i, ti] = info["final_physics"][ok]
        self.act[i, ti] = action[ok]
        self.disc[i, ti] = (~terminated[ok]).float()[:, None]
        for k, buf in self.extra.items():
            buf[i, ti] = extra[k][ok]
        self.t = torch.where(ok, t, self.t)  # an unstable step is dropped: the episode ends at the last good state

        done = terminated | truncated | unstable | (self.t >= self.limit)
        if done.any():
            self._save(done)
            self.limit[done] = self.max_len
            if on_done is not None:
                on_done(done)
            self.start(next_obs, next_physics, done)

    def _save(self, done: torch.Tensor) -> None:
        idx = done.nonzero().squeeze(-1)
        lengths = self.t[idx].cpu().numpy()
        tags = self.tag[idx].cpu().numpy()
        Lmax = int(lengths.max())
        obs = self.obs[idx, : Lmax + 1].cpu().numpy()
        act = self.act[idx, : Lmax + 1].cpu().numpy()
        phys = self.phys[idx, : Lmax + 1].cpu().numpy()
        disc = self.disc[idx, : Lmax + 1].cpu().numpy()
        ext = {k: v[idx, : Lmax + 1].cpu().numpy() for k, v in self.extra.items()}
        for j, L in enumerate(lengths):
            if L < self.min_len:
                continue
            tag = f"_{self.tags[tags[j]]}" if self.tags else ""
            path = self.out_dir / f"{self.prefix}{tag}_{self.n_episodes:07d}_{L}.npz"
            if self.tags:
                self.tag_counts[self.tags[tags[j]]] += 1
            self.n_episodes += 1
            self.n_transitions += int(L)
            self.n_terminated += int(disc[j, L, 0] == 0)
            arrays = dict(observation=obs[j, : L + 1], action=act[j, : L + 1], physics=phys[j, : L + 1], discount=disc[j, : L + 1],
                          **{k: v[j, : L + 1] for k, v in ext.items()})
            self._pending.append(self._pool.submit(np.savez, path, **arrays))
        self._pending = [f for f in self._pending if not f.done()]

    def close(self) -> None:
        for f in self._pending:
            f.result()
        self._pool.shutdown()
