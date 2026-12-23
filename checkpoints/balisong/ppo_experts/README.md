# Balisong PPO experts

One checkpoint per trick:

| Trick | File | Success | Dropped | Tested from |
|-------|------|---------|---------|-------------|
| Open | `open.pt` | 99.6% | 0.1% | closed knife at rest |
| Close | `close.pt` | 89.7% | 1.8% | open grips left by `open.pt` |
| Reverse open | `open_rev.pt` | 99.1% | - | closed knife at rest |
| Reverse close | `close_rev.pt` | 97.3% | 1.1% | open grips left by the reverse opener |
| Rollover | `rollover.pt` | 99.6% | 0.3% | open grips left by `open.pt` and `open_rev.pt` |
| Repeated flips, usual direction | `open.pt` + `close.pt` | 93.9% | - | closed knife at rest, 2 or more half-flips in 3 s |
| Repeated flips, reverse | `open_rev_chain.pt` + `close_rev_chain.pt` | 90.4% | - | closed knife at rest, 2 or more half-flips in 3 s |
| Repeated flips, single policy | `flip.pt` | 4.4% | 9.2% | its own training starts (failed design, kept for reference) |

For a single reverse trick use `open_rev.pt` / `close_rev.pt`; to do them in turn use the `_chain` pair, which was
trained on each other's grips. Success never counts a dropped knife.

## Training and dataset C

Per-trick PPO experts for the Sharpa hand + balisong env, trained with `scripts/balisong/train_ppo.py` in
MuJoCo Warp. `open.pt` and `close.pt` are the exact checkpoints that generated dataset C v6 (same files as
`datasets/balisong_c/experts/`). `checkpoints/balisong/td_jepa_c_bc3` was trained on dataset C v3, generated
with the previous open expert (`open.pt` as of commit ae8b2f4) and the same close expert.

| File | Task | Source run | Env steps | Used for dataset C |
|------|------|------------|-----------|--------------------|
| `open.pt`  | open_wedge | `runs/balisong_ppo/ft3/open_wedge`: the previous open expert (`runs/balisong_ppo/ft/open`) fine-tuned 300M steps on `open_wedge` (`runs/balisong_ppo/ft/open_wedge`), 200M more with knuckle links counted in the wedge check (`runs/balisong_ppo/ft2/open_wedge`), then 100M with half the starts from close-expert end states (`datasets/balisong_starts/open_reopen_mixed.pt`) to win back reopening a just-closed knife | 300M + 300M + 200M + 100M | yes (v6) |
| `close.pt` | close | `runs/balisong_ppo/close` (starts: open-expert end states, half synthetic partly-closed) | 1.0B | yes |
| `flip.pt`  | flip  | `runs/balisong_ppo/flip` | 1.0B | no: 4% success |
| `open_rev.pt` | open_rev | `runs/balisong_ppo/rev5/open_rev`, from the first reverse opener (`runs/balisong_ppo/open_rev`, 262M steps) | 262M + 1.0B | not yet |
| `open_rev_chain.pt` | open_rev_chain | `runs/balisong_ppo/rchain1/open_rev_chain`: the reverse opener at 786M steps, trained further on the grips the reverse closer leaves | 262M + 786M + 600M | not yet |
| `close_rev.pt` | close_rev | `runs/balisong_ppo/crev1/close_rev`, final, from `close.pt` | 1.0B | not yet |
| `close_rev_chain.pt` | close_rev | the same run at 629M steps, which follows the chain opener better than the final one (15.5% against 22.9% of 6 s chains dropped) | 629M | not yet |
| `rollover.pt` | rollover | `runs/balisong_ppo/roll1/rollover`, from `open.pt` | 1.0B | not yet |

## Doing one trick after another

How often each trick (column) works right after the one in the row, from random sequences of commands
(`scripts/balisong/trick_sequences.py`, `open.pt`, `close.pt`, `open_rev_chain.pt`, `close_rev_chain.pt`, `rollover.pt`;
at least 2700 handovers per entry, 3 s per trick, turned the right way and not dropped, rollover = 2 full turns):

| After | Open | Reverse open | Close | Reverse close | Rollover |
|-------|------|--------------|-------|---------------|----------|
| closed at rest | 99.4% | 99.7% | - | - | - |
| Open | - | - | 91.9% | **51.6%** | 99.4% |
| Reverse open | - | - | **23.9%** | 93.3% | 97.2% |
| Close | 96.1% | **66.2%** | - | - | - |
| Reverse close | **62.9%** | 87.1% | - | - | - |
| Rollover | - | - | 95.2% | **18.8%** | - |

The experts follow each other well within one direction and much less reliably when the direction changes (bold): many
of those closings do close the knife, but turn it the other way.

## Results of the open, close and flip experts

4096 episodes of 300 steps (3 s) per start set, deterministic actions. Success excludes dropped episodes;
"stall" is neither success nor drop. Air starts use the tightened air reset of commit 5c8c4ac (knife closer
to the palm, less spin); the previous open expert scored 27.5% / 31.9% dropped on the old, wider air starts.

| Expert | Start set | Success | Dropped | Stall |
|--------|-----------|---------|---------|-------|
| open  | closed knife resting on the palm | 99.6% | 0.1% | 0.3% |
| open  | knife thrown in the air above the hand | 46.4% | 15.2% | 38.4% |
| open  | close-expert end states (reopening, as in chain episodes) | 95.3% | 3.5% | 1.2% |
| open (previous expert) | knife thrown in the air above the hand | 34.6% | 14.7% | 50.7% |
| open (previous expert) | close-expert end states | 95.7% | 2.3% | 2.0% |
| close | real open-expert end states | 89.7% | 1.8% | 8.5% |
| close | synthetic partly-closed states | 47.9% | 8.7% | 43.4% |
| flip  | task reset (training, sampled actions) | 4.4% (0.46 half-flips / episode) | 9.2% | - |

The stalls are stable grips the expert never leaves:

- **Open, from air starts:** the knife is caught nearly open (one handle ~155 deg, the other ~120-130 deg)
  with a finger, usually the index proximal phalanx, or the palm between the handles. The `open_wedge`
  fine-tune penalises a finger link touching both handles there; that cut the wedged stalls of the previous
  expert (39%) to ~12% and raised air-start success from 34.5% to 47.3%. That stage reopened a just-closed knife worse (4.6%
  dropped, which raised chain-episode drops in dataset C from 13% to 18%), fixed by the last 100M steps.
- **Close:** one handle is pinched in the thumb-index web while the rest of the knife hangs half-closed.

The handle-speed fine-tunes in `metamotivo/envs/balisong/tasks.py` (`close_speed`, `close_safe`,
`open_speed`) did not beat these experts; their outcomes are recorded there, as is `open_wedge`'s.

## Use

```python
import torch
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM
from scripts.balisong.train_ppo import ActorCritic, PPOConfig

ck = torch.load("checkpoints/balisong/ppo_experts/open.pt", map_location="cpu", weights_only=False)
ac = ActorCritic(ck.get("obs_dim", OBS_DIM), N_HAND, PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])}))
ac.load_state_dict(ck["model"])
action = ac.act(obs, deterministic=True)  # obs: make_reward_fn(TASKS[ck["task"]]).policy_obs(env observation)
```

Some experts have extra task-memory inputs after the 105 environment ones (`obs_dim`): 9 for flip, 2 for the reverse
openers, 3 for the reverse closers and 4 for the rollover. `policy_obs` adds them. Slow-motion rollouts:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_policy --checkpoint checkpoints/balisong/ppo_experts/open.pt \
    --out runs/balisong_ppo/open_expert.mp4
```

Regenerate dataset C from these experts:

```bash
python -m scripts.balisong.generate_dataset_c --open_checkpoint checkpoints/balisong/ppo_experts/open.pt \
    --close_checkpoint checkpoints/balisong/ppo_experts/close.pt
```
