# Balisong PPO experts (dataset C)

Per-trick PPO experts for the Sharpa hand + balisong env, trained with `scripts/balisong/train_ppo.py` in
MuJoCo Warp. `open.pt` and `close.pt` are the exact checkpoints that generated dataset C (same files as
`datasets/balisong_c/experts/`), from which `checkpoints/balisong/td_jepa_c_bc3` was trained.

| File | Task | Source run | Env steps | Used for dataset C |
|------|------|------------|-----------|--------------------|
| `open.pt`  | open  | `runs/balisong_ppo/ft/open` (fine-tuned from `runs/balisong_ppo/open`, 50% close-expert end states) | 300M | yes |
| `close.pt` | close | `runs/balisong_ppo/close` (starts: open-expert end states, half synthetic partly-closed) | 1.0B | yes |
| `flip.pt`  | flip  | `runs/balisong_ppo/flip` | 1.0B | no: 4% success |

## Results

4096 episodes of 300 steps (3 s) per start set. Success excludes dropped episodes; "stall" is neither
success nor drop.

| Expert | Start set | Success | Dropped | Stall |
|--------|-----------|---------|---------|-------|
| open  | closed knife resting on the palm | 99.9% | 0.0% | 0.1% |
| open  | knife thrown in the air above the hand | 27.5% | 31.9% | 40.6% |
| close | real open-expert end states | 89.7% | 1.8% | 8.5% |
| close | synthetic partly-closed states | 47.9% | 8.7% | 43.4% |
| flip  | task reset (training, sampled actions) | 4.4% (0.46 half-flips / episode) | 9.2% | - |

The stalls are stable grips the expert never leaves:

- **Open, from air starts:** the knife is caught nearly open (one handle ~155 deg, the other ~120 deg)
  with a finger, usually the index proximal phalanx, or the palm between the handles.
- **Close:** one handle is pinched in the thumb-index web while the rest of the knife hangs half-closed.

The handle-speed fine-tunes in `metamotivo/envs/balisong/tasks.py` (`close_speed`, `close_safe`,
`open_speed`) did not beat these experts; their outcomes are recorded there.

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

The flip expert's observation has 9 extra task-memory inputs (`obs_dim` 114). Slow-motion rollouts:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_policy --checkpoint checkpoints/balisong/ppo_experts/open.pt \
    --out runs/balisong_ppo/open_expert.mp4
```

Regenerate dataset C from these experts:

```bash
python -m scripts.balisong.generate_dataset_c --open_checkpoint checkpoints/balisong/ppo_experts/open.pt \
    --close_checkpoint checkpoints/balisong/ppo_experts/close.pt
```
