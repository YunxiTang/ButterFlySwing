# Five-trick policy

One policy that is told which trick to do and chains them: open, close, reverse open, reverse close and rollover.

How often each trick (column) works right after the one in the row, over 69,738 tricks in random order. A trick counts once
it is finished, turned the right way, and has held its end state for 0.1 s (rollover: two full turns).

| After | Open | Reverse open | Close | Reverse close | Rollover |
|---|---|---|---|---|---|
| closed at rest | 99.8% | 99.5% | - | - | - |
| Open | - | - | 100% | 100% | 100% |
| Reverse open | - | - | 100% | 100% | 100% |
| Close | 100% | 100% | - | - | - |
| Reverse close | 100% | 100% | - | - | - |
| Rollover | - | - | 100% | 100% | - |

A trick takes 0.27-0.49 s on average, and the blade touches the hand in 0.07% of steps. This is another seed than the test
during training (99.6% for opening from rest, 99.9% for close after reverse open, 0.14% blade contact).

Limits:

- The next command has to come soon. Kept waiting after a reverse open for up to 0.7 s more, it lost some knives; it never
  practised that. `generate_dataset_d.py` lets the reverse opening expert do such waits.
- In 41% of steps the hand base moves faster than what we assumed an arm could follow (`ARM_LIMITS` in
  `metamotivo/envs/balisong/warp_env.py`).
- Simulation only, exact knife state, one training run.

## Use

```bash
# the table above
MUJOCO_GL=egl python -m scripts.balisong.distill_commanded --eval checkpoints/balisong/five_tricks/five_tricks.pt --device cuda:0
# one rollout of a list of tricks, exported for scripts/balisong/blender_render.py
MUJOCO_GL=egl python -m scripts.balisong.export_commanded --checkpoint checkpoints/balisong/five_tricks/five_tricks.pt \
    --out_dir runs/clips --clip my_list --device cuda:0 --tricks open rollover close_rev open_rev close
```

The policy's input is the environment observation, the commanded trick (one-hot) and a small memory of the turn since the
command (`commanded_obs` in `scripts/balisong/distill_commanded.py`), so it is not a `play_policy.py` checkpoint.

## Training

1. `distill_commanded.py`: imitates the five experts in [`../ppo_experts`](../ppo_experts/README.md) while driving the
   simulation itself (DAgger).
2. `ppo_commanded.py`, three runs, each from a checkpoint of the one before: 210M steps, then 52M with more practice from
   rest and a higher cost for blade contact, then 630M that also penalise fast motion of the hand base. `config.json` has the
   settings of the last run.
