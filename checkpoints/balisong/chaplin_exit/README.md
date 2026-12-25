# The way out of the chaplin

Two networks that catch the knife out of the spin and go on with other tricks. They are the teachers for that part of the
[six-trick policy](../six_tricks/README.md), which does the same in one network.

- `catch_open.pt`: the **catch expert**. It takes the knife that orbits the index finger back into the palm, open. A PPO expert
  like those in [`../ppo_experts`](../ppo_experts/README.md) (task `catch_open`).
- `five_after_catch.pt`: the **five-trick policy** after more practice from the grips that such a catch leaves. The one in
  [`../five_tricks`](../five_tricks/README.md) does not know them.

Spin, catch, then two more tricks, with these two networks: 98.6-99.5% of 2048 runs, depending on the two tricks. Without
them, no policy or expert that we had could leave the spin in more than 0.8% of runs.

**Why open.** An expert that catches the knife closed works too (99%), but the next trick then failed after about a quarter of
its catches. So the command after a chaplin is an opening, in either direction: a caught knife has no turn to count. To end with a
closed knife, open, then close.

Limits: during the catch, the blade touches the hand in about 18% of steps, and the hand base moves faster than what we assumed
an arm could follow in 99% of them. Simulation only, one training run.

## Use

```bash
# spins of the six-trick policy as starts, then the test above
MUJOCO_GL=egl python -m scripts.balisong.chaplin_exit --mode spins --out runs/chaplin_exit/spins.pt
MUJOCO_GL=egl python -m scripts.balisong.chaplin_exit --mode test --spins runs/chaplin_exit/spins.pt
```

## Training

1. **Catch expert**: `train_ppo.py --task catch_open`, 300M steps, 8192 environments, from the opening expert, with
   `--env.drop_below 0.2 --env.drop_distance 0.35 --ppo.init_log_std -1.0 --ppo.min_std 0.1`. Start states: 65% spins of the
   six-trick policy (`chaplin_exit.py --mode spins`), 20% grips of `../chaplin_release`, 15% partly closed grips of the opening
   expert.
2. **Five tricks**: `ppo_commanded.py --caught` from the five-trick policy, 183M steps with the grips of a half-trained catch
   expert, then 157M with those of the final one (`chaplin_exit.py --mode caught`), with
   `--caught_share 0.7 --restart_share 0.25 --cut_penalty 1.5 --wrist_penalty 0.15 --wrist_ramp 0.01 --teacher_coef 0`.

The start states are not in the repo; the first mode of `chaplin_exit.py` makes the spins, and the second the grips after a catch.
