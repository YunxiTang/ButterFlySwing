# The way out of the chaplin

Networks that catch the knife out of the spin and go on with other tricks. They are the teachers for that part of the
[six-trick policy](../six_tricks/README.md). There are three pairs; the last one is in use, and the other two are the steps on the way to it.

**For the gentler spin** of [`chaplin_pickup_gentle.pt`](../chaplin_pickup/README.md), within the arm's limits (in use):

- `catch_open_gentle.pt`: the **catch expert**, with the same cap as in the second pair (`--catch_cap 0.8`).
- `five_after_gentle.pt`: the five-trick policy after practice from the grips that it leaves, and that the six-trick policy leaves.

The gentler spin needs its own catch: the second pair, trained on the fast one, catches only 33.8% of these knives. On 4096 new spins:

| Spin, catch, then | Caught | First trick after it | Second trick after it |
|---|---|---|---|
| close, open | 99.2% | 98.2% | 98.1% |
| reverse close, reverse open | 99.4% | 98.6% | 98.5% |
| rollover, close | 99.3% | 99.0% | 99.0% |

4.6-4.7% of the catch's steps are over the arm's limits, and the edge or tip of the blade touches the hand in 2.7-2.9% of the catches.

**For the fast spin, within the arm's limits:**

- `catch_open_capped.pt`: the **catch expert**, trained while the motion of the hand base was capped at 0.8 times what we assumed an arm could
  do (`--env.arm_share 0.8 --env.arm_lead 0.03`). Use it with the same cap (`--catch_cap 0.8`).
- `five_after_capped_catch.pt`: the five-trick policy after practice from the grips that it leaves.

On 4096 new spins it catches 99.3% of knives (99.5% for the first expert below), with 4.6% of the steps over the arm's limits instead of
99.6%, and the edge or tip of the blade touches the hand in 5.2% of the catches instead of 7.3%. Spin, catch, then two more tricks:
98.0-99.2% of 2048 runs.

**For the fast spin, without the cap**, the first pair:

- `catch_open.pt`: the **catch expert**. It takes the knife that orbits the index finger back into the palm, open. A PPO expert
  like those in [`../ppo_experts`](../ppo_experts/README.md) (task `catch_open`).
- `five_after_catch.pt`: the **five-trick policy** after more practice from the grips that such a catch leaves. The one in
  [`../five_tricks`](../five_tricks/README.md) does not know them.

Spin, catch, then two more tricks, with this first pair: 98.6-99.5% of 2048 runs, depending on the two tricks. Without
them, no policy or expert that we had could leave the spin in more than 0.8% of runs.

**Why open.** An expert that catches the knife closed works too (99%), but the next trick then failed after about a quarter of
its catches. So the command after a chaplin is an opening, in either direction: a caught knife has no turn to count. To end with a
closed knife, open, then close.

Limits: during the catch, the blade touches the hand in about 18% of steps, mostly with its blunt spine. The first pair (fast spin, no cap) moves the hand base
faster than what we assumed an arm could follow in 99% of the steps. Simulation only, one training run.

## Use

```bash
# spins of the chaplin expert as starts, then the test above
MUJOCO_GL=egl python -m scripts.balisong.chaplin_exit --mode spins --by_experts --out runs/chaplin_exit/spins.pt
MUJOCO_GL=egl python -m scripts.balisong.chaplin_exit --mode test --spins runs/chaplin_exit/spins.pt --num_envs 4096
```

## Training

1. **Catch expert**: `train_ppo.py --task catch_open`, 300M steps, 8192 environments, from the opening expert, with
   `--env.drop_below 0.2 --env.drop_distance 0.35 --ppo.init_log_std -1.0 --ppo.min_std 0.1`. Start states: 65% spins of the
   six-trick policy (`chaplin_exit.py --mode spins`), 20% grips of `../chaplin_release`, 15% partly closed grips of the opening
   expert.
2. **Five tricks**: `ppo_commanded.py --caught` from the five-trick policy, 183M steps with the grips of a half-trained catch
   expert, then 157M with those of the final one (`chaplin_exit.py --mode caught`), with
   `--caught_share 0.7 --restart_share 0.25 --cut_penalty 1.5 --wrist_penalty 0.15 --wrist_ramp 0.01 --teacher_coef 0`.

3. **Capped catch expert**: from the first one, in several runs, with `--cut_penalty 5 --wrist_penalty 0.15` and a cap that tightened to 0.8 times the
   limits. At first the cap depended on a plan that the policy could not observe, and the six-trick policy could not copy the result.
   The last 100M steps use one that is computed from the observation (`--env.arm_lead 0.03`).
4. **Five tricks**: step 2 again, 105M steps with the grips of the capped expert.
5. **Catch expert for the gentler spin**: from the capped one, 200M steps with the settings of step 3. 65% of the starts are gentle spins and the
   others those of the earlier steps.
6. **Five tricks**: step 2 again, 105M steps with the grips of the new catch expert, then 300M more. For these, three quarters of the grips
   came from the six-trick policy's own catches (`--mode caught --by_six`), and those from which a trick had failed (`--mode grips`, 2.7%) were
   repeated until they were about 30% of the starts. From new grips of the six-trick policy, 1.7% of the closes failed before the 300M steps and
   0.5% after them.

The start states are not in the repo; `chaplin_exit.py` makes the spins (`--mode spins`) and the grips after a catch (`--mode caught`).
