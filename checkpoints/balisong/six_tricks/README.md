# Six-trick policy

One policy that is told which trick to do and chains them: open, close, reverse open, reverse close, rollover, and the chaplin
as the last one. It is the [five-trick policy](../five_tricks/README.md) with a sixth command, in one network that moves all 28
joints.

**Chaplin**, 8192 runs per start; success: still orbiting the finger 5 s after the finger is in the V.

| Start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| after a close | 99.6% | 99.2% |
| after a reverse close | 99.8% | 99.6% |
| closed knife at rest | 99.0% | 96.7% |

**The other five**: how often each trick (column) works right after the one in the row, over 91,588 tricks in random order. A
trick counts once it is finished, turned the right way, and has held its end state for 0.1 s (rollover: two full turns).

| After | Open | Reverse open | Close | Reverse close | Rollover |
|---|---|---|---|---|---|
| closed at rest | 99.3% | 98.7% | - | - | - |
| Open | - | - | 99.9% | 99.9% | 100% |
| Reverse open | - | - | 99.7% | 99.7% | 99.8% |
| Close | 100% | 100% | - | - | - |
| Reverse close | 100% | 100% | - | - | - |
| Rollover | - | - | 100% | 99.9% | - |

**Flips** from rest, six half-flips without a drop, 2048 runs: 98.8%, in reverse 97.1%.

The blade touches the hand in 0.34% of steps. The five-trick policy is slightly better on these five (99.8% and 99.5% from rest,
99.9% and 99.2% for the flips, 0.07% blade contact).

**Whole sequences**: ten random lists of 6 to 10 tricks, each with all six and the chaplin last, 512 runs each. 98.1% finish the
list and keep the knife orbiting for 2.5 s.

**Waiting**: how often the knife is still in the hand when no new command follows a finished trick, 2048 runs each.

| After | 0.5 s | 1 s | 2 s | 5 s | five-trick policy, 5 s |
|---|---|---|---|---|---|
| Open | 100% | 100% | 100% | 100% | 100% |
| Reverse open | 98.1% | 95.2% | 93.6% | 92.2% | 90.1% |
| Close | 100% | 98.8% | 29.6% | 2.6% | 99.8% |
| Reverse close | 100% | 99.8% | 98.1% | 95.4% | 99.9% |
| Rollover | 100% | 100% | 100% | 99.9% | 100% |

So the next command has to come within about a second of a close. In training, a new command always came right away.

Limits: nothing catches the knife out of the chaplin; the hand base moves faster than what we assumed an arm could follow
(`ARM_LIMITS` in `metamotivo/envs/balisong/warp_env.py`) in 42% of the steps of the first five tricks, and this was not measured
for the chaplin; simulation only, exact knife state, one training run.

## Use

```bash
# the tests above, except the sequences, the flips and the waiting
MUJOCO_GL=egl python -m scripts.balisong.distill_six --eval checkpoints/balisong/six_tricks/six_tricks.pt
# ten random sequences, exported for scripts/balisong/blender_render.py
MUJOCO_GL=egl python -m scripts.balisong.export_six --out_dir runs/six_clips
```

`eval.json` is the test at the end of training. The policy's input is that of the five-trick policy plus the chaplin command and
17 values about the finger, the V and the spin (`six_obs` in `distill_six.py`), so it is not a `play_policy.py` checkpoint.

## Training

`distill_six.py` (DAgger: the policy drives, the teachers say what they would do) on two simulations at once: random sequences,
with the five-trick policy as the teacher, and chaplins, with [`../chaplin_pickup`](../chaplin_pickup/README.md). Half of the
chaplins start from closed grips that the policy itself gets into. 30 minutes with chaplin experts from an earlier stage (about
56% from closed grips), then 40 minutes with the final ones (`config.json`).
