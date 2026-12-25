# Six-trick policy

One policy that is told which trick to do and chains them: open, close, reverse open, reverse close, rollover and the chaplin.
It catches the knife out of the chaplin and goes on, and it waits between tricks. It is the [five-trick policy](../five_tricks/README.md)
with a sixth command, in one network that moves all 28 joints.

**Chaplin**, 8192 runs per start; success: still orbiting the finger 5 s after the finger is in the V.

| Start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| after a close | 99.8% | 99.4% |
| after a reverse close | 99.8% | 99.8% |
| closed knife at rest | 98.4% | 95.7% |

**Out of the chaplin**: the command is an opening (`open` or `open_rev`; a caught knife has no turn to count), which ends with the
knife open in the palm. Then any trick that starts from an open knife can follow. 8192 runs each, from the policy's own spins:

| Chaplin, then | Caught | First trick after it | Second trick after it |
|---|---|---|---|
| open, close, open | 99.4% | 97.8% | 97.6% |
| open, reverse close, reverse open | 99.4% | 98.5% | 98.0% |
| open, rollover, close | 99.5% | 99.4% | 99.2% |
| reverse open, rollover, reverse close | 99.5% | 99.4% | 99.2% |
| reverse open, close, reverse open | 99.3% | 97.4% | 97.1% |

The shares count from the chaplin on. The catch takes 0.4 s (median). With a wait of 2 s after the catch, 97.5-99.0% do both
tricks. Most failures are a close that gets stuck in the caught grip, not a drop. How often that happens depends on where in the turn the
command comes: 0.1-4.5% of runs in a test at six points. A rollover first avoids most of it.

**The other five**: how often each trick (column) works right after the one in the row, over 92,752 tricks in random order. A
trick counts once it is finished, turned the right way, and has held its end state for 0.1 s (rollover: two full turns).

| After | Open | Reverse open | Close | Reverse close | Rollover |
|---|---|---|---|---|---|
| closed at rest | 99.8% | 99.2% | - | - | - |
| Open | - | - | 100% | 100% | 100% |
| Reverse open | - | - | 99.9% | 99.9% | 99.9% |
| Close | 100% | 100% | - | - | - |
| Reverse close | 100% | 100% | - | - | - |
| Rollover | - | - | 100% | 99.9% | - |

**Flips** from rest, six half-flips without a drop, 2048 runs: 99.8%, in reverse 99.0%.

The blade touches the hand in 0.17% of the steps of these five, and in 21-23% of the steps of the catch.

**Whole sequences**: ten random lists of 6 to 10 tricks, each with all six and the chaplin last, 512 runs each. 99.3% finish the
list and keep the knife orbiting for 2.5 s. Six lists of 9 to 12 tricks with two chaplins each, not
only at the end: 94.9-97.5% of 2048 runs each finish. Each chaplin spins for 2.0-2.2 s there, another time in every run; with
exactly 2.0 s in all of them, which happens to be a bad point of the turn, it is 87.0-96.9% (1024 runs each).

**Waiting**: how often the knife is still in the hand when a finished trick stays commanded, 2048 runs each.

| After | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|
| Open | 100% | 100% | 100% | 100% |
| Reverse open | 100% | 99.8% | 99.0% | 97.5% |
| Close | 100% | 100% | 100% | 99.4% |
| Reverse close | 100% | 100% | 100% | 100% |
| Rollover | 100% | 100% | 100% | 100% |

If the command is instead sent again each time it is done, it is 99.3-100% after 5 s. (An earlier version of this page had a table
of that second kind but described it as waiting without a new command.)

**Compared with the first version** of this policy, which could not leave the chaplin and lost the knife soon after a close: the flips
are better (98.8% and 97.1% before) and so are the starts from rest (99.3% and 98.7%), but the chaplin from the closed knife at
rest is slightly worse (99.0% before).

Limits: the hand base moves faster than what we assumed an arm could follow (`ARM_LIMITS` in
`metamotivo/envs/balisong/warp_env.py`) in 39% of the steps of the five tricks and in 88-95% of those of the catch; this was not
measured for the chaplin itself. Simulation only, exact knife state, one training run.

## Use

```bash
# the tests above, except the whole sequences and the flips
MUJOCO_GL=egl python -m scripts.balisong.distill_six --eval checkpoints/balisong/six_tricks/six_tricks.pt
# ten random sequences that end with the chaplin, exported for scripts/balisong/blender_render.py
MUJOCO_GL=egl python -m scripts.balisong.export_six --out_dir runs/six_clips
# one list of your own, with chaplins anywhere (an opening has to follow each)
MUJOCO_GL=egl python -m scripts.balisong.export_exit --out_dir runs/exit_clips --clip my_list \
    --tricks open close chaplin open rollover close chaplin open_rev close_rev
```

`eval.json` is the output of the first command. The policy's input is that of the five-trick policy plus the chaplin command and
17 values about the finger, the V and the spin (`six_obs` in `distill_six.py`), so it is not a `play_policy.py` checkpoint.

## Training

`distill_six.py` (DAgger: the policy drives, the teachers say what they would do) on three simulations at once:

- random sequences, with the five-trick policy as the teacher;
- chaplins, with [`../chaplin_pickup`](../chaplin_pickup/README.md). Half of them start from closed grips that the policy itself
  gets into;
- ways out of the policy's own chaplins, with [`../chaplin_exit`](../chaplin_exit/README.md).

A third of the finished tricks stay commanded for up to 4 s more. The five-trick policy loses the knife during some of these waits, so
the teacher is changed there (`WaitTeacher`).

The runs, each from the result of the one before:

1. 70 minutes on the first two simulations, without waits. This was the first version of the policy.
2. 40 minutes with waits.
3. 50 minutes with the ways out. The reverse flips fell to 95.5%, while two different five-trick policies were teaching.
4. 50 minutes with one of them, `five_after_catch.pt`, for both. The knife was now often lost when a reverse open was sent again.
5. 30 minutes with a better teacher for that case (`config.json`).

`distill_six.py` now has these teachers and waits by default. Training everything in one go was not tried.
