# Six-trick policy

One policy that is told which trick to do and chains them: open, close, reverse open, reverse close, rollover and the chaplin.
It catches the knife out of the chaplin and goes on, and it waits between tricks. It is the [five-trick policy](../five_tricks/README.md)
with a sixth command.

**It is a mixture of nine small networks**, not a single one (`Mixture` in `scripts/balisong/train_ppo.py`, 5.9M weights):

| Network | Hidden layers | Where it comes from |
|---|---|---|
| Open, reverse close, rollover | 1024-512-256 each | exact copies of the five-trick teacher, not trained further |
| Close, reverse open, chaplin | 1024-512-256 each | the previous single network, trained further by imitation |
| Catch out of the chaplin, fingers | 512-256-128 | exact copy of the catch expert, not trained further |
| Catch, hand base | 1024-512-256 | trained by imitation, to stay within the arm's limits |
| Catch detector | 256-128 | trained with labels |

The command picks the network of its trick. A catch has the same command as an ordinary opening, so the detector decides from what the
policy observes how much of the catch networks to use. From outside it is one policy: one input, one command, 28 joint targets.

**Chaplin**, 8192 runs per start; success: still orbiting the finger 5 s after the finger is in the V. The knife makes 2.7 turns per second, and the
hand base stays within what we assumed an arm could do in more than 99.9% of the steps of the spin.

| Start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| after a close | 99.8% | 99.8% |
| after a reverse close | 99.9% | 99.9% |
| closed knife at rest | 99.2% | 98.8% |

**Out of the chaplin**: the command is an opening (`open` or `open_rev`; a caught knife has no turn to count), which ends with the
knife open in the palm. Then any trick that starts from an open knife can follow. 8192 runs each, from the policy's own spins:

| Chaplin, then | Caught | First trick after it | Second trick after it |
|---|---|---|---|
| open, close, open | 99.6% | 99.1% | 99.1% |
| open, reverse close, reverse open | 99.7% | 99.3% | 99.2% |
| open, rollover, close | 99.7% | 99.4% | 99.4% |
| reverse open, rollover, reverse close | 99.7% | 99.4% | 99.3% |
| reverse open, close, reverse open | 99.5% | 99% | 98.8% |

The shares count from the chaplin on. The catch takes 0.4 s (median). With a wait of 2 s after the catch, 98.9-99.3% do both
tricks. Lists with a close right after the catch fail more often than those with a rollover first.

**The other five**: how often each trick (column) works right after the one in the row, over 96,926 tricks in random order. A
trick counts once it is finished, turned the right way, and has held its end state for 0.1 s (rollover: two full turns).

| After | Open | Reverse open | Close | Reverse close | Rollover |
|---|---|---|---|---|---|
| closed at rest | 99.9% | 99.5% | - | - | - |
| Open | - | - | 100% | 100% | 100% |
| Reverse open | - | - | 99.9% | 100% | 100% |
| Close | 100% | 100% | - | - | - |
| Reverse close | 100% | 100% | - | - | - |
| Rollover | - | - | 100% | 100% | - |

**Flips** from rest, six half-flips without a drop, 2048 runs: 99.9%, in reverse 99.2%.

The blade touches the hand in 0.1% of the steps of these five. In the catch it does in 14.3-15.2%, but that is mostly the blunt spine, on which
the chaplin rests: the edge or tip touches the hand in 1-1.6% of the catches.

**Whole sequences**: ten random lists of 6 to 10 tricks, each with all six and the chaplin last, 512 runs each. 99.6% finish the
list and keep the knife orbiting for 2.5 s. Six lists of 9 to 12 tricks with two chaplins each, not
only at the end: 95.3-97.5% of 1024 runs each finish. Each chaplin spins for 2.0-2.2 s there, another time in every run.

**Waiting**: how often the knife is still in the hand when a finished trick stays commanded, 2048 runs each.

| After | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|
| Open | 100% | 100% | 100% | 100% |
| Reverse open | 100% | 99.7% | 99% | 98.6% |
| Close | 100% | 100% | 100% | 100% |
| Reverse close | 100% | 100% | 100% | 100% |
| Rollover | 100% | 100% | 100% | 100% |

If the command is instead sent again each time it is done, it is 99.3-100% after 5 s.

**Compared with the previous version**, the same kind of mixture with a fast chaplin:

| | Previous | This one |
|---|---|---|
| Turns per second of the chaplin | 5.2 | 2.7 |
| Steps of the spin beyond the arm's limits | 89% (its teacher) | under 0.1% |
| Chaplin for 5 s after a close, without edge contact | 97.0% | 99.8% |
| Caught out of the chaplin | 99.6-99.8% | 99.5-99.7% |
| Steps of the catch beyond the arm's limits | 3% | 7-8% |
| Catches in which the edge or tip touches the hand | 4.2-4.4% | 1-1.2% |
| Catch, then two more tricks | 98.5-99.5% | 98.8-99.4% |
| Lists of 9 to 12 tricks, two chaplins (mean of six) | 94.5-98.2% (96.7%) | 95.3-97.5% (96.2%) |
| Knife still held 5 s after a reverse open | 99.5% | 98.6% |

The catch stays within the limits less well than before, and waiting after a reverse open is slightly less safe.

Limits: the hand base moves faster than what we assumed an arm could follow (`ARM_LIMITS` in
`metamotivo/envs/balisong/warp_env.py`) in 36.5% of the steps of the five tricks, and in 97-98% of those on the way onto the finger, the
first 0.4 s of the chaplin. An arm could not follow that part. Simulation only, exact knife state, one training run.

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

The runs, each from the result of the one before (1-3 with the fast chaplin and its catch):

1. 240 minutes in five runs, as a single network: the first two simulations, then waits, then the ways out. This was the previous version.
2. 90 minutes in two runs with new teachers for the ways out: `catch_open_capped.pt`, which stays within the arm's limits, and
   `five_after_capped_catch.pt`, which practised from its grips. The policy lost about a percentage point in the catch.
3. 90 minutes as a mixture (`--mixture`, `config.json`). The networks of open, reverse close, rollover and the catch's fingers start as their teachers
   and stay so. The others start from the network of step 2, whose checkpoint is not in the repo.
4. 110 minutes with the gentler chaplin (`chaplin_pickup_gentle.pt`), a catch trained on it (`catch_open_gentle.pt`) and an earlier version of
   `five_after_gentle.pt`. The copied networks were copied again from the new teachers. Lists with two chaplins then finished in 91.8-95.8% of
   runs, mostly because the tricks after a catch failed more often.
5. 110 minutes more after that five-trick policy had practised further, also from the grips that the policy of step 4 left (`config.json`).

Steps of the catch beyond the arm's limits, for the single network of step 2 and the mixture of step 3, which had the same teachers: 6-8% and 3%. Two more
tricks after the catch: 96.0-98.1% and 98.5-99.5%. Lists with two chaplins: 91.1-94.4% and 94.5-98.2%.

Before step 3 we fitted several layouts to the same recorded states, all from the network of step 2, with 6000 updates each. Mean squared error
of the actions on held-out worlds, times 1000:

| Layout | Five tricks | Chaplin | Catch, fingers | After the catch |
|---|---|---|---|---|
| before the fit | 3.83 | 1.77 | 9.82 | 4.61 |
| the same single network | 3.31 | 1.45 | 9.00 | 4.64 |
| single, twice as wide | 3.14 | 1.38 | 8.26 | 4.40 |
| 4 networks, learned gate | 2.97 | 1.26 | 8.36 | 4.07 |
| one per command | 2.84 | 0.97 | 9.26 | 3.24 |
| one per command and two free ones, learned gate | 2.76 | 1.12 | 7.96 | 3.61 |
| one per command and a wide one for the catch | 2.45 | 0.97 | 8.19 | 3.04 |

The final layout is the last one, with the teachers copied where one network is all of the teacher. Training everything in one go was not tried.
