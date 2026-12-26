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

**Chaplin**, 8192 runs per start; success: still orbiting the finger 5 s after the finger is in the V.

| Start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| after a close | 99.5% | 97.0% |
| after a reverse close | 99.8% | 99.7% |
| closed knife at rest | 98.9% | 96.8% |

**Out of the chaplin**: the command is an opening (`open` or `open_rev`; a caught knife has no turn to count), which ends with the
knife open in the palm. Then any trick that starts from an open knife can follow. 8192 runs each, from the policy's own spins:

| Chaplin, then | Caught | First trick after it | Second trick after it |
|---|---|---|---|
| open, close, open | 99.7% | 98.8% | 98.7% |
| open, reverse close, reverse open | 99.6% | 98.8% | 98.6% |
| open, rollover, close | 99.6% | 99.5% | 99.5% |
| reverse open, rollover, reverse close | 99.8% | 99.7% | 99.5% |
| reverse open, close, reverse open | 99.6% | 98.6% | 98.5% |

The shares count from the chaplin on. The catch takes 0.4 s (median). With a wait of 2 s after the catch, 97.7-99.6% do both
tricks. Lists with a close right after the catch fail more often than those with a rollover first.

**The other five**: how often each trick (column) works right after the one in the row, over 93,721 tricks in random order. A
trick counts once it is finished, turned the right way, and has held its end state for 0.1 s (rollover: two full turns).

| After | Open | Reverse open | Close | Reverse close | Rollover |
|---|---|---|---|---|---|
| closed at rest | 99.8% | 99.3% | - | - | - |
| Open | - | - | 100% | 100% | 100% |
| Reverse open | - | - | 99.9% | 99.9% | 100% |
| Close | 100% | 100% | - | - | - |
| Reverse close | 100% | 100% | - | - | - |
| Rollover | - | - | 100% | 100% | - |

**Flips** from rest, six half-flips without a drop, 2048 runs: 99.8%, in reverse 99.5%.

The blade touches the hand in 0.1% of the steps of these five. In the catch it does in 20-22%, but that is mostly the blunt spine, on which
the chaplin rests: the edge or tip touches the hand in 4.1-4.7% of the catches.

**Whole sequences**: ten random lists of 6 to 10 tricks, each with all six and the chaplin last, 512 runs each. 99.4% finish the
list and keep the knife orbiting for 2.5 s. Six lists of 9 to 12 tricks with two chaplins each, not
only at the end: 94.5-98.2% of 1024 runs each finish. Each chaplin spins for 2.0-2.2 s there, another time in every run.

**Waiting**: how often the knife is still in the hand when a finished trick stays commanded, 2048 runs each.

| After | 0.5 s | 1 s | 2 s | 5 s |
|---|---|---|---|---|
| Open | 100% | 100% | 100% | 100% |
| Reverse open | 99.9% | 99.8% | 99.7% | 99.5% |
| Close | 100% | 100% | 100% | 99.9% |
| Reverse close | 100% | 100% | 100% | 100% |
| Rollover | 100% | 100% | 100% | 100% |

If the command is instead sent again each time it is done, it is 98.9-100% after 5 s.

**Compared with the previous version**, a single network of 1024-512-256:

| | Previous | Same teachers as now, single network | This one |
|---|---|---|---|
| Steps of the catch beyond the arm's limits [1] | 88-95% | 6-8% | 3% |
| Caught out of the chaplin | 99.3-99.5% | 98.4-99.0% | 99.6-99.8% |
| Catch, then two more tricks | 97.1-99.2% | 96.0-98.1% | 98.5-99.5% |
| Lists of 9 to 12 tricks, two chaplins | 94.9-97.5% | 91.1-94.4% | 94.5-98.2% |
| Six reverse half-flips | 99.0% | 98.1% | 99.5% |

[1] Lost knives are followed until the end of the run, which lowers the first number. Only up to the moment of the catch, in the caught ones of 4096 runs per
list, it is 99.7-99.9% for the previous version and 2.5-3.0% for this one.

Two things are slightly worse than in the previous version: the edge touches the hand in 3% of the chaplins after a close (0.6% before),
and a reverse open that is commanded again and again keeps the knife for 5 s in 98.9% of runs (99.4% before).

Limits: the hand base moves faster than what we assumed an arm could follow (`ARM_LIMITS` in
`metamotivo/envs/balisong/warp_env.py`) in 37% of the steps of the five tricks and in most steps of the chaplin (89% for the chaplin
expert that it learned from). Simulation only, exact knife state, one training run.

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

1. 240 minutes in five runs, as a single network: the first two simulations, then waits, then the ways out. This was the previous version.
2. 90 minutes in two runs with new teachers for the ways out: `catch_open_capped.pt`, which stays within the arm's limits, and
   `five_after_capped_catch.pt`, which practised from its grips. The policy lost about a percentage point in the catch.
3. 90 minutes as a mixture (`--mixture`, `config.json`). The networks of open, reverse close, rollover and the catch's fingers start as their teachers
   and stay so. The others start from the network of step 2, whose checkpoint is not in the repo.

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
