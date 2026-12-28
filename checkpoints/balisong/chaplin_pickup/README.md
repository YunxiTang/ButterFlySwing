# Chaplin from a closed knife

The last stage of the chaplin: from a closed grip to the knife orbiting the index finger. Two networks, trained together:

- the **pickup policy** opens the knife so that the V between blade and safe handle lands on the index finger. It moves all 28
  joints and started as the reverse opening expert.
- the **chaplin expert** takes over once the finger is in the V. It started as [`../chaplin_release`](../chaplin_release/README.md)
  and corrects the circling controller below it.

There are two versions. The **gentler** one is in use; it was trained from the first one with a cap on the motion of the hand base, so that an arm
could follow the spin. 4096 runs per start, success: still orbiting the finger 5 s after the finger is in the V.

| Gentler version, start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| closed grips recorded with noise (dataset D) | 96.5% | 95.7% |
| after a close of the six-trick policy | 99.6% | 99.6% |
| after a reverse close of the six-trick policy | 99.9% | 99.9% |
| closed knife at rest | 99.3% | 99.0% |

| | First version | Gentler version |
|---|---|---|
| Turns per second | 5.2 | 2.7 |
| Steps of the spin beyond what we assumed an arm could do (`ARM_LIMITS`) | 89% | 0.0% |
| Steps on the way onto the finger beyond it | 98-100% | 97-98% |

The way onto the finger, about 0.4 s, had no cap, and an arm could not follow it. The spin, not the way in, is what the cap changed.

| First version, start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| closed grips recorded with noise (dataset D) | 95.6% | 93.0% |
| after a close of the five-trick policy | 99.7% | 99.3% |
| after a reverse close of the five-trick policy | 99.9% | 99.8% |
| closed knife at rest | 99.4% | 97.9% |

With closed grips of the six-trick policy instead of the five-trick one, the edge touched the hand far more often after a close: only 71.4% of the
runs were without it. The gentler version does not have this problem.

- `chaplin_pickup_gentle.pt`: both networks of the gentler version (`model`: pickup policy, `expert`: chaplin expert). The expert was
  trained together with the cap, `trim_base` in `metamotivo/envs/balisong/warp_env.py`, which `train_pickup.py` and `distill_six.py` apply.
- `chaplin_pickup.pt`: both networks of the first version.
- `starts.pt`: the start states: 12,085 closed grips, and 5,721 states on the way to 83 moments in which the finger got into the V
  by accident, found in dataset D. Built by `make_pickup_starts.py`; the search for the moments is not in the repo.
- `config.json`: settings of run 2 below.

## Training

`train_pickup.py`, on one RTX PRO 6000:

1. 90 minutes, from `chaplin_release` and from the pickup policy of an earlier run that had failed (0%). That one had started as the
   reverse opening expert (`open_rev_chain.pt`), which is the script's default start; going there directly was not tried. Result: 93.7% from the recorded grips (1.5 s test), but only 51.7%
   without touching the edge. For the first 27 minutes it stayed below 4%.
2. A second run from there, with a higher cost for touching the edge. This is its checkpoint from minute 33. The run went on to
   60 minutes and reached 96.8% in the same test, against 95.6% here.
3. The gentler version, 120 minutes from there with a cap on the hand base during the spin. The cap is computed from the observation. It started at
   3 times the limits and got tighter, down to 0.8 times after about 50 minutes, each time at least 85% of the spins that began with a closed knife still lasted.
   This is the checkpoint from minute 97:

   ```bash
   python -m scripts.balisong.train_pickup --init checkpoints/balisong/chaplin_pickup/chaplin_pickup.pt --demo_share 0.2 \
       --take_bonus 0.3 --edge_penalty 1.5 --arm_share 0.8 --spin_steps 300 --wrist_penalty 0.05 --out runs/chaplin_gentle/g1
   ```

What made it work, compared with that earlier run: training both networks together; starting most
episodes on the recorded ways to the V; choosing those starts by their running success rate, so that they move back towards the
closed knife; and more time, with a small cost for running out of it. These were not tested one by one.

Limits: one spin direction, one seed, simulation only. The catch out of the spin is in [`../chaplin_exit`](../chaplin_exit/README.md). It is not a `play_policy.py` checkpoint; it is
the teacher in `distill_six.py`, and [`../six_tricks`](../six_tricks/README.md) does the same in one network.
