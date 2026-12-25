# Chaplin from a closed knife

The last stage of the chaplin: from a closed grip to the knife orbiting the index finger. Two networks, trained together:

- the **pickup policy** opens the knife so that the V between blade and safe handle lands on the index finger. It moves all 28
  joints and started as the reverse opening expert.
- the **chaplin expert** takes over once the finger is in the V. It started as [`../chaplin_release`](../chaplin_release/README.md)
  and corrects the circling controller below it.

4096 runs per start, success: still orbiting the finger 5 s after the finger is in the V.

| Start | Success | Also no contact with the cutting edge at any time |
|---|---|---|
| closed grips recorded with noise (dataset D) | 95.6% | 93.0% |
| after a close of the five-trick policy | 99.7% | 99.3% |
| after a reverse close of the five-trick policy | 99.9% | 99.8% |
| closed knife at rest | 99.4% | 97.9% |

About 5 turns per second. In an earlier check, half of the knives were on the finger within 0.42 s.

- `chaplin_pickup.pt`: both networks (`model`: pickup policy, `expert`: chaplin expert).
- `starts.pt`: the start states: 12,085 closed grips, and 5,721 states on the way to 83 moments in which the finger got into the V
  by accident, found in dataset D. Built by `make_pickup_starts.py`; the search for the moments is not in the repo.
- `config.json`: settings of the second run.

## Training

`train_pickup.py`, on one RTX PRO 6000:

1. 90 minutes, from `chaplin_release` and from the pickup policy of an earlier run that had failed (0%). That one had started as the
   reverse opening expert (`open_rev_chain.pt`), which is the script's default start; going there directly was not tried. Result: 93.7% from the recorded grips (1.5 s test), but only 51.7%
   without touching the edge. For the first 27 minutes it stayed below 4%.
2. A second run from there, with a higher cost for touching the edge. This is its checkpoint from minute 33. The run went on to
   60 minutes and reached 96.8% in the same test, against 95.6% here.

What made it work, compared with that earlier run: training both networks together; starting most
episodes on the recorded ways to the V; choosing those starts by their running success rate, so that they move back towards the
closed knife; and more time, with a small cost for running out of it. These were not tested one by one.

Limits: one spin direction, one seed, simulation only. The catch out of the spin is in [`../chaplin_exit`](../chaplin_exit/README.md). It is not a `play_policy.py` checkpoint; it is
the teacher in `distill_six.py`, and [`../six_tricks`](../six_tricks/README.md) does the same in one network.
