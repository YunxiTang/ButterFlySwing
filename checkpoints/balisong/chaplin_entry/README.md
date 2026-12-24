# Chaplin expert that starts the spin itself

Continues from [`../chaplin/chaplin.pt`](../chaplin/README.md). The knife starts hanging still over the index finger; the
hand swings it up in one big sweep and then keeps it circling, with smaller and smaller circles.

6 s tests on free pivots, 1024 random starts each. Success: on the finger at the end, at least 1 turn/s in the second
half, no edge contact.

| Start | Policy | Success | Median turns |
|---|---|---|---|
| hanging still | `chaplin_entry.pt` | 96.9% | 25.4 |
| hanging still | `../chaplin/chaplin.pt` | 0% (2048 starts) | 0.1 |
| already spinning | `chaplin_entry.pt` | 95.6% | 26.4 |
| already spinning | `../chaplin/chaplin.pt` | 98-99% (two runs) | 25.1 |

Trained for 40 minutes on one RTX 5080 (this is the best checkpoint by turns from hanging still). Starts got slower step
by step, from the usual spin down to none, each time 70% of the slowest ones lasted the whole 3 s episode.

Limits: the knife is placed on the finger, so getting there from an open grip is not covered; one spin direction, one knife
orientation, one seed, simulation only. It is not a `play_policy.py` checkpoint; use:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin_entry/chaplin_entry.pt
```

The training command is at the top of `scripts/balisong/train_chaplin.py`.
