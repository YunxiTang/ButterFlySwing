# Chaplin expert that starts the spin itself

Continues from [`../chaplin/chaplin.pt`](../chaplin/README.md). The knife hangs over the index finger; the hand swings it
up in one big sweep and then keeps it circling, with smaller and smaller circles.

6 s tests on free pivots, 1024 random starts each. Success: on the finger at the end, at least 1 turn/s in the second
half, no edge contact.

| Start | This policy | First version (`56cf627`) |
|---|---|---|
| has hung for 0.4-0.8 s, finger level | 67.7% | 0.8% |
| just placed, not moving, finger 30° up | 99.7% | 97.1% |
| already spinning | 96.9% | 95.6% |

**Correction:** the first version of this page gave 96.9% "from hanging still". That was only true if the hand swung right
after the knife was placed on the finger: after 0.1 s of hanging it was 89%, after 0.2 s 51%, from 0.4 s on 0%.

Most of the failures in the first row are knives that would not have stayed on the finger anyway. In an earlier test,
starts where the knife stays on for at least 1.5 s if the hand does nothing (52% of them) succeeded in 98% of the cases,
and those where it falls within 0.2 s never did.

What changed: in training, 70% of the starts have now hung for up to 0.8 s. Meanwhile the finger is level, because the
hanging knife slides down a finger that points 30° up; the hand raises it while it swings. 40 minutes on one RTX 5080,
after a shorter run without the level finger.

Limits: the knife is put on the finger, so getting there from an open grip is not covered; one spin direction, one knife
orientation, one seed, simulation only. It is not a `play_policy.py` checkpoint; use (`--start_speed 0` for the second
row, `1` for the third):

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin_entry/chaplin_entry.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```

Trained with `scripts/balisong/train_chaplin.py --entry --settle 0.8`; all settings are in `config.json`.
