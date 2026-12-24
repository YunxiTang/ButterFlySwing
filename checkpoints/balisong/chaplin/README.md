# Chaplin expert

The knife orbits the index finger, which sits in the corner of the V between the folded blade's spine and the safe handle.

| 6 s test, free pivots, 1024 random starts | Circling controller alone | `chaplin.pt` |
|---|---|---|
| Success (on the finger at the end, at least 1 turn/s in the second half, no edge contact) | 0% | 98.6% |
| Median turns | 0.3 | 25.1 |

The controller's figures are from the start of training (8192 starts, another seed).

- `chaplin.pt`: PPO policy. It corrects the circling controller, and moves the hand base and the index finger only.
- `controller.pt`: the circling controller, tuned by `chaplin_feasibility.py` with stiff pivots and the finger 30 degrees up.
- `config.json`: training settings.

Trained for about 21 minutes on one RTX 5080. The handle pivots start stiff (2 N m) and loosen to the knife model's own
friction (8e-4 N m) as the policy improves; stopped by hand before the hour was up.

Limits: every episode starts with the knife already spinning on the finger (no entry from a grip yet); one spin direction,
one knife orientation, one seed, simulation only. It is not a `play_policy.py` checkpoint; use:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin/chaplin.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```

To retrain:

```bash
python -m scripts.balisong.chaplin_feasibility --controllers locked --generations 30 --seconds 2 --finger_up 30 \
    --hinge_friction 2.0 --out runs/chaplin_feasibility/up30_stiff
python -m scripts.balisong.train_chaplin --combos 0
```

The scripts look for the hand model in `../third_party/sharpa-urdf-usd-xml`; change it with `--sharpa_root`.
