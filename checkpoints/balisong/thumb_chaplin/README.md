# Thumb chaplin expert

The knife orbits the thumb instead of the index finger. The thumb sits in the corner of the V between the folded blade's spine and the safe handle, as the index finger does in the [chaplin](../chaplin/README.md).

| 6 s test, free pivots, 8,192 random starts | `thumb_chaplin.pt` |
|---|---|
| Success (on the finger at the end, at least 1 turn/s in the second half, no edge contact) | 97.3% |
| Median turns | 25.8 |
| Median speed | 4.3 turns/s |

- `thumb_chaplin.pt`: PPO policy. It corrects the circling controller, and moves the hand base and the thumb only.
- `controller.pt`: the circling controller, tuned by `chaplin_feasibility.py` with stiff pivots and the thumb 45 degrees up.
- `config.json`: training settings.

Trained for 30 minutes on one GPU. As for the chaplin, the handle pivots start stiff (2 N m) and loosen to the knife model's own friction (8e-4 N m) as the policy improves.

Limits:

- Every episode starts with the knife already spinning on the finger. The policy cannot bring the knife there, and cannot catch it afterwards.
- The hand base accelerates harder than the 13 m/s² that we assume for a robot arm in 99% of the steps.
- One spin direction, one knife orientation, one seed, simulation only. It is not part of the six-trick policy.

It is not a `play_policy.py` checkpoint; use:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/thumb_chaplin/thumb_chaplin.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/thumb_chaplin
```

To retrain:

```bash
python -m scripts.balisong.chaplin_feasibility --controllers locked --generations 30 --seconds 2 --finger thumb --finger_up 45 \
    --hinge_friction 2.0 --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/chaplin_feasibility/thumb_up45
python -m scripts.balisong.train_chaplin --finger thumb --finger_up 45 --combos 0 --minutes 30 --eval_every 4 \
    --controller runs/chaplin_feasibility/thumb_up45/locked.pt --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/thumb_chaplin
```
