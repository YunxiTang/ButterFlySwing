# Reverse chaplin expert

The knife orbits the index finger in the opposite direction to the [chaplin](../chaplin/README.md), and with its other face outward.

| 6 s test, free pivots, 8,192 random starts | `chaplin_reverse.pt` |
|---|---|
| Success (on the finger at the end, at least 1 turn/s in the second half, no edge contact) | 98.7% |
| Median turns | 26.7 |
| Median speed | 4.5 turns/s |

- `chaplin_reverse.pt`: PPO policy. It corrects the circling controller, and moves the hand base and the index finger only.
- The circling controller is the one of the chaplin, [controller.pt](../chaplin/controller.pt), which holds settings for both directions and both faces.
- `config.json`: training settings.

Trained for 30 minutes on one GPU, with the pivots loosened as for the chaplin.

Limits:

- Every episode starts with the knife already spinning on the finger. The policy cannot bring the knife there, and cannot catch it afterwards.
- The hand base accelerates harder than the 13 m/s² that we assume for a robot arm in 87% of the steps.
- One spin direction, one knife orientation, one seed, simulation only. It is not part of the six-trick policy.
- Because the other face is outward, the moves onto the finger and off it that we trained for the chaplin do not fit this spin.

It is not a `play_policy.py` checkpoint; use:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin_reverse/chaplin_reverse.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/chaplin_reverse
```

To retrain:

```bash
python -m scripts.balisong.train_chaplin --combos 3 --controller checkpoints/balisong/chaplin/controller.pt --minutes 30 --eval_every 4 \
    --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/chaplin_reverse
```
