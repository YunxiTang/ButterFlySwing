# Chaplin expert that lets go of the handle first

One step before [`../chaplin_entry`](../chaplin_entry/README.md): the V between blade and bite handle sits on the index
finger and the other fingers still grip the safe handle. The fingers let go, the knife hangs, and the hand swings it up and
keeps it circling.

6 s tests on free pivots. Success: on the finger at the end, at least 1 turn/s in the second half, no edge contact.

| Start | Success | Starts |
|---|---|---|
| handle gripped, kinds of grip not used in training | 91.6% (92.9% in the test after training) | 1024 (8192) |
| knife has hung for 0.4-0.8 s | 71.0% | 8192 |

**How to read this:** the first 0.4 s, in which the fingers open, are not learned. Each start in `releases.pt` comes with an
opening pose, found by random search, after which the knife hangs on the finger for at least 1.2 s if the hand does nothing
more; only about 1% of random openings do that twice. The policy takes over after the 0.4 s. So this is the success for
selected ways of letting go, not for any grip.

How it was made:

1. `make_chaplin_grips.py`: grips with the V on the finger. `make_chaplin_releases.py`: ways to let go (2105, from 120 kinds
   of grip; a fifth of the kinds is kept for testing).
2. `distill_chaplin.py`: the swing-up expert copied into a policy that can move all fingers.
3. `train_chaplin.py --grips`: 7 minutes with releases that were only checked for 0.4 s, then 7 minutes with these
   (54.3% before, 72.5% after), then 40 minutes more. Its settings are in `config.json`. This is the checkpoint from
   minute 23, the best in the regular test on the kept-aside grips; that test was also used to choose it. Later ones were
   at 90-91% there while the training starts still improved, so more kinds of grip would help more than more time.

To train again or go on, two more files are here:

- `student.pt`: the copied swing-up from step 2, where step 3 starts (`train_chaplin.py --init`).
- `grips.pt`: the grips from step 1 that `releases.pt` was made from (`make_chaplin_releases.py --grips`,
  `chaplin_pickup_check.py --route closed --grips`).

Limits: getting from an open grip to this grip is not covered; one spin direction, one knife orientation, one seed,
simulation only. It is not a `play_policy.py` checkpoint; use:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin --checkpoint checkpoints/balisong/chaplin_release/chaplin_release.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```
