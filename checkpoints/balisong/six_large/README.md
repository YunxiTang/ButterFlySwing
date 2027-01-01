# Inputs for training one large network

[train_six_large.sh](../../../scripts/balisong/train_six_large.sh) trains a single network of 6.3 million weights with the teachers of the published [six-trick policy](../six_tricks/README.md), to compare the two. This folder holds the inputs that are not stored with another checkpoint. It contains no trained large network.

| File | Contents |
|---|---|
| `start.pt` | the small six-trick network that the published policy also started from |
| `five_gentle.pt` | the teacher for the first five tricks in the second stage |
| `lists.txt` | the six lists of tricks, with two chaplins each, that both policies are tested on |
