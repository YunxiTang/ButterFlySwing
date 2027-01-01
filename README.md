<h1 align="center">ButterFlySwing</h1>

<p align="center"><b>Butterfly-knife tricks with a dexterous robotic hand, learned in simulation and chained by a single policy</b></p>

<p align="center">
  <a href="https://github.com/google-deepmind/mujoco_warp"><img alt="Simulator: MuJoCo Warp" src="https://img.shields.io/badge/simulator-MuJoCo%20Warp-1f67bd"></a>
  <a href="pyproject.toml"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-1f67bd"></a>
  <a href="LICENSE"><img alt="License: CC BY-NC 4.0" src="https://img.shields.io/badge/license-CC%20BY--NC%204.0-565a5f"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#method">Method</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training">Training</a> ·
  <a href="paper/handover.pdf">Paper draft</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center"><img src="media/flip.gif" alt="The hand opens and closes the knife repeatedly" width="480"></p>

## Overview

A butterfly knife (balisong) has two handles that swing freely on hinges. A hand can move them only through contact and inertia, and it has to keep off the blade. ButterFlySwing teaches butterfly-knife tricks to a simulated 22-joint [Sharpa Wave hand](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) on a six-axis floating base, in [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

The repository contains two agents:

- **The six-trick policy** receives a command for each trick and chains the tricks in any feasible order. It is a mixture of small expert networks.
- **The zero-shot agent** receives only a reward function and performs the matching trick without further training. It is based on [TD-JEPA](https://arxiv.org/abs/2510.00739).

### Highlights

- **Six tricks in one policy:** open, close, reverse open, reverse close, rollover and the chaplin, in which the knife orbits the index finger.
- **Reliable sequences:** ten random lists of 6 to 10 tricks, each with all six and the chaplin last, are completed in 99.6% of 5,120 runs.
- **Spins inside a sequence:** the hand catches the knife out of the chaplin and continues. Lists of 9 to 12 tricks with two chaplins succeed in 95.3–97.5% of runs.
- **Included:** checkpoints with their test results, the training code, and a Blender pipeline for the videos.

## Results

All results are from simulation. The GIFs are slowed down: single tricks 4x, the sequence 2.5x, flips and all chaplins 2x, and the mid-air catch about 3x.

### Six-trick policy

<p align="center">
  <img src="media/tricks/six.gif" alt="All six tricks in one sequence" width="480"><br>
  <em>Reverse open, close, open, rollover, reverse close, chaplin (<a href="media/blender_six/six_02_small.mp4">video</a>)</em>
</p>

| ![Open](media/tricks/open.gif) | ![Close](media/tricks/close.gif) | ![Reverse open](media/tricks/open_rev.gif) |
|:---:|:---:|:---:|
| **Open** | **Close** | **Reverse open** |
| ![Reverse close](media/tricks/close_rev.gif) | ![Rollover](media/tricks/rollover.gif) | ![Chaplin](media/tricks/chaplin.gif) |
| **Reverse close** | **Rollover** | **Chaplin** |
| ![Flips](media/tricks/flip.gif) | ![Reverse flips](media/tricks/flip_rev.gif) | |
| **Flips** | **Reverse flips** | |

| Trick | Command | Starts from | Success of the policy | Success of the expert |
|---|---|---|---|---|
| Open | `open` | closed knife | 99.9% from rest, 100% after a trick | 99.6% |
| Close | `close` | open knife | 99.9–100% | 89.7% |
| Reverse open: the knife rolls the other way | `open_rev` | closed knife | 99.5% from rest, 100% after a trick | 99.1% |
| Reverse close: the knife rolls the other way | `close_rev` | open knife | 100% | 97.3% |
| Rollover: the open knife spins about its long axis | `rollover` | open knife | 100% (two full turns) | 99.6% (one full turn) |
| Chaplin: the knife orbits the index finger, 2.7 turns per second | `chaplin` | closed knife | 99.2% from rest, 99.8–99.9% after a trick | 99.3% from rest, 99.6–99.9% after a trick |
| Catch out of the chaplin, in 0.4 s (median) | `open`, `open_rev` | spinning knife | 99.5–99.7% | 99.2–99.4% |
| Flips: open and close in turn | `open`, `close` | closed knife at rest | 99.9% (three times) | 93.9% (once) |
| Reverse flips: reverse open and reverse close in turn | `open_rev`, `close_rev` | closed knife at rest | 99.2% (three times) | 90.4% (once) |

**Sequences.** After a chaplin, the catch and two more tricks succeed in 98.8–99.4% of 8,192 runs, depending on the tricks. Between two tricks the policy can wait: after 5 s without a new command, it still holds the knife in 98.6–100% of runs.

<details>
<summary><b>Test conditions and further videos</b></summary>

- **Policy:** a trick counts as a success if it is finished, turned the right way, and its end state is held for 0.1 s, in random sequences of tricks. Flips: 2,048 runs of six half-flips without a drop. Chaplin: 8,192 runs per start, still orbiting after 5 s. Lists of 9 to 12 tricks: six lists, 1,024 runs each. The full test is with the [checkpoint](checkpoints/balisong/six_tricks/README.md).
- **Experts:** one PPO expert per trick, two for the flips and the chaplin, and a separate one for the catch. The first five tricks and the flips are tested in 3 s episodes, which is longer and harder than the test of the policy. A dropped knife never counts as a success. See [ppo_experts](checkpoints/balisong/ppo_experts/README.md), [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md) and [chaplin_exit](checkpoints/balisong/chaplin_exit/README.md).
- **GIFs:** they show runs without blade contact. The chaplin is by the current policy, the others are by its first version, which could not yet catch the knife out of the chaplin or wait after a close.
- **Videos:** [chaplins inside a list of tricks](media/blender_exit/exit_x4_small.mp4) (earlier version, with a faster spin), [chaplin, open, close](media/blender_exit/chaplin_gentle_small.mp4), [6 s of reverse flips](media/blender_rev/flip_rev_small.mp4) (two experts), [12 s of flips](media/blender_long/studio/flip_long_small.mp4) (zero-shot agent).

</details>

### Zero-shot agent

The agent infers each trick from its reward function. Its training data does not contain the reverse tricks, the rollover or the chaplin yet.

| ![Hold](media/tricks/hold.gif) | ![Catch and open](media/tricks/catch_open.gif) |
|:---:|:---:|
| **Hold** | **Catch and open** |

| Task | Starts from | Success within 3 s |
|---|---|---|
| Open (`open`) | closed knife at rest | 99.4% |
| Hold (`hold`): keep the knife in the hand, usually after opening it | knife on the palm | 97.8% |
| Flips (`flip`): at least two half-flips | closed knife at rest | 94.8% |
| Close (`close`) | open knife in the hand | 88.8% |
| Catch and open (`open`) | knife in the air, handles at random angles | 35.7% (expert: 46.4%) |

The catch in the GIF is a rare good one: most knives in this test are already partly open, and few catches of a closed knife succeed.

### What makes the tricks chain

**Practice on handovers.** The same five-trick policy, which had only imitated the experts, was trained further in three ways, with 131 million steps each:

| Practice | One trick from its usual start | Ten tricks in a row |
|---|---|---|
| None (imitation only) | 87.6% | 5.6% |
| Single tricks from their usual starts | 99.7% | 0.5% |
| Single tricks, also from the grips that other tricks leave | 99.7% | 79.9% |
| Whole sequences | 99.1% | **96.4%** |

The three rows with practice are means over three training seeds.

**A large enough policy.** Five versions of the six-trick policy were trained equally long, with the same teachers:

| Structure | Weights | Seeds | Chaplin from rest | Lists of 9–12 tricks with two chaplins: average (range) |
|---|---|---|---|---|
| Small single network | 0.8 M | 3 | 63.4% | 64% (59–70%) |
| Wide single network | 2.9 M | 1 | 80.3% | 87% (83–90%) |
| Large single network | 6.3 M | 3 | 91.0% | 93% (91–96%) |
| Mixture, partly copied from the teachers | 5.9 M | 3 | 92.1% | 91% (87–93%) |
| Mixture, all networks trained | 6.5 M | 1 | 89.5% | 94% (93–95%) |

Ranges cover the six lists and all seeds. The small network is mainly too small: a single network as large as the mixture does at least as well, so separate networks are not necessary. The mixture's advantage is practical, since most tricks use only one of its small networks, about an eighth the size of the large one. The included policy is a mixture. It learned from a different version of the chaplin teacher and is not one of these five.

We also trained the large network with the teachers of the included policy, in the same three stages, and gave both the same tests (one seed each):

| Test | Included mixture | Large single network |
|---|---|---|
| Chaplin from rest | 99.2% | 99.3% |
| Catch, then two more tricks | 98.8–99.4% | 98.7–99.2% |
| Lists of 6–10 tricks, chaplin last | 99.6% | 99.1% |
| Lists of 9–12 tricks with two chaplins: average (range) | 96.1% (94.7–97.3%) | 94.9% (93.4–96.6%) |

For the last row, the mixture was tested again next to the large network, which gave a slightly different range than the 95.3–97.5% above. The large network does nearly as well. The mixture's small lead may be chance, or come from its last teacher, which had practised on grips that the mixture left. The included policy stays the mixture. The details are in the [paper draft](paper/handover.pdf).

### New spins (in progress)

| ![Thumb chaplin](media/tricks/thumb_spin.gif) | ![Reverse chaplin](media/tricks/chaplin_rev.gif) |
|:---:|:---:|
| **Thumb chaplin** | **Reverse chaplin** |

| Trick | Turns per second | Still spinning after 6 s |
|---|---|---|
| Thumb chaplin: the knife orbits the thumb instead of the index finger | 4.3 | 97.3% |
| Reverse chaplin: the knife orbits the index finger the other way round | 4.5 | 98.7% |

Each is a new expert, tested in 8,192 runs. They start with the knife already spinning on the finger and cannot catch it afterwards. Both accelerate the hand harder than we assume a robot arm could. They are not part of the six-trick policy. Checkpoints: [thumb_chaplin](checkpoints/balisong/thumb_chaplin/README.md) and [chaplin_reverse](checkpoints/balisong/chaplin_reverse/README.md).

### Trick status

☒ done, ☐ to do. *Works*: at least one policy performs the trick in simulation. *One policy*: the six-trick policy performs it. The remaining tricks come from [this tutorial](https://www.youtube.com/watch?v=15D_LWIguL8), with the steps needed to connect them.

| Trick | Works | One policy | Notes |
|---|:---:|:---:|---|
| Open | ☒ | ☒ | 99.9% from rest |
| Close | ☒ | ☒ | 99.9–100% |
| Reverse open | ☒ | ☒ | 99.5% from rest |
| Reverse close | ☒ | ☒ | 100% |
| Rollover | ☒ | ☒ | 100% |
| Chaplin | ☒ | ☒ | 99.2% from rest |
| Catch out of the chaplin | ☒ | ☒ | 99.5–99.7% |
| Flips | ☒ | ☒ | 99.9% |
| Reverse flips | ☒ | ☒ | 99.2% |
| Thumb chaplin | ☒ | ☐ | 97.3%, from a knife already spinning on the thumb |
| Reverse chaplin | ☒ | ☐ | 98.7%, from a knife already spinning on the finger |
| Index-to-thumb pass | ☐ | ☐ | from the chaplin to the thumb chaplin; in tests the thumb takes the knife in 90% of tries, but the spin then stops |
| Onto the thumb and off it again | ☐ | ☐ | start the thumb chaplin from the hand, and catch the knife afterwards |
| Thumb rollover | ☐ | ☐ | a first attempt did not work |
| Behind the 8 ball | ☐ | ☐ | chaplin, thumb chaplin, thumb rollover and catch in one go |
| Aerial | ☐ | ☐ | throw and catch; best so far 44% caught |
| Full twirl | ☐ | ☐ |  |
| Fan | ☐ | ☐ |  |
| Helix | ☐ | ☐ |  |
| Blender | ☐ | ☐ |  |
| Ladder | ☐ | ☐ |  |
| Reverse behind the 8 ball | ☐ | ☐ | also needs a reverse thumb chaplin |

## Method

### Six-trick policy

1. **Experts.** PPO trains one expert per trick.
2. **Imitation.** One policy learns from all experts while it controls the simulation itself ([distill_commanded.py](scripts/balisong/distill_commanded.py), [distill_six.py](scripts/balisong/distill_six.py)).
3. **Handovers.** Each trick ends in a grip that the next expert may never have seen. The policy therefore practises on random sequences ([ppo_commanded.py](scripts/balisong/ppo_commanded.py)) and on the grips that a catch leaves behind.
4. **Mixture of experts.** The policy has one small network per trick, selected by the command, and two for the catch, switched on by a learned classifier. From the outside it is one policy, with one observation, one command and 28 joint targets ([architecture](checkpoints/balisong/six_tricks/README.md)).

<details>
<summary><b>Training history of the policy</b></summary>

1. One PPO expert is trained per trick.
2. One policy imitates the first five experts while it controls the simulation itself.
3. PPO on random sequences fixes transitions that the experts do not know either. The result is the [five-trick policy](checkpoints/balisong/five_tricks/README.md).
4. The chaplin is added by imitation, with the five-trick policy and the chaplin experts as teachers.
5. A catch expert learns to bring the spinning knife back into the palm, and the five-trick policy practises from the grips that this leaves. The motion of the hand base is capped in this training. Both then teach the six-trick policy in its own spins ([chaplin_exit](checkpoints/balisong/chaplin_exit/README.md)). A finished trick often stays commanded for up to 4 s, so that the policy learns to wait.
6. The single network is split into one per trick and two for the catch, and trained further. The single network lost about one knife in 80 in the capped catch, the mixture about one in 300.
7. The chaplin experts are retrained with a tighter cap on the hand base. The knife then turns half as fast, and the old catch failed on two thirds of these spins. The catch and the tricks after it therefore practise again, and the six-trick policy learns from the new teachers.

</details>

<details>
<summary><b>Learning the chaplin backwards</b></summary>

No expert ever performed a chaplin by chance, so it was learned backwards, from the spin towards the closed knife:

| The expert starts from | Success | Checkpoint |
|---|---|---|
| the knife already spinning on the finger | 98–99% | [chaplin](checkpoints/balisong/chaplin/README.md) |
| the knife hanging on the finger for 0.4–0.8 s | 67.7% <sup>a</sup> | [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md) |
| the fingertip in the V between blade and safe handle, the other fingers still gripping the handle | 91.6% <sup>b</sup> | [chaplin_release](checkpoints/balisong/chaplin_release/README.md) |
| a closed knife, in grips recorded with noise | 95.6% <sup>c</sup> | [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md) |

First three rows: 6 s tests. Success means still on the finger at the end, at least one turn per second in the second half, and no contact with the cutting edge.

<sup>a</sup> Many of these knives fall within a fraction of a second whatever the hand does. Right after the knife is placed on the finger, success is 99.7%.<br>
<sup>b</sup> For selected ways of opening the fingers, found by random search. That part (0.4 s) is not learned.<br>
<sup>c</sup> Still orbiting 5 s after the finger is in the V. In 93.0% of runs the hand also never touches the edge.

</details>

### Zero-shot agent

1. **Data.** The experts are rolled out with noise and chained, which gives 5.9 million transitions without reward labels.
2. **Training.** [TD-JEPA](https://arxiv.org/abs/2510.00739) is trained on this data without rewards.
3. **Inference.** A reward function is turned into a task vector by least squares, and the agent performs the trick with no further training.

## Installation

Requirements: Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone -b balisong https://github.com/YunxiTang/ButterFlySwing.git
cd ButterFlySwing
uv sync --all-extras
source .venv/bin/activate
bash scripts/balisong/fetch_sharpa.sh   # hand model (Apache-2.0), into third_party/
```

Set `MUJOCO_GL=egl` to render without a display. To select a GPU, set `CUDA_VISIBLE_DEVICES`.

## Quick start

**View the scene** in the MuJoCo viewer:

```bash
python -m scripts.balisong.view_scene --knife_state open
```

**Test the six-trick policy** on random sequences of tricks and on chaplins:

```bash
MUJOCO_GL=egl python -m scripts.balisong.distill_six --eval checkpoints/balisong/six_tricks/six_tricks.pt
```

**Render a sequence.** This exports ten random sequences and renders one with [Blender](https://www.blender.org) 4.5. To choose the list of tricks yourself, use `export_exit`.

```bash
MUJOCO_GL=egl python -m scripts.balisong.export_six --out_dir runs/six_clips
blender -b -P scripts/balisong/blender_render.py -- --clip_dir runs/six_clips --clip six_01 --out runs/six_clips/six_01.mp4 \
    --preset studio --width 1280 --height 960 --margin 0.95 --speed 0.4 --samples 64 --captions
```

**Play a single expert** as a slow-motion video:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_policy \
    --checkpoint checkpoints/balisong/ppo_experts/open.pt --out runs/open_expert.mp4
```

<details>
<summary><b>Chaplin expert and zero-shot agent</b></summary>

Test the chaplin expert that lets go of the handle, and render its median and worst rollouts to `runs/chaplin_play`:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin \
    --checkpoint checkpoints/balisong/chaplin_release/chaplin_release.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```

The chaplin scripts look for the hand model in `../third_party` by default and need this `--sharpa_root`. The six-trick scripts and `train_pickup.py` do not.

The zero-shot agent infers each trick from labelled transitions, so it also needs dataset C. The dataset is not in the repository; generate it first (step 2 under [Training](#training)).

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_zero_shot \
    --model checkpoints/balisong/td_jepa_c_bc3/model --out_dir runs/zero_shot_videos
```

</details>

## Training

### Experts and zero-shot agent

```bash
# 1. Experts (16,384 parallel environments)
python -m scripts.balisong.train_ppo --task open --total_steps 1_000_000_000 --env.num_envs 16384

# 2. Dataset C, from the included experts
python -m scripts.balisong.generate_dataset_c \
    --open_checkpoint checkpoints/balisong/ppo_experts/open.pt \
    --close_checkpoint checkpoints/balisong/ppo_experts/close.pt

# 3. Zero-shot agent, with an evaluation every 250,000 updates
MUJOCO_GL=egl python -m scripts.train.proprio.launch_td_jepa_balisong --datasets balisong_c --bc_coeff 3.0
```

The closing expert must start from open grips, so training it and generating dataset C both need a start-state file. [make_start_bank.py](scripts/balisong/make_start_bank.py) builds it from the opening expert. The included experts went through several rounds of fine-tuning, listed in their [notes](checkpoints/balisong/ppo_experts/README.md).

### Chaplin and six-trick policy

```bash
# Pickup policy and chaplin expert, trained together from closed grips: 90 minutes, then with a higher cost for touching the edge
python -m scripts.balisong.train_pickup --out runs/chaplin_pickup/j1 --take_bonus 0.3 --edge_penalty 0.1 --minutes 90
python -m scripts.balisong.train_pickup --out runs/chaplin_pickup/j2 --init runs/chaplin_pickup/j1/latest.pt \
    --take_bonus 0.3 --edge_penalty 1.5 --demo_share 0.2 --minutes 60

# The same chaplin at a speed that an arm could follow
python -m scripts.balisong.train_pickup --out runs/chaplin_gentle/g1 --init runs/chaplin_pickup/j2/latest.pt --demo_share 0.2 \
    --take_bonus 0.3 --edge_penalty 1.5 --arm_share 0.8 --spin_steps 300 --wrist_penalty 0.05 --minutes 120

# The six-trick policy as a single network, from the included five-trick policy, chaplin experts and catch expert (the defaults)
python -m scripts.balisong.distill_six --run_dir runs/six/d1 --minutes 120 --base_weight 4 --chaplin_base_weight 4 --catch_weight 5 --exit_back 0.5
# ... then as a mixture
python -m scripts.balisong.distill_six --run_dir runs/six/m1 --init runs/six/d1/latest.pt --mixture --minutes 90 --updates 150 --lr 3e-4 \
    --teacher_share 0.1 --p_again 0.2 --base_weight 4 --chaplin_base_weight 4 --catch_weight 5 --exit_back 0.5
```

To train one large network with the teachers of the published mixture and test both on the same lists, run `bash scripts/balisong/train_six_large.sh`. It took just under 4 hours on an RTX PRO 6000; with `DRY=1` it only checks that everything runs, in about 5 minutes.

All the included results come from runs that continued earlier ones, and we did not train the six-trick policy in one go; the notes with the [chaplin](checkpoints/balisong/chaplin_pickup/README.md) and the [six-trick policy](checkpoints/balisong/six_tricks/README.md) have the details. The stages before that are described with their checkpoints: [chaplin](checkpoints/balisong/chaplin/README.md), [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md), [chaplin_release](checkpoints/balisong/chaplin_release/README.md).

## Repository structure

| Path | Contents |
|---|---|
| [metamotivo/envs/balisong](metamotivo/envs/balisong) | hand and knife model, GPU environment, tasks and rewards |
| [metamotivo/evaluations/balisong.py](metamotivo/evaluations/balisong.py) | zero-shot evaluation and trick rewards |
| [scripts/balisong](scripts/balisong) | expert training, data generation, playback, Blender rendering, world-model experiments |
| [checkpoints/balisong/six_tricks](checkpoints/balisong/six_tricks/README.md) | the six-trick policy, with test results |
| [checkpoints/balisong/six_large](checkpoints/balisong/six_large/README.md) | inputs for training one large network (no trained policy) |
| [checkpoints/balisong/five_tricks](checkpoints/balisong/five_tricks/README.md) | the five-trick policy that it grew out of |
| [checkpoints/balisong/td_jepa_c_bc3](checkpoints/balisong/td_jepa_c_bc3/README.md) | the zero-shot agent |
| [checkpoints/balisong/ppo_experts](checkpoints/balisong/ppo_experts/README.md) | one expert per trick, with test results |
| [checkpoints/balisong/chaplin](checkpoints/balisong/chaplin/README.md), [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md), [chaplin_release](checkpoints/balisong/chaplin_release/README.md), [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md), [chaplin_exit](checkpoints/balisong/chaplin_exit/README.md) | the chaplin experts and the way out of it, with test results |
| [checkpoints/balisong/thumb_chaplin](checkpoints/balisong/thumb_chaplin/README.md), [chaplin_reverse](checkpoints/balisong/chaplin_reverse/README.md) | the experts for the two new spins, with test results |
| [paper](paper) | paper draft |

## Limitations

- **Simulation only.** The policy observes the exact state of the knife, and the contact parameters are not matched to a real knife.
- **Arm limits.** We assume that a robot arm can move the hand at up to 1.7 m/s and 13 m/s², and turn it at up to 2.5 rad/s and 25 rad/s². The spin of the chaplin stays within these limits, and the catch exceeds them in 7–8% of steps. The first five tricks exceed them in 37% of steps, and the move that brings the knife onto the finger (about 0.4 s) in most steps.
- **Blade contact.** It is penalised but still happens. The edge or tip touches the hand in 1–1.6% of catches out of the chaplin; in the first five tricks, the blade does so in 0.1% of steps.
- **Mid-air catches.** Catching a thrown knife is unreliable.
- **Closing after a catch.** A close right after the catch out of the chaplin gets stuck in about 1% of runs.
- **Seeds.** Results come from one training seed per configuration, except for the comparison of practice and three of the five networks in the comparison of sizes, which have three.

## Citation

If you use this repository, please cite it as:

```bibtex
@misc{tang2026butterflyswing,
  title={ButterFlySwing: Butterfly-Knife Tricks with a Dexterous Robotic Hand},
  author={Tang, Yunxi},
  year={2026},
  howpublished={\url{https://github.com/YunxiTang/ButterFlySwing}}
}
```

If you use the learning algorithm of the zero-shot agent, please also cite TD-JEPA:

```bibtex
@article{bagatella2025td,
  title={TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning},
  author={Bagatella, Marco and Pirotta, Matteo and Touati, Ahmed and Lazaric, Alessandro and Tirinzoni, Andrea},
  journal={arXiv preprint arXiv:2510.00739},
  year={2025}
}
```

## Acknowledgements

ButterFlySwing is developed by Yunxi Tang at The Chinese University of Hong Kong. It builds on:

| Project | Used for |
|---|---|
| [TD-JEPA](https://github.com/facebookresearch/td_jepa) (Meta FAIR) | the learning algorithm and training code; this repository is a fork of it |
| [Meta Motivo](https://github.com/facebookresearch/metamotivo) (Meta FAIR) | the codebase that TD-JEPA is based on |
| [Sharpa Wave hand models](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) (Sharpa Robotics) | the robotic hand |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Google DeepMind and NVIDIA) | GPU physics simulation |
| [SuperMimic](https://arxiv.org/abs/2610.28480) (Liao et al.) | the idea behind our world-model experiments, which use our own code |
| [Blender](https://www.blender.org) | video rendering |

## License

This project is released under CC BY-NC 4.0, inherited from TD-JEPA; see [LICENSE](LICENSE). The Sharpa hand model is downloaded separately and is licensed under Apache-2.0.
