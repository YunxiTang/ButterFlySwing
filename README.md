# ButterFlySwing

**A simulated robotic hand that does butterfly-knife (balisong) tricks: one policy for all of them, and an agent that is asked for a trick only by its reward function.**

![Repeated zero-shot flips](media/flip.gif)

A 22-joint [Sharpa Wave hand](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) on a six-axis floating base handles a knife with two free hinges. The hand can move the hinges only through contact and inertia, and it must keep off the blade. Everything runs in simulation, in [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

How the zero-shot agent works:

1. **Experts.** PPO trains one policy per trick, such as opening and closing.
2. **Data.** The experts are rolled out with noise and chained (open, close, open, ...), giving 5.9 million transitions without reward labels.
3. **One agent.** [TD-JEPA](https://arxiv.org/abs/2510.00739) is trained on this data without rewards.
4. **Tricks on request.** A reward function is turned into a task vector by least squares, and the agent performs the trick with no further training.

## Supported tricks

All of them are in simulation, and the GIFs are slowed down (tricks 4x, flips and chaplin 2x, catch about 3x).

### One policy, five tricks

One policy is told which trick to do and can chain them in any order that makes sense: a closed knife is opened, an open one closed or rolled.

| | Trick | Starts from | Success [1] | Expert alone [2] |
|---|---|---|---|---|
| ![Open](media/tricks/open.gif) | **Open** (`open`) | closed knife | 99.6% from rest, 100% after a trick | 99.6% |
| ![Close](media/tricks/close.gif) | **Close** (`close`) | open knife | 99.9-100% | 89.7% |
| ![Reverse open](media/tricks/open_rev.gif) | **Reverse open** (`open_rev`): the knife rolls the other way | closed knife | 99.5% from rest, 100% after a trick | 99.1% |
| ![Reverse close](media/tricks/close_rev.gif) | **Reverse close** (`close_rev`): the knife rolls the other way | open knife | 100% | 97.3% |
| ![Rollover](media/tricks/rollover.gif) | **Rollover** (`rollover`): the open knife spins about its long axis in the fingers | open knife | 100% (two full turns) | 99.6% (one full turn) |
| ![Flips](media/tricks/flip.gif) | **Flips**: open and close in turn | closed knife at rest | 99.9% (3 x open and close) | 93.9% (2 half-flips) |
| ![Reverse flips](media/tricks/flip_rev.gif) | **Reverse flips**: reverse open and reverse close in turn | closed knife at rest | 99.2% (3 x open and close) | 90.4% (2 half-flips) |

Longer videos: [all five tricks in one go](media/blender_rev/all_tricks.mp4) (an earlier version of the policy), [12 s of flips](media/blender_long/studio/flip_long_small.mp4) (zero-shot agent), [6 s of reverse flips](media/blender_rev/flip_rev_small.mp4) (two experts).

[1] The trick is finished, turned the right way, and its end state held for 0.1 s, in random sequences of tricks; flips: 1024 runs of six half-flips without a drop. The policy then expects the next command: made to wait after a reverse open, it sometimes loses the knife. It was trained by imitating the experts ([distill_commanded.py](scripts/balisong/distill_commanded.py)), then with PPO ([ppo_commanded.py](scripts/balisong/ppo_commanded.py)). The policy and its full test are in [checkpoints/balisong/five_tricks](checkpoints/balisong/five_tricks/README.md).

[2] One PPO expert per trick (two for the flips), in 3 s episodes, a longer and so harder test than [1]. A dropped knife never counts as a success. The experts are in [checkpoints/balisong/ppo_experts](checkpoints/balisong/ppo_experts/README.md).

### Zero-shot agent

The TD-JEPA agent gets each trick only as a reward function. It knows the usual tricks so far; the reverse ones and the rollover are not in its training data yet.

| | Trick | Starts from | Success in 3 s |
|---|---|---|---|
| ![Hold](media/tricks/hold.gif) | **Hold** (`hold`): keep the knife in the hand; it usually opens it first | knife on the palm | 97.8% |
| ![Catch and open](media/tricks/catch_open.gif) | **Catch and open** (`open`) | knife in the air, handles at random angles | 35.7% (expert: 46.4%) |
| as above | **Open** (`open`) | closed knife at rest | 99.4% |
| as above | **Close** (`close`) | open knife in the hand | 88.8% |
| [video above](media/flip.gif) | **Flips** (`flip`): at least 2 half-flips | closed knife at rest | 94.8% |

The catch is a rare good one: most starts of this test are already partly open, and few catches of a closed knife work.

### In progress: the chaplin

| | The knife orbits the index finger |
|---|---|
| ![Chaplin](media/tricks/chaplin.gif) | The fingertip sits in the V between the blade and the safe handle. The GIF shows the median of 256 tests: the fingers let go of the handle, the knife hangs, and the hand swings it up; it goes on for about 24 turns in 6 s. |

It is learned backwards, from the spin towards the grip, one PPO expert per stage. These experts are separate from the policies above, and the start from a normal grip is still missing.

| The expert starts from | Success | Expert |
|---|---|---|
| the knife already spinning on the finger | 98-99% | [chaplin](checkpoints/balisong/chaplin/README.md) |
| the knife hanging on the finger for 0.4-0.8 s | 67.7% [3] | [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md) |
| the fingertip in the V, the other fingers still gripping the safe handle | 91.6% [4] | [chaplin_release](checkpoints/balisong/chaplin_release/README.md) |
| a normal grip | not solved | [checks so far](scripts/balisong/chaplin_pickup_check.py) |

Tests last 6 s; success means still on the finger at the end, at least 1 turn/s in the second half, and no contact with the cutting edge.

[3] Many of these knives fall off within a fraction of a second whatever the hand does. Right after the knife is placed on the finger, it is 99.7%.

[4] For selected ways of opening the fingers, found by random search; that part (0.4 s) is not learned.

## Installation

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync --all-extras
source .venv/bin/activate
bash scripts/balisong/fetch_sharpa.sh   # hand model (Apache-2.0), into third_party/
```

Set `MUJOCO_GL=egl` to render without a display.

## Try it

Look at the scene in the MuJoCo viewer:

```bash
python -m scripts.balisong.view_scene --knife_state open
```

Test the five-trick policy on random sequences of tricks:

```bash
MUJOCO_GL=egl python -m scripts.balisong.distill_commanded --eval checkpoints/balisong/five_tricks/five_tricks.pt --device cuda:0
```

Render the opening expert to a slow-motion video. The checkpoint is included:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_policy \
    --checkpoint checkpoints/balisong/ppo_experts/open.pt --out runs/open_expert.mp4
```

Test the chaplin expert that lets go of the handle, and render its median and worst rollouts to `runs/chaplin_play`:

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_chaplin \
    --checkpoint checkpoints/balisong/chaplin_release/chaplin_release.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```

The chaplin scripts look for the hand model in `../third_party` by default, so they all need this `--sharpa_root` after the installation above.

The zero-shot agent also needs dataset C, because it infers each trick from labelled transitions. The dataset is not in the repo, so generate it first (step 2 below):

```bash
MUJOCO_GL=egl python -m scripts.balisong.play_zero_shot \
    --model checkpoints/balisong/td_jepa_c_bc3/model --out_dir runs/zero_shot_videos
```

## Train it yourself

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

### The chaplin

Everything needed to go on from the current state is in [chaplin_release](checkpoints/balisong/chaplin_release/README.md):

```bash
C=checkpoints/balisong/chaplin_release

# Release expert again, from the copied swing-up expert
python -m scripts.balisong.train_chaplin --entry --settle 0.8 --grace 2.2 --combos 0 --hinge_start 8e-4 --minutes 45 \
    --init $C/student.pt --grips $C/releases.pt --controller checkpoints/balisong/chaplin/controller.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/chaplin_release

# Open question: from a knife that is only partly open to the start of the release, and on from there
python -m scripts.balisong.chaplin_pickup_check --route closed --start_angle 30 --grips $C/grips.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml --out runs/chaplin_pickup/closed.pt
python -m scripts.balisong.chaplin_pickup_check --route finish --states runs/chaplin_pickup/closed.pt \
    --sharpa_root third_party/sharpa-urdf-usd-xml
```

## Repository layout

| Path | Contents |
|---|---|
| [metamotivo/envs/balisong](metamotivo/envs/balisong) | hand and knife model, GPU environment, tasks and rewards |
| [metamotivo/evaluations/balisong.py](metamotivo/evaluations/balisong.py) | zero-shot evaluation and trick rewards |
| [scripts/balisong](scripts/balisong) | expert training, data generation, playback, Blender rendering, world-model experiments |
| [checkpoints/balisong/five_tricks](checkpoints/balisong/five_tricks/README.md) | the five-trick policy, with test results |
| [checkpoints/balisong/td_jepa_c_bc3](checkpoints/balisong/td_jepa_c_bc3/README.md) | the zero-shot agent |
| [checkpoints/balisong/ppo_experts](checkpoints/balisong/ppo_experts/README.md) | one expert per trick, with test results |
| [checkpoints/balisong/chaplin](checkpoints/balisong/chaplin/README.md), [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md), [chaplin_release](checkpoints/balisong/chaplin_release/README.md) | the chaplin experts, with test results |
| [paper](paper) | paper draft |

## Limitations

- Simulation only: the policy sees the exact knife state, and the contact parameters are not matched to a real knife.
- Catching a thrown knife is unreliable.
- Blade contact is penalised but still happens.
- Results come from one training seed per configuration.

## Credits

ButterFlySwing is by Yunxi Tang, The Chinese University of Hong Kong. It builds on:

| Project | Used for |
|---|---|
| [TD-JEPA](https://github.com/facebookresearch/td_jepa) (Meta FAIR) | the learning algorithm and training code; this repository is a fork of it |
| [Meta Motivo](https://github.com/facebookresearch/metamotivo) (Meta FAIR) | the codebase that TD-JEPA is based on |
| [Sharpa Wave hand models](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) (Sharpa Robotics) | the robotic hand |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) (Google DeepMind and NVIDIA) | GPU physics simulation |
| [SuperMimic](https://arxiv.org/abs/2610.28480) (Liao et al.) | the idea behind our world-model experiments, which use our own code |
| [Blender](https://www.blender.org) | video rendering |

If you use the learning algorithm, please cite the TD-JEPA paper:

```bibtex
@article{bagatella2025td,
  title={TD-JEPA: Latent-predictive Representations for Zero-Shot Reinforcement Learning},
  author={Bagatella, Marco and Pirotta, Matteo and Touati, Ahmed and Lazaric, Alessandro and Tirinzoni, Andrea},
  journal={arXiv preprint arXiv:2510.00739},
  year={2025}
}
```

## License

CC BY-NC 4.0, inherited from TD-JEPA. See [LICENSE](LICENSE). The Sharpa hand model is downloaded separately under Apache-2.0.
