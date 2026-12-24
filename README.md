# ButterFlySwing

**One policy that does butterfly-knife (balisong) tricks with a simulated robotic hand, asked for each trick only by its reward function.**

![Repeated zero-shot flips](media/flip.gif)

A 22-joint [Sharpa Wave hand](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) on a six-axis floating base handles a knife with two free hinges. The hand can move the hinges only through contact and inertia, and it must keep off the blade. Everything runs in simulation, in [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).

How it works:

1. **Experts.** PPO trains one policy per trick, such as opening and closing.
2. **Data.** The experts are rolled out with noise and chained (open, close, open, ...), giving 5.9 million transitions without reward labels.
3. **One agent.** [TD-JEPA](https://arxiv.org/abs/2510.00739) is trained on this data without rewards.
4. **Tricks on request.** A reward function is turned into a task vector by least squares, and the agent performs the trick with no further training.

## Supported tricks

| Trick | Starts from | Zero-shot agent | PPO expert | Task name | Video |
|---|---|---|---|---|---|
| Hold | knife on the palm | 97.8% | - | `hold` | |
| Open | closed knife at rest | 99.4% | 99.6% | `open` | |
| Catch and open | knife in the air, handles at random angles | 35.7% | 46.4% | `open` | |
| Close | open knife in the hand | 88.8% | 89.7% | `close` | |
| Repeated flips (at least 2 half-flips in 3 s) | closed knife at rest | 94.8% | 4.4% [1] | `flip` | [12 s of flips](media/blender_long/studio/flip_long_small.mp4) |
| Reverse open (the knife rolls the other way) | closed knife at rest | not trained yet | 99.1% | `open_rev` | [slow motion](media/blender_rev/open_rev.mp4) |
| Reverse close | open knife in the hand, after a reverse open | not trained yet | 97.3% | `close_rev` | [slow motion](media/blender_rev/close_rev.mp4) |
| Continuous reverse flips (at least 2 half-flips in 3 s) | closed knife at rest | not trained yet | 90.4% [2] | `open_rev_chain` + `close_rev` | [6 s of flips](media/blender_rev/flip_rev_small.mp4) |
| Rollover (the open knife spins about its long axis in the fingers, at least one full turn) | open knife in the hand | not trained yet | 99.6% [3] | `rollover` | [slow motion](media/blender_rev/rollover.mp4) |

Success rates are from 1024 or more simulated episodes of 3 s, and a dropped knife does not count as a success.

[1] Measured on the flip expert's mixed training starts, not only from rest.

[2] Two experts handing over to each other ([chain_experts.py](scripts/balisong/chain_experts.py)). Over 6 s they average 7.0 half-flips and drop the knife in 15.5% of episodes; the usual pair averages 9.6 and drops it in 14.5%.

[3] Taking over from either opening expert. The typical 3 s episode has 19 full turns, and 0.3% of episodes end in a drop.

The reverse and rollover videos each show the best of 1024 rollouts; the reverse ones come from earlier versions of the experts. All the experts are in [checkpoints/balisong/ppo_experts](checkpoints/balisong/ppo_experts/README.md).

### In progress: the chaplin

The knife orbits the index finger, with the fingertip in the V between the blade and the safe handle. It is learned backwards, from the spin towards the grip, one PPO expert per stage; these are not part of the zero-shot agent yet.

| The expert starts from | Success | Expert |
|---|---|---|
| the knife already spinning on the finger | 98-99% | [chaplin](checkpoints/balisong/chaplin/README.md) |
| the knife hanging on the finger for 0.4-0.8 s | 67.7% [4] | [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md) |
| the fingertip in the V, the other fingers still gripping the safe handle | 91.6% [5] | [chaplin_release](checkpoints/balisong/chaplin_release/README.md) |
| a normal grip | not solved | [checks so far](scripts/balisong/chaplin_pickup_check.py) |

Tests last 6 s; success means still on the finger at the end, at least 1 turn/s in the second half, and no contact with the cutting edge.

[4] Many of these knives fall off within a fraction of a second whatever the hand does. Right after the knife is placed on the finger, it is 99.7%.

[5] For selected ways of opening the fingers, found by random search; that part (0.4 s) is not learned.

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
