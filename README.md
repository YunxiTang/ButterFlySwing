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

All of them are in simulation, and the GIFs are slowed down (tricks 4x, the sequence 2.5x, flips, chaplin and thumb spin 2x, catch about 3x).

### One policy, six tricks

One policy is told which trick to do and can chain them in any order that makes sense: a closed knife is opened, an open one closed or rolled. The chaplin starts from the closed knife, and an opening command ends it: the hand catches the knife out of the spin, open, and any trick can follow. Between two tricks it can wait.

![All six tricks in one go](media/tricks/six.gif)

*Reverse open, close, open, rollover, reverse close, chaplin* ([video](media/blender_six/six_02_small.mp4)). In ten random lists of 6 to 10 tricks, each with all six and the chaplin last, 99.6% of 5120 runs finished the list with the knife still spinning on the finger.

**Chaplins in the middle**: *open, close, chaplin, open, rollover, close, chaplin, reverse open, reverse close*, all by one policy ([video](media/blender_exit/exit_x4_small.mp4) of an earlier version, with a faster spin). After a chaplin, the catch and two more tricks work in 98.8-99.4% of 8192 runs, depending on the tricks. Long lists with two chaplins are harder: six lists of 9 to 12 tricks were finished in 95.3-97.5% of 1024 runs each.

**A chaplin that an arm could follow, almost**: the spin now makes 2.7 turns per second instead of 5.2 and stays within what we assume a robot arm can do ([video](media/blender_exit/chaplin_gentle_small.mp4): *chaplin, open, close*). The throw that brings the knife onto the finger, about 0.4 s, is still too fast for one.

**Inside, the policy is a mixture of small networks**: one per trick, chosen by the command, and two for the catch, switched on by a small network that recognises it. Some are exact copies of the experts that taught it, the others learned by imitation. It takes one input and one command, like a single network ([details](checkpoints/balisong/six_tricks/README.md)).

| | Trick | Starts from | Success [1] | Expert alone [2] |
|---|---|---|---|---|
| ![Open](media/tricks/open.gif) | **Open** (`open`) | closed knife | 99.9% from rest, 100% after a trick | 99.6% |
| ![Close](media/tricks/close.gif) | **Close** (`close`) | open knife | 99.9-100% | 89.7% |
| ![Reverse open](media/tricks/open_rev.gif) | **Reverse open** (`open_rev`): the knife rolls the other way | closed knife | 99.5% from rest, 100% after a trick | 99.1% |
| ![Reverse close](media/tricks/close_rev.gif) | **Reverse close** (`close_rev`): the knife rolls the other way | open knife | 100% | 97.3% |
| ![Rollover](media/tricks/rollover.gif) | **Rollover** (`rollover`): the open knife spins about its long axis in the fingers | open knife | 100% (two full turns) | 99.6% (one full turn) |
| ![Chaplin](media/tricks/chaplin.gif) | **Chaplin** (`chaplin`): the hand opens the knife onto the index finger and keeps it orbiting there, about 2.7 turns per second | closed knife | 99.2% from rest, 99.8-99.9% after a trick (still orbiting after 5 s) | 99.3% from rest, 99.6-99.9% after a trick |
| [video above](media/blender_exit/exit_x4_small.mp4) | **Catch out of the chaplin** (`open` or `open_rev`): back into the palm, open | spinning knife | 99.5-99.7%, in 0.4 s (median) | 99.2-99.4% |
| ![Flips](media/tricks/flip.gif) | **Flips**: open and close in turn | closed knife at rest | 99.9% (3 x open and close) | 93.9% (2 half-flips) |
| ![Reverse flips](media/tricks/flip_rev.gif) | **Reverse flips**: reverse open and reverse close in turn | closed knife at rest | 99.2% (3 x open and close) | 90.4% (2 half-flips) |

The GIFs in this table show runs without blade contact. The chaplin is by the current policy, the others are by its first version, which could not catch the knife out of the chaplin or wait after a close. The [five-trick policy](checkpoints/balisong/five_tricks/README.md) that it grew out of is as good at the first five, but cannot do the chaplin. Longer videos: [12 s of flips](media/blender_long/studio/flip_long_small.mp4) (zero-shot agent), [6 s of reverse flips](media/blender_rev/flip_rev_small.mp4) (two experts).

[1] The trick is finished, turned the right way, and its end state held for 0.1 s, in random sequences of tricks; flips: 2048 runs of six half-flips without a drop; chaplin: 8192 runs per start. Without a new command, the policy keeps the knife: after 5 s it still holds it in 98.6-100% of runs. The policy and its full test are in [checkpoints/balisong/six_tricks](checkpoints/balisong/six_tricks/README.md).

[2] One PPO expert per trick (two for the flips and the chaplin; the catch has its own). For the first five and the flips, in 3 s episodes, a longer and so harder test than [1]. A dropped knife never counts as a success. The experts are in [ppo_experts](checkpoints/balisong/ppo_experts/README.md), [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md) and [chaplin_exit](checkpoints/balisong/chaplin_exit/README.md).

### In progress: the thumb spin

| | Trick | Starts from | Success |
|---|---|---|---|
| ![Thumb spin](media/tricks/thumb_spin.gif) | **Thumb spin**: like the chaplin, but round the thumb, about 4.3 turns per second | knife already spinning on the thumb | 97.3% (still spinning after 6 s, 8192 runs) |

This is a new expert, not yet part of the policy above. It cannot bring the knife onto the thumb or catch it afterwards, and it accelerates the hand harder than we assume a robot arm could.

### Zero-shot agent

The TD-JEPA agent gets each trick only as a reward function. It knows the usual tricks so far; the reverse ones, the rollover and the chaplin are not in its training data yet.

| | Trick | Starts from | Success in 3 s |
|---|---|---|---|
| ![Hold](media/tricks/hold.gif) | **Hold** (`hold`): keep the knife in the hand; it usually opens it first | knife on the palm | 97.8% |
| ![Catch and open](media/tricks/catch_open.gif) | **Catch and open** (`open`) | knife in the air, handles at random angles | 35.7% (expert: 46.4%) |
| as above | **Open** (`open`) | closed knife at rest | 99.4% |
| as above | **Close** (`close`) | open knife in the hand | 88.8% |
| [video above](media/flip.gif) | **Flips** (`flip`): at least 2 half-flips | closed knife at rest | 94.8% |

The catch is a rare good one: most starts of this test are already partly open, and few catches of a closed knife work.

### How the policy learned

1. One PPO expert per trick.
2. One policy imitates the first five experts while it drives the simulation itself ([distill_commanded.py](scripts/balisong/distill_commanded.py)).
3. PPO on random sequences fixes the transitions that the experts do not know either ([ppo_commanded.py](scripts/balisong/ppo_commanded.py)).
4. The chaplin is added in the same way as in step 2, with the five-trick policy and the chaplin experts as teachers ([distill_six.py](scripts/balisong/distill_six.py)).
5. A catch expert learns to bring the spinning knife back into the palm, and the five-trick policy practises from the grips that this leaves. The motion of the hand base is capped during this training, so that an arm could follow it. Both teach the six-trick policy in its own spins ([chaplin_exit](checkpoints/balisong/chaplin_exit/README.md)). In the same training, a finished trick often stays commanded for up to 4 s, so that the policy learns to wait.
6. The single network is split into one per trick and two for the catch, and trained further. As a single network, it copied the capped catch less well and lost about one knife in 80 there; as a mixture it loses about one in 300.
7. The chaplin experts are trained again with a cap on the hand base that gets tighter, so that an arm could follow the spin. The knife then turns half as fast, and the old catch failed on two thirds of these spins, so the catch and the tricks after it practise again, and the six-trick policy learns from the new teachers.

No expert ever did a chaplin by chance, so it was learned backwards, from the spin towards the closed knife:

| The expert starts from | Success [3] | Expert |
|---|---|---|
| the knife already spinning on the finger | 98-99% | [chaplin](checkpoints/balisong/chaplin/README.md) |
| the knife hanging on the finger for 0.4-0.8 s | 67.7% [4] | [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md) |
| the fingertip in the V between blade and safe handle, the other fingers still gripping the handle | 91.6% [5] | [chaplin_release](checkpoints/balisong/chaplin_release/README.md) |
| a closed knife, in grips recorded with noise | 95.6% | [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md) |

[3] First three rows: 6 s tests; success means still on the finger at the end, at least 1 turn/s in the second half, and no contact with the cutting edge. Last row: still orbiting 5 s after the finger is in the V; 93.0% also never touch the edge.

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

Test the six-trick policy on random sequences of tricks and on chaplins:

```bash
MUJOCO_GL=egl python -m scripts.balisong.distill_six --eval checkpoints/balisong/six_tricks/six_tricks.pt
```

Export ten random sequences of it (or, with `export_exit`, one list of your own with chaplins anywhere), and render one with [Blender](https://www.blender.org) 4.5:

```bash
MUJOCO_GL=egl python -m scripts.balisong.export_six --out_dir runs/six_clips
blender -b -P scripts/balisong/blender_render.py -- --clip_dir runs/six_clips --clip six_01 --out runs/six_clips/six_01.mp4 \
    --preset studio --width 1280 --height 960 --margin 0.95 --speed 0.4 --samples 64 --captions
```

These two use the first GPU; choose another one with `CUDA_VISIBLE_DEVICES`.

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

The chaplin scripts look for the hand model in `../third_party` by default, so they need this `--sharpa_root` after the installation above; the six-trick scripts and `train_pickup.py` do not.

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

### The chaplin and the six-trick policy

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

All the included results come from runs that continued earlier ones, and we did not train the six-trick policy in one go; the notes with the [chaplin](checkpoints/balisong/chaplin_pickup/README.md) and the [six-trick policy](checkpoints/balisong/six_tricks/README.md) have the details. The stages before that are described with their checkpoints: [chaplin](checkpoints/balisong/chaplin/README.md), [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md), [chaplin_release](checkpoints/balisong/chaplin_release/README.md).

## Repository layout

| Path | Contents |
|---|---|
| [metamotivo/envs/balisong](metamotivo/envs/balisong) | hand and knife model, GPU environment, tasks and rewards |
| [metamotivo/evaluations/balisong.py](metamotivo/evaluations/balisong.py) | zero-shot evaluation and trick rewards |
| [scripts/balisong](scripts/balisong) | expert training, data generation, playback, Blender rendering, world-model experiments |
| [checkpoints/balisong/six_tricks](checkpoints/balisong/six_tricks/README.md) | the six-trick policy, with test results |
| [checkpoints/balisong/five_tricks](checkpoints/balisong/five_tricks/README.md) | the five-trick policy that it grew out of |
| [checkpoints/balisong/td_jepa_c_bc3](checkpoints/balisong/td_jepa_c_bc3/README.md) | the zero-shot agent |
| [checkpoints/balisong/ppo_experts](checkpoints/balisong/ppo_experts/README.md) | one expert per trick, with test results |
| [checkpoints/balisong/chaplin](checkpoints/balisong/chaplin/README.md), [chaplin_entry](checkpoints/balisong/chaplin_entry/README.md), [chaplin_release](checkpoints/balisong/chaplin_release/README.md), [chaplin_pickup](checkpoints/balisong/chaplin_pickup/README.md), [chaplin_exit](checkpoints/balisong/chaplin_exit/README.md) | the chaplin experts and the way out of it, with test results |
| [paper](paper) | paper draft |

## Limitations

- Simulation only: the policy sees the exact knife state, and the contact parameters are not matched to a real knife.
- Catching a thrown knife is unreliable.
- A close right after the catch out of the chaplin sometimes gets stuck, in about 1% of runs.
- The hand base often moves faster than what we assumed an arm could follow: in 37% of steps in the first five tricks, and in most steps of the chaplin (89% for its expert). The catch out of the chaplin was trained to stay within these limits and exceeds them in 3% of steps.
- Blade contact is penalised but still happens, above all in that catch: the edge or tip touches the hand in 4-5% of catches. In the first five tricks, the blade does in 0.1% of steps.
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
