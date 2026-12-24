"""TD-JEPA on the balisong datasets (B: reward-free exploration, C: expert rollouts), zero-shot evaluation
on hold / open / close in the batched MJWarp env (metamotivo/evaluations/balisong.py).

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 python -m scripts.train.proprio.launch_td_jepa_balisong \\
        --data_path datasets --workdir_root runs/td_jepa_balisong

The sweep configs compare dataset mixtures (B only, C only, B+C).
"""

import copy
import dataclasses

import tyro

from metamotivo.misc.launcher_utils import all_combinations_of_nested_dicts_for_sweep, flatten, launch_trials

BASE_CFG = {
    "num_train_steps": 2_000_000,
    "eval_every_steps": 250_000,
    "checkpoint_every_steps": 250_000,
    "data": {
        "name": "balisong",
        "domain": "balisong",
        "datasets": ["balisong_b", "balisong_c"],
        "obs_type": "state",
    },
    "env": {"name": "balisong", "task": "open"},
    "agent": {
        "name": "TDJEPAAgent",
        "compile": True,
        "model": {
            "device": "cuda",
            # observations mix positions, rotations, velocities and actions on very different scales
            "obs_normalizer": {"name": "BatchNormNormalizerConfig"},
            "archi": {
                "phi_predictor": {"name": "ForwardArchi", "hidden_dim": 1024, "hidden_layers": 1},
                "psi_predictor": {"name": "ForwardArchi", "hidden_dim": 1024, "hidden_layers": 1},
                "actor": {"hidden_dim": 1024, "hidden_layers": 1, "name": "simple"},
                "phi_mlp_encoder": {"hidden_dim": 256, "hidden_layers": 0, "norm": True},
                "psi_mlp_encoder": {"hidden_dim": 256, "hidden_layers": 2, "norm": True},
                "phi_dim": 256,
                "psi_dim": 50,
                "norm_z": True,
            },
        },
        "train": {
            "batch_size": 1024,
            # 100 Hz control: opening takes ~50 steps, closing ~100, so a longer horizon than DMC's 0.98
            "discount": 0.99,
            "phi_ortho_coef": 0.1,
            "psi_ortho_coef": 0.1,
            "encoder_target_tau": 0.001,
            "predictor_target_tau": 0.001,
        },
    },
    "evaluations": [
        {
            "name": "balisong_reward_eval",
            "tasks": ["hold", "open", "close", "flip"],
            "num_envs": 1024,
            "num_inference_samples": 50_000,
            "device": "cuda:0",
        }
    ],
}


def sweep_datasets():
    return {"data.datasets": [["balisong_b"], ["balisong_c"], ["balisong_b", "balisong_c"]]}


@dataclasses.dataclass
class LaunchArgs:
    data_path: str = "datasets"
    datasets: list[str] | None = None  # e.g. --datasets balisong_c
    # behaviour-cloning weight on the actor (TD3+BC style). 0 suits broad exploration data; the expert-heavy
    # balisong data needs it, as OGBench does (0.3 / 3.0 in launch_td_jepa_ogbench.py)
    bc_coeff: float | None = None
    # dataset D: share of samples trained with their own trick's z, and the cloning weight of the others
    trick_z_ratio: float | None = None
    bc_unmatched: float | None = None
    workdir_root: str = "runs/td_jepa_balisong"
    num_train_steps: int | None = None
    eval_every_steps: int | None = None
    num_eval_envs: int | None = None
    use_wandb: bool = False
    wandb_gname: str | None = "td_jepa_balisong"
    wandb_ename: str | None = None
    wandb_pname: str | None = "td_jepa"
    sweep_config: str | None = None
    first_only: bool = False
    dry: bool = False
    slurm: bool = False
    exca: bool = False


def main(args: LaunchArgs):
    base_cfg = copy.deepcopy(BASE_CFG)
    base_cfg["data"]["dataset_root"] = args.data_path
    if args.bc_coeff is not None:
        base_cfg["agent"]["train"]["bc_coeff"] = args.bc_coeff
    for k in ("trick_z_ratio", "bc_unmatched"):
        if getattr(args, k) is not None:
            base_cfg["agent"]["train"][k] = getattr(args, k)
    if args.datasets is not None:
        base_cfg["data"]["datasets"] = list(args.datasets)
    if args.num_train_steps is not None:
        base_cfg["num_train_steps"] = args.num_train_steps
    if args.eval_every_steps is not None:
        base_cfg["eval_every_steps"] = base_cfg["checkpoint_every_steps"] = args.eval_every_steps
    if args.num_eval_envs is not None:
        base_cfg["evaluations"][0]["num_envs"] = args.num_eval_envs
    sweep_params = {} if args.sweep_config is None else globals()[args.sweep_config]()
    trials = []
    for i, trial in enumerate(all_combinations_of_nested_dicts_for_sweep(sweep_params)):
        trial = flatten(trial)
        trial.update(flatten({
            "use_wandb": args.use_wandb,
            "wandb_ename": args.wandb_ename,
            "wandb_pname": args.wandb_pname,
            "wandb_gname": args.wandb_gname,
            "work_dir": f"{args.workdir_root}/{i}",
        }))
        trials.append(trial)
    launch_trials(base_cfg, trials, args.first_only, args.dry, args.slurm, args.exca)


if __name__ == "__main__":
    main(tyro.cli(LaunchArgs))
