"""Dataset D: random sequences of all five tricks, every transition labelled with the trick it was commanded to do.

The commanded policy (ppo_commanded.py) drives most of the episodes and the per-trick experts the rest, with action noise whose
size is drawn per episode. Some finished tricks stay commanded for a while, so that holding the end state is covered too. After a
reverse opening its expert does that part: the commanded policy only ever practised to be given the next trick at once, and
there it loses the knife if it has to wait (81% kept, 99.7% with the expert; it holds the other end states well). The experts in turn fail to follow each other from the usual to the reverse
tricks and back, so their own episodes keep to the pairs in EXPERT_PAIRS.
Same layout as datasets B and C (recorder.py) plus, aligned with `action`:
    trick         index into trick_rewards.TRICKS
    clean_action  the target for behaviour cloning: what the commanded policy (while holding a finished reverse opening: its expert)
                  would do here without noise, whoever drives
    knife         palm-frame knife state after the transition (trick_rewards.pack_knife), for the rewards

    MUJOCO_GL=egl python -m scripts.balisong.generate_dataset_d --out_dir datasets/balisong_d/buffer
"""

import dataclasses
import json
import shutil
import time
from pathlib import Path

import torch
import tyro

from metamotivo.envs.balisong.recorder import EpisodeRecorder
from metamotivo.envs.balisong.trick_rewards import KNIFE_DIM, KNIFE_FIELDS, TRICKS, pack_knife
from metamotivo.envs.balisong.warp_env import N_HAND, OBS_DIM, OBS_LAYOUT
from scripts.balisong import trick_sequences
from scripts.balisong.distill_commanded import commanded_obs
from scripts.balisong.train_ppo import ActorCritic, PPOConfig
from scripts.balisong.trick_sequences import EXPERTS, Score, Teachers, TrickSequences, show

DRIVERS = ["unified", "experts"]
EXPERT_PAIRS = [("open", "close"), ("open", "rollover"), ("close", "open"), ("open_rev", "close_rev"), ("open_rev", "rollover"),
                ("close_rev", "open_rev"), ("rollover", "close"), ("rest", "open"), ("rest", "open_rev")]
SETTLED = 10  # steps of success after which a trick counts as finished


@dataclasses.dataclass
class Args:
    out_dir: str = "datasets/balisong_d/buffer"
    num_transitions: int = 5_000_000
    checkpoint: str = "checkpoints/balisong/five_tricks/five_tricks.pt"
    p_unified: float = 0.8
    p_clean: float = 0.15  # share of episodes without noise
    noise_hi: float = 0.3  # the others: action noise std drawn from U(0, noise_hi)
    p_hold: float = 0.3  # share of commands that go on after the trick is finished, for a time drawn from `hold` (steps)
    hold: tuple[int, int] = (20, 150)
    num_envs: int = 4096
    episode_steps: int = 400
    device: str = "cuda:1"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    assert TRICKS == trick_sequences.TRICKS
    torch.manual_seed(a.seed)
    out = Path(a.out_dir)
    assert not any(out.glob("*.npz")), f"{out} already holds episodes"
    (out.parent / "experts").mkdir(parents=True, exist_ok=True)
    for name, path in {"unified": a.checkpoint, **EXPERTS}.items():
        shutil.copy(path, out.parent / "experts" / f"{name}.pt")
    N, dev = a.num_envs, torch.device(a.device)
    ck = torch.load(a.checkpoint, map_location=dev, weights_only=False)
    ac = ActorCritic(ck["obs_dim"], N_HAND, PPOConfig(**ck["ppo"])).to(dev)
    ac.load_state_dict(ck["model"])
    seq = TrickSequences(N, a.device, a.seed, limit=500)
    names = [*TRICKS, "rest"]
    pairs = torch.zeros_like(seq.weights)
    for p, k in EXPERT_PAIRS:
        pairs[names.index(p), names.index(k)] = 1.0

    def draw_hold(n: int) -> torch.Tensor:
        long = torch.randint(a.hold[0], a.hold[1] + 1, (n,), device=dev)
        return SETTLED + long * (torch.rand(n, device=dev) < a.p_hold)

    seq.switch_after = draw_hold(N)
    teach, env = Teachers(seq, EXPERTS), seq.env
    extra = {"trick": 1, "clean_action": N_HAND, "knife": KNIFE_DIM}
    rec = EpisodeRecorder(N, OBS_DIM, N_HAND, env.mj_model.nq + env.mj_model.nv, a.episode_steps, out, dev, tags=DRIVERS, extra=extra)
    noise = torch.zeros(N, 1, device=dev)

    def draw(mask: torch.Tensor) -> None:
        """Driver and noise of the episodes that start now."""
        n = int(mask.sum())
        rec.tag[mask] = (torch.rand(n, device=dev) >= a.p_unified).long()
        noise[mask] = a.noise_hi * torch.rand(n, 1, device=dev) * (torch.rand(n, 1, device=dev) >= a.p_clean)

    draw(torch.ones(N, dtype=torch.bool, device=dev))
    # spread the episode ends, so that files are not all written at once
    rec.limit = torch.randint(a.episode_steps // 4, a.episode_steps + 1, (N,), device=dev)
    rec.start(seq.obs, env.physics())
    score = Score(seq, 10**12)
    settled = torch.zeros(N, dtype=torch.bool, device=dev)
    t0, steps = time.time(), 0
    while rec.n_transitions < a.num_transitions:
        expert = teach.act(seq.obs).clamp(-1, 1)
        by_expert = settled & (seq.cmd == TRICKS.index("open_rev"))
        clean = torch.where(by_expert[:, None], expert, ac.act(commanded_obs(seq), True).clamp(-1, 1))
        mean = torch.where(rec.tag[:, None] == 0, clean, expert)
        action = (mean + noise * torch.randn_like(mean)).clamp(-1, 1)
        o = seq.step(action)
        teach.observe(o)
        score.add(o)
        if o["new"].any():
            seq.switch_after = torch.where(o["new"], draw_hold(N), seq.switch_after)
            again = o["new"] & (rec.tag == 1)
            seq.cmd = torch.where(again, torch.multinomial(pairs[seq.prev], 1).squeeze(-1), seq.cmd)
        settled = (settled | (seq.streak >= SETTLED)) & ~o["new"]
        rec.record(action, seq.obs, env.physics(), o["dropped"], o["late"], o["info"],
                   extra={"trick": o["cmd"][:, None].float(), "clean_action": clean, "knife": pack_knife(o["state"])}, on_done=draw)
        steps += 1
        if steps % 100 == 0:
            r = score.result()["all"]
            print(f"{rec.n_transitions:,} transitions in {rec.n_episodes:,} episodes | {steps * N / (time.time() - t0):,.0f} env steps/s"
                  f" | tricks done {r['success']}% dropped {r['dropped']}%", flush=True)
    rec.close()
    result = score.result()
    show(result)
    meta = {"obs_layout": OBS_LAYOUT, "tricks": TRICKS, "knife_fields": KNIFE_FIELDS, "drivers": DRIVERS, "experts": {"unified": a.checkpoint, **EXPERTS},
            "action": "28 actuator targets in [-1, 1]: 6 float-base (x, y, z, roll, pitch, yaw) then 22 finger joints",
            "physics": "concat(qpos[37], qvel[36]); knife qpos = 7 free joint + bite_hinge + safe_hinge",
            "args": dataclasses.asdict(a), "env": dataclasses.asdict(env.cfg), "transitions": rec.n_transitions, "episodes": rec.tag_counts, "tricks_done": result}
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"Done: {rec.n_transitions:,} transitions, {rec.n_episodes:,} episodes in {out} | {rec.tag_counts}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
