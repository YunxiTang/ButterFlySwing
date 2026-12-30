"""Test a thumb chaplin policy that takes over just after a pass from the index finger, and film a typical try with the pass before it.

    MUJOCO_GL=egl .venv/bin/python -m scripts.balisong.play_passes --checkpoint checkpoints/balisong/thumb_chaplin/thumb_chaplin.pt \
        --passes runs/index_to_thumb/passes.pt --out runs/index_to_thumb/test
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import torch
import tyro

from scripts.balisong.play_chaplin import video
from scripts.balisong.train_chaplin import FREE, ActorCritic, ChaplinEnv, PPOConfig
from scripts.balisong.train_chaplin import Args as TrainArgs


@dataclasses.dataclass
class Args:
    checkpoint: str = "checkpoints/balisong/thumb_chaplin/thumb_chaplin.pt"
    passes: str = "runs/index_to_thumb/passes.pt"
    out: str = "runs/index_to_thumb/test"
    sharpa_root: str = "third_party/sharpa-urdf-usd-xml"
    num_envs: int = 4096
    seconds: float = 3.0
    release: tuple[float, ...] = (0.3,)  # s, settings of the blend to compare
    circle_in: tuple[float, ...] = (0.1,)
    centre_in: tuple[float, ...] = (1.0,)
    controller_only: bool = False
    film: bool = True
    slow: float = 0.25


@torch.no_grad()
def main(a: Args) -> None:
    ck = torch.load(a.checkpoint, weights_only=False)
    cfg = json.loads((Path(a.checkpoint).parent / "config.json").read_text())
    e = ChaplinEnv(TrainArgs(num_envs=a.num_envs, seed=777, controller=cfg["controller"], combos=tuple(cfg["combos"]), finger=cfg["finger"], finger_up=cfg["finger_up"],
                             grace=cfg.get("grace", 1.5), passes=a.passes, sharpa_root=a.sharpa_root))
    ac = ActorCritic(ck["obs_dim"], len(e.names), PPOConfig(**{**ck["ppo"], "hidden": tuple(ck["ppo"]["hidden"])})).to(e.dev)
    ac.load_state_dict(ck["model"])
    bank = torch.load(a.passes)
    test, reached = bank["test"], bank["reached"]
    delay, T = test["delay"].to(e.dev), round(a.seconds / e.dt)
    e.bank, e.testing = e.eval_bank, True
    e.set_hinge(FREE)
    out, best = Path(a.out), None
    out.mkdir(parents=True, exist_ok=True)
    for e.a.release in a.release:
        for e.a.circle_in in a.circle_in:
            for e.a.centre_in in a.centre_in:
                e.gen.manual_seed(12345)
                e.reset(torch.ones(e.N, dtype=torch.bool, device=e.dev))
                row, gap = e.row.clone(), (e.tgt0 - e.tgt)[:, e.ids].abs().mean(0)
                alive = torch.ones(e.N, dtype=torch.bool, device=e.dev)
                life, turns, half, edge, film = torch.zeros(e.N, device=e.dev), torch.zeros(e.N, device=e.dev), None, ~alive, []
                far = 0.0
                for t in range(T):
                    o = e.obs()
                    if t == 0:
                        far = ((o - ac.obs_norm.mean).abs() / ac.obs_norm.var.sqrt() > 5).float().sum(-1).mean().item()
                    _, term, _, info = e.step(torch.zeros((e.N, len(e.names)), device=e.dev) if a.controller_only else ac.act(o, deterministic=True))
                    alive &= ~term
                    turns, life = torch.where(alive, e.net, turns), life + alive * e.dt
                    edge |= info["edge"] & alive
                    if t == T // 2:
                        half = turns.clone()
                    film.append(e.env.qpos[:256].cpu())
                ok = alive & (turns - half >= a.seconds / 2) & ~edge
                d = delay[row]
                by = {f"{v:.2f}": round(ok[(d - v).abs() < 1e-3].float().mean().item(), 3) for v in reached}
                r = {"release": e.a.release, "circle_in": e.a.circle_in, "centre_in": e.a.centre_in, "kept": round(ok.float().mean().item(), 3), "kept_by_delay": by,
                     "of_all_passes": {k: round(by[f"{k:.2f}"] * v, 3) for k, v in reached.items()}, "median_life_s": round(life.median().item(), 2),
                     "alive_after_1s": round((life >= 0.99).float().mean().item(), 3), "edge": round(edge.float().mean().item(), 3),
                     "turns_per_s_at_end_if_kept": round((((turns - half) / (a.seconds / 2))[ok].median().item() if ok.any() else 0.0), 2)}
                print("TEST", json.dumps(r), flush=True)
                if best is None:
                    print("pose gap (m, rad):", dict(zip(e.names, [round(v, 3) for v in gap.tolist()])), "inputs beyond 5 std at the start:", round(far, 1))
                if best is None or r["kept"] > best[0]:
                    best = (r["kept"], r, row[:256].cpu(), torch.stack(film).numpy(), life[:256].cpu().numpy(), ok[:256].cpu().numpy())
    if a.film:
        _, r, row, film, life, ok = best
        for name, c in (("kept", np.flatnonzero(ok)), ("typical", np.arange(len(ok)))):
            if len(c):
                i = int(c[np.argsort(life[c], kind="stable")[len(c) // 2]])
                n = min(len(film), round(life[i] / e.dt) + 50)
                q = np.concatenate([test["film"][row[i], : int(test["at"][row[i]]) + 1].numpy(), film[:n, i]])
                np.save(out / f"{name}_qpos.npy", q)
                video(e.env.mj_model, q, out / f"{name}.mp4", a.slow / e.dt)
                print(f"{name}: try {i}, {life[i]:.2f} s on the thumb after the takeover, which is at {(int(test['at'][row[i]]) + 1) * e.dt:.2f} s")
    (out / "result.json").write_text(json.dumps(best[1], indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
