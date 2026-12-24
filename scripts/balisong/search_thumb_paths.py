"""Better start states for "thumb_rollover": points along motions in which the knife really travels round the thumb.

Starts from the on-thumb states of make_thumb_bank.py and searches in rounds: draw stored states evenly over how far they
have turned, move the hand to a random nearby pose from each, and store the states this leads to as long as the knife is
still on the thumb, its blade never touched the hand and it is not tumbling. After the random move a trained policy takes
over, and only states from which the knife ends up open and held are kept: without that check the search was full of
knives falling off the thumb, turned past 200 deg but beyond saving (0 of ~1400 caught). Every state keeps its
pass so far (ThumbRolloverTracker.pass_state), which the task's tracker takes over as the head start (bank key "net").

With --finger index the same for the chaplin (a whole turn round the index finger, the blade's spine may touch the hand).

    PYTHONPATH=. python -m scripts.balisong.search_thumb_paths --out datasets/balisong_starts/thumb_paths.pt
"""

import dataclasses
import math

import torch
import tyro

from metamotivo.envs.balisong.tasks import ThumbRolloverTracker, chaplin_tracker, open_success
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig
from scripts.balisong.chain_experts import Expert


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/thumb_paths.pt"
    source: str = "datasets/balisong_starts/thumb_rollover.pt"
    finger: str = "thumb"
    resume: tuple[str, ...] = ()  # carry on from the path points in these files (earlier outputs)
    rounds: int = 40
    recover: int = 72  # steps in which a policy has to bring the knife back open and held
    policies: tuple[str, ...] = ("checkpoints/balisong/ppo_experts/open.pt",
                                 "runs/balisong_ppo/thumb5/thumb_rollover/checkpoint_latest.pt")
    segment: int = 8  # steps per round
    num_envs: int = 8192
    bins: int = 12  # over the pass (270 deg, chaplin 360)
    per_bin: int = 20000
    size: int = 65536
    grip_frac: float = 0.4
    finger_move: float = 0.35  # largest std of a segment's change of the finger targets (actions in [-1, 1])
    wrist_move: float = 0.15  # the same for the hand's base: small, an arm has to follow it
    wrist_shift: float = 0.15  # and for its position (1.0 = 6 cm): a chaplin is kept going by circling the finger
    # rad/s onward about the axis of the pass; slower states are not kept. Without it the archive fills up with knives the
    # recovery policy has already stopped, nudged round a little per round: turned 225 deg but at rest
    min_spin: float = 3.0
    max_spin: float = 35.0  # rad/s
    device: str = "cuda:1"
    seed: int = 0


@torch.no_grad()
def main(a: Args) -> None:
    dev, N = a.device, a.num_envs
    torch.manual_seed(a.seed)
    env = BalisongWarpEnv(BalisongEnvConfig(num_envs=N, device=dev, seed=a.seed, episode_steps=10**6,
                                            reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0, state_bank_size=2048)))
    env.reward_fn = lambda s, act: torch.zeros(len(act), device=dev)
    b = torch.load(a.source, map_location=dev)
    on_thumb = b["partial"].bool()
    make = ThumbRolloverTracker if a.finger == "thumb" else chaplin_tracker
    full = make().turn
    # archive per bin of |net turn|: qpos, qvel, ctrl, net
    arch = [[] for _ in range(a.bins + 1)]  # the last bin: pass complete
    k = on_thumb.nonzero().squeeze(-1)
    arch[0] = [torch.cat([b["qpos"][k], b["qvel"][k], b["act"][k], torch.zeros(len(k), 5, device=dev)], -1)]
    nq, nv = b["qpos"].shape[1], b["qvel"].shape[1]
    everyone = torch.ones(N, dtype=torch.bool, device=dev)
    pols = [Expert(p, dev) for p in a.policies]
    arch0, arch[0] = arch[0][0], []
    for f in a.resume:
        p = torch.load(f, map_location=dev)
        p = torch.cat([p["qpos"], p["qvel"], p["act"], p["net"]], -1)[p["partial"].bool()]
        idx = (p[:, -5].abs() / full * a.bins).long().clamp(max=a.bins)
        for i in idx.unique().tolist():
            arch[i] = [torch.cat([*arch[i], p[idx == i]])]
    for rnd in range(a.rounds):
        if not arch[0] or rnd % 4 == 0:  # new blood from the original on-thumb states
            arch[0] = [torch.cat([*arch[0], arch0[torch.randint(0, len(arch0), (a.per_bin // 4,), device=dev)]])]
        filled = [i for i in range(a.bins) if arch[i]]
        # half of the draws go to the two furthest bins
        far = [i for i in filled[-2:]]
        which = [far[j % len(far)] if j < N // 2 else filled[j % len(filled)] for j in range(N)]
        which = torch.tensor(which, device=dev)
        x = torch.zeros(N, nq + nv + 28 + 5, device=dev)
        for i in filled:
            m = which == i
            x[m] = arch[i][0][torch.randint(0, len(arch[i][0]), (int(m.sum()),), device=dev)]
        q, v, c, net = x[:, :nq], x[:, nq : nq + nv], x[:, nq + nv : -5], x[:, -5:]
        env.reset_to(everyone, q, v, c)
        tr = make()
        tr.reset(None, env.knife_state())
        old = net[:, 0] != 0  # carry on with the pass this state was in, about the same axis
        tr.net, tr.air, tr.going = net[:, 0].clone(), net[:, 4].clone(), old.float()
        tr.axis = torch.where(old[:, None], net[:, 1:4], tr.axis)
        a0 = env.ctrl_to_action(c)
        size = torch.rand(N, 1, device=dev) * torch.cat([torch.full((3,), a.wrist_shift, device=dev), torch.full((3,), a.wrist_move, device=dev), torch.full((22,), a.finger_move, device=dev)])
        goal = (a0 + size * torch.randn_like(a0)).clamp(-1, 1)
        clean, alive, caught = everyone.clone(), everyone.clone(), torch.zeros(N, dtype=torch.bool, device=dev)
        snaps, n_full, obs = [], torch.zeros(N, dtype=torch.bool, device=dev), None
        for t in range(a.segment + a.recover):
            if t < a.segment:
                act = a0 + (goal - a0) * (t + 1) / a.segment
            else:
                acts = []
                for p in pols:
                    x = obs if p.tracker is None else torch.cat([obs, tr.features()], -1)
                    acts.append(p.ac.act(x, True))
                act = torch.stack(acts)[torch.arange(N, device=dev) % len(pols), torch.arange(N, device=dev)]
            obs, term, _, inf = env.step(act)
            s = inf["state"]
            tr(dict(s))
            alive &= ~term
            n_full |= alive & (tr.net.abs() >= full)
            if t >= a.segment + a.recover - 15:
                caught |= open_success(s)
            clean &= alive & (s["edge_contact"] == 0) & (tr.going > 0) & (s["angvel"].norm(dim=-1) < a.max_spin)
            if t % 6 == 5:
                st = torch.cat([inf["final_physics"], env.action_to_ctrl(act), tr.pass_state()], -1)
                onward = (s["angvel"] * tr.axis).sum(-1) * tr.net.sign() > a.min_spin
                snaps.append((st, clean & (tr.on > 0) & onward))
        good = alive & caught
        st = torch.cat([z[k & good] for z, k in snaps])
        idx = (st[:, -5].abs() / full * a.bins).long().clamp(max=a.bins)
        for i in idx.unique().tolist():
            new = torch.cat([*arch[i], st[idx == i]])
            arch[i] = [new[torch.randperm(len(new), device=dev)[: a.per_bin]]]
        if (rnd + 1) % 4 == 0:
            print(f"round {rnd + 1}: caught {good.float().mean():.2f}, full pass and caught {(n_full & good).float().mean():.4f}; states per {full * 180 / math.pi / a.bins:.1f} deg", [len(z[0]) if z else 0 for z in arch], flush=True)
    filled = [z[0] for z in arch if z]
    n_grip = int(a.grip_frac * a.size)
    n_each = math.ceil((a.size - n_grip) / len(filled))
    g = (~on_thumb).nonzero().squeeze(-1)
    g = g[torch.randint(0, len(g), (n_grip,), device=dev)]
    out = [torch.cat([b["qpos"][g], b["qvel"][g], b["act"][g], torch.zeros(n_grip, 5, device=dev)], -1)]
    out += [z[torch.randint(0, len(z), (n_each,), device=dev)] for z in filled]
    X = torch.cat(out)[: a.size].cpu()
    torch.save({"qpos": X[:, :nq], "qvel": X[:, nq : nq + nv], "act": X[:, nq + nv : -5], "net": X[:, -5:],
                "partial": torch.arange(len(X)) >= n_grip, "source": "search_thumb_paths"}, a.out)
    print(f"{n_grip} open grips + {len(X) - n_grip} points along paths -> {a.out}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
