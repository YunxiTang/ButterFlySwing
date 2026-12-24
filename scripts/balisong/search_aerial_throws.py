"""Is a standard aerial possible for this hand? Searches throws of the open knife that turn it once end over end in free
flight and lets the existing experts try to catch it.

A throw = a start grip, targets for all 28 joints at a few times (straight lines between them), and which expert takes over
after how much of the turn. An evolutionary search improves throws on separate islands. The hand's base follows its targets
within a robot arm's limits (rewards.WRIST_LIMITS), and the measured base motion is checked as well.

The turn is counted by the task's own AerialTracker: the least that blade or either handle has turned about the hinge axis
in one free flight. (Counting the blade alone, the first search found "full turns" in which one handle folded shut and the
knife tipped over: the whole knife had turned by about 80 deg.)

With --gentle the arm's limits also hold for the catch, the targets go on through it (an expert may take over at any point
or not before the end), and throws are judged over repeated tries with noise on the fingers.

    PYTHONPATH=. python -m scripts.balisong.search_aerial_throws --out datasets/balisong_starts/aerial_throws.pt
"""

import dataclasses
import math

import torch
import tyro

from metamotivo.envs.balisong.rewards import WRIST_LIMITS, wrist_load
from metamotivo.envs.balisong.tasks import AerialTracker, open_success
from metamotivo.envs.balisong.warp_env import BalisongEnvConfig, BalisongWarpEnv, ResetConfig, quat_to_mat
from scripts.balisong.chain_experts import Expert

LAG = (0.11,) * 3 + (0.186,) * 3  # s, damping / stiffness of the base's actuators: the targets lead the motion by this
POLICY_RANGE = (0.06,) * 3 + (1.0,) * 3  # base range the experts were trained with


@dataclasses.dataclass
class Args:
    out: str = "datasets/balisong_starts/aerial_throws.pt"
    source: str = "datasets/balisong_starts/chaplin.pt"  # its open grips
    policies: tuple[str, ...] = ("checkpoints/balisong/ppo_experts/open.pt",
                                 "runs/balisong_ppo/chaplin1/chaplin/checkpoint_latest.pt")
    init: tuple[str, ...] = ()  # throws of earlier searches, for half of the islands (--gentle: all)
    gentle: bool = False
    search_noise: float = 0.01  # with --gentle: on the finger targets during the search
    base_range: float = 0.06  # m the hand can be moved either way
    rounds: int = 60
    num_envs: int = 8192
    islands: int = 8
    elites: int = 48  # per island
    knots: int = 7
    knot_steps: int = 7
    recover: int = 80  # steps for the catch
    wrist_share: float = 0.85  # of the arm's limits, for the planned base motion
    test_noise: float = 0.02  # final test: noise on the finger targets (actions in [-1, 1])
    device: str = "cuda:0"
    seed: int = 0


def clean(s):
    """An unstable world has NaNs in its state, which a tracker would keep and pass on to its policy for good."""
    for k, v in s.items():
        s[k] = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return s


class Thrower:
    def __init__(self, a: Args):
        self.a, self.dev, self.N = a, a.device, a.num_envs
        self.env = env = BalisongWarpEnv(BalisongEnvConfig(
            num_envs=a.num_envs, device=a.device, seed=a.seed, episode_steps=10**6, base_trans_range=a.base_range, drop_distance=0.45, drop_below=0.10,
            reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0, state_bank_size=1024)))
        env.reward_fn = self.hook
        b = torch.load(a.source, map_location=self.dev)
        g = ~b["partial"].bool()
        self.qpos, self.qvel, self.ctrl = b["qpos"][g], b["qvel"][g], b["act"][g]
        self.pols = [Expert(p, self.dev) for p in a.policies]
        t = lambda x: torch.tensor(x, device=self.dev)  # noqa: E731
        self.lag, self.span = t(LAG), t((a.base_range,) * 3 + (1.0,) * 3)
        self.old_span = t(POLICY_RANGE)
        self.tracking = False
        self.touch = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.tracker, self.rec_ctrl, self.rec_net, self.rec_full = AerialTracker(), [], [], []  # a task tracker to run along (make_aerial_bank)

    def hook(self, s, act):  # runs before finished worlds are reset
        e, N = self.env, self.N
        self.touch = s["touch"] > 0
        if self.tracking:
            self.tracker(clean(s))
            self.rec_net.append(self.tracker.pass_state())
            self.rec_full.append((self.tracker.full > 0) | (self.tracker.turns > 0))
        R = quat_to_mat(e.qpos[:, e.kq + 3 : e.kq + 7])
        s["world_rot"] = R.clone()
        s["world_w"] = (R @ e.qvel[:, e.kv + 3 : e.kv + 6, None]).squeeze(-1)
        return torch.zeros(N, device=self.dev)

    def limit(self, x, v, goal):
        """One step of the base towards its goal within the arm's speed and acceleration."""
        dt, out = 0.01, []
        for i, (vm, am) in enumerate(((WRIST_LIMITS[0], WRIST_LIMITS[1]), (WRIST_LIMITS[2], WRIST_LIMITS[3]))):
            j = slice(3 * i, 3 * i + 3)
            vm, am = vm * self.a.wrist_share, am * self.a.wrist_share
            d = goal[:, j] - x[:, j]
            r = d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            want = d / r * torch.minimum(torch.minimum((2 * 0.8 * am * r).sqrt(), r / (2 * dt)), torch.full_like(r, vm))
            dv = want - v[:, j]
            dv = dv * (am * dt / dv.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1)
            out.append(v[:, j] + dv)
        v = torch.cat(out, -1)
        return x + v * dt, v

    @torch.no_grad()
    def run(self, g, noise=0.0, limit_catch=False, record=False):
        """g: genes. Returns per-world results of one throw + catch."""
        a, env, N, dev = self.a, self.env, self.N, self.dev
        i = g["start"]
        obs = env.reset_to(torch.ones(N, dtype=torch.bool, device=dev), self.qpos[i], self.qvel[i], self.ctrl[i])
        for p in self.pols:
            p.reset(None, env.knife_state())
        self.tracking, self.rec_ctrl, self.rec_net, self.rec_full, self.rec_goal, self.rec_plan = True, [], [], [], [], []
        self.tracker.reset(None, env.knife_state())
        whole = torch.zeros(N, device=dev)
        c0 = self.ctrl[i]
        x, v = c0[:, :6].clone(), torch.zeros(N, 6, device=dev)
        lo, hi = env.act_lo, env.act_hi
        T = a.knots * a.knot_steps
        knots = torch.cat([torch.zeros(N, 1, 28, device=dev), g["delta"]], 1)
        z = lambda *s: torch.zeros(N, *s, device=dev)  # noqa: E731
        alive, flying = torch.ones(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
        turn, best, axis, last, taken, okcount = z(), z(), z(3), z(3), z() > 0, z()
        kind, horiz, bestkind, besthoriz, sep, over, cut, near, air, bestair = (z() for _ in range(10))
        load_t, load_c = z(4), z(4)
        near_v, rec, snap = z() + 99, [], None
        end = z() - 1
        for t in range(T + a.recover):
            u = min((t + 1) / a.knot_steps, a.knots)
            k = min(int(u), a.knots - 1)
            d = knots[:, k] + (knots[:, k + 1] - knots[:, k]) * (u - k)
            goal = torch.minimum(torch.maximum(c0 + d * (hi - lo) / 2, lo), hi)
            taken |= (whole >= g["take"]) | (t >= T)
            ctrl = goal.clone()
            if taken.any():
                o = obs.clone()  # the experts know their own, smaller base range
                o[:, -28:-22] = (env.ctrl[:, :6] / self.old_span).clamp(-1, 1)
                acts = torch.stack([p.act(o, True) for p in self.pols]).clamp(-1, 1)[g["pol"], torch.arange(N, device=dev)]
                pc = env.action_to_ctrl(acts)
                pc[:, :6] = acts[:, :6] * self.old_span
                ctrl = torch.where(taken[:, None], pc, ctrl)
            free = taken & (not limit_catch)
            target = ctrl.clone()
            if record:
                self.rec_plan.append(torch.cat([x, v, taken[:, None].float()], -1))  # before the step
            nx, nv = self.limit(x, v, ctrl[:, :6])
            lead = nx + self.lag * nv
            ctrl[:, :6] = torch.where(free[:, None], ctrl[:, :6], lead)
            x, v = torch.where(free[:, None], env.qpos[:, :6], nx), torch.where(free[:, None], env.qvel[:, :6], nv)
            if noise:
                ctrl[:, 6:] += noise * torch.randn(N, 22, device=dev) * (hi - lo)[6:] / 2 * (~taken[:, None] | a.gentle)
            obs, term, _, inf = env.step(env.ctrl_to_action(ctrl))
            s = clean(inf["state"])
            for p in self.pols:
                if p.tracker is not None:
                    p.tracker(dict(s))
            alive &= ~term
            if record:
                rec.append(inf["final_physics"].clone())
                self.rec_ctrl.append(ctrl.clone())
                self.rec_goal.append(torch.cat([target[:, :6], ctrl[:, 6:]], -1))  # the base's part before the arm's limits
            load = wrist_load(s)
            load_t = torch.where((alive & ~taken)[:, None], torch.maximum(load_t, load), load_t)
            load_c = torch.where((alive & taken)[:, None], torch.maximum(load_c, load), load_c)
            blade, wz = s["world_rot"][:, :, 0], s["world_w"]
            # a flight starts at the first step without contact; its axis is the turning axis, square to the blade
            free_now = alive & ~self.touch
            fresh = free_now & ~flying
            ax = wz - (wz * blade).sum(-1, keepdim=True) * blade
            ax = ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            axis = torch.where(fresh[:, None], ax, axis)
            turn, air = torch.where(fresh, 0 * turn, turn), torch.where(fresh, 0 * air, air + 1)
            kind = torch.where(fresh, (axis * s["world_rot"][:, :, 2]).sum(-1).abs(), kind)
            horiz = torch.where(fresh, 1 - axis[:, 2].abs(), horiz)
            step = torch.atan2((torch.cross(last, blade, dim=-1) * axis).sum(-1), (last * blade).sum(-1))
            tipped = (blade * axis).sum(-1).abs() > math.sin(math.pi / 4)
            go = free_now & ~fresh & ~tipped
            turn = torch.where(go, turn + step, turn)
            flying = free_now & ~tipped
            last = blade.clone()
            whole = torch.where(alive, torch.maximum(whole, s["net_turn"]), whole)
            imp = go & (turn > best)
            best = torch.where(imp, turn, best)
            for dst, src in ((bestkind, kind), (besthoriz, horiz), (bestair, air)):
                dst[imp] = src[imp]
            r = (s["pos"] - torch.tensor((0.03, 0.0, 0.06), device=dev)).norm(dim=-1)
            sep = torch.where(imp, torch.maximum(sep, r), sep)
            # how close the knife comes back (and how slowly) once the turn is done
            closeness = torch.exp(-torch.relu(r - 0.05) / 0.06) * torch.exp(-s["linvel"].norm(dim=-1) / 4)
            near = torch.where(alive & (whole >= math.radians(330)), torch.maximum(near, closeness), near)
            cut += alive * (s["edge_contact"] > 0)
            if t >= T + a.recover - 20:
                okcount += alive & open_success(s)
        caught = alive & (okcount >= 15) & (self.tracker.turns > 0)
        over_t = torch.relu(load_t - 1).sum(-1)
        over_all = torch.relu(torch.maximum(load_t, load_c) - 1).sum(-1)
        out = {"turn": torch.rad2deg(whole) + 0.01, "blade_turn": torch.rad2deg(best), "caught": caught, "alive": alive, "cut": cut, "near": near, "air": bestair / 100, "kind": bestkind,
               "horiz": besthoriz, "sep": sep, "load_t": load_t, "load_c": load_c, "over": over_all if a.gentle else over_t, "over_throw": over_t}
        f = (whole / math.radians(330)).clamp(max=1) + 0.2 * (best / math.radians(330)).clamp(max=1) + near + 0.3 * alive + 3.0 * (caught & (out["turn"] >= 330)) - (0.1 if a.gentle else 0.05) * cut.clamp(max=10) * (out["turn"] >= 330)
        out["score"] = torch.nan_to_num(f - out["over"].clamp(max=3), nan=-9.0)
        return (out, torch.stack(rec, 1)) if record else out

    def fresh(self, n):
        d = self.dev
        size = torch.rand(n, 1, 1, device=d) * 0.7
        return {"start": torch.randint(0, len(self.qpos), (n,), device=d),
                "delta": (size * torch.randn(n, self.a.knots, 28, device=d)).clamp(-2, 2),
                "take": math.radians(60) + math.radians(265) * torch.rand(n, device=d),
                "pol": torch.randint(0, len(self.pols), (n,), device=d)}


def pick(g, i):
    return {k: v[i] for k, v in g.items()}


@torch.no_grad()
def main(a: Args) -> None:
    torch.manual_seed(a.seed)
    th = Thrower(a)
    N, dev = a.num_envs, a.device
    isl = torch.arange(N, device=dev) % a.islands
    pop, el = th.fresh(N), None
    if a.init:
        files = [torch.load(f, map_location=dev, weights_only=False) for f in a.init]
        old = {k: torch.cat([f["genes"][k].to(dev) for f in files]) for k in pop}
        w = torch.ones(len(old["take"]), device=dev)
        if a.gentle:  # favour throws that were already caught gently at times
            res = [f["results"] for f in files]
            w = 0.02 + torch.cat([r["noisy fingers"]["rate"] + 5 * r["catch within arm limits too"]["rate"] for r in res]).to(dev)
        o = pick(old, torch.multinomial(w, N, replacement=True))
        n_old = o["delta"].shape[1]
        if n_old < a.knots:  # longer than the old ones: hold the last targets
            o["delta"] = torch.cat([o["delta"], o["delta"][:, -1:].expand(-1, a.knots - n_old, -1)], 1)
        o["delta"] = (o["delta"] + 0.3 * torch.rand(N, 1, 1, device=dev) * torch.randn_like(o["delta"]) * (torch.rand(N, 1, 1, device=dev) < 0.7)).clamp(-2, 2)
        o["take"] = o["take"].clamp(1.0, 5.7)
        for k in pop:
            pop[k] = torch.where((isl < (a.islands if a.gentle else a.islands // 2)).view(-1, *[1] * (pop[k].dim() - 1)), o[k], pop[k])
    # --gentle: running mean score of a throw over the rounds it survived; a child starts from its parent's
    avg, tries = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    q = lambda x: "/".join(f"{y:.2f}" for y in torch.quantile(x.float(), torch.tensor([0.5, 0.9, 1.0], device=dev)).tolist()) if len(x) else "-"  # noqa: E731
    for rnd in range(a.rounds):
        o = th.run(pop, noise=a.search_noise, limit_catch=True) if a.gentle else th.run(pop)
        est = o["score"]
        if a.gentle:
            avg += (est - avg) / (tries + 1) if rnd == 0 else (est - avg) / (tries + 1).clamp(max=12)
            tries += 1
            est = avg
        full = o["turn"] >= 330
        ok = full & o["caught"]
        if a.gentle and rnd % 5 == 4:
            es = [avg[isl == i].topk(a.elites).values for i in range(a.islands)]
            print(f"   gentle: mean score of the best throws per island {[round(e.mean().item(), 2) for e in es]}, pol {torch.bincount(pop['pol'], minlength=len(th.pols)).tolist()}", flush=True)
        if rnd % 5 == 4 or rnd == a.rounds - 1 or rnd == 0:
            within = o["over"] == 0
            print(f"round {rnd + 1}: free turn deg p50/90/max {q(o['turn'])} | full turn {full.float().mean():.3f} (within arm limits {(full & within).float().mean():.3f}) "
                  f"| caught {ok.float().mean():.4f} (within {(ok & within).float().mean():.4f}, no edge contact {(ok & within & (o['cut'] == 0)).float().mean():.4f}) "
                  f"| best score per island {[round(o['score'][isl == i].max().item(), 2) for i in range(a.islands)]}", flush=True)
        parts, mem = [], []
        for i in range(a.islands):
            m = (isl == i).nonzero().squeeze(-1)
            g, sc = pick(pop, m), est[m]
            top = sc.topk(a.elites).indices
            e = pick(g, top)
            n = len(m) - a.elites
            j = torch.randint(0, a.elites, (n,), device=dev)
            c = {k: v.clone() for k, v in pick(e, j).items()}
            mate = pick(e, torch.randint(0, a.elites, (n,), device=dev))
            cross = (torch.rand(n, device=dev) < 0.25)[:, None, None] & (torch.rand(n, 1, 28, device=dev) < 0.5)
            c["delta"] = torch.where(cross, mate["delta"], c["delta"])
            size = 0.5 * 10 ** (-2 * torch.rand(n, 1, 1, device=dev))
            which = torch.rand(n, a.knots, 28, device=dev) < 10 ** (-1.5 * torch.rand(n, 1, 1, device=dev))
            c["delta"] = (c["delta"] + size * which * torch.randn_like(c["delta"])).clamp(-2, 2)
            c["take"] = (c["take"] + 0.3 * torch.randn(n, device=dev) * (torch.rand(n, device=dev) < 0.5)).clamp(1.0, 8.0 if a.gentle else 5.7)
            c["pol"] = torch.where(torch.rand(n, device=dev) < 0.1, torch.randint(0, len(th.pols), (n,), device=dev), c["pol"])
            new = th.fresh(n)
            rep = torch.rand(n, device=dev) < 0.08  # a new grip for a known throw, or a new throw
            c["start"] = torch.where(rep, new["start"], c["start"])
            scrap = torch.rand(n, device=dev) < (0.3 if rnd < 5 else 0.04)
            for k in c:
                c[k] = torch.where(scrap.view(-1, *[1] * (c[k].dim() - 1)), new[k], c[k])
            parts.append({k: torch.cat([e[k], c[k]]) for k in c})
            mem.append((torch.cat([sc[top], sc[top][j].clamp(max=3.0)]), torch.cat([tries[m][top], torch.ones(n, device=dev)])))
        el = {k: torch.stack([p[k][: a.elites] for p in parts]) for k in pop}
        if rnd % 10 == 9:  # in case the run is cut short
            torch.save({"genes": {k: v.flatten(0, 1).cpu() for k, v in el.items()}, "args": dataclasses.asdict(a)}, a.out + ".part")
        order = torch.cat([(isl == i).nonzero().squeeze(-1) for i in range(a.islands)])
        flat = {k: torch.cat([p[k] for p in parts]) for k in pop}
        inv = torch.empty_like(order)
        inv[order] = torch.arange(N, device=dev)
        pop = pick(flat, inv)
        avg, tries = (torch.cat(x)[inv] for x in zip(*mem, strict=True))
    # final test: each of the best throws many times with noise on the fingers
    best = {k: v.flatten(0, 1) for k, v in el.items()}
    M = len(best["take"])
    rep = torch.arange(N, device=dev) % M
    res = {}
    for name, kw in (("exact", {}), ("noisy fingers", {"noise": a.test_noise}), ("catch within arm limits too", {"noise": a.test_noise, "limit_catch": True})):
        o = th.run(pick(best, rep), **kw)
        cnt = torch.bincount(rep, minlength=M).float()
        mean = lambda x: torch.zeros(M, device=dev).index_add_(0, rep, x.float()) / cnt  # noqa: E731
        full, inside = o["turn"] >= 330, o["over"] == 0
        rate = mean(full & o["caught"])
        res[name] = {k: v.cpu() for k, v in o.items()} | {"rate": rate.cpu()}
        f = full
        print(f"{name}: full turn {full.float().mean():.3f}, throw within arm limits {(full & inside).float().mean():.3f}, caught {(full & o['caught']).float().mean():.3f} "
              f"(no edge contact {(full & o['caught'] & (o['cut'] == 0)).float().mean():.3f}); of the full turns: caught {o['caught'][f].float().mean():.3f}, air time s {q(o['air'][f])}, "
              f"height cm {q(o['sep'][f] * 100)}, hinge-axis share {q(o['kind'][f])}, axis level {q(o['horiz'][f])}, load throw {[round(x, 2) for x in o['load_t'][f].median(0).values.tolist()] if f.any() else '-'}, "
              f"load catch {[round(x, 2) for x in o['load_c'][f].median(0).values.tolist()] if f.any() else '-'}\n"
              f"   best throw per island caught {[round(x, 2) for x in rate.view(a.islands, -1).max(-1).values.tolist()]}", flush=True)
    torch.save({"genes": {k: v.cpu() for k, v in best.items()}, "results": res, "args": dataclasses.asdict(a)}, a.out)
    print("->", a.out, flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
