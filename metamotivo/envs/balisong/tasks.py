"""Trick specifications for training the per-trick experts (dataset C).

A task = reward on the palm-frame knife state (see rewards.py) + the initial-state mixture its
episodes start from + a success indicator for logging. Rewards are kept in [0, ~2.5] per step, plus
sparse bonuses.

Some tasks need memory across steps (flip counts completed half-flips, which a single state cannot
tell apart from jitter). Their TaskSpec has a `tracker` factory; the tracker's `features()` are
appended to the env observation for the expert policy only (datasets keep the plain observation).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable

import torch

from .rewards import cut, held, r_open
from .warp_env import ResetConfig

State = dict[str, torch.Tensor]


@dataclasses.dataclass
class TaskSpec:
    reward: Callable[[State], torch.Tensor]
    success: Callable[[State], torch.Tensor]
    reset: ResetConfig
    hold_weight: float = 0.2  # dense "keep the knife in the hand" term, so dropping is always worse
    action_rate_penalty: float = 0.02  # * mean squared change of the action between steps
    cut_penalty: float = 1.0  # per step in which the blade touches the hand (as large as the open bonus)
    # one-off penalty when the knife is dropped (episode terminates); without it, once penalties make the
    # expected future reward negative, dropping the knife early becomes the best way to end the episode
    drop_penalty: float = 20.0
    tracker: Callable[[], "KnifeFlipTracker | PotentialShaping | DirectedOpening"] | None = None  # per-env memory, see KnifeFlipTracker

    @property
    def extra_obs_dim(self) -> int:
        return 0 if self.tracker is None else self.tracker().feature_dim


# a handle counts as closed below 20 deg and open above 160 deg; the knife when both handles are
CLOSED_ANGLE = math.radians(20.0)
OPEN_ANGLE = math.radians(160.0)


class KnifeFlipTracker:
    """Per-env memory of the last end the whole knife reached (0 closed, 1 open) and the knife's
    orientation in the palm frame at that moment.

    A half-flip is the knife going from one end to the other: BOTH handles have to reach the far end
    (a full basic opening or closing), so working one handle back and forth earns nothing. The reward:
      * progress shaping phi(s') - phi(s), with phi = handle progress towards the far end (summed over
        both handles) + rot_weight * angle the knife has turned relative to the palm since the last end
        (/ pi, so the knife has to visibly swing around the hand, not be worked inside a closed fist).
        Back-and-forth motion that does not complete a half-flip sums to zero (no jitter farming).
      * a bonus per completed half-flip, paid only while the knife is held and the blade is off the hand.
      * a smaller milestone bonus the first time in a leg each handle reaches the far end (also clean).
        Unlike the shaping it is not taken back if the handle swings away again, so the first step of
        a closing (one handle swinging shut) is worth trying; it is paid at most once per handle per
        leg, so swinging one handle back and forth cannot farm it.
    After a half-flip, phi restarts from ~0 for the next leg without being charged as negative progress.
    """

    # last end (+-1), handles that already reached the far end this leg (+-1 each),
    # and the knife rotation since the last end (first two columns)
    feature_dim = 9

    def __init__(self, progress_weight: float = 2.0, rot_weight: float = 4.0, flip_bonus: float = 6.0,
                 handle_bonus: float = 2.0):
        self.progress_weight, self.rot_weight, self.flip_bonus = progress_weight, rot_weight, flip_bonus
        self.handle_bonus = handle_bonus
        self.last_end = self.R_end = self.phi = self.count = self.reached = None
        self.R = None  # current knife rotation in the palm frame, for features()

    def _rel(self, rot: torch.Tensor) -> torch.Tensor:
        return self.R_end.transpose(-1, -2) @ rot  # rotation since the last end, in the knife frame

    def _phi(self, hinge: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
        x = (hinge / math.pi).clamp(0, 1)
        prog = torch.where(self.last_end[:, None] > 0.5, 1 - x, x).sum(-1)
        cos = ((self._rel(rot).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        return self.progress_weight * prog + self.rot_weight * torch.arccos(cos) / math.pi

    def _at_target(self, hinge: torch.Tensor) -> torch.Tensor:
        """(N, 2): handle is at the far end of the current leg."""
        return torch.where(self.last_end[:, None] > 0.5, hinge < CLOSED_ANGLE, hinge > OPEN_ANGLE)

    def reset(self, mask: torch.Tensor | None, s: dict[str, torch.Tensor]) -> None:
        hinge, rot = s["hinge"], s["rot"]
        end = (hinge.mean(-1) > math.pi / 2).float()  # start from the nearer end; the first target is the far one
        if self.last_end is None or mask is None:
            self.last_end, self.R_end = end.clone(), rot.clone()
            self.count = torch.zeros(len(hinge), device=hinge.device)
        else:
            self.last_end[mask], self.R_end[mask], self.count[mask] = end[mask], rot[mask], 0
        phi, reached = self._phi(hinge, rot), self._at_target(hinge)  # a handle starting at the far end earns nothing
        if self.phi is None or mask is None:
            self.phi, self.R, self.reached = phi, rot.clone(), reached
        else:
            self.phi[mask], self.R[mask], self.reached[mask] = phi[mask], rot[mask], reached[mask]

    def __call__(self, s: dict[str, torch.Tensor]) -> torch.Tensor:
        """Reward for the transition into state s; adds s["half_flips"] (clean knife half-flips this episode)."""
        hinge, rot = s["hinge"], s["rot"]
        phi = self._phi(hinge, rot)
        shaping = phi - self.phi
        ok = (held(s) > 0.5) & (s["blade_contact"] == 0)
        at = self._at_target(hinge)
        first = at & ~self.reached
        milestones = (first & ok[:, None]).float().sum(-1)
        self.reached |= at  # a handle reaching the end while cutting / not held loses its milestone for this leg
        done = at.all(-1)
        clean = done & ok
        self.last_end = torch.where(done, 1 - self.last_end, self.last_end)
        self.reached &= ~done[:, None]  # new leg (a handle cannot already be at the new far end)
        self.R_end = torch.where(done[:, None, None], rot, self.R_end)
        self.phi = self._phi(hinge, rot)
        self.R = rot.clone()
        self.count += clean.float()
        s["half_flips"] = self.count.clone()
        return shaping + self.flip_bonus * clean.float() + self.handle_bonus * milestones

    def features(self) -> torch.Tensor:
        rel = self._rel(self.R)[..., :2].transpose(-1, -2).reshape(-1, 6)
        return torch.cat([self.last_end[:, None] * 2 - 1, self.reached.float() * 2 - 1, rel], -1)


class PotentialShaping:
    """Per-env memory of phi(s) for progress shaping: the reward is weight * (phi(s') - phi(s)).

    Unlike a per-step reward on phi itself, holding a state halfway (e.g. the knife clamped half-closed
    in a fist) earns nothing; only getting closer to the goal does, and backing off is charged.
    No policy features (feature_dim 0): the shaping depends on the current state only.
    """

    feature_dim = 0

    def __init__(self, phi: Callable[[State], torch.Tensor], weight: float):
        self.phi_fn, self.weight, self.phi = phi, weight, None

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        phi = self.phi_fn(s)
        if self.phi is None or mask is None:
            self.phi = phi
        else:
            self.phi[mask] = phi[mask]

    def __call__(self, s: State) -> torch.Tensor:
        phi = self.phi_fn(s)
        r = self.weight * (phi - self.phi)
        self.phi = phi
        return r

    def features(self) -> torch.Tensor:
        return torch.zeros((len(self.phi), 0), device=self.phi.device)


def open_success(s: State) -> torch.Tensor:
    return (held(s) > 0.5) & (s["hinge"] > 0.9 * math.pi).all(-1) & (s["blade_contact"] == 0)


def r_close_both(s: State) -> torch.Tensor:
    """Both handles closing while held. Mostly scored on the *more* open handle (like r_open on the less
    open one), so shutting one handle and leaving the other open earns little."""
    x = (s["hinge"] / math.pi).clamp(0, 1)
    return held(s) * (0.3 * (1 - x.mean(-1)) + 0.7 * (1 - x.max(-1).values))


def close_success(s: State) -> torch.Tensor:
    return (held(s) > 0.5) & (s["hinge"] < CLOSED_ANGLE).all(-1) & (s["blade_contact"] == 0)


def r_close_speed(s: State, vmax: float = 8.0) -> torch.Tensor:
    """Speed of the more open handle towards closed (rad/s / vmax, capped at 1) while held and not yet closed.

    A dense signal for the flick that frees a knife hanging half-closed from a pinch grip (see "close_speed"):
    progress shaping alone pays nothing until the handle actually moves, and from that grip random
    exploration almost never produces the swing."""
    h, v = s["hinge"], s["hinge_vel"]
    i = h.argmax(-1, keepdim=True)
    closing = (-v.gather(-1, i).squeeze(-1)).clamp(min=0)  # hinge angle decreasing = closing
    not_closed = h.max(-1).values > CLOSED_ANGLE
    return held(s) * (closing / vmax).clamp(max=1.0) * not_closed.float()


def r_open_speed(s: State, vmax: float = 8.0) -> torch.Tensor:
    """Speed of the less open handle towards open (rad/s / vmax, capped at 1) while held and not yet open.

    The open counterpart of r_close_speed, for the open expert's air-start stall: a knife caught nearly
    open (one handle ~160 deg, the other stuck at ~120 deg) with a finger or the palm between the handles.
    r_open already pays ~0.7 per step there, and freeing the handle means first moving the finger out."""
    h, v = s["hinge"], s["hinge_vel"]
    i = h.argmin(-1, keepdim=True)
    opening = v.gather(-1, i).squeeze(-1).clamp(min=0)  # hinge angle increasing = opening
    not_open = h.min(-1).values < 0.9 * math.pi  # open_success threshold
    return held(s) * (opening / vmax).clamp(max=1.0) * not_open.float()


def wedged(s: State) -> torch.Tensor:
    """A finger link touching both handles while the knife is mostly but not fully open (the more open handle
    past 90 deg, the less open one short of open_success): the open expert's air-start stall, a finger
    between two nearly open handles. Closed or open knives are not counted (gripping a closed knife or
    resting a finger between open handles is fine)."""
    h = s["hinge"]
    stage = (h.max(-1).values > 0.5 * math.pi) & (h.min(-1).values < 0.9 * math.pi)
    return s["finger_wedge"] * stage.float()


class DirectedOpening:
    """Opening that only pays if the knife rolls the requested way round the palm's finger axis (palm z).

    The plain "open" reward does not mention direction and every expert trained on it rolls the knife the same
    way (median +187 deg on the first opening, +140 deg on later ones; never negative). sign = -1 asks for the
    mirror image. Memory: the signed roll away from the closed rest pose, frozen the first time both handles are
    open, so opening the usual way and turning the open knife back afterwards does not count.
      * shaping on the roll up to `full` (paid once, charged back if undone)
      * per step, scaled by how much of `need` was rolled the right way: r_open, and r_open_speed for the less open
        handle swinging open
      * `success_bonus` per step while successfully open after rolling the right way
    Tried before, both 0% success from the closed rest start:
      * r_open per step + 1 on success, no speed term (runs/balisong_ppo/open_rev, 283M steps): rolled the knife
        over, then pried the handles to ~80 deg and held them there.
      * r_open as one-off progress shaping + 2 on success, with part-done starts (rev3, 194M, and rev4, 136M steps):
        held the closed knife still; waiting costs nothing and trying risks a drop.
    Meant for episodes starting from a closed knife; adds s["dir_ok"] and s["roll"] (rad, positive = requested way).
    """

    feature_dim = 2  # roll / pi, opened yet (+-1)

    def __init__(self, sign: float, need: float = math.radians(60.0), full: float = math.radians(120.0), weight: float = 5.0,
                 speed_weight: float = 0.5, success_bonus: float = 2.0, from_start: bool = False):
        """from_start: count the roll from wherever the knife starts instead of from the closed rest pose, and ask for
        proportionally less of it if the handles are already part-open (for the grips the reverse closer leaves)."""
        self.sign, self.need, self.full, self.weight, self.from_start = sign, need, full, weight, from_start
        self.speed_weight, self.success_bonus = speed_weight, success_bonus
        self.R = self.roll = self.opened = self.phi = self.scale = None

    def _start_roll(self, rot: torch.Tensor) -> torch.Tensor:
        """Roll already done at the start: angle of the blade normal from where it points in the closed rest pose
        (out of the palm, +x). ~0 for rest starts, > 0 for the part-rolled ones of make_roll_bank.py."""
        if self.from_start:
            return torch.zeros(len(rot), device=rot.device)
        return self.sign * torch.atan2(rot[:, 1, 2], rot[:, 0, 2])

    def _start_scale(self, s: State) -> torch.Tensor:
        """Share of `need` and `full` asked for in an episode that starts in s."""
        if self.from_start:
            return (1 - s["hinge"].mean(-1) / math.pi).clamp(0.05, 1)
        return torch.ones(len(s["hinge"]), device=s["hinge"].device)

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        scale = self._start_scale(s)
        self.scale = scale if self.scale is None or mask is None else torch.where(mask, scale, self.scale)
        if self.R is None or mask is None:
            self.R = s["rot"].clone()
            self.roll = self._start_roll(self.R)
            self.opened = torch.zeros(len(self.R), dtype=torch.bool, device=self.R.device)
        else:
            self.R[mask], self.roll[mask], self.opened[mask] = s["rot"][mask], self._start_roll(s["rot"][mask]), False
        phi = self._phi()
        self.phi = phi if self.phi is None or mask is None else torch.where(mask, phi, self.phi)

    def _gate(self) -> torch.Tensor:
        return (self.roll / (self.need * self.scale)).clamp(0, 1)

    def _phi(self) -> torch.Tensor:
        return self.weight * (self.roll / (self.full * self.scale)).clamp(-1, 1)

    def _turn(self, s: State, done: torch.Tensor) -> None:
        """Add this step's turn to the roll, unless the trick was finished before; then note whether it is now."""
        d = s["rot"] @ self.R.transpose(-1, -2)  # turn of this step, in the palm frame
        dz = torch.atan2(d[:, 1, 0] - d[:, 0, 1], d.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)  # ~ rotation about z
        self.roll = self.roll + self.sign * dz * (~self.opened).float()
        self.R = s["rot"].clone()
        self.opened = self.opened | done

    def __call__(self, s: State) -> torch.Tensor:
        self._turn(s, (s["hinge"] > 0.9 * math.pi).all(-1))
        s["roll"], s["dir_ok"] = self.roll.clone(), self.roll >= self.need * self.scale
        phi, old = self._phi(), self.phi
        self.phi = phi
        return (phi - old + self._gate() * (r_open(s) + self.speed_weight * r_open_speed(s))
                + self.success_bonus * (open_success(s) & s["dir_ok"]).float())

    def features(self) -> torch.Tensor:
        return torch.stack([self.roll / math.pi, self.opened.float() * 2 - 1], -1)


class DirectedClosing(DirectedOpening):
    """Closing that only pays if the knife rolls the requested way round the palm's finger axis (palm z).

    The usual close expert rolls the knife by -61 deg (median, 99% negative), back from the usual opening's +187.
    sign = +1 asks for the reverse closing, which undoes the reverse opening (-183). The roll counts from the start of
    the episode and freezes the first time the knife is closed. A knife that starts partly closed needs
    proportionally less of it: `need` and `full` are scaled by how open the handles are at the start.
      * progress shaping (paid once, charged back if undone) on the roll, and on r_close_both scaled by how much of
        `need` was rolled the right way. Closedness is not paid per step: that was farmed by clamping the knife
        half-closed in a fist (see "close")
      * per step: r_close_speed, scaled the same way, and `success_bonus` while closed after rolling the right way
    """

    feature_dim = 3  # roll / pi, closed yet (+-1), roll needed / pi

    def __init__(self, sign: float, need: float = math.radians(30.0), full: float = math.radians(60.0), weight: float = 5.0,
                 close_weight: float = 10.0, speed_weight: float = 0.5, success_bonus: float = 2.0):
        super().__init__(sign, need, full, weight, speed_weight, success_bonus)
        self.close_weight = close_weight

    def _start_roll(self, rot: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(rot), device=rot.device)

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        self.state = s  # _phi also needs the hinge angles
        super().reset(mask, s)

    def _start_scale(self, s: State) -> torch.Tensor:
        return (s["hinge"].mean(-1) / math.pi).clamp(0.05, 1)

    def _phi(self) -> torch.Tensor:
        return (self.weight * (self.roll / (self.full * self.scale)).clamp(-1, 1)
                + self.close_weight * self._gate() * r_close_both(self.state))

    def __call__(self, s: State) -> torch.Tensor:
        self._turn(s, (s["hinge"] < CLOSED_ANGLE).all(-1))
        s["roll"], s["dir_ok"] = self.roll.clone(), self.roll >= self.need * self.scale
        self.state = s
        phi, old = self._phi(), self.phi
        self.phi = phi
        return (phi - old + self._gate() * self.speed_weight * r_close_speed(s)
                + self.success_bonus * (close_success(s) & s["dir_ok"]).float())

    def features(self) -> torch.Tensor:
        return torch.cat([super().features(), (self.need * self.scale / math.pi)[:, None]], -1)


class RolloverTracker:
    """Rollover: the open knife spins about its long (blade) axis in the fingers.

    Memory: the net turn about the knife's x axis relative to the palm, counted only while both handles are open past
    `min_open` and the knife is near the palm, and the furthest net turn so far. Either direction is fine.
      * progress is paid only for new ground: a net turn further than ever before in the episode, `weight` per full
        turn, so rocking the knife back and forth earns nothing (r_rollover, a reward on spin speed, would pay for it)
      * a bonus per completed full turn, paid once the knife is open, held and off the blade
    Adds s["turns"] (completed turns, bonus paid) and s["net_turn"] (rad).
    """

    feature_dim = 4  # sin / cos of the net turn, net turn (full turns / 3), how far behind the furthest it is

    def __init__(self, weight: float = 20.0, turn_bonus: float = 10.0, min_open: float = math.radians(120.0)):
        self.weight, self.turn_bonus, self.min_open = weight, turn_bonus, min_open
        self.R = self.net = self.far = self.turns = None

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        if self.R is None or mask is None:
            self.R = s["rot"].clone()
            self.net, self.far, self.turns = (torch.zeros(len(self.R), device=self.R.device) for _ in range(3))
        else:
            self.R[mask] = s["rot"][mask]
            self.net[mask], self.far[mask], self.turns[mask] = 0, 0, 0

    def __call__(self, s: State) -> torch.Tensor:
        d = self.R.transpose(-1, -2) @ s["rot"]  # turn of this step, in the knife frame
        dx = torch.atan2(d[:, 2, 1] - d[:, 1, 2], d.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)  # ~ rotation about x
        self.R = s["rot"].clone()
        on = (s["hinge"].min(-1).values > self.min_open) & (held(s) > 0.5)
        self.net = self.net + dx * on.float()
        far = torch.maximum(self.far, self.net.abs())
        r = self.weight * (far - self.far) / (2 * math.pi)
        self.far = far
        due = (far >= 2 * math.pi * (self.turns + 1)) & open_success(s)
        self.turns = self.turns + due.float()
        s["turns"], s["net_turn"] = self.turns.clone(), self.net.clone()
        return r + self.turn_bonus * due.float()

    def features(self) -> torch.Tensor:
        t = self.net / (2 * math.pi)
        return torch.stack([torch.sin(self.net), torch.cos(self.net), (t / 3).clamp(-2, 2),
                            ((self.far - self.net.abs()) / math.pi).clamp(0, 2)], -1)


def flip_success(s: State) -> torch.Tensor:
    """At least two clean knife half-flips (e.g. a full opening, then a full closing) in the episode so far."""
    return s["half_flips"] >= 2


TASKS: dict[str, TaskSpec] = {
    # basic opening: from a closed knife on the palm to both handles open, knife still in hand,
    # without the blade touching the hand
    "open": TaskSpec(
        reward=lambda s: r_open(s) + 1.0 * open_success(s).float(),
        success=open_success,
        reset=ResetConfig(p_rest_closed=0.6, p_rest_open=0.0, p_air=0.4),
    ),
    # opening with the knife rolling the other way round the finger axis than the "open" expert does. From closed
    # rest starts only: for a knife starting in the air with random hinges the direction means little.
    "open_rev": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: open_success(s) & s["dir_ok"],
        reset=ResetConfig(p_rest_closed=1.0, p_rest_open=0.0, p_air=0.0),
        tracker=lambda: DirectedOpening(sign=-1.0),
    ),
    # open_rev that also reopens a knife the reverse closer has just closed, for continuous reverse flips. That knife
    # lies across the palm, rolled ~133 deg from the rest pose; the open_rev expert never reopened it (0 of 1024
    # chains). Fine-tune from open_rev with --start_bank datasets/balisong_starts/close_rev_expert_partopen.pt.
    "open_rev_chain": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: open_success(s) & s["dir_ok"],
        reset=ResetConfig(p_rest_closed=1.0, p_rest_open=0.0, p_air=0.0),
        tracker=lambda: DirectedOpening(sign=-1.0, from_start=True),
    ),
    # open + a bonus for the less open handle swinging open (r_open_speed), for fine-tuning the open expert
    # out of its air-start stall (finger or palm between nearly open handles). Weight 0.3: 0.5 on the
    # close counterpart freed more stalls but doubled the drops.
    # Result (ft from runs/balisong_ppo/ft/open, 30% air-stall starts, stopped at 90M): no gain. Stall poses
    # 0.9% -> 1.5% success, fixed air starts 27.5% -> 24.3%; rest starts unchanged at 99.9%.
    "open_speed": TaskSpec(
        reward=lambda s: r_open(s) + 1.0 * open_success(s).float() + 0.3 * r_open_speed(s),
        success=open_success,
        reset=ResetConfig(p_rest_closed=0.6, p_rest_open=0.0, p_air=0.4),
    ),
    # open - a penalty per step in which a finger is wedged between two nearly open handles (wedged), for
    # fine-tuning the open expert out of its air-start stall: in 40% of those stalls a finger link touches both
    # handles (vs 7% of successes) and r_open still pays ~0.7 per step there. The penalty drops that to ~0.2,
    # still above the -0.2 hold-term loss of a drop, so freeing the finger must not cost the knife.
    # Result (300M from ppo_experts/open, finger phalanges only): new air starts 34.5% -> 39.7% success at 210M,
    # drops unchanged (15.6%); stuck episodes wedged 39% -> 7%, partly by moving the wedge onto the index
    # knuckle link (2% -> 14% of stalls), now counted as well. Continued 200M with the knuckle links counted
    # (runs/balisong_ppo/ft2/open_wedge): 47.3% success, 15.5% drops, rest starts 99.9%, but reopening from
    # close-expert end states dropped 4.6% (was 2.3%). 100M more with half the starts there
    # (runs/balisong_ppo/ft3/open_wedge): air 46.4% / 15.2%, reopening 95.3% / 3.5% -> new open expert.
    "open_wedge": TaskSpec(
        reward=lambda s: r_open(s) + 1.0 * open_success(s).float() - 0.5 * wedged(s),
        success=open_success,
        reset=ResetConfig(p_rest_closed=0.4, p_rest_open=0.0, p_air=0.6),
    ),
    # basic closing: from an open (or partly open) knife held in the hand to both handles shut around the
    # blade, knife still in hand, blade off the hand. Train with --start_bank (end states of the open
    # expert, scripts/balisong/make_start_bank.py) so it starts where the open expert leaves off and the
    # two chain into flips; the rest_open reset below is only the fallback mixture.
    # Progress towards closed is paid as shaping (a full close from open is worth 10 in total), not per
    # step: a per-step reward on how closed the handles are was farmed by clamping the knife half-closed
    # (~50 deg) in a fist. The only per-step reward is for the knife fully and cleanly closed.
    "close": TaskSpec(
        reward=lambda s: 1.0 * close_success(s).float(),
        success=close_success,
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=lambda: PotentialShaping(r_close_both, weight=10.0),
    ),
    # closing with the knife rolling the other way round the finger axis than the "close" expert does. Train from the
    # reverse opener's open grips (--start_bank datasets/balisong_starts/open_rev_expert_partclosed.pt,
    # --start_bank_frac 1.0); they differ from the usual ones (the "close" expert drops 71% of them).
    "close_rev": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: close_success(s) & s["dir_ok"],
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=lambda: DirectedClosing(sign=1.0),
    ),
    # close + a bonus for the more open handle swinging shut (r_close_speed), for fine-tuning the close expert
    # out of its stall: a handle pinched in the thumb web with the rest of the knife hanging half-closed, a
    # pose the policy holds forever because nothing pays until the hanging handle swings. Swinging it back
    # and forth earns at most ~0.5 * 0.5 per step, well below the 1 per step for the knife closed.
    # Result (300M steps from runs/balisong_ppo/close, 40% stall starts): stall poses 2.3% -> 13.8% success,
    # but from real open-expert states 89.7% -> 87.5% success with drops 1.8% -> 4.4%.
    "close_speed": TaskSpec(
        reward=lambda s: 1.0 * close_success(s).float() + 0.5 * r_close_speed(s),
        success=close_success,
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=lambda: PotentialShaping(r_close_both, weight=10.0),
    ),
    # close_speed with a smaller speed bonus and twice the drop penalty, fine-tuned from the close_speed expert:
    # that one frees ~14% of stalls but drops the knife from real open starts more often (4.4% vs 1.8%).
    # Result (stopped at 45M): worse, real open-expert states 85.6% success / 6.0% drops at 25M.
    "close_safe": TaskSpec(
        reward=lambda s: 1.0 * close_success(s).float() + 0.3 * r_close_speed(s),
        success=close_success,
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=lambda: PotentialShaping(r_close_both, weight=10.0),
        drop_penalty=40.0,
    ),
    # the open knife spinning about its long axis in the fingers: at least one full net turn, ending open and held with
    # the blade off the hand. Train from the open grips of both openers and lifted, spinning copies of them
    # (scripts/balisong/make_spin_bank.py, --start_bank_frac 1.0).
    "rollover": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: (s["turns"] >= 1) & open_success(s),
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=RolloverTracker,
        drop_penalty=10.0,
    ),
    # repeated full openings / closings (half-flips) without dropping the knife or touching the blade;
    # the reward comes from the tracker (progress shaping + per-half-flip bonus)
    "flip": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=flip_success,
        reset=ResetConfig(p_rest_closed=0.3, p_rest_open=0.4, p_air=0.3),
        tracker=KnifeFlipTracker,
    ),
}


class RewardFn:
    """Env reward hook: task reward (+ tracker reward) + hold term - blade-contact and action-rate penalties.

    The env calls it on the pre-reset state of every world each step, then on_reset() for the worlds it
    reset. `features()` is the tracker memory for the next observation (None without a tracker), and
    `final_features` the memory before the reset, to pair with info["final_obs"].
    """

    def __init__(self, task: TaskSpec):
        self.task = task
        self.tracker = task.tracker() if task.tracker is not None else None
        self.prev_action = None
        self.fresh = None  # worlds whose first step is next: no action-rate penalty against the old episode
        self.final_features = None

    def __call__(self, state: State, action: torch.Tensor) -> torch.Tensor:
        t = self.task
        r = t.reward(state) + t.hold_weight * held(state) - t.cut_penalty * cut(state)
        if self.tracker is not None:
            r = r + self.tracker(state)
            self.final_features = self.tracker.features().clone()
        if self.prev_action is not None and self.prev_action.shape == action.shape:
            rate = (action - self.prev_action).pow(2).mean(-1)
            if self.fresh is not None:
                rate = rate * (~self.fresh).float()
            r = r - t.action_rate_penalty * rate
        self.prev_action = action.detach().clone()
        self.fresh = torch.zeros(len(action), dtype=torch.bool, device=action.device)
        return r

    def on_reset(self, mask: torch.Tensor | None, state: State) -> None:
        if self.tracker is not None:
            self.tracker.reset(mask, state)
        if mask is None:
            self.prev_action = self.fresh = None
        elif self.fresh is not None:
            self.fresh |= mask

    def features(self) -> torch.Tensor | None:
        return None if self.tracker is None else self.tracker.features()

    def policy_obs(self, obs: torch.Tensor, final: bool = False) -> torch.Tensor:
        """Expert-policy input: env observation + tracker memory (pre-reset memory for final_obs)."""
        f = self.final_features if final else self.features()
        return obs if f is None else torch.cat([obs, f], -1)


def make_reward_fn(task: TaskSpec) -> RewardFn:
    return RewardFn(task)
