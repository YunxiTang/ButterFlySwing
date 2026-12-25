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

from .rewards import PALM_CENTER, WRIST_LIMITS, cut, held, r_open, wrist_excess
from .warp_env import ResetConfig

State = dict[str, torch.Tensor]
HANDLE_SIDE = (-1.0, 1.0)  # which way (knife +y / -y) the bite / safe handle swings from closed


@dataclasses.dataclass
class TaskSpec:
    reward: Callable[[State], torch.Tensor]
    success: Callable[[State], torch.Tensor]
    reset: ResetConfig
    hold_weight: float = 0.2  # dense "keep the knife in the hand" term, so dropping is always worse
    action_rate_penalty: float = 0.02  # * mean squared change of the action between steps
    cut_penalty: float = 1.0  # per step in which the blade touches the hand (as large as the open bonus)
    spine_ok: bool = False  # the cut penalty leaves out contacts on the blade's blunt spine
    wrist_penalty: float = 0.0  # * how far the hand's base moves beyond wrist_limits (rewards.wrist_excess)
    wrist_limits: tuple[float, float, float, float] = WRIST_LIMITS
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


def caught(s: State, close: bool) -> torch.Tensor:
    """0..1: how far a knife that orbits the index finger has come back into the palm, and closed (or opened) there. Reaches
    further than held(), which is ~0 for a knife on the fingertip."""
    d = (s["pos"] - torch.tensor(PALM_CENTER, device=s["pos"].device)).norm(dim=-1)
    x = (s["hinge"] / math.pi).clamp(0, 1)
    end = 0.3 * (1 - x.mean(-1)) + 0.7 * (1 - x.max(-1).values) if close else 0.3 * x.mean(-1) + 0.7 * x.min(-1).values
    return torch.exp(-(d - 0.06).clamp(min=0) / 0.06) * (0.4 + 0.6 * end)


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


def around_thumb(s: State, finger: str = "thumb") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where the knife is relative to the thumb: thumb direction u (N, 3), distance of the pivot from the thumb's axis,
    how far along the thumb the pivot is (0 base, 1 tip), and |cos| between u and the knife's hinge axis. `finger` = "index" for
    the same about the index finger."""
    a, b = s[finger][:, 0], s[finger][:, 1]
    u = b - a
    length = u.norm(dim=-1, keepdim=True)
    u = u / length
    d = s["pos"] - a
    along = (d * u).sum(-1, keepdim=True)
    return u, (d - along * u).norm(dim=-1), (along / length).squeeze(-1), (u * s["rot"][..., :, 2]).sum(-1).abs()


class ThumbRolloverTracker:
    """Thumb rollover: the knife goes round the thumb and is caught open again.

    A pass counts while the thumb goes through the plane the knife turns in: hinge axis roughly along the thumb, pivot
    within `radius` of the thumb's axis and between its base and its tip. A pass starts with the knife on the thumb, and
    its hinge axis at that moment (palm frame) is the axis of the pass. The memory is how far the blade's direction has
    swung round that fixed axis, either way. A pass is lost once the knife has been off the thumb for `grace` steps, has
    turned more than `max_air` in total while off it, or its hinge axis has tipped more than 45 deg from the pass's axis.
    (Adding up the rotation about the thumb instead was farmed: rolls about the knife's long axis and wobbles summed to
    270 deg while the blade swung by only 35.)
      * `credit` (training only): a knife that starts on the thumb already turning gets a random part of the pass, up to
        this share, as already done, so that finishing one can be learned before a whole one works. Such a rollover
        counts in s["turns"] but not in s["earned"]
      * paid once per rollover, for new ground only: bringing the knife to the thumb (`approach`), turning about it up
        to `turn` (`weight`), and opening the knife again after that (`reopen`)
      * `bonus` once the knife is open, held and off the blade after a full pass; then the next rollover can start
    Adds s["turns"] (rollovers finished), s["net_turn"] (rad) and s["on_thumb"].
    """

    feature_dim = 5  # net turn of this pass, furthest so far, pass complete, on the thumb, distance from the thumb

    def __init__(self, turn: float = math.radians(270.0), radius: float = 0.05, grace: int = 8, approach: float = 3.0,
                 weight: float = 20.0, reopen: float = 5.0, bonus: float = 15.0,
                 max_air: float = math.radians(90.0), finger: str = "thumb"):
        self.finger = finger  # "index": the chaplin, see TASKS["chaplin"]
        self.turn, self.radius, self.grace, self.max_air = turn, radius, grace, max_air
        self.w_approach, self.w_turn, self.w_reopen, self.bonus = approach, weight, reopen, bonus
        self.credit = 0.0
        self.R = None

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        names = ("net", "far", "near", "opened", "full", "off", "turns", "on", "dist", "given", "earned",
                 "going", "air")  # a pass is under way; turn made off the thumb in it
        if self.R is None or mask is None:
            self.R, self.axis = s["rot"].clone(), s["rot"][..., :, 2].clone()
            for n in names:
                setattr(self, n, torch.zeros(len(self.R), device=self.R.device))
        else:
            self.R[mask], self.axis[mask] = s["rot"][mask], s["rot"][mask][..., :, 2]
            for n in names:
                getattr(self, n)[mask] = 0
        if self.credit > 0:
            u, dist, along, align = around_thumb(s, self.finger)
            spin = (s["angvel"] * u).sum(-1)
            m = self._on(dist, along, align) & (spin.abs() > 2.0)
            if mask is not None:
                m &= mask
            part = self.turn * self.credit * torch.rand(len(m), device=m.device)
            sign = spin.sign()
            if "start_net" in s:  # the start's own pass so far (see pass_state) instead of a random part of one
                p = s["start_net"]
                m = p[:, 0] != 0 if mask is None else mask & (p[:, 0] != 0)
                part, sign = p[:, 0].abs().clamp(max=self.turn), p[:, 0].sign()
                self.axis = torch.where(m[:, None], p[:, 1:4], self.axis)
                self.air = torch.where(m, p[:, 4], self.air)
            self.going = torch.where(m, torch.ones_like(part), self.going)
            self.net = torch.where(m, part * sign, self.net)
            self.far = torch.where(m, part, self.far)
            self.given = torch.where(m, torch.ones_like(part), self.given)
            self.full = torch.where(m & (part >= self.turn), torch.ones_like(part), self.full)

    def pass_state(self) -> torch.Tensor:
        """The current pass, (N, 5): net turn, its axis, turn made off the thumb. For start banks (key "net")."""
        return torch.cat([(self.net * self.going)[:, None], self.axis, self.air[:, None]], -1)

    def _on(self, dist, along, align) -> torch.Tensor:
        return (dist < self.radius) & (along > 0.1) & (along < 1.0) & (align > 0.7)

    def __call__(self, s: State) -> torch.Tensor:
        _, dist, along, align = around_thumb(s, self.finger)
        self.dist = dist
        x0, x, z, n = self.R[..., :, 0], s["rot"][..., :, 0], s["rot"][..., :, 2], self.axis
        self.R = s["rot"].clone()
        # how far the blade's direction swung round the axis of the pass in this step
        step = torch.atan2((n * torch.linalg.cross(x0, x)).sum(-1), (x0 * x).sum(-1) - (x0 * n).sum(-1) * (x * n).sum(-1))
        on = self._on(dist, along, align)
        self.on = on.float()
        self.off = torch.where(on, 0.0, self.off + 1)
        air = self.air + step.abs() * ~on
        # a short hop off the thumb belongs to the pass
        touring = (self.going > 0) & (self.off < self.grace) & (air < self.max_air) & ((z * n).sum(-1) > 0.7)
        self.net, self.air = torch.where(touring, self.net + step, 0.0), air * touring
        start = on & ~touring
        self.axis = torch.where(start[:, None], z, n)
        self.going = (touring | start).float()
        lost = (self.given > 0) & ~touring & (self.full == 0)  # a lost pass also loses its head start
        self.given, self.far = self.given * ~lost, self.far * ~lost
        far = torch.maximum(self.far, self.net.abs().clamp(max=self.turn))
        outside = torch.relu(0.1 - along) + torch.relu(along - 1.0)
        near = torch.maximum(self.near, align.square() * torch.exp(-(torch.relu(dist - self.radius) + 0.08 * outside) / 0.04))
        self.full = torch.maximum(self.full, (far >= self.turn).float())
        opened = torch.maximum(self.opened, self.full * r_open(s))
        r = (self.w_approach * (near - self.near) + self.w_turn * (far - self.far) / self.turn
             + self.w_reopen * (opened - self.opened))
        self.near, self.far, self.opened = near, far, opened
        due = (self.full > 0) & open_success(s)
        self.turns = self.turns + due
        self.earned = self.earned + (due & (self.given == 0))
        for n in ("net", "far", "near", "opened", "full", "given", "going", "air"):
            setattr(self, n, getattr(self, n) * ~due)
        s["turns"], s["net_turn"], s["on_thumb"] = self.turns.clone(), self.net.clone(), self.on.clone()
        s["earned"] = self.earned.clone()
        return r + self.bonus * due

    def features(self) -> torch.Tensor:
        return torch.stack([(self.net / self.turn).clamp(-2, 2), self.far / self.turn, self.full, self.on,
                            (self.dist / 0.05).clamp(max=3)], -1)


def chaplin_tracker() -> ThumbRolloverTracker:
    """Chaplin: the knife makes a whole turn round the index finger, resting on the blade's spine or a handle, and is
    caught open. Same rules as the thumb rollover (the blade's direction has to swing round a fixed axis), but 360 deg,
    and the pivot may be a little further from the finger, which lies along the spine."""
    return ThumbRolloverTracker(turn=math.radians(360.0), radius=0.06, finger="index")


class AerialTracker:
    """Standard aerial: the open knife leaves the hand, the whole knife turns once end over end in free flight, and it is
    caught open.

    A flight starts at the first step in which nothing of the knife touches the hand; its axis is the knife's hinge axis at
    that moment, in world coordinates (the hand turns meanwhile). The turn is that of the piece (blade, either handle) that
    has turned least the way the knife goes round, so handles that merely swing do not count. A flight is lost
    when the hand has touched the knife for more than `max_touch` steps in it, or the hinge axis tips by more than 45 deg.
      * paid once, for new ground only: the turn (`weight`); after a full turn, bringing the knife back slowly to the palm
        (`approach`) and having it open in the hand (`reopen`)
      * `bonus` once the knife has been open, in the hand and off the blade for `hold` steps in a row, at most `window`
        steps after the turn was complete; half of it depends on how open the handles stayed in flight
      * `credit` > 0: starts from a bank carry on with their flight (start_net, see pass_state), counted in s["turns"] but
        not in s["earned"]
    Adds s["turns"], s["earned"], s["net_turn"] (rad) and s["flying"].
    """

    feature_dim = 5  # turn in this flight, furthest so far, turn complete, in flight, steps held after it

    def __init__(self, turn: float = math.radians(330.0), max_touch: int = 4, hold: int = 15, window: int = 100,
                 weight: float = 15.0, approach: float = 5.0, reopen: float = 5.0, bonus: float = 20.0,
                 clean: float = 0.0):
        self.clean = clean  # on top of the bonus if the edge or tip has not touched the hand since the last one (or the start)
        self.turn, self.max_touch, self.hold, self.window = turn, max_touch, hold, window
        self.w_turn, self.w_approach, self.w_reopen, self.bonus = weight, approach, reopen, bonus
        self.credit = 0.0
        self.dirs = None

    @staticmethod
    def pieces(s: State) -> tuple[torch.Tensor, torch.Tensor]:
        """World directions of blade, bite and safe handle (N, 3, 3), all pointing the same way when open, and hinge axis."""
        R = s["palm_rot"] @ s["rot"]
        h, x, y = s["hinge"], R[:, :, 0], R[:, :, 1]
        side = torch.tensor(HANDLE_SIDE, device=h.device)
        a = -(torch.cos(h)[..., None] * x[:, None] + (side * torch.sin(h))[..., None] * y[:, None])
        return torch.cat([x[:, None], a], 1), R[:, :, 2]

    def reset(self, mask: torch.Tensor | None, s: State) -> None:
        dirs, z = self.pieces(s)
        n = len(z)
        names = ("far", "full", "since", "held", "near", "opened", "turns", "earned", "flying", "touched", "given", "openness", "steps", "cuts")
        if self.dirs is None or mask is None:
            mask = torch.ones(n, dtype=torch.bool, device=z.device)
            self.dirs, self.axis, self.net = dirs.clone(), z.clone(), torch.zeros(n, 3, device=z.device)
            for k in names:
                setattr(self, k, torch.zeros(n, device=z.device))
        else:
            self.dirs[mask], self.axis[mask], self.net[mask] = dirs[mask], z[mask], 0
            for k in names:
                getattr(self, k)[mask] = 0
        if self.credit > 0 and "start_net" in s:
            p = s["start_net"]
            m = mask & (p[:, 4] > 0)
            done = p[:, 0].abs().clamp(max=self.turn)
            self.axis = torch.where(m[:, None], p[:, 1:4], self.axis)
            self.net = torch.where(m[:, None], p[:, :1].expand(-1, 3), self.net)
            self.far = torch.where(m, done, self.far)
            self.full = torch.where(m, (done >= self.turn).float(), self.full)
            self.flying, self.given = torch.where(m, 1.0, self.flying), torch.where(m, 1.0, self.given)
            self.steps, self.openness = torch.where(m, 1.0, self.steps), torch.where(m, s["hinge"].min(-1).values.clamp(0, math.pi) / math.pi, self.openness)

    def least(self) -> torch.Tensor:
        """Turn of the piece that has turned least, signed; 0 if the pieces have gone different ways."""
        lo, hi = self.net.min(-1).values, self.net.max(-1).values
        return torch.where(lo > 0, lo, torch.where(hi < 0, hi, 0.0))

    def pass_state(self) -> torch.Tensor:
        """The current flight, (N, 5): turn, axis (world), in flight. For start banks (key "net")."""
        return torch.cat([(self.least() * self.flying)[:, None], self.axis, self.flying[:, None]], -1)

    def __call__(self, s: State) -> torch.Tensor:
        dirs, z = self.pieces(s)
        n = self.axis[:, None]
        x0, x = self.dirs, dirs
        step = torch.atan2((n * torch.linalg.cross(x0, x)).sum(-1), (x0 * x).sum(-1) - (x0 * n).sum(-1) * (x * n).sum(-1))
        self.dirs = dirs.clone()
        touch = s["touch"] > 0
        self.touched = self.touched + touch
        on = (self.flying > 0) & (self.touched <= self.max_touch) & ((z * self.axis).sum(-1) > 0.7)
        start = ~touch & ~on
        self.net = torch.where(on[:, None], self.net + step * ~touch[:, None], 0.0)  # turning against the hand does not count
        self.axis = torch.where(start[:, None], z, self.axis)
        self.touched = torch.where(start, 0.0, self.touched)
        open_now = s["hinge"].min(-1).values.clamp(0, math.pi) / math.pi
        turning = on & (self.full == 0)
        self.openness = torch.where(start & (self.full == 0), open_now, self.openness + open_now * turning)
        self.steps = torch.where(start & (self.full == 0), 1.0, self.steps + turning)
        lost = (self.given > 0) & ~on & (self.full == 0)  # a lost flight also loses its head start
        self.given, self.far = self.given * ~lost, self.far * ~lost
        self.flying = (on | start).float()
        turned = self.least().abs() * self.flying
        far = torch.maximum(self.far, turned.clamp(max=self.turn))
        self.full = torch.maximum(self.full, (turned >= self.turn).float())
        self.since = (self.since + 1) * self.full
        late = self.since > self.window  # not caught in time: needs another flight
        self.full, self.since = self.full * ~late, self.since * ~late
        slow = torch.exp(-s["linvel"].norm(dim=-1) / 2)
        near = torch.maximum(self.near, self.full * held(s) * slow)
        opened = torch.maximum(self.opened, self.full * touch * r_open(s))
        r = self.w_turn * (far - self.far) / self.turn + self.w_approach * (near - self.near) + self.w_reopen * (opened - self.opened)
        self.far, self.near, self.opened = far, near, opened
        self.held = (self.held + 1) * ((self.full > 0) & touch & open_success(s))
        due = self.held >= self.hold
        quality = 0.5 + 0.5 * self.openness / self.steps.clamp(min=1)
        self.cuts = self.cuts + (s["edge_contact"] > 0) if self.clean > 0 else self.cuts
        pay = self.bonus * due * quality + self.clean * due * (self.cuts == 0)
        self.cuts = self.cuts * ~due
        self.turns, self.earned = self.turns + due, self.earned + (due & (self.given == 0))
        for k in ("far", "near", "opened", "full", "since", "held", "given"):
            setattr(self, k, getattr(self, k) * ~due)
        s["turns"], s["earned"], s["net_turn"], s["flying"] = self.turns.clone(), self.earned.clone(), turned, self.flying.clone()
        return r + pay

    def features(self) -> torch.Tensor:
        return torch.stack([(self.least() * self.flying / self.turn).clamp(-2, 2), self.far / self.turn, self.full, self.flying, self.held / self.hold], -1)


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
    # out of the chaplin: from a knife orbiting the index finger (--start_bank, --start_bank_frac 1.0) to a closed or an open
    # knife in the hand
    "catch_close": TaskSpec(
        reward=lambda s: 1.0 * close_success(s).float() + 0.3 * r_close_speed(s),
        success=close_success,
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        spine_ok=True,
        tracker=lambda: PotentialShaping(lambda s: caught(s, True), weight=20.0),
    ),
    "catch_open": TaskSpec(
        reward=lambda s: 1.0 * open_success(s).float() + 0.3 * r_open_speed(s),
        success=open_success,
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        spine_ok=True,
        tracker=lambda: PotentialShaping(lambda s: caught(s, False), weight=20.0),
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
    # the open knife swings round the thumb and is caught open again (the flippers' "rollover"; the task above is a roll
    # about the knife's long axis). Train with --start_bank datasets/balisong_starts/thumb_rollover.pt
    # (scripts/balisong/make_thumb_bank.py), whose easier half starts on the thumb, already turning.
    "thumb_rollover": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: (s["turns"] >= 1) & open_success(s),
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=ThumbRolloverTracker,
        drop_penalty=10.0,
    ),
    # the open knife makes a whole turn round the index finger, resting on its spine or a handle, and is caught open. Train
    # with --credit 1 and a start bank of scripts/balisong/search_thumb_paths.py --finger index
    "chaplin": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: (s["turns"] >= 1) & open_success(s),
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=chaplin_tracker,
        spine_ok=True,
        drop_penalty=10.0,
    ),
    # the open knife is thrown, turns once end over end in the air and is caught open. Train with --credit 1, a start bank of
    # scripts/balisong/make_aerial_bank.py and --env.drop_distance 0.4 (throws go up to 0.35 m from the palm)
    "aerial": TaskSpec(
        reward=lambda s: torch.zeros(len(s["hinge"]), device=s["hinge"].device),
        success=lambda s: (s["turns"] >= 1) & open_success(s),
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=AerialTracker,
        spine_ok=True,
        drop_penalty=10.0,
    ),
    # "aerial" by copying: the env (copy_env.CopyEnv) plays a throw that worked, the policy corrects it, and is also paid per
    # step for staying close to it. No pay for just holding the knife, which kept "aerial" from throwing at all
    "aerial_copy": TaskSpec(
        reward=lambda s: 0.25 * s["track"],
        success=lambda s: (s["turns"] >= 1) & open_success(s),
        reset=ResetConfig(p_rest_closed=0.0, p_rest_open=1.0, p_air=0.0),
        tracker=lambda: AerialTracker(clean=20.0),
        spine_ok=True,
        cut_penalty=2.0,
        hold_weight=0.0,
        wrist_penalty=0.1,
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
        r = t.reward(state) + t.hold_weight * held(state) - t.cut_penalty * cut({"blade_contact": state["edge_contact"]} if t.spine_ok else state)
        if t.wrist_penalty > 0:
            r = r - t.wrist_penalty * wrist_excess(state, t.wrist_limits)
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
