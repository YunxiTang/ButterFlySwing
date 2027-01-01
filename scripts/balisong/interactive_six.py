"""Interactive keyboard-controlled butterfly-knife demo for the six-trick MoE policy.

On macOS, launch with MuJoCo's GUI Python wrapper:
    .venv/bin/mjpython -m scripts.balisong.interactive_six

On Linux:
    python -m scripts.balisong.interactive_six --device cuda:0

Headless test (verify a combo without opening a GUI window):
    uv run -m scripts.balisong.interactive_six --headless --tricks open close chaplin open rollover close

Controls (zero conflict with MuJoCo viewer shortcuts):
    In the terminal window (recommended, no Enter needed):
        1 : open        (from closed knife, or catch out of a chaplin)
        2 : open_rev    (from closed knife, or catch out of a chaplin)
        3 : close       (from open knife)
        4 : close_rev   (from open knife)
        5 : rollover    (from open knife)
        6 : chaplin     (from closed knife)
        a : toggle auto-combo mode
        r : reset knife to closed at rest
        p / Space : pause / resume

    Or directly inside the MuJoCo viewer window (using keys MuJoCo does not bind):
        Q:open  K:open_rev  O:close  X:close_rev  Y:rollover  B:chaplin  Z:auto  Backspace:reset
"""

from __future__ import annotations

import dataclasses
import select
import sys
import termios
import threading
import time
import tty
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np
import torch
import tyro

from scripts.balisong.distill_six import ChaplinWorlds, ExitWorlds, five_obs, load_policy
from scripts.balisong.export_six import place
from scripts.balisong.trick_sequences import CLOSES, OPENS, TRICKS

TERM_KEY_TO_TRICK = {
    "1": "open",
    "2": "open_rev",
    "3": "close",
    "4": "close_rev",
    "5": "rollover",
    "6": "chaplin",
}

# Keys not used by MuJoCo's built-in viewer shortcuts (0-5, A, C, E, F, G, H, I, J, L, M, N, P, S, T, U, V, W, Space)
VIEWER_KEY_TO_TRICK = {
    ord("Q"): "open",
    ord("K"): "open_rev",
    ord("O"): "close",
    ord("X"): "close_rev",
    ord("Y"): "rollover",
    ord("B"): "chaplin",
}

LEGAL_FROM = {
    "closed": {"open", "open_rev", "chaplin"},
    "open": {"close", "close_rev", "rollover"},
    "chaplin": {"open", "open_rev"},
}


@dataclasses.dataclass
class Args:
    checkpoint: str = "checkpoints/balisong/six_tricks/six_tricks.pt"
    pickup: str = "checkpoints/balisong/chaplin_pickup/chaplin_pickup_gentle.pt"
    device: str = "cpu"
    speed: float = 1.0  # playback speed multiplier (e.g. 0.5 for 2x slow motion)
    seed: int = 0
    auto: bool = False  # start in auto-combo mode
    headless: bool = False  # run --tricks without opening a viewer window
    tricks: tuple[str, ...] = ("open", "close", "chaplin", "open", "rollover", "close")
    chaplin_spin_steps: int = 180  # how long auto/headless mode spins before catching


class InteractiveSix:
    def __init__(self, a: Args):
        self.a = a
        self.dev = a.device
        torch.manual_seed(a.seed)
        self.ac = load_policy(a.checkpoint, self.dev)
        self.seq = ExitWorlds(1, self.dev, a.seed, back=0.0)
        self.cha = ChaplinWorlds(a.pickup, 1, self.dev, a.seed, 10**9)
        self.env = self.seq.env
        self.usual_cfg = dataclasses.replace(
            self.env.cfg,
            drop_below=type(self.env.cfg)().drop_below,
            drop_distance=type(self.env.cfg)().drop_distance,
        )
        self.wide_cfg = self.env.cfg
        self.everyone = torch.ones(1, dtype=torch.bool, device=self.dev)
        self.rng = np.random.default_rng(a.seed)
        self.queue: deque[str] = deque()
        self.auto = a.auto
        self.paused = False
        self.completed = 0
        self.reset()

    def reset(self) -> None:
        self.in_chaplin = False
        self.chaplin_spin_age = 0
        self.knife_state = "closed"  # "closed", "open", "chaplin"
        self.active_cmd: str | None = None
        self.trick_done = True
        self.env.cfg = self.usual_cfg
        self.seq.obs = self.env.reset()
        self.seq.state = self.env.knife_state()
        self.seq.any_way[:] = False
        self.seq.state = self.env.knife_state()
        self.seq.limit = 10**9
        self.seq.switch_after = torch.tensor([10**9], device=self.dev)
        self.seq.streak[:], self.seq.since[:], self.seq.wrong[:] = 0, 0, 0
        for j in self.seq.judges:
            j.reset(None, self.seq.state)
        self.seq.cmd[:] = TRICKS.index("open")
        self.queue.clear()
        print(
            "\n[RESET] Closed knife at rest.\n"
            "  Terminal keys : 1:open  2:open_rev  3:close  4:close_rev  5:rollover  6:chaplin  a:auto  r:reset  p:pause\n"
            "  Viewer keys   : Q:open  K:open_rev  O:close  X:close_rev  Y:rollover  B:chaplin  Z:auto  Backspace:reset",
            flush=True,
        )

    def current_qpos(self) -> np.ndarray:
        env = self.cha.env if self.in_chaplin else self.env
        return env.qpos[0].detach().cpu().numpy()

    def current_qvel(self) -> np.ndarray:
        env = self.cha.env if self.in_chaplin else self.env
        return env.qvel[0].detach().cpu().numpy()

    def _start_trick(self, trick: str) -> None:
        if trick == "chaplin":
            q, v, u = self.env.qpos.clone(), self.env.qvel.clone(), self.env.ctrl.clone()
            place(self.cha, q, v, u)
            self.in_chaplin = True
            self.chaplin_spin_age = 0
            self.knife_state = "chaplin"
            self.active_cmd = "chaplin"
            self.trick_done = False
            print(f"  -> CMD: chaplin (completed={self.completed})", flush=True)
            return

        if self.in_chaplin:
            # Transition out of chaplin into ExitWorlds for catch + open
            q, v, u = self.cha.env.qpos.clone(), self.cha.env.qvel.clone(), self.cha.env.ctrl.clone()
            self.in_chaplin = False
            self.env.cfg = self.wide_cfg
            self.seq.obs = self.env.reset_to(self.everyone, q, v, u)
            self.seq.state = self.env.knife_state()
            self.seq.any_way[:] = True
        else:
            self.env.cfg = self.usual_cfg
            self.seq.any_way[:] = False

        self.seq.state = self.env.knife_state()
        self.seq.limit = 10**9
        self.seq.switch_after = torch.tensor([10**9], device=self.dev)
        self.seq.streak[:], self.seq.since[:], self.seq.wrong[:] = 0, 0, 0
        for j in self.seq.judges:
            j.reset(None, self.seq.state)
        self.seq.cmd[:] = TRICKS.index(trick)
        self.active_cmd = trick
        self.trick_done = False
        print(f"  -> CMD: {trick} (completed={self.completed})", flush=True)

    def request_trick(self, trick: str) -> None:
        if self.in_chaplin:
            if trick in LEGAL_FROM["chaplin"]:
                if self.chaplin_spin_age < 20:
                    self.queue.append(trick)
                    print(f"  [queued {trick} until chaplin spins up]", flush=True)
                else:
                    self._start_trick(trick)
            else:
                print(f"  [ignored {trick}: while spinning in chaplin, press 1 (open) or 2 (open_rev) to catch]", flush=True)
            return

        if self.trick_done:
            if trick in LEGAL_FROM[self.knife_state]:
                self._start_trick(trick)
            else:
                print(f"  [ignored {trick}: knife is {self.knife_state}, legal={sorted(LEGAL_FROM[self.knife_state])}]", flush=True)
        else:
            self.queue.append(trick)
            print(f"  [queued {trick}]", flush=True)

    def _pick_auto_trick(self) -> str:
        if self.knife_state == "chaplin":
            return str(self.rng.choice(["open", "open_rev"]))
        if self.knife_state == "closed":
            return str(self.rng.choice(["open", "open_rev", "chaplin"], p=[0.4, 0.35, 0.25]))
        return str(self.rng.choice(["close", "close_rev", "rollover"], p=[0.35, 0.35, 0.30]))

    @torch.no_grad()
    def step(self) -> bool:
        """Advance one control step (10 ms). Returns False if dropped/lost (and auto-resets)."""
        if self.active_cmd is None:
            # Hold closed knife at rest until first command
            if self.queue:
                self._start_trick(self.queue.popleft())
            elif self.auto:
                self._start_trick(self._pick_auto_trick())
            else:
                return True

        if self.in_chaplin:
            _, done, _ = self.cha.step(self.cha.drive(self.ac))
            if self.cha.mode[0]:
                self.chaplin_spin_age += 1
            if done[0]:
                print("  [DROPPED/LOST during chaplin] auto-resetting...", flush=True)
                self.reset()
                return False
            min_spin = self.a.chaplin_spin_steps if self.a.headless else 50
            if self.queue and self.chaplin_spin_age >= min_spin:
                nxt = self.queue[0]
                if nxt in LEGAL_FROM["chaplin"]:
                    self.queue.popleft()
                    self.completed += 1
                    self._start_trick(nxt)
                else:
                    self.queue.popleft()
            elif self.auto and self.chaplin_spin_age >= self.a.chaplin_spin_steps:
                self.completed += 1
                self._start_trick(self._pick_auto_trick())
            return True

        act = self.ac.act(five_obs(self.seq), True)
        o = self.seq.step(act)
        if o["dropped"][0]:
            print(f"  [DROPPED during {self.active_cmd}] auto-resetting...", flush=True)
            self.reset()
            return False

        if not self.trick_done and self.seq.streak[0] >= 10:
            self.trick_done = True
            self.completed += 1
            idx = TRICKS.index(self.active_cmd)
            self.knife_state = "open" if idx in (*OPENS, TRICKS.index("rollover")) else "closed"
            print(f"  [DONE: {self.active_cmd} -> knife {self.knife_state} | total={self.completed}]", flush=True)
            if self.queue:
                nxt = self.queue.popleft()
                if nxt in LEGAL_FROM[self.knife_state]:
                    self._start_trick(nxt)
                else:
                    print(f"  [skipped queued {nxt}: knife is {self.knife_state}]", flush=True)
            elif self.auto:
                self._start_trick(self._pick_auto_trick())
        return True


def run_headless(a: Args) -> None:
    sim = InteractiveSix(a)
    for t in a.tricks:
        sim.queue.append(t)
    max_steps = 300 * len(a.tricks) + a.chaplin_spin_steps * a.tricks.count("chaplin")
    t0 = time.time()
    for step_i in range(max_steps):
        if sim.in_chaplin and sim.chaplin_spin_age >= a.chaplin_spin_steps and sim.queue:
            nxt = sim.queue.popleft()
            sim.completed += 1
            sim._start_trick(nxt)
        ok = sim.step()
        if not ok:
            raise RuntimeError(f"Combo failed at step {step_i}")
        if not sim.queue and (sim.trick_done or (sim.in_chaplin and sim.chaplin_spin_age >= a.chaplin_spin_steps)):
            if sim.in_chaplin:
                sim.completed += 1
            dt = time.time() - t0
            print(f"\nHEADLESS SUCCESS: completed {sim.completed}/{len(a.tricks)} tricks in {step_i + 1} steps ({dt:.2f}s wall)", flush=True)
            return
    raise RuntimeError(f"Timed out: completed {sim.completed}/{len(a.tricks)} tricks")


def run_viewer(a: Args) -> None:
    sim = InteractiveSix(a)
    model = sim.env.mj_model
    data = mujoco.MjData(model)
    data.qpos[:] = sim.current_qpos()
    data.qvel[:] = sim.current_qvel()
    mujoco.mj_forward(model, data)

    def on_key(keycode: int) -> None:
        if keycode in VIEWER_KEY_TO_TRICK:
            sim.request_trick(VIEWER_KEY_TO_TRICK[keycode])
        elif keycode == 259:  # Backspace
            sim.reset()
        elif keycode in (ord("z"), ord("Z")):
            sim.auto = not sim.auto
            print(f"  [AUTO-COMBO: {'ON' if sim.auto else 'OFF'}]", flush=True)

    stop_tty = threading.Event()

    def tty_reader() -> None:
        if not sys.stdin.isatty():
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not stop_tty.is_set():
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    ch = sys.stdin.read(1)
                    if ch in TERM_KEY_TO_TRICK:
                        sim.request_trick(TERM_KEY_TO_TRICK[ch])
                    elif ch in ("a", "A"):
                        sim.auto = not sim.auto
                        print(f"  [AUTO-COMBO: {'ON' if sim.auto else 'OFF'}]", flush=True)
                    elif ch in ("r", "R"):
                        sim.reset()
                    elif ch in ("p", "P", " "):
                        sim.paused = not sim.paused
                        print(f"  [{'PAUSED' if sim.paused else 'RESUMED'}]", flush=True)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    t_in = threading.Thread(target=tty_reader, daemon=True)
    t_in.start()
    dt = sim.env.cfg.control_dt / max(a.speed, 0.05)
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
            while viewer.is_running():
                t0 = time.time()
                if not sim.paused:
                    sim.step()
                    data.qpos[:] = sim.current_qpos()
                    data.qvel[:] = sim.current_qvel()
                    mujoco.mj_forward(model, data)
                    viewer.sync()
                sleep = dt - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)
    finally:
        stop_tty.set()
        t_in.join(timeout=0.2)


def main(a: Args) -> None:
    if a.headless:
        run_headless(a)
    else:
        run_viewer(a)


if __name__ == "__main__":
    main(tyro.cli(Args))
