"""Plots of handover_maps.py: the grips that a trick leaves, and from which grips the next trick works, before and after practice.

Before: practice from the usual starts; after: practice on whole sequences, both from the same imitating policy. Both are drawn in
the same coordinates, on the same grips (those left by all recorded policies). With several seeds, one is drawn and the 2 x 2 table
shows the mean and the standard deviation over all of them. Needs matplotlib, which is not in the environment
of the repo; runs on the CPU:

    PYTHONPATH=$PWD uv run --with matplotlib python -m scripts.balisong.plot_handover_maps --maps runs/handover/maps_{1,2,3}.pt --draw 2 --out paper/figs
"""

import dataclasses
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
import tyro

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

WORKS = LinearSegmentedColormap.from_list("works", ["#ededed", "#c9e2ee", "#7fbbd9"])  # light, so that the dots stand out
INK, KINDS = "#191919", {"usual": "#d1342b", "sequences": "#14285a"}
AREA, DOTS = "blue", ("red", "dark")  # what the notes in the plot call these colours
NAMES = {"open": "Open", "close": "Close", "open_rev": "Reverse open", "close_rev": "Reverse close", "rollover": "Rollover"}


@dataclasses.dataclass
class Args:
    maps: tuple[str, ...]  # one per seed; all of them count in the 2 x 2 table
    draw: int = 0  # which of them is drawn
    out: str = "paper/figs"
    show: tuple[str, ...] = ("close_rev>open", "close>open_rev")
    explain: str = "close_rev>open"  # the handover that explains the maps of all of them, and where its notes point to
    spots: tuple[tuple[float, float], ...] = ((0.13, 0.62), (0.55, 0.40), (0.24, 0.86), (0.39, 0.55), (0.72, 0.45))


class Maps:
    def __init__(self, path: str):
        d = torch.load(path)
        e = d["ends"]
        self.givers, self.tricks = list(d["givers"]), list(d["tricks"])
        self.prev, self.giver, self.pos = e["prev"].numpy(), e["giver"].numpy(), 1000 * e["pos"].numpy()
        self.state, self.cmd, self.ok = d["state"].numpy(), d["cmd"].numpy(), {k: v.numpy() for k, v in d["ok"].items()}
        self.config = np.concatenate([e["pos"].numpy() / 0.01, e["rot"].numpy() / 0.3, e["hinge"].numpy() / 0.3], 1)  # of the knife in the hand
        self.pairs = [(a, b) for a in range(5) for b in range(5) if ((self.prev[self.state] == a) & (self.cmd == b)).any()]

    def share(self, giver: str, receiver: str, pair: tuple[int, int] | None = None) -> float:
        w = self.giver[self.state] == self.givers.index(giver)
        if pair:
            w &= (self.prev[self.state] == pair[0]) & (self.cmd == pair[1])
        return 100 * float(self.ok[receiver][w].mean())


def panel(ax, m: Maps, a: int, b: int, receiver: str, physical: bool, size: float) -> None:
    """Shading: how often trick b works from the grips around this point, all policies' grips together. Dots: grips after trick a."""
    i = np.flatnonzero(m.prev == a)
    if physical:
        x = m.pos[i][:, 1:3]
    else:  # the two main directions in which the knife's pose differs between the grips after this trick
        c = m.config[i] - m.config[i].mean(0)
        x = c @ np.linalg.svd(c, full_matrices=False)[2][:2].T
    w, y = (m.prev[m.state] == a) & (m.cmd == b), np.zeros(len(m.prev))
    y[m.state[w]] = m.ok[receiver][w]
    y = y[i]
    lo, hi = np.percentile(x, [0.5, 99.5], 0)
    lo, hi = lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 90), np.linspace(lo[1], hi[1], 90))
    h = 0.055 * (hi - lo)
    k = np.exp(-0.5 * (((gx[..., None] - x[:, 0]) / h[0]) ** 2 + ((gy[..., None] - x[:, 1]) / h[1]) ** 2))
    near = k.sum(-1)
    p = np.where(near < 2, np.nan, (k * y).sum(-1) / np.maximum(near, 1e-9))
    ax.imshow(np.ma.masked_invalid(p), origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]), aspect="auto", cmap=WORKS, vmin=0, vmax=1)
    if np.nanmax(p) > 0.9 > np.nanmin(p):
        ax.contour(gx, gy, p, levels=[0.9], colors=INK, linewidths=0.6)
    for q, c in KINDS.items():
        s = m.giver[i] == m.givers.index(q)
        ax.scatter(x[s, 0], x[s, 1], s=size, c=c, lw=0, alpha=0.8, rasterized=True)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))


def keys(fig, y: float, x0: float, x1: float) -> None:
    dots = [Line2D([], [], marker="o", ls="", ms=3.5, color=c, label=f"grips left after {t} practice") for c, t in zip(KINDS.values(), ("usual-start", "sequence"))]
    fig.legend(handles=dots, loc="center left", bbox_to_anchor=(x0, y), frameon=False, ncol=2, handletextpad=0.2, columnspacing=1.2, fontsize=7, borderpad=0)
    h = 0.08 / fig.get_figheight()
    ax = fig.add_axes([x1, y - h / 2, 0.09, h])
    ax.imshow(np.linspace(0, 1, 64)[None], aspect="auto", cmap=WORKS)
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    fig.text(x1 - 0.005, y, "next trick works: 0%", ha="right", va="center", fontsize=7)
    fig.text(x1 + 0.095, y, "100%  (line: 90%)", va="center", fontsize=7)


def main_figure(a: Args, seeds: list[Maps]) -> None:
    m, width, height, bottom = seeds[a.draw], 0.168, 0.50, 0.29
    fig = plt.figure(figsize=(6.75, 2.1))
    for n, pair in enumerate(a.show):
        p, left = tuple(m.tricks.index(k) for k in pair.split(">")), (0.05, 0.45)[n]
        fig.text(left + width + 0.004, 0.995, f"({'ab'[n]}) {NAMES[m.tricks[p[0]]]} \u2192 {NAMES[m.tricks[p[1]]].lower()}", ha="center", va="top", fontsize=8, weight="bold")
        for j, r in enumerate(KINDS):
            ax = fig.add_axes([left + j * (width + 0.008), bottom, width, height])
            panel(ax, m, *p, r, True, 2.2)
            ax.set_title("next trick after\n" + ("usual-start practice", "sequence practice")[j], fontsize=6.8, pad=2.5)
            ax.set_xlabel("across the palm (mm)", fontsize=6.5, labelpad=1)
            ax.tick_params(length=2, width=0.4, pad=1.5, labelsize=6)
            ax.locator_params(nbins=4)
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("towards fingertips (mm)", fontsize=6.5, labelpad=1)
            for (q, c), (x, y, ha, va) in zip(KINDS.items(), ((0.03, 0.04, "left", "bottom"), (0.97, 0.96, "right", "top"))):
                ax.text(x, y, f"{m.share(q, r, p):.0f}%", transform=ax.transAxes, fontsize=7, ha=ha, va=va, color=INK, bbox={"fc": "white", "ec": c, "lw": 0.8, "pad": 1.2})
    ax = fig.add_axes([0.855, bottom, 0.14, height])
    fig.text(0.92, 0.995, f"(c) All {len(m.pairs)} handovers", ha="center", va="top", fontsize=8, weight="bold")
    for i, q in enumerate(KINDS):
        for j, r in enumerate(KINDS):
            v = [s.share(q, r) for s in seeds]
            ink = INK
            ax.add_patch(plt.Rectangle((j + 0.02, 1.02 - i), 0.96, 0.96, color=WORKS(np.mean(v) / 100), lw=0))
            ax.text(j + 0.5, 1.5 - i + 0.1 * (len(v) > 1), f"{np.mean(v):.1f}%", ha="center", va="center", fontsize=8.5, color=ink)
            if len(v) > 1:
                ax.text(j + 0.5, 1.28 - i, f"\u00b1 {np.std(v, ddof=1):.1f}", ha="center", va="center", fontsize=6.3, color=ink)
    ax.set(xlim=(0, 2), ylim=(0, 2), xticks=[0.5, 1.5], yticks=[1.5, 0.5])
    ax.set_xticklabels(["usual", "sequ."], fontsize=6.8)
    ax.set_yticklabels(["usual", "sequ."], fontsize=6.8, rotation=90, va="center")
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("next trick after", fontsize=6.8, labelpad=1)
    ax.set_ylabel("grips left after", fontsize=6.8, labelpad=1)
    keys(fig, 0.055, 0.03, 0.70)
    fig.savefig(Path(a.out) / "handover_maps.pdf", dpi=300)


def note(ax, text: str, at: tuple[float, float], to: tuple[float, float], ha: str) -> None:
    """An explanation next to a panel, with a line to the place it is about; both in shares of the panel."""
    ax.annotate(text, xy=to, xytext=at, xycoords="axes fraction", textcoords="axes fraction", ha=ha, va="center", fontsize=7, color=INK, linespacing=1.15, annotation_clip=False,
                arrowprops={"arrowstyle": "-|>,head_length=0.25,head_width=0.12", "lw": 0.7, "color": INK, "shrinkA": 2, "shrinkB": 0})


def percent(ax, m: Maps, p: tuple[int, int], r: str, size: float, y: float) -> None:
    """Below a panel: how often the next trick works from the grips of each colour."""
    for (q, c), x in zip(KINDS.items(), (0.27, 0.77)):
        ax.plot(x - 0.17, y, "o", ms=size * 0.55, color=c, transform=ax.transAxes, clip_on=False)
        ax.text(x - 0.10, y - 0.01, f"{m.share(q, r, p):.0f}%", transform=ax.transAxes, fontsize=size, ha="left", va="center", color=INK)


def all_figure(a: Args, m: Maps) -> None:
    """One handover, large and explained, then all of them."""
    W, H = 6.75, 7.5
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    say = lambda x, y, s, **kw: fig.text(x / W, 1 - y / H, s, **{"ha": "center", "va": "center", "color": INK, **kw})
    p = tuple(m.tricks.index(k) for k in a.explain.split(">"))
    first, then = NAMES[m.tricks[p[0]]].lower(), NAMES[m.tricks[p[1]]].lower()
    say(W / 2, 0.09, f"How to read a pair of maps: {first} \u2192 {then}", fontsize=8.5, weight="bold")
    say(W / 2, 0.26, "Each point of a map is one way in which the knife can lie in the hand; points close together are similar grips.", fontsize=7.5)
    left, right = box(1.50, 0.74, 1.72, 1.22), box(3.53, 0.74, 1.72, 1.22)
    for ax, r, x, s in ((left, "usual", 2.36, f"BEFORE: {then} has practised\nusual starts only"), (right, "sequences", 4.39, f"AFTER: {then} has practised\nwhole sequences")):
        panel(ax, m, *p, r, False, 3.0)
        ax.set(xticks=[], yticks=[])
        say(x, 0.57, s, fontsize=7.2, linespacing=1.1)
        percent(ax, m, p, r, 8, -0.09)
    note(left, f"One dot: the knife\nas one {first}\nleft it in the hand", (-0.07, 0.86), a.spots[0], "right")
    note(left, f"Grey: from here,\n{then} fails", (-0.07, 0.42), a.spots[1], "right")
    note(left, f"How often {then}\nworks from the\n{DOTS[0]} / {DOTS[1]} dots", (-0.07, -0.07), (0.03, -0.09), "right")
    note(right, f"{AREA.capitalize()}: from here,\n{then} works", (1.07, 0.88), a.spots[2], "left")
    note(right, "Black line: works\nin 90% of tries", (1.07, 0.56), a.spots[3], "left")
    note(right, f"{DOTS[0].capitalize()} dots outside\nthe {AREA}: {then}\noften fails", (1.07, 0.22), a.spots[4], "left")
    note(right, f"Nearly all {DOTS[1]} dots\nare in the {AREA}", (1.07, -0.09), (0.93, -0.09), "left")
    dots = [Line2D([], [], marker="o", ls="", ms=4, color=c, label=s) for c, s in zip(KINDS.values(), ("left by a first trick that practised usual starts only", "left by a first trick that practised whole sequences"))]
    fig.legend(handles=dots, loc="center", bbox_to_anchor=(0.5, 1 - 2.33 / H), frameon=False, ncol=2, handletextpad=0.2, columnspacing=2, fontsize=7.5, borderpad=0)
    fig.add_artist(Line2D([0.01, 0.99], [1 - 2.49 / H] * 2, color="#9a9a9a", lw=0.5))
    say(W / 2, 2.62, f"All {len(m.pairs)} handovers: after practice on sequences, the maps turn {AREA} and the {DOTS[1]} dots lie in the {AREA}", fontsize=8.5, weight="bold")
    w, h, gap = 1.03, 0.72, 0.04
    for n, p in enumerate(m.pairs):
        x, y = 0.06 + (n % 3) * 2.265, 3.07 + (n // 3) * 1.18
        say(x + w + gap / 2, y - 0.23, f"{NAMES[m.tricks[p[0]]]} \u2192 {NAMES[m.tricks[p[1]]].lower()}", fontsize=7.5, weight="bold")
        for k, r in enumerate(KINDS):
            ax = box(x + k * (w + gap), y, w, h)
            panel(ax, m, *p, r, False, 1.2)
            ax.set(xticks=[], yticks=[])
            say(x + k * (w + gap) + w / 2, y - 0.08, ("before", "after")[k], fontsize=6.8)
            percent(ax, m, p, r, 6.8, -0.12)
    fig.savefig(Path(a.out) / "handover_maps_all.pdf", dpi=250)


def main(a: Args) -> None:
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.linewidth": 0.5, "pdf.fonttype": 42})
    seeds = [Maps(p) for p in a.maps]
    main_figure(a, seeds)
    all_figure(a, seeds[a.draw])
    m = seeds[0]
    for q in m.givers:
        print("grips of", q, json.dumps({r: [round(s.share(q, r), 1) for s in seeds if q in s.givers and r in s.ok] for r in m.ok}))
    for k, t in enumerate(m.tricks):  # how far the knife's position spreads at the end of a trick, per seed
        spread = {q: [round(float(np.sqrt(s.pos[(s.prev == k) & (s.giver == s.givers.index(q))].var(0).sum())), 1) for s in seeds if q in s.givers] for q in m.givers}
        print("spread (mm) after", t, json.dumps(spread))


if __name__ == "__main__":
    main(tyro.cli(Args))
