"""Render the six Elder Seals V2 strategy figures as 300 dpi PNGs.

Every plotted result is read from the converged Phase 2B run artifacts under
``rl/checkpoints/v2_gh200_converged``. Figures carry no titles or prose, since the captions in the
PDF explainer and the web guide hold the narrative. Finished PNGs are copied to ``public/guide/figures``.

Usage: ``python rl/analysis/render_figures.py [fig1 fig3 ...]`` (no arguments renders all).
"""

from __future__ import annotations

import json
import math
import shutil
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from collections import deque
from collections.abc import Callable, Sequence
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, MultipleLocator
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = REPO_ROOT / "rl" / "checkpoints" / "v2_gh200_converged"
FIGURE_DIR = REPO_ROOT / "rl" / "analysis" / "figures"
GUIDE_FIGURE_DIR = REPO_ROOT / "public" / "guide" / "figures"

# 1920s Maine coastal palette
IVORY = "#FAF8F3"
PAPER = "#FFFFFF"
INK = "#231E18"
MUTED = "#6B6257"
GRID = "#E4DDD0"
SLATE = "#1F4E5F"
EMERALD = "#2A7B5C"
AMBER = "#C97B1E"
CRIMSON = "#A82A38"
PLUM = "#664B8A"
BRASS = "#B88B2E"
STONE = "#8A8175"

DIFFICULTIES = ("introductory", "standard", "expert")
DIFFICULTY_LABELS = {"introductory": "Introductory", "standard": "Standard", "expert": "Expert"}
PLAYER_COUNTS = ("2p", "3p", "4p")
# Party size is encoded by color and by marker shape
PARTY_STYLE = {
    "2p": ("2-player", SLATE, "o"),
    "3p": ("3-player", EMERALD, "s"),
    "4p": ("4-player", AMBER, "D"),
}
LOSS_CAUSES = (
    ("cthulhu_awakened", "Cthulhu Awakened", PLUM),
    ("no_cultists_in_supply", "Cultist Supply", "#DDA04A"),
    ("all_investigators_insane", "All Insane", CRIMSON),
    ("player_deck_exhausted", "Deck Exhausted", SLATE),
    ("no_shoggoths_in_supply", "Shoggoth Supply", STONE),
)

# The report's turn-0 feature names sit one column away from the order the featurizer writes
# (rl/sim/featurizer_v2.py, hidden_global[0..15]): column 0 repeats the first Dread Rising position,
# so each stored name from the second onward belongs to the quantity before it. This table maps each stored
# name to the quantity its column really holds; load_turn0_features asserts the fingerprint of the shift.
TURN0_COLUMN_MEANING = {
    "dread1_pos": ("1st Dread Rising depth", "deck"),
    "dread3_pos": ("2nd Dread Rising depth", "deck"),
    "dread4_pos": ("3rd Dread Rising depth", "deck"),
    "draws_to_5th_portland": ("4th Dread Rising depth", "deck"),
    "draws_to_5th_bangor": ("5th Portland Clue depth", "deck"),
    "draws_to_5th_eastport": ("5th Bangor Clue depth", "deck"),
    "draws_to_5th_bar_harbor": ("5th Eastport Clue depth", "deck"),
    "shoggoth_icons_next3": ("5th Bar Harbor Clue depth", "deck"),
    "shoggoth_icons_next6": ("Shoggoth icons, next 3", "deck"),
    "has_hastur": ("Shoggoth icons, next 6", "deck"),
    "has_yig": ("Hastur", "old_one"),
    "has_dagon": ("Yig", "old_one"),
    "has_azathoth": ("Dagon", "old_one"),
    "has_ithaqua": ("Azathoth", "old_one"),
}

WILSON_Z = 1.959964


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Source Sans 3", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "mathtext.fontset": "stixsans",
        "figure.facecolor": IVORY,
        "savefig.facecolor": IVORY,
        "axes.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 10.5,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def load_json(*parts: str) -> dict[str, Any]:
    return json.loads(RUN_DIR.joinpath(*parts).read_text(encoding="utf-8"))


def load_validation_curve(stage: str) -> tuple[np.ndarray, np.ndarray]:
    """Validation steps in millions and win rates in percent, with resume duplicates removed."""
    lines = (RUN_DIR / stage / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    curve = {r["step"]: r["win_rate"] for r in rows if r["event"] == "validation"}
    steps = sorted(curve)
    return np.array(steps) / 1e6, 100 * np.array([curve[s] for s in steps])


def load_turn0_features() -> list[dict[str, Any]]:
    """Turn-0 attributions under the names of the quantities their columns hold."""
    rows = {r["feature"]: r for r in load_json("analysis", "deep_strategy_report.json")
            ["turn0_winnability_oracle"]["feature_attributions"]}
    # A presence flag cannot have a median of 1/3, and the first two columns are copies
    assert rows["dread1_pos"]["corr_with_win"] == rows["dread2_pos"]["corr_with_win"]
    assert abs(rows["has_hastur"]["median"] - 1 / 3) < 1e-3, "Column shift not present; revisit TURN0_COLUMN_MEANING"
    return [
        {"label": label, "kind": kind, "corr": rows[name]["corr_with_win"]}
        for name, (label, kind) in TURN0_COLUMN_MEANING.items()
    ]


def wilson_interval(rate: float, games: int) -> tuple[float, float]:
    """95% Wilson score interval as proportions."""
    assert 0 <= rate <= 1 and games > 0, f"Invalid rate: {rate} over {games}"
    z2 = WILSON_Z**2
    center = (rate + z2 / (2 * games)) / (1 + z2 / games)
    half = WILSON_Z / (1 + z2 / games) * math.sqrt(rate * (1 - rate) / games + z2 / (4 * games**2))
    return max(0.0, center - half), min(1.0, center + half)


def signed(value: float, digits: int = 1) -> str:
    """Signed number with an ASCII hyphen for negatives."""
    return f"{value:+.{digits}f}"


def blend(color: str, target: str, amount: float) -> str:
    a, b = np.array(to_rgb(color)), np.array(to_rgb(target))
    return to_hex(a + (b - a) * amount)


def readable_text_color(background: str | Sequence[float]) -> str:
    rgb = np.array(to_rgb(background))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return INK if float(linear @ np.array([0.2126, 0.7152, 0.0722])) > 0.2 else PAPER


def add_axes_inches(fig: Figure, x: float, y: float, width: float, height: float, **kwargs: Any) -> Axes:
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes((x / fig_w, y / fig_h, width / fig_w, height / fig_h), **kwargs)


def add_panel_letter(fig: Figure, x: float, y: float, letter: str) -> None:
    fig_w, fig_h = fig.get_size_inches()
    fig.text(x / fig_w, y / fig_h, letter, fontsize=16, fontweight="bold", ha="left", va="top", color=INK)


def party_legend(ax: Axes, **kwargs: Any) -> None:
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=7.5, label=name) for name, c, m in PARTY_STYLE.values()]
    options = {"loc": "lower right", "bbox_to_anchor": (1.0, 1.01), "ncol": 3, "handletextpad": 0.2,
               "columnspacing": 1.3, "borderaxespad": 0.0}
    ax.legend(handles=handles, **(options | kwargs))


def save_figure(fig: Figure, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    GUIDE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    shutil.copyfile(path, GUIDE_FIGURE_DIR / name)
    return path


# ---------------------------------------------------------------- Figure 1: convergence and ladder


def render_fig1() -> Path:
    report = load_json("analysis", "deep_strategy_report.json")
    manifest = load_json("suite_manifest.json")
    ladder = report["ladder"]
    v1_rate = 100 * ladder["v1"]["win_rate"]

    fig = plt.figure(figsize=(12.5, 5.2))
    add_panel_letter(fig, 0.05, 5.15, "A")
    add_panel_letter(fig, 6.75, 5.15, "B")

    # A: raw validation evaluations, 648 games each
    ax = add_axes_inches(fig, 0.75, 0.65, 5.35, 4.0)
    ax.grid(axis="y")
    curves = (
        ("student_converged", "CPU Student V2", EMERALD, "o", "-", 2.6),
        ("flagship_converged", "Flagship-L", SLATE, "s", "-", 1.9),
        ("omniscient_converged", "Omniscient V2", AMBER, "D", (0, (4, 1.5)), 1.9),
    )
    ax.axhline(v1_rate, color=STONE, lw=1.3, ls=(0, (5, 3)), zorder=2)
    ax.text(104.5, v1_rate - 0.45, f"v1  {v1_rate:.1f}%", ha="right", va="top", fontsize=9.5, color=MUTED)
    handles = []
    for stage, label, color, marker, style, width in curves:
        steps, rates = load_validation_curve(stage)
        ax.plot(steps, rates, color=color, ls=style, lw=width, marker=marker, ms=4.6, mec=PAPER, mew=0.7, zorder=4)
        best = int(np.argmax(rates))
        ax.plot(steps[best], rates[best], marker=marker, ms=10.5, color=color, mec=PAPER, mew=1.4, zorder=6)
        ax.annotate(f"{rates[best]:.1f}%", (steps[best], rates[best]), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10.5, fontweight="bold", color=INK, zorder=7)
        handles.append(Line2D([], [], color=color, ls=style, lw=width, marker=marker, ms=6, mec=PAPER, label=label))
    ax.set_xlim(-2, 106)
    ax.set_ylim(12, 42)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Environment steps in stage (millions)")
    ax.set_ylabel("Validation win rate")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=3, handlelength=2.5,
              columnspacing=1.4, borderaxespad=0.0)

    # B: matched-seed ladder with the stored Wilson intervals
    flagship_m = manifest["flagship_summary"]["actor_params"] / 1e6
    omniscient_m = manifest["omniscient_summary"]["actor_params"] / 1e6
    student_m = manifest["student_summary"]["actor_params"] / 1e6
    student_mb = manifest["cpu_export_verify"]["weights_bytes"] / 2**20
    rows = (
        ("cpu_student_v2", "CPU Student V2", f"{student_m:.1f}M, {student_mb:.1f} MB", EMERALD),
        ("flagship_v2_search", "Flagship 1-Ply Search", f"{flagship_m:.1f}M, n=450", blend(SLATE, PAPER, 0.45)),
        ("omniscient_v2", "Omniscient V2", f"{omniscient_m:.1f}M, hidden decks", AMBER),
        ("flagship_v2_greedy", "Flagship-L", f"{flagship_m:.1f}M", SLATE),
        ("v1", "v1", "previous release", STONE),
        ("random", "Random", "uniform legal moves", STONE),
    )
    ax = add_axes_inches(fig, 8.75, 0.65, 3.55, 4.0)
    ax.grid(axis="x")
    for i, (key, label, tag, color) in enumerate(rows):
        y = len(rows) - 1 - i
        entry = ladder[key]
        rate, (lo, hi) = 100 * entry["win_rate"], (100 * v for v in entry["ci95"])
        champion = key == "cpu_student_v2"
        ax.barh(y, rate, height=0.6, color=color, zorder=3)
        ax.errorbar(rate, y, xerr=[[rate - lo], [hi - rate]], color=INK, lw=1.3, capsize=3.5, capthick=1.3, zorder=5)
        ax.text(hi + 1.0, y, f"{rate:.1f}%", va="center", ha="left", fontsize=12.5 if champion else 11,
                fontweight="bold" if champion else "normal")
        ax.text(-1.2, y + 0.13, label, va="center", ha="right", fontsize=11, fontweight="bold" if champion else "normal",
                clip_on=False)
        ax.text(-1.2, y - 0.2, tag, va="center", ha="right", fontsize=8.8, color=MUTED, clip_on=False)
    ax.set_xlim(0, 50)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Win rate on matched seeds (95% CI)")
    return save_figure(fig, "fig1_convergence_and_ladder.png")


# ---------------------------------------------------------------- Figure 2: difficulty, party size, endings


def render_fig2() -> Path:
    ladder = load_json("analysis", "deep_strategy_report.json")["ladder"]
    champion, v1 = ladder["cpu_student_v2"], ladder["v1"]
    fig = plt.figure(figsize=(12.0, 5.2))
    add_panel_letter(fig, 0.05, 5.15, "A")
    add_panel_letter(fig, 6.15, 5.15, "B")

    # A: champion win rate per cell with the lift over v1, and marginals outside the grid
    ax = add_axes_inches(fig, 1.25, 0.35, 4.5, 4.3)
    cmap = LinearSegmentedColormap.from_list("sea", ["#EFF5F1", "#9CC9B2", EMERALD, "#14493A"])
    low, high = 15.0, 65.0
    for r, diff in enumerate(DIFFICULTIES):
        for c, pc in enumerate(PLAYER_COUNTS):
            cell, base = champion["cells"][f"{diff}_{pc}"], v1["cells"][f"{diff}_{pc}"]
            assert cell["n"] == base["n"] == 600
            rate = 100 * cell["wr"]
            color = cmap((rate - low) / (high - low))
            ax.add_patch(FancyBboxPatch((c + 0.03, 2 - r + 0.03), 0.94, 0.94, fc=color, ec="none",
                                        boxstyle="round,pad=0,rounding_size=0.05"))
            ink = readable_text_color(color[:3])
            ax.text(c + 0.5, 2 - r + 0.58, f"{rate:.1f}%", ha="center", va="center", fontsize=17, fontweight="bold",
                    color=ink)
            ax.text(c + 0.5, 2 - r + 0.27, f"({signed(rate - 100 * base['wr'])} vs v1)", ha="center", va="center",
                    fontsize=9.8, color=ink)
    for r, diff in enumerate(DIFFICULTIES):
        ax.text(-0.08, 2 - r + 0.5, DIFFICULTY_LABELS[diff], ha="right", va="center", fontsize=11)
        ax.text(3.33, 2 - r + 0.5, f"{100 * champion['by_difficulty'][diff]['wr']:.1f}%", ha="center", va="center",
                fontsize=12)
    for c, pc in enumerate(PLAYER_COUNTS):
        ax.text(c + 0.5, 3.1, pc.upper(), ha="center", va="bottom", fontsize=11.5)
        ax.text(c + 0.5, -0.17, f"{100 * champion['by_player_count'][pc]['wr']:.1f}%", ha="center", va="center",
                fontsize=12)
    ax.text(3.33, 3.1, "All", ha="center", va="bottom", fontsize=11.5)
    ax.text(-0.08, -0.17, "All", ha="right", va="center", fontsize=11)
    ax.text(3.33, -0.17, f"{100 * champion['win_rate']:.1f}%", ha="center", va="center", fontsize=13, fontweight="bold")
    ax.add_line(Line2D([3.05, 3.05], [0.03, 2.97], color=STONE, lw=0.9))
    ax.add_line(Line2D([0.03, 2.97], [-0.02, -0.02], color=STONE, lw=0.9))
    ax.set_xlim(0, 3.6)
    ax.set_ylim(-0.35, 3.3)
    ax.axis("off")

    # B, upper: loss causes, which the run records per policy and not per party size
    ax = add_axes_inches(fig, 7.75, 2.25, 4.1, 2.0)
    policies = (("random", "Random"), ("v1", "v1"), ("flagship_v2_greedy", "Flagship-L"),
                ("omniscient_v2", "Omniscient V2"), ("cpu_student_v2", "CPU Student V2"))
    for i, (key, label) in enumerate(policies):
        y = len(policies) - 1 - i
        left = 0.0
        for cause, _, color in LOSS_CAUSES:
            share = 100 * ladder[key]["loss_reason_breakdown"][cause]
            ax.barh(y, share, left=left, height=0.68, color=color, ec=PAPER, lw=1.3, zorder=3)
            if share >= 6:
                ax.text(left + share / 2, y, f"{share:.0f}", ha="center", va="center", fontsize=9.5,
                        color=readable_text_color(color), zorder=4)
            left += share
        assert abs(left - 100) < 0.1, f"Loss causes for {key} sum to {left}"
        ax.text(-1.5, y, label, ha="right", va="center", fontsize=10.5,
                fontweight="bold" if key == "cpu_student_v2" else "normal")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, len(policies) - 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of losses", labelpad=2)
    ax.legend(handles=[Patch(fc=c, label=name) for _, name, c in LOSS_CAUSES], loc="lower left",
              bbox_to_anchor=(-0.24, 1.02), ncol=3, handlelength=1.0, handleheight=1.0, columnspacing=1.2,
              handletextpad=0.5, borderaxespad=0.0, labelspacing=0.35)

    # B, lower: gates sealed by the end of the game for each party size, v1 to champion
    ax = add_axes_inches(fig, 7.75, 0.55, 4.1, 0.98)
    ax.grid(axis="x")
    for i, pc in enumerate(PLAYER_COUNTS):
        y = 2 - i
        gates = [float(np.mean([m["cells"][f"{d}_{pc}"]["avg_gates"] for d in DIFFICULTIES])) for m in (v1, champion)]
        ax.plot(gates, [y, y], color=blend(EMERALD, PAPER, 0.45), lw=3.2, zorder=2)
        ax.plot(gates[0], y, "o", ms=7.5, color=STONE, mec=PAPER, mew=1, zorder=4)
        ax.plot(gates[1], y, "o", ms=9, color=EMERALD, mec=PAPER, mew=1, zorder=4)
        ax.text(gates[0] - 0.06, y, f"{gates[0]:.2f}", ha="right", va="center", fontsize=9.3, color=MUTED)
        ax.text(gates[1] + 0.07, y, f"{gates[1]:.2f}", ha="left", va="center", fontsize=10, fontweight="bold")
        ax.text(1.16, y, pc.upper(), ha="right", va="center", fontsize=10.5)
    ax.plot([], [], "o", ms=7.5, color=STONE, label="v1")
    ax.plot([], [], "o", ms=8.5, color=EMERALD, label="CPU Student V2")
    ax.legend(loc="center right", bbox_to_anchor=(1.02, 0.5), handletextpad=0.1, labelspacing=0.5)
    ax.set_xlim(1.2, 4.0)
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Gates sealed per game (win = 4)", labelpad=2)
    return save_figure(fig, "fig2_difficulty_and_player_heatmap.png")


# ---------------------------------------------------------------- Figure 3: solvability and the turn-0 oracle


def render_fig3() -> Path:
    report = load_json("analysis", "deep_strategy_report.json")
    sweep, paired = report["solvability_sweep"], report["paired_flagship_vs_omniscient"]
    fig = plt.figure(figsize=(12.5, 5.6))
    add_panel_letter(fig, 0.05, 5.55, "A")
    add_panel_letter(fig, 6.55, 5.55, "B")

    # A: every marker is a measured endpoint at 1 or 16 tries
    ax = add_axes_inches(fig, 1.55, 0.65, 4.45, 4.05)
    names = {"introductory": "Intro", "standard": "Standard", "expert": "Expert"}
    rows = [(f"{names[d]} {pc.upper()}", sweep["cells"][f"{d}_{pc}"]) for d in DIFFICULTIES for pc in PLAYER_COUNTS]
    rows.append(("All 900", sweep["overall"]))
    ys = [10.9 - i - 0.35 * (i // 3) for i in range(len(rows))]
    for (label, cell), y in zip(rows, ys):
        overall = label == "All 900"
        unsolved = cell["unsolved_tail_pct"]
        winnable = 100 - unsolved
        ax.barh(y, winnable, height=0.66, color=blend(EMERALD, PAPER, 0.72), zorder=2)
        ax.barh(y, unsolved, left=winnable, height=0.66, color=CRIMSON, ec=PAPER, lw=1.2, zorder=2)
        one, many, omni = (100 * cell[k] for k in ("fair_1try_wr", "fair_16try_wr", "omni_16try_wr"))
        ax.plot([one, many], [y, y], color=SLATE, lw=1.8, zorder=3)
        ax.plot(one, y, "o", ms=7.5, color=PAPER, mec=SLATE, mew=1.8, zorder=5)
        ax.plot(many, y, "o", ms=7.5, color=SLATE, mec=PAPER, mew=0.9, zorder=5)
        ax.plot(omni, y, "D", ms=6, color=AMBER, mec=PAPER, mew=0.9, zorder=6)
        ax.text(102, y, f"{unsolved:.1f}%" if overall else f"{unsolved:.0f}%", ha="left", va="center", fontsize=10.5,
                fontweight="bold", color=CRIMSON)
        ax.text(-2, y, label, ha="right", va="center", fontsize=10.5, fontweight="bold" if overall else "normal")
    ax.set_xlim(0, 100)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of deals")
    handles = [
        Line2D([], [], marker="o", ls="", ms=7.5, color=PAPER, mec=SLATE, mew=1.8, label="Fair, 1 try"),
        Line2D([], [], marker="o", ls="", ms=7.5, color=SLATE, label="Fair, 16 tries"),
        Line2D([], [], marker="D", ls="", ms=6, color=AMBER, label="Omniscient, 16 tries"),
        Patch(fc=blend(EMERALD, PAPER, 0.72), label="Winnable"),
        Patch(fc=CRIMSON, label="Unsolved"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.27, 1.015), ncol=3, columnspacing=1.5,
              handletextpad=0.4, handlelength=1.3, borderaxespad=0.0, labelspacing=0.4)

    # B, upper: outcome of the same 5,400 deals under the fair and omniscient policies
    ax = add_axes_inches(fig, 7.0, 4.2, 5.3, 0.5)
    parts = (
        ("both_win_pct", "Both win", EMERALD), ("oracle_only_win_pct", "Oracle only", AMBER),
        ("flagship_only_win_pct", "Fair only", SLATE), ("both_lose_pct", "Both lose", "#CFC7B8"),
    )
    left = 0.0
    for key, label, color in parts:
        share = paired[key]
        ax.barh(0, share, left=left, height=1, color=color, ec=PAPER, lw=1.6)
        ax.text(left + share / 2, 0, f"{share:.1f}%", ha="center", va="center", fontsize=11, fontweight="bold",
                color=readable_text_color(color))
        ax.text(left + share / 2, 0.62, label, ha="center", va="bottom", fontsize=10)
        left += share
    assert abs(left - 100) < 0.05
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")

    # B, lower: correlation of turn-0 deal features with an omniscient win
    ax = add_axes_inches(fig, 9.15, 0.65, 3.15, 3.15)
    features = sorted(load_turn0_features(), key=lambda f: -abs(f["corr"]))[:10]
    half = WILSON_Z / math.sqrt(report["turn0_winnability_oracle"]["oracle_metrics"]["count"])
    ax.axvspan(-half, half, color=GRID, alpha=0.75, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    for i, feature in enumerate(features):
        y, corr = len(features) - 1 - i, feature["corr"]
        color = EMERALD if corr > 0 else CRIMSON
        ax.plot([0, corr], [y, y], color=color, lw=2.4, zorder=3)
        ax.plot(corr, y, "o" if feature["kind"] == "deck" else "^", ms=8.5, color=color, mec=PAPER, mew=1, zorder=4)
        ax.text(corr + (0.013 if corr > 0 else -0.013), y, signed(corr, 3), ha="left" if corr > 0 else "right",
                va="center", fontsize=9.3)
        ax.text(-0.155, y, feature["label"], ha="right", va="center", fontsize=10)
    ax.set_xlim(-0.145, 0.315)
    ax.set_ylim(-0.6, len(features) - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_xlabel("Correlation with winning")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=7.5, color=MUTED, label="Deck order"),
                       Line2D([], [], marker="^", ls="", ms=7.5, color=MUTED, label="Old One in track")],
              loc="lower right", bbox_to_anchor=(1.03, 0.02), handletextpad=0.1)
    return save_figure(fig, "fig3_solvability_and_impossibility.png")


# ---------------------------------------------------------------- Figure 4: roles, relics, Old Ones


def render_fig4() -> Path:
    strategy = load_json("analysis", "deep_strategy_report.json")["strategy_by_player_count"]
    count = load_json("analysis", "deep_strategy_report.json")["turn0_winnability_oracle"]["oracle_metrics"]["count"]
    fig = plt.figure(figsize=(12.5, 6.2))
    add_panel_letter(fig, 0.05, 6.15, "A")
    add_panel_letter(fig, 6.45, 6.15, "B")

    def by_name(kind: str) -> dict[str, dict[str, dict[str, Any]]]:
        table: dict[str, dict[str, dict[str, Any]]] = {}
        for pc in PLAYER_COUNTS:
            for entry in strategy[pc][kind]:
                table.setdefault(entry["name"], {})[pc] = entry
        return dict(sorted(table.items(), key=lambda kv: -np.mean([e["lift_pp"] for e in kv[1].values()])))

    # A: role lift over the party-size baseline with Wilson intervals
    ax = add_axes_inches(fig, 2.05, 0.65, 3.9, 5.05)
    roles = by_name("roles")
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    ax.grid(axis="x")
    for i, (name, entries) in enumerate(roles.items()):
        y = len(roles) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=IVORY, zorder=0)
        for offset, pc in zip((0.25, 0, -0.25), PLAYER_COUNTS):
            _, color, marker = PARTY_STYLE[pc]
            entry, base = entries[pc], strategy[pc]["base_wr"]
            lo, hi = (100 * (v - base) for v in entry["ci95"])
            ax.plot([lo, hi], [y + offset] * 2, color=color, lw=1.7, alpha=0.75, zorder=3)
            ax.plot(entry["lift_pp"], y + offset, marker, ms=7.5, color=color, mec=PAPER, mew=0.9, zorder=4)
            if i == 0:
                ax.text(hi + 0.5, y + offset, signed(entry["lift_pp"]), va="center", ha="left", fontsize=9.8,
                        fontweight="bold" if pc == "2p" else "normal")
        ax.text(-9.3, y, name, ha="right", va="center", fontsize=10.8, fontweight="bold" if i == 0 else "normal")
    ax.set_xlim(-9, 20)
    ax.set_ylim(-0.55, len(roles) - 0.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Win-rate lift over party-size average (pp, 95% CI)")
    party_legend(ax)

    # B, upper: relic lift in games where the relic was played
    ax = add_axes_inches(fig, 8.55, 2.35, 3.75, 3.35)
    relics = by_name("relics")
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    ax.grid(axis="x")
    for i, (name, entries) in enumerate(relics.items()):
        y = len(relics) - 1 - i
        lifts = [entries[pc]["lift_pp"] for pc in PLAYER_COUNTS]
        ax.plot([min(lifts), max(lifts)], [y, y], color="#CFC7B8", lw=2.6, zorder=2)
        for pc, lift in zip(PLAYER_COUNTS, lifts):
            _, color, marker = PARTY_STYLE[pc]
            ax.plot(lift, y, marker, ms=7, color=color, mec=PAPER, mew=0.9, zorder=4)
        ax.text(-1.55, y, name, ha="right", va="center", fontsize=10)
    ax.set_xlim(-1.4, 9.2)
    ax.set_ylim(-0.6, len(relics) - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("Win-rate lift when played (pp)", labelpad=2)
    party_legend(ax)

    # B, lower: Old Ones waiting in the hidden track
    ax = add_axes_inches(fig, 8.55, 0.65, 3.75, 0.98)
    old_ones = sorted((f for f in load_turn0_features() if f["kind"] == "old_one"), key=lambda f: f["corr"])
    half = WILSON_Z / math.sqrt(count)
    ax.axvspan(-half, half, color=GRID, alpha=0.75, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=0.9, zorder=2)
    for i, feature in enumerate(old_ones):
        y, corr = len(old_ones) - 1 - i, feature["corr"]
        color = EMERALD if corr > 0 else CRIMSON
        ax.barh(y, corr, height=0.56, color=color, zorder=3)
        ax.text(corr + (0.002 if corr > 0 else -0.002), y, signed(corr, 3), ha="left" if corr > 0 else "right",
                va="center", fontsize=9.3, zorder=5)
        ax.text(-0.0815, y, feature["label"], ha="right", va="center", fontsize=10)
    ax.set_xlim(-0.08, 0.08)
    ax.set_ylim(-0.6, len(old_ones) - 0.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.04))
    ax.set_xlabel("Correlation with winning", labelpad=2)
    return save_figure(fig, "fig4_roles_relics_and_old_ones.png")


# ---------------------------------------------------------------- Figure 5: ablations and behaviors


def render_fig5() -> Path:
    report = load_json("analysis", "deep_strategy_report.json")
    ablations, strategy = report["counterfactual_ablation_deltas_pp"], report["strategy_by_player_count"]
    fig = plt.figure(figsize=(12.5, 5.6))
    add_panel_letter(fig, 0.05, 5.55, "A")
    add_panel_letter(fig, 6.25, 5.55, "B")

    # A: win-rate change when one action type is forbidden
    ax = add_axes_inches(fig, 1.55, 0.65, 4.2, 4.45)
    rows = (("no_relic_plays", "Relic plays"), ("no_shoggoth_kills", "Shoggoth kills"), ("no_bus_hops", "Bus hops"),
            ("no_gate_traversal", "Gate traversals"), ("no_early_clue_trades", "Early Clue trades"))
    ax.grid(axis="x")
    for i, (key, label) in enumerate(rows):
        y = len(rows) - 1 - i
        for offset, pc in zip((0.27, 0, -0.27), PLAYER_COUNTS):
            delta = ablations[pc][key]
            ax.barh(y + offset, delta, height=0.24, color=PARTY_STYLE[pc][1], zorder=3)
            ax.text(delta - 0.6, y + offset, f"{delta:.1f}", ha="right", va="center", fontsize=9.8)
        ax.text(0.8, y, label, ha="left", va="center", fontsize=10.8, clip_on=False)
    ax.axvline(0, color=INK, lw=1.0, zorder=4)
    ax.set_xlim(-42, 0)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlabel("Win-rate change when forbidden (pp)")
    ax.legend(handles=[Patch(fc=c, label=name) for name, c, _ in PARTY_STYLE.values()], loc="lower left",
              bbox_to_anchor=(0.0, 1.01), ncol=3, handlelength=1.1, handleheight=1.0, columnspacing=1.3,
              handletextpad=0.5, borderaxespad=0.0)
    ax.set_position([0.35 / 12.5, 0.65 / 5.6, 4.2 / 12.5, 4.45 / 5.6])

    # B, upper: win rate without the good habit (hollow) and with it (filled)
    ax = add_axes_inches(fig, 8.55, 2.5, 3.75, 2.6)
    habits = (
        ("zero_clue_trades", "Any Clue trade"),
        ("cultist_supply_below_12_pre_g1", "Cultist supply 12+"),
        ("ignored_wave1_flashpoint", "Hot Wave handled"),
    )
    ax.grid(axis="x")
    for i, (key, label) in enumerate(habits):
        y = len(habits) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=IVORY, zorder=0)
        for offset, pc in zip((0.28, 0, -0.28), PLAYER_COUNTS):
            _, color, marker = PARTY_STYLE[pc]
            split = strategy[pc]["behaviors"][key]
            bad, good = 100 * split["yes_wr"], 100 * split["no_wr"]
            ax.plot([bad, good], [y + offset] * 2, color=blend(color, PAPER, 0.5), lw=2.4, zorder=2)
            ax.plot(bad, y + offset, marker, ms=6.5, color=PAPER, mec=color, mew=1.6, zorder=4)
            ax.plot(good, y + offset, marker, ms=7.5, color=color, mec=PAPER, mew=0.8, zorder=4)
            ax.text(good + 1.4, y + offset, f"{good:.1f}", ha="left", va="center", fontsize=9.3)
            ax.text(bad - 1.4, y + offset, f"{bad:.1f}", ha="right", va="center", fontsize=9.3, color=MUTED)
        ax.text(-6.8, y, label, ha="right", va="center", fontsize=10.8)
    ax.set_xlim(-6, 62)
    ax.set_ylim(-0.5, len(habits) - 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, 61, 20), [f"{v}%" for v in range(0, 61, 20)])
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=7.5, label=name) for name, c, m in PARTY_STYLE.values()]
    handles += [Line2D([], [], marker="o", ls="", ms=6.5, color=PAPER, mec=INK, mew=1.6, label="Without"),
                Line2D([], [], marker="o", ls="", ms=7.5, color=INK, label="With")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.01, 1.01), ncol=5, handletextpad=0.1,
              columnspacing=1.1, borderaxespad=0.0)

    # B, lower: first action of the game
    ax = add_axes_inches(fig, 8.55, 0.65, 3.75, 1.45)
    openings = (("defeat_shoggoth", "Open: Shoggoth kill"), ("clue_trade", "Open: Clue trade"), ("walk", "Open: Walk"),
                ("bus_hop", "Open: Bus hop"))
    ax.grid(axis="x")
    for i, (key, label) in enumerate(openings):
        y = len(openings) - 1 - i
        for offset, pc in zip((0.26, 0, -0.26), PLAYER_COUNTS):
            _, color, marker = PARTY_STYLE[pc]
            entry = strategy[pc]["behaviors"]["turn1_openings"][key]
            lo, hi = wilson_interval(entry["wr"], entry["n"])
            ax.plot([100 * lo, 100 * hi], [y + offset] * 2, color=color, lw=1.4, alpha=0.7, zorder=3)
            ax.plot(100 * entry["wr"], y + offset, marker, ms=5.6, color=color, mec=PAPER, mew=0.7, zorder=4)
        ax.text(-6.8, y, label, ha="right", va="center", fontsize=10.3)
    ax.set_xlim(-6, 62)
    ax.set_ylim(-0.55, len(openings) - 0.45)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks(range(0, 61, 20), [f"{v}%" for v in range(0, 61, 20)])
    ax.set_xlabel("Win rate")
    return save_figure(fig, "fig5_tactical_counterfactuals.png")


# ---------------------------------------------------------------- Figure 6: architecture schematic


class Schematic:
    """Drawing primitives for one schematic, in inch coordinates on a bare axes."""

    def __init__(self, width: float, height: float, seed: int = 7) -> None:
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.rng = np.random.default_rng(seed)

    def label(self, x: float, y: float, text: str, size: float = 9, **kwargs: Any) -> None:
        options = {"ha": "center", "va": "center", "color": INK, "zorder": 12} | kwargs
        self.ax.text(x, y, text, fontsize=size, **options)

    def slab(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        colors: list[list[str]],
        depth: float = 0.1,
        texture: float = 0.42,
        zorder: float = 5,
        cell_edge: float = 0.35,
        col_widths: Sequence[float] | None = None,
        row_heights: Sequence[float] | None = None,
    ) -> None:
        """Extruded matrix slab; colors is rows (top first) by columns, tinted per cell."""
        n_rows, n_cols = len(colors), len(colors[0])
        widths = np.array(col_widths if col_widths is not None else [1.0] * n_cols, dtype=float)
        heights = np.array(row_heights if row_heights is not None else [1.0] * n_rows, dtype=float)
        xs = x + width * np.concatenate([[0], np.cumsum(widths / widths.sum())])
        ys = y + height * (1 - np.concatenate([[0], np.cumsum(heights / heights.sum())]))
        tints = self.rng.uniform(0, texture, size=(n_rows, n_cols))
        d = depth
        for j in range(n_cols):
            top = [(xs[j], y + height), (xs[j] + d, y + height + d), (xs[j + 1] + d, y + height + d),
                   (xs[j + 1], y + height)]
            self.ax.add_patch(Polygon(top, color=blend(colors[0][j], PAPER, 0.55), lw=0.4, zorder=zorder))
        for i in range(n_rows):
            side = [(x + width, ys[i]), (x + width + d, ys[i] + d), (x + width + d, ys[i + 1] + d),
                    (x + width, ys[i + 1])]
            self.ax.add_patch(Polygon(side, color=blend(colors[i][-1], INK, 0.3), lw=0.4, zorder=zorder))
            for j in range(n_cols):
                self.ax.add_patch(Rectangle(
                    (xs[j], ys[i + 1]), xs[j + 1] - xs[j], ys[i] - ys[i + 1], zorder=zorder + 0.1,
                    fc=blend(colors[i][j], PAPER, tints[i, j]), ec=PAPER, lw=cell_edge,
                ))
        outline = [(x, y), (x, y + height), (x + d, y + height + d), (x + width + d, y + height + d),
                   (x + width + d, y + d), (x + width, y)]
        self.ax.add_patch(Polygon(outline, fc="none", ec=INK, lw=0.8, zorder=zorder + 0.2, joinstyle="round"))
        front = [(x, y + height), (x + width, y + height), (x + width, y)]
        self.ax.add_line(Line2D(*zip(*front), color=INK, lw=0.6, zorder=zorder + 0.2))
        self.ax.add_line(Line2D([x + width, x + width + d], [y + height, y + height + d], color=INK, lw=0.6,
                                zorder=zorder + 0.2))

    def chip(self, x: float, y: float, size: float, color: str, derived: bool = False) -> None:
        self.ax.add_patch(FancyBboxPatch(
            (x - size / 2, y - size / 2), size, size, boxstyle="round,pad=0,rounding_size=0.045",
            fc=blend(color, PAPER, 0.62) if derived else color, ec=color if derived else blend(color, INK, 0.35),
            lw=1.0 if derived else 0.7, ls=(0, (2, 1.3)) if derived else "-", zorder=6,
        ))

    def trapezoid(self, x: float, y: float, width: float, left_h: float, right_h: float, color: str) -> None:
        corners = [(x, y - left_h / 2), (x, y + left_h / 2), (x + width, y + right_h / 2), (x + width, y - right_h / 2)]
        self.ax.add_patch(Polygon(corners, fc=blend(color, PAPER, 0.62), ec=color, lw=1.3, zorder=5, joinstyle="round"))

    def pill(self, x: float, y: float, width: float, text: str, height: float = 0.27, size: float = 8.5,
             edge: str = INK, **kwargs: Any) -> None:
        self.ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height, boxstyle=f"round,pad=0,rounding_size={height / 2}",
            fc=PAPER, ec=edge, lw=1.0, zorder=10,
        ))
        self.label(x, y - 0.008, text, size, **kwargs)

    def operator(self, x: float, y: float, symbol: str, radius: float = 0.16, filled: bool = False) -> None:
        self.ax.add_patch(Circle((x, y), radius, fc=INK if filled else PAPER, ec=INK, lw=1.3, zorder=10))
        color = PAPER if filled else INK
        assert symbol in ("+", "x"), f"Unknown operator {symbol}"
        arm = radius * (0.58 if symbol == "+" else 0.42)
        strokes = ((arm, 0), (0, arm)) if symbol == "+" else ((arm, arm), (arm, -arm))
        for dx, dy in strokes:
            self.ax.add_line(Line2D([x - dx, x + dx], [y - dy, y + dy], color=color, lw=1.7, zorder=11,
                                    solid_capstyle="butt"))

    def flow(self, points: Sequence[tuple[float, float]], color: str = INK, lw: float = 1.3, dashed: bool = False,
             head: bool = True, radius: float = 0.12, zorder: float = 4) -> None:
        """Polyline arrow with rounded corners; a dashed shaft still gets a solid head."""
        if dashed and head:
            end, before_end = np.array(points[-1], dtype=float), np.array(points[-2], dtype=float)
            direction = (end - before_end) / np.linalg.norm(end - before_end)
            self.flow([*points[:-1], tuple(end - 0.07 * direction)], color, lw, True, False, radius, zorder)
            self.flow([tuple(end - 0.075 * direction), tuple(end)], color, lw, False, True, radius, zorder)
            return
        pts = [np.array(p, dtype=float) for p in points]
        vertices, codes = [pts[0]], [MplPath.MOVETO]
        for prev, corner, following in zip(pts, pts[1:], pts[2:]):
            before = corner + (prev - corner) / np.linalg.norm(prev - corner) * radius
            after = corner + (following - corner) / np.linalg.norm(following - corner) * radius
            vertices += [before, corner, after]
            codes += [MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3]
        vertices.append(pts[-1])
        codes.append(MplPath.LINETO)
        self.ax.add_patch(FancyArrowPatch(
            path=MplPath(vertices, codes), arrowstyle="-|>,head_length=0.42,head_width=0.2" if head else "-",
            mutation_scale=12, lw=lw, color=color, ls=(0, (3.2, 2)) if dashed else "-", zorder=zorder, fill=head,
            capstyle="butt", joinstyle="round",
        ))

    def junction(self, x: float, y: float) -> None:
        self.ax.add_patch(Circle((x, y), 0.038, fc=INK, ec="none", zorder=6))


TOWN_COLORS = (SLATE, EMERALD, AMBER, PLUM)
TOWN_NAMES = ("Portland", "Bangor", "Eastport", "Bar Harbor")
TOKEN_COLORS = {"Loc": SLATE, "Inv": EMERALD, "OO": PLUM, "Relic": BRASS, "Hand": "#5C9AA8", "Disc": "#9A8F80",
                "Folio": "#B5651D", "Global": INK}
# Hand-placed map positions in the featurizer's location order, six per town, on a unit square
NODE_XY = (
    (0.16, 0.44), (0.05, 0.30), (0.20, 0.22), (0.06, 0.12), (0.22, 0.04), (0.36, 0.16),
    (0.20, 0.62), (0.05, 0.84), (0.20, 0.80), (0.16, 0.97), (0.35, 0.92), (0.46, 0.76),
    (0.52, 0.10), (0.78, 0.03), (0.78, 0.18), (0.93, 0.22), (0.65, 0.12), (0.90, 0.38),
    (0.84, 0.54), (0.64, 0.66), (0.80, 0.72), (0.95, 0.80), (0.74, 0.87), (0.90, 0.96),
)


def board_graph() -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Board edges, shortest-path distances, and normalized adjacency from the exported student manifest."""
    graph = load_json("web_export", "coach_manifest_v2.json")["graph"]
    norm = np.array(graph["a_norm_24x24"])  # (24, 24)
    edges = [(i, j) for i in range(24) for j in range(i + 1, 24) if norm[i, j] > 0]
    assert norm.shape == (24, 24) and len(edges) == 31, f"Unexpected board: {norm.shape}, {len(edges)} edges"
    dist = np.full((24, 24), -1)
    for source in range(24):
        dist[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for other in np.flatnonzero(norm[node] > 0):
                if dist[source, other] < 0:
                    dist[source, other] = dist[source, node] + 1
                    queue.append(int(other))
    assert dist.min() == 0, "Board graph is disconnected"
    return edges, dist, norm


def draw_board(s: Schematic, x: float, y: float, width: float, height: float, node: float, lw: float) -> None:
    edges, _, _ = board_graph()
    points = [(x + width * u, y + height * v) for u, v in NODE_XY]
    for i, j in edges:
        same = i // 6 == j // 6
        s.ax.add_line(Line2D(*zip(points[i], points[j]), color=TOWN_COLORS[i // 6] if same else STONE, lw=lw,
                             ls="-" if same else (0, (2.2, 1.3)), zorder=5, solid_capstyle="round"))
    for i, (px, py) in enumerate(points):
        s.ax.add_patch(Circle((px, py), node, fc=TOWN_COLORS[i // 6], ec=PAPER, lw=0.8, zorder=6))


def soft_panel(s: Schematic, x: float, y: float, width: float, height: float, color: str) -> None:
    s.ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.14",
                                  fc=blend(color, IVORY, 0.9), ec=blend(color, IVORY, 0.45), lw=1.0, zorder=1))


def tower(s: Schematic, x: float, y: float, width: float, left_h: float, right_h: float, color: str, blocks: int,
          block_color: str | None = None) -> None:
    """Trapezoid tower holding one slab per network block."""
    s.trapezoid(x, y, width, left_h, right_h, color)
    pitch = (width - 0.14) / blocks
    for i in range(blocks):
        bx = x + 0.09 + i * pitch
        frac = (bx - x) / width
        h = (left_h + (right_h - left_h) * frac) * 0.66
        s.slab(bx, y - h / 2 - 0.02, pitch * 0.45, h, [[block_color or color]] * 10, depth=0.05, texture=0.55,
               zorder=6 + 0.3 * i, cell_edge=0.25)


def policy_bars(s: Schematic, x: float, y: float, height: float, color: str, scale: float = 0.5) -> None:
    """Action distribution with two masked slots; bar lengths are illustrative."""
    probs = (0.10, 0.62, 0.0, 0.20, 0.0, 0.08)
    row = height / len(probs)
    s.slab(x, y - height / 2, 0.15, height, [[blend(color, PAPER, 0.75 * (1 - p / 0.62))] if p else ["#E6E0D5"]
                                             for p in probs], depth=0.07, texture=0.0, cell_edge=0.7)
    for i, p in enumerate(probs):
        py = y + height / 2 - (i + 0.5) * row
        if p:
            s.ax.add_patch(Rectangle((x + 0.27, py - row * 0.27), scale * p / 0.62, row * 0.54, fc=color, ec="none",
                                     zorder=5))
        else:
            s.label(x + 0.075, py - 0.005, "×", 7.5, color=MUTED)


def bit_slab(s: Schematic, x: float, y: float, side: float, cells: int, color: str) -> None:
    bits = s.rng.integers(0, 2, size=(cells, cells))
    s.slab(x, y, side, side, [[color if b else blend(color, PAPER, 0.78) for b in row] for row in bits], depth=0.07,
           texture=0.1, cell_edge=0.25)


def render_fig6() -> Path:
    manifest = load_json("suite_manifest.json")
    _, dist, norm = board_graph()
    top1 = max(h["top1_match"] for h in load_json("distill_converged", "ab_comparison.json")
               ["candidates"]["cpu_student"]["history"] if h.get("val", {}).get("win_rate", 0) > 0.32)
    params = {k: manifest[f"{k}_summary"]["actor_params"] / 1e6 for k in ("flagship", "omniscient", "student")}
    critic_m = manifest["flagship_summary"]["critic_params"] / 1e6
    steps_m = manifest["student_summary"]["total_steps"] / 1e6
    bin_mb = manifest["cpu_export_verify"]["weights_bytes"] / 2**20
    onnx_mb = manifest["flagship_onnx"]["mb"]
    cpu_ms = manifest["distill_summary"]["candidates"]["cpu_student"]["cpu_latency"]["mean_ms"]

    s = Schematic(13.5, 6.5)
    s.label(0.12, 6.3, "A", 16, fontweight="bold", ha="left")
    s.label(0.12, 2.92, "B", 16, fontweight="bold", ha="left")

    # ------------------------------------------------ Row A: public inputs
    ya = 4.5
    draw_board(s, 0.5, 4.98, 1.5, 1.15, 0.045, 1.5)
    for (tx, ty, ha), name, color in zip(((0.92, 5.04, "left"), (0.98, 6.27, "center"), (1.88, 4.86, "center"),
                                          (1.75, 6.27, "center")), TOWN_NAMES, TOWN_COLORS):
        if name == "Portland":
            tx, ty, ha = 0.72, 4.86, "center"
        s.label(tx, ty, name, 8.3, color=color, ha=ha, fontweight="bold")
    far = dist.max()
    s.slab(2.62, 5.02, 1.0, 1.0, [[blend(SLATE, PAPER, 0.92 * dist[i, j] / far) for j in range(24)] for i in range(24)],
           depth=0.1, texture=0.0, cell_edge=0.15)
    s.label(3.17, 6.28, "24 × 24", 9.5)
    s.flow([(2.08, 5.52), (2.58, 5.52)])

    counts = (("Loc", 24), ("Inv", 4), ("OO", 7), ("Relic", 12), ("Hand", 32), ("Disc", 60), ("Folio", 4))
    for i, (name, count) in enumerate(counts):
        cy = 4.56 - i * 0.185
        s.label(0.98, cy, f"{name} {count}", 9, ha="right")
        shown = min(count, 7)
        for k in range(shown):
            s.chip(1.12 + k * 0.145, cy, 0.125, TOKEN_COLORS[name])
        if count > shown:
            for k in range(3):
                s.ax.add_patch(Circle((1.12 + shown * 0.145 - 0.02 + k * 0.055, cy), 0.013, fc=MUTED, ec="none",
                                      zorder=6))
    # Token stack: one row per contextual token in tokenizer order; hands are pooled into investigators
    rows = ["Global"] + ["Loc"] * 24 + ["Inv"] * 4 + ["OO"] * 7 + ["Relic"] * 12 + ["Folio"] * 4 + ["Disc"] * 4
    assert len(rows) == 56
    s.slab(2.78, 3.42, 0.62, 1.22, [[TOKEN_COLORS[r]] * 9 for r in rows], depth=0.1, texture=0.55, cell_edge=0.12)
    s.label(3.13, 3.24, "N × d", 9.5)
    s.flow([(2.33, 4.0), (2.74, 4.0)])

    # Transformer tower with shortest-path pair bias
    soft_panel(s, 4.02, 3.5, 6.72, 2.02, SLATE)
    tower(s, 4.3, ya, 1.75, 1.66, 1.2, SLATE, 8)
    s.flow([(3.54, 4.0), (3.82, 4.0), (3.82, ya), (4.26, ya)])
    s.flow([(3.76, 5.72), (5.0, 5.72), (5.0, 5.3)], color=SLATE, lw=1.6)
    s.pill(4.4, 5.72, 0.82, "Pair Bias", size=9, edge=SLATE)
    s.label(5.17, 3.64, "Graphormer ×8", 9.5)
    s.label(6.62, 5.76, "Flagship-L", 12, fontweight="bold", ha="left")
    s.label(7.6, 5.755, f"{params['flagship']:.1f}M", 10.5, ha="left", color=MUTED)

    # Contextual tokens, then win-probability head above and action pointer to the right
    s.flow([(6.07, ya), (6.3, ya)])
    s.slab(6.34, ya - 0.45, 0.24, 0.9, [["#5C9AA8"] * 3 for _ in range(12)], depth=0.08, texture=0.6)
    s.flow([(6.5, ya + 0.56), (6.5, 5.25), (7.0, 5.25)])
    s.trapezoid(7.03, 5.25, 0.26, 0.42, 0.22, EMERALD)
    s.flow([(7.3, 5.25), (7.52, 5.25)])
    s.slab(7.55, 5.18, 0.14, 0.14, [[EMERALD]], depth=0.06, texture=0.0)
    s.label(7.86, 5.26, r"$P(\mathrm{win})$", 10.5, ha="left")
    cross_x = 7.3
    s.flow([(6.68, ya), (cross_x - 0.17, ya)])
    s.operator(cross_x, ya, "x")
    s.pill(cross_x + 0.06, ya + 0.33, 0.9, "Cross-Attn", size=9, height=0.25)
    s.slab(6.9, 3.66, 0.7, 0.36, [[AMBER] * 9 for _ in range(5)], depth=0.07, texture=0.6)
    s.label(6.81, 3.84, "K × d", 9.5, ha="right")
    s.flow([(cross_x, 4.1), (cross_x, ya - 0.17)], color=AMBER, lw=1.6)
    s.flow([(cross_x + 0.17, ya), (7.9, ya)])
    s.trapezoid(7.93, ya, 0.36, 0.95, 0.5, AMBER)
    s.label(8.24, 3.84, "Pointer Head", 9.5)
    s.flow([(8.3, ya), (8.5, ya)])
    s.pill(8.83, ya, 0.64, "Mask 0", size=9)
    s.flow([(9.16, ya), (9.32, ya)])
    s.pill(9.67, ya, 0.68, "softmax", size=9)
    s.flow([(10.02, ya), (10.14, ya)], lw=1.1)
    policy_bars(s, 9.98 + 0.18, ya, 0.8, CRIMSON, 0.26)
    s.label(10.36, 5.14, r"$\pi(a\,|\,s)$", 10.5)

    # Hidden-state branch, used for training and analysis only
    soft_panel(s, 10.98, 3.4, 2.4, 2.98, CRIMSON)
    s.pill(12.95, 6.2, 0.72, "Train only", size=8.8, edge=CRIMSON, height=0.25)
    deck_colors = [TOWN_COLORS[k] for k in s.rng.integers(0, 4, size=56)]
    for k in (9, 23, 36, 50):
        deck_colors[k] = CRIMSON
    s.slab(11.14, 5.3, 0.66, 0.62, [deck_colors[8 * i:8 * i + 8] for i in range(7)], depth=0.08, texture=0.25,
           cell_edge=0.5)
    s.label(11.5, 6.17, "Deck 56", 9)
    s.slab(11.14, 4.38, 0.66, 0.34, [[TOWN_COLORS[k] for k in s.rng.integers(0, 4, size=8)] for _ in range(3)],
           depth=0.08, texture=0.25, cell_edge=0.5)
    s.label(11.5, 4.96, "Summon 24", 9)
    y_critic, y_oracle = 5.55, 4.1
    fork = 12.06
    s.flow([(11.92, 5.62), (fork, 5.62)], head=False)
    s.flow([(11.92, 4.58), (fork, 4.58)], head=False)
    s.ax.add_line(Line2D([fork, fork], [4.58, 5.62], color=INK, lw=1.3, zorder=4))
    s.junction(fork, 4.58)
    s.junction(fork, 5.62)
    s.flow([(fork, 5.62), (12.26, 5.62)], lw=1.3)
    tower(s, 12.3, 5.62, 0.58, 0.82, 0.5, CRIMSON, 4)
    s.flow([(12.9, 5.62), (13.02, 5.62)], lw=1.1)
    s.slab(13.05, 5.55, 0.14, 0.14, [[CRIMSON]], depth=0.05, texture=0.0)
    s.label(13.15, 5.34, r"$V$", 10.5)
    s.label(12.62, 5.03, f"Critic {critic_m:.1f}M", 9.3, fontweight="bold")
    s.flow([(fork, 4.58), (fork, y_oracle + 0.17)], lw=1.3)
    s.operator(fork, y_oracle, "+")
    s.label(fork - 0.22, y_oracle + 0.02, "0", 10.5, ha="right", fontweight="bold")
    s.flow([(fork + 0.17, y_oracle), (12.38, y_oracle)], lw=1.3)
    tower(s, 12.42, y_oracle, 0.56, 0.76, 0.54, PLUM, 4)
    s.label(12.62, 3.55, f"Oracle {params['omniscient']:.1f}M", 9.3, fontweight="bold")
    s.flow([(13.0, y_oracle), (13.12, y_oracle)], lw=1.1)
    s.label(13.25, y_oracle, r"$\pi^{*}$", 11)
    s.flow([(5.17, 3.48), (5.17, 3.27), (fork, 3.27), (fork, y_oracle - 0.17)], color=SLATE, dashed=True, lw=1.4)
    s.pill(9.1, 3.27, 0.98, "Warm Start", size=9, edge=SLATE)

    # ------------------------------------------------ Row B: distillation, solo training, export
    yb = 1.62
    tower(s, 0.5, yb, 1.0, 1.3, 0.94, SLATE, 8)
    s.label(1.0, 2.5, "Flagship-L", 10.5, fontweight="bold")
    s.flow([(1.52, yb), (1.78, yb)], head=False)
    s.pill(2.24, yb, 0.96, "DAgger 48×", size=9, edge=SLATE)
    s.flow([(2.72, yb), (3.16, yb)])
    s.label(2.3, yb - 0.3, f"{100 * top1:.1f}% top-1", 9, color=MUTED)
    s.flow([(4.0, 2.64), (4.0, 2.78), (2.24, 2.78), (2.24, yb + 0.16)], dashed=True, lw=1.2, color=EMERALD)

    soft_panel(s, 3.2, 0.5, 5.2, 2.13, EMERALD)
    s.label(5.58, 2.84, "CPU Student V2", 12, fontweight="bold", ha="left")
    s.label(7.13, 2.835, f"{params['student']:.2f}M", 10.5, color=MUTED, ha="left")
    draw_board(s, 3.36, 1.6, 0.86, 0.76, 0.03, 1.1)
    s.flow([(4.27, 1.97), (4.42, 1.97)], lw=1.1)
    sparse = [[blend(EMERALD, PAPER, 0.55 * (1 - norm[i, j] / norm.max())) if norm[i, j] > 0 else "#F3EFE6"
               for j in range(24)] for i in range(24)]
    s.slab(4.46, 1.58, 0.76, 0.76, sparse, depth=0.08, texture=0.0, cell_edge=0.12)
    s.label(4.88, 2.52, "Sparse CSR", 9)
    s.label(4.62, 1.4, "Graph Conv ×2", 9)
    chip_order = ("Inv", "OO", "Relic", "Hand", "Disc", "Folio")
    for i, name in enumerate(chip_order):
        for k in range(2):
            s.chip(3.6 + i * 0.29, 0.98 - 0.15 * k, 0.125, TOKEN_COLORS[name])
            s.chip(3.6 + i * 0.29 + 0.135, 0.98 - 0.15 * k, 0.125, TOKEN_COLORS[name])
    join = 5.62
    s.flow([(5.34, 1.97), (join, 1.97), (join, yb + 0.15)], radius=0.1)
    s.flow([(5.3, 0.9), (join, 0.9), (join, yb - 0.17)], radius=0.1)
    s.operator(join, yb, "+", radius=0.145)
    previous = join + 0.15
    for i in range(4):
        bx = 5.96 + i * 0.35
        s.flow([(previous, yb), (bx - 0.01, yb)], lw=1.1)
        s.slab(bx, yb - 0.42, 0.15, 0.84, [[EMERALD] * 2 for _ in range(10)], depth=0.08, texture=0.6)
        previous = bx + 0.23
    s.label(6.58, 0.98, "ResMLP ×4", 9)
    s.flow([(previous, yb), (7.41, yb)], lw=1.1)
    s.trapezoid(7.44, yb, 0.3, 0.84, 0.44, AMBER)
    s.label(7.6, 0.98, "Fused Pointer", 9)
    s.flow([(7.75, yb), (7.89, yb)], lw=1.1)
    policy_bars(s, 7.92, yb, 0.66, CRIMSON, 0.16)

    # Untethered self-play loop around a die
    cx, radius = 9.38, 0.44
    s.flow([(8.43, yb), (cx - radius - 0.1, yb)])
    for start, end in ((200, 340), (20, 160)):
        angles = np.radians(np.linspace(start, end, 40))
        arc = np.column_stack([cx + radius * np.cos(angles), yb + radius * np.sin(angles)])
        s.ax.add_patch(FancyArrowPatch(path=MplPath(arc), arrowstyle="-|>,head_length=0.42,head_width=0.22",
                                       mutation_scale=13, lw=2.1, color=EMERALD, zorder=5, fill=False))
    s.ax.add_patch(FancyBboxPatch((cx - 0.17, yb - 0.17), 0.34, 0.34, boxstyle="round,pad=0,rounding_size=0.07",
                                  fc=PAPER, ec=INK, lw=1.3, zorder=6))
    for dx, dy in ((-0.085, 0.085), (0.085, -0.085), (0, 0), (-0.085, -0.085), (0.085, 0.085)):
        s.ax.add_patch(Circle((cx + dx, yb + dy), 0.027, fc=INK, ec="none", zorder=7))
    s.pill(cx, 2.36, 0.84, "Solo PPO", size=9, edge=EMERALD)
    s.label(cx, 0.96, f"{steps_m:.1f}M steps", 9.5)
    s.label(cx, 0.75, "26k steps/s", 9.5, color=MUTED)
    s.flow([(cx + radius + 0.1, yb), (10.38, yb), (10.38, 2.2), (10.84, 2.2)])

    # Exports: slab areas are proportional to file size
    small = 0.28
    large = small * math.sqrt(onnx_mb / bin_mb)
    bit_slab(s, 10.9, 2.2 - small / 2, small, 5, EMERALD)
    s.pill(11.83, 2.37, 0.84, "FP16 .bin", size=9, edge=EMERALD)
    s.label(11.93, 2.08, f"{bin_mb:.2f} MB, {cpu_ms:.1f} ms", 9.5, fontweight="bold")
    bit_slab(s, 10.9, 0.36, large, 18, SLATE)
    s.flow([(1.0, 0.94), (1.0, 0.26), (10.56, 0.26), (10.56, 0.8), (10.86, 0.8)], color=SLATE, lw=1.4)
    s.pill(5.8, 0.26, 1.0, "ORT Export", size=9, edge=SLATE)
    s.label(11.45, 1.63, f"WebGPU, {onnx_mb:.1f} MB", 9.5, fontweight="bold")

    # Browser window receiving both models
    wx, wy, ww, wh = 12.56, 0.5, 0.84, 0.72
    s.ax.add_patch(FancyBboxPatch((wx, wy), ww, wh, boxstyle="round,pad=0,rounding_size=0.06", fc=PAPER, ec=INK, lw=1.3,
                                  zorder=5))
    s.ax.add_line(Line2D([wx, wx + ww], [wy + wh - 0.14] * 2, color=INK, lw=1.0, zorder=6))
    for k, color in enumerate((CRIMSON, AMBER, EMERALD)):
        s.ax.add_patch(Circle((wx + 0.09 + 0.1 * k, wy + wh - 0.07), 0.028, fc=color, ec="none", zorder=6))
    draw_board(s, wx + 0.13, wy + 0.07, ww - 0.26, wh - 0.28, 0.02, 0.8)
    s.label(wx + ww / 2, wy - 0.14, "Browser", 9.5)
    s.flow([(12.58, 2.2), (wx + 0.5, 2.2), (wx + 0.5, wy + wh + 0.03)], color=EMERALD, lw=1.6)
    s.flow([(10.9 + large + 0.1, 0.84), (wx - 0.03, 0.84)], color=SLATE, dashed=True, lw=1.4)
    s.pill(12.28, 1.06, 0.48, "Opt-in", size=8.5, edge=SLATE, height=0.24)
    return save_figure(s.fig, "fig6_architecture_schematic.png")


RENDERERS: dict[str, Callable[[], Path]] = {
    "fig1": render_fig1,
    "fig2": render_fig2,
    "fig3": render_fig3,
    "fig4": render_fig4,
    "fig5": render_fig5,
    "fig6": render_fig6,
}


def main(names: Sequence[str]) -> None:
    unknown = set(names) - set(RENDERERS)
    assert not unknown, f"Unknown figures: {sorted(unknown)}; choose from {list(RENDERERS)}"
    configure_style()
    for name in names or RENDERERS:
        path = RENDERERS[name]()
        height, width = plt.imread(path).shape[:2]
        print(f"{path.name}: {width} x {height} px, {path.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main(sys.argv[1:])
