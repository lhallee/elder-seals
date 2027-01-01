"""Render the six Elder Seals RL analysis figures as 300 dpi PNGs.

Every plotted result is read from the run artifacts under ``rl/checkpoints``. The one typed
value is ``BROWSER_LATENCY_LABEL``, which no run artifact records. Figures carry no titles or prose, since
the captions in ``STRATEGY_REPORT.md`` hold the narrative.

Usage: ``python rl/analysis/render_figures.py [fig1 fig3 ...]`` (no arguments renders all).
"""

from __future__ import annotations

import json
import math
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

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


RL_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = RL_ROOT / "checkpoints" / "gh200_run"
PILOT_REPORT = RL_ROOT / "checkpoints" / "pilot_eval_report.json"
FIGURE_DIR = RL_ROOT / "analysis" / "figures"

# 1920s Maine scientific palette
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
STONE = "#7E7568"
DARK_TEXT = "#1C1712"
LIGHT_TEXT = "#FAF8F3"

DIFFICULTIES = ("introductory", "standard", "expert")
DIFFICULTY_LABELS = {"introductory": "Introductory", "standard": "Standard", "expert": "Expert"}
DIFFICULTY_COLORS = {"introductory": EMERALD, "standard": SLATE, "expert": CRIMSON}
PLAYER_COUNTS = ("2p", "3p", "4p")

# Display names follow src/engine/catalog.ts
INVESTIGATOR_NAMES = {
    "investigator": "Harbor Detective",
    "slayer": "Deepwater Harpooner",
    "physician": "Coastal Physician",
    "correspondent": "Gazette Correspondent",
    "illusionist": "Antiquarian Illusionist",
    "chauffeur": "Timberland Driver",
    "esotericist": "Lighthouse Keeper",
}
# Listed in the fixed order used inside every roster label
ROSTER_SHORT_NAMES = {
    "investigator": "Detective",
    "slayer": "Harpooner",
    "physician": "Physician",
    "esotericist": "Keeper",
    "correspondent": "Gazette",
    "illusionist": "Illusionist",
    "chauffeur": "Driver",
}
RELIC_NAMES = {
    "beacon_lamp": "Keeper's Beacon Lamp",
    "scrimshaw_idol": "Scrimshaw Idol",
    "granite_fetish": "Granite Sea-Fetish",
    "bowdoin_folio": "Bowdoin Folio",
    "granite_ward_stone": "Granite Ward Stone",
    "mariners_sandglass": "Mariner's Sandglass",
    "fresnel_lens": "Abyssal Fresnel Lens",
    "sigil_of_leng": "Sigil of Leng",
    "silver_harbor_key": "Silver Lighthouse Key",
    "fog_bell_chime": "Chime of the Fog Bell",
    "caulked_iron_box": "Caulked Iron Strongbox",
    "binnacle_mirror": "Binnacle Mirror",
}
ACTION_NAMES = {
    "take_bus": "Take Bus",
    "walk": "Walk",
    "play_relic": "Play Relic",
    "give_clue": "Give Clue",
    "take_clue": "Take Clue",
    "esotericist_move_cultist": "Move Cultist",
    "esotericist_move_shoggoth": "Move Shoggoth",
    "defeat_cultist": "Defeat Cultist",
    "defeat_shoggoth": "Defeat Shoggoth",
    "correspondent_bus_hop": "Bus Hop",
    "seal_gate": "Seal Gate",
    "use_gate": "Use Gate",
}
LOSS_CAUSES = (
    ("cthulhu_awakened", "Cthulhu Awakened", PLUM),
    ("no_cultists_in_supply", "No Cultists", "#DDA04A"),
    ("all_investigators_insane", "All Insane", CRIMSON),
    ("player_deck_exhausted", "Deck Exhausted", SLATE),
    ("no_shoggoths_in_supply", "No Shoggoths", STONE),
)

WILSON_Z = 1.959964
SMOOTHING_WINDOW = 5
BROWSER_LATENCY_LABEL = "1.4 ms TS"


def configure_style() -> None:
    sans = ["Segoe UI", "Source Sans 3", "Arial", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.size": 9.5,
        "mathtext.fontset": "stixsans",
        "figure.facecolor": IVORY,
        "savefig.facecolor": IVORY,
        "axes.facecolor": PAPER,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 10,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.unicode_minus": True,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "hatch.linewidth": 0.6,
    })


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metrics() -> list[dict[str, Any]]:
    lines = (RUN_DIR / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def wilson_interval(wins: int, games: int) -> tuple[float, float]:
    """95% Wilson score interval, matching the intervals stored in the eval reports."""
    assert 0 <= wins <= games and games > 0, f"Invalid counts: {wins}/{games}"
    p = wins / games
    z2 = WILSON_Z**2
    center = (p + z2 / (2 * games)) / (1 + z2 / games)
    half = WILSON_Z / (1 + z2 / games) * math.sqrt(p * (1 - p) / games + z2 / (4 * games**2))
    return max(0.0, center - half), min(1.0, center + half)


def rate_percent(entry: dict[str, Any], games_key: str = "games") -> tuple[float, float, float]:
    """Win rate and 95% interval in percent, recomputed from counts to avoid double rounding."""
    wins, games = entry["wins"], entry[games_key]
    lo, hi = wilson_interval(wins, games)
    assert np.allclose((lo, hi), entry["ci95"], atol=2e-4), f"Interval mismatch: {(lo, hi)} vs {entry['ci95']}"
    return 100 * wins / games, 100 * lo, 100 * hi


def format_percent(value: float) -> str:
    """One decimal, rounding halves up (6.25 becomes 6.3)."""
    return f"{math.floor(value * 10 + 0.5 + 1e-9) / 10:.1f}%"


def blend(color: str, target: str, amount: float) -> str:
    a, b = np.array(to_rgb(color)), np.array(to_rgb(target))
    return to_hex(a + (b - a) * amount)


def relative_luminance(color: str | Sequence[float]) -> float:
    rgb = np.array(to_rgb(color))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float(linear @ np.array([0.2126, 0.7152, 0.0722]))


def readable_text_color(background: str | Sequence[float]) -> str:
    bg = relative_luminance(background) + 0.05
    dark_contrast = bg / (relative_luminance(DARK_TEXT) + 0.05)
    light_contrast = (relative_luminance(LIGHT_TEXT) + 0.05) / bg
    return DARK_TEXT if dark_contrast >= light_contrast else LIGHT_TEXT


def add_axes_inches(fig: Figure, x: float, y: float, width: float, height: float, **kwargs: Any) -> Axes:
    fig_w, fig_h = fig.get_size_inches()
    return fig.add_axes((x / fig_w, y / fig_h, width / fig_w, height / fig_h), **kwargs)


def add_panel_letter(ax: Axes, letter: str) -> None:
    ax.annotate(
        letter, xy=(0, 1), xycoords="axes fraction", xytext=(-30, 11), textcoords="offset points",
        fontsize=14, fontweight="bold", ha="right", va="bottom", color=INK, annotation_clip=False,
    )


def add_top_legend(ax: Axes, handles: list[Any], ncol: int, **kwargs: Any) -> None:
    options: dict[str, Any] = {
        "loc": "lower left", "bbox_to_anchor": (-0.012, 1.012), "ncol": ncol, "borderaxespad": 0.0,
        "borderpad": 0.2, "handlelength": 1.7, "handletextpad": 0.5, "columnspacing": 1.3, "labelspacing": 0.35,
    }
    ax.legend(handles=handles, **(options | kwargs))


def save_figure(fig: Figure, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- Figure 1: training curves


def centered_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Centered moving average, averaging whatever part of the window exists at the ends."""
    assert window % 2 == 1, "window must be odd"
    half = window // 2
    return np.array([values[max(0, i - half):i + half + 1].mean() for i in range(len(values))])


def render_fig1() -> Path:
    rows = load_metrics()
    val = [r for r in rows if r["event"] in ("validation", "validation_final")]
    train = [r for r in rows if r["event"] == "train"]
    val_steps = np.array([r["step"] for r in val]) / 1e6
    train_steps = np.array([r["step"] for r in train]) / 1e6
    x_max = val_steps[-1]

    fig = plt.figure(figsize=(15.5, 4.6))
    ax_a = add_axes_inches(fig, 0.75, 0.62, 4.05, 3.3)
    ax_b = add_axes_inches(fig, 5.85, 0.62, 3.75, 3.3)
    ax_c = add_axes_inches(fig, 11.15, 1.72, 3.7, 2.2)
    ax_brier = add_axes_inches(fig, 11.15, 0.62, 3.7, 0.92, sharex=ax_c)

    # A: validation win rate by difficulty, raw evaluations behind a centered mean
    ax_a.grid(axis="y")
    series = [
        (DIFFICULTY_LABELS[d], DIFFICULTY_COLORS[d], "-", 2.0,
         np.array([r["win_rate_by_difficulty"][d] for r in val]) * 100)
        for d in DIFFICULTIES
    ]
    series.append(("Overall", INK, (0, (4, 1.6)), 2.4, np.array([r["win_rate"] for r in val]) * 100))
    for _, color, style, width, values in series:
        ax_a.plot(val_steps, values, color=color, lw=0.8, alpha=0.28, zorder=2)
        ax_a.plot(val_steps, centered_mean(values, SMOOTHING_WINDOW), color=color, ls=style, lw=width, zorder=4)

    stage_order: list[str] = []
    markers: list[tuple[float, str]] = []
    for row in train:
        if row["curriculum_stage"] not in stage_order:
            stage_order.append(row["curriculum_stage"])
            if len(stage_order) > 1:
                markers.append((row["step"] / 1e6, f"Stage {len(stage_order)}"))
    markers.append((next(r["step"] for r in train if r["shaping_weight"] == 0.0) / 1e6, "PBRS=0"))
    y_top = 36.0
    for x, tag in markers:
        ax_a.axvline(x, color=STONE, lw=0.8, ls=(0, (3, 2.5)), alpha=0.75, zorder=1)
        ax_a.text(x + 0.8, y_top - 0.4, tag, rotation=90, ha="left", va="top", fontsize=7.4, color=MUTED)
    ax_a.set_ylim(0, y_top)
    ax_a.yaxis.set_major_locator(MultipleLocator(5))
    ax_a.set_ylabel("Validation win rate (%)")
    handles = [Line2D([], [], color=c, ls=s, lw=w, label=name) for name, c, s, w, _ in series]
    handles += [
        Line2D([], [], color=STONE, lw=0.9, alpha=0.55, label="Raw eval"),
        Line2D([], [], color=STONE, lw=2.0, label=f"{SMOOTHING_WINDOW}-eval mean"),
    ]
    # Column-major legend fill: difficulties on the first row, line meanings on the second
    add_top_legend(ax_a, [handles[i] for i in (0, 3, 1, 4, 2, 5)], ncol=3, handlelength=2.35)

    # B: gates sealed and turns survived
    ax_b.grid(axis="y")
    gates = [r["avg_gates_sealed"] for r in val]
    turns = [r["avg_turns"] for r in val]
    ax_turns = ax_b.twinx()
    ax_turns.spines["right"].set_visible(True)
    gate_line, = ax_b.plot(val_steps, gates, color=EMERALD, lw=2.2, label="Gates sealed")
    turn_line, = ax_turns.plot(val_steps, turns, color=AMBER, lw=2.0, ls=(0, (4, 1.6)), label="Turns survived")
    ax_b.set_ylim(0, 2.6)
    ax_turns.set_ylim(0, 18)
    ax_b.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_turns.yaxis.set_major_locator(MultipleLocator(3))
    ax_b.set_ylabel("Average gates sealed", color=EMERALD)
    ax_turns.set_ylabel("Average turns", color=AMBER, rotation=270, labelpad=15)
    ax_b.tick_params(axis="y", colors=EMERALD)
    ax_turns.tick_params(axis="y", colors=AMBER)
    ax_b.spines["left"].set_color(EMERALD)
    ax_turns.spines["right"].set_color(AMBER)
    ax_turns.spines["left"].set_visible(False)
    add_top_legend(ax_b, [gate_line, turn_line], ncol=2, handlelength=2.3)

    # C: entropy and shaping weight above, Brier score on its own right-hand scale below
    ax_c.grid(axis="y")
    ax_shape = ax_c.twinx()
    entropy_line, = ax_c.plot(train_steps, [r["entropy"] for r in train], color=SLATE, lw=1.8, label="Entropy")
    shape_line, = ax_shape.plot(
        train_steps, [r["shaping_weight"] for r in train], color=BRASS, lw=2.0, ls=(0, (4, 1.6)),
        label="Shaping weight", clip_on=False, zorder=5,
    )
    ax_c.set_ylim(0, 2.2)
    ax_c.yaxis.set_major_locator(MultipleLocator(0.5))
    ax_shape.set_ylim(0, 1.1)
    ax_shape.yaxis.set_major_locator(MultipleLocator(0.25))
    ax_c.set_ylabel("Policy entropy (nats)", color=SLATE)
    ax_shape.set_ylabel("Shaping weight", color=BRASS, rotation=270, labelpad=15)
    ax_c.tick_params(axis="y", colors=SLATE)
    ax_c.tick_params(axis="x", labelbottom=False)
    ax_shape.tick_params(axis="y", colors=BRASS)
    ax_c.spines["left"].set_color(SLATE)
    ax_shape.spines["right"].set(visible=True, color=BRASS)
    ax_shape.spines["left"].set_visible(False)

    brier_line, = ax_brier.plot(
        val_steps, [r["win_prob_brier"] for r in val], color=CRIMSON, lw=1.8, label="Brier score",
    )
    ax_brier.grid(axis="y")
    ax_brier.set_ylim(0, 0.32)
    ax_brier.yaxis.set_major_locator(MultipleLocator(0.1))
    ax_brier.yaxis.tick_right()
    ax_brier.yaxis.set_label_position("right")
    ax_brier.set_ylabel("Brier", color=CRIMSON, rotation=270, labelpad=15)
    ax_brier.tick_params(axis="y", colors=CRIMSON)
    ax_brier.spines["right"].set(visible=True, color=CRIMSON)
    ax_brier.spines["left"].set_visible(False)
    add_top_legend(ax_c, [entropy_line, shape_line, brier_line], ncol=3, handlelength=2.0)

    for ax in (ax_a, ax_b, ax_brier):
        ax.set_xlim(0, x_max)
        ax.xaxis.set_major_locator(MultipleLocator(30))
        ax.set_xlabel("Environment steps (millions)")
    for ax, letter in ((ax_a, "A"), (ax_b, "B"), (ax_c, "C")):
        add_panel_letter(ax, letter)
    return save_figure(fig, "fig1_training_curves.png")


# ---------------------------------------------------------------- Figure 2: win-rate heatmap


def render_fig2() -> Path:
    report = load_json(RUN_DIR / "eval_report.json")
    lookahead = load_json(RUN_DIR / "lookahead_report.json")
    random_eval = load_json(RUN_DIR / "random_baseline_eval.json")
    coverage = load_json(RUN_DIR / "winnable_seeds.json")["coverage"]

    fig = plt.figure(figsize=(13.8, 5.2))
    ax_a = add_axes_inches(fig, 1.2, 0.65, 4.7, 4.0)
    ax_bar = add_axes_inches(fig, 6.05, 0.65, 0.16, 4.0)
    ax_b = add_axes_inches(fig, 7.75, 0.65, 5.85, 4.0)

    # A: 3 x 3 greedy win rate
    cmap = LinearSegmentedColormap.from_list(
        "maine_coast", ["#FBF4E4", "#F0CF8E", "#D9953C", "#5E9467", EMERALD, SLATE, "#143845"],
    )
    cells = [[report["grid"][d][p] for p in PLAYER_COUNTS] for d in DIFFICULTIES]
    rates = np.array([[rate_percent(c)[0] for c in row] for row in cells])  # (3, 3)
    v_max = 35.0
    image = ax_a.imshow(rates, cmap=cmap, vmin=0, vmax=v_max, aspect="auto")
    for i, row in enumerate(cells):
        for j, cell in enumerate(row):
            color = readable_text_color(cmap(rates[i, j] / v_max)[:3])
            _, lo, hi = rate_percent(cell)
            ax_a.text(j, i - 0.13, format_percent(rates[i, j]), ha="center", va="center", fontsize=18,
                      fontweight="bold", color=color)
            ax_a.text(j, i + 0.14, f"[{lo:.1f}–{hi:.1f}]", ha="center", va="center", fontsize=9.5, color=color)
            ax_a.text(j, i + 0.31, f"{cell['avg_gates_sealed']:.2f}g", ha="center", va="center", fontsize=9.5,
                      color=color)
    ax_a.set_xticks(range(3), [p.upper() for p in PLAYER_COUNTS], fontsize=10.5)
    ax_a.set_yticks(range(3), [DIFFICULTY_LABELS[d] for d in DIFFICULTIES], fontsize=10.5)
    ax_a.set_xlabel("Player count")
    ax_a.tick_params(length=0, pad=6)
    ax_a.spines[:].set_visible(False)
    ax_a.set_xticks([0.5, 1.5], minor=True)
    ax_a.set_yticks([0.5, 1.5], minor=True)
    ax_a.grid(which="minor", color=IVORY, lw=3.5)
    ax_a.tick_params(which="minor", length=0)
    colorbar = fig.colorbar(image, cax=ax_bar, ticks=np.arange(0, v_max + 1, 5))
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=3, width=0.7)
    colorbar.set_label("Win rate (%)", rotation=270, labelpad=15)

    # B: method comparison
    def pooled_winnable(difficulty: str) -> tuple[float, float, float]:
        buckets = [coverage[difficulty][p] for p in PLAYER_COUNTS]
        proven = sum(b["proven_winnable_count"] for b in buckets)
        tested = sum(b["candidates_tested"] for b in buckets)
        lo, hi = wilson_interval(proven, tested)
        return 100 * proven / tested, 100 * lo, 100 * hi

    methods: list[tuple[str, str, Callable[[str], tuple[float, float, float]]]] = [
        ("Random", STONE, lambda d: rate_percent(random_eval["by_difficulty"][d])),
        ("Greedy Policy", SLATE, lambda d: rate_percent(report["by_difficulty"][d])),
        ("1-Ply Lookahead", AMBER, lambda d: rate_percent(lookahead["by_difficulty"][d])),
        ("6-Attempt Winnable", EMERALD, pooled_winnable),
    ]
    bar_width, pitch = 0.19, 0.215
    ax_b.grid(axis="y")
    for m, (_, color, getter) in enumerate(methods):
        for g, difficulty in enumerate(DIFFICULTIES):
            rate, lo, hi = getter(difficulty)
            x = g + (m - 1.5) * pitch
            if rate > 0:
                ax_b.bar(x, rate, width=bar_width, color=color, zorder=3)
                ax_b.errorbar(x, rate, yerr=[[rate - lo], [hi - rate]], color=INK, lw=1.1, capsize=3, capthick=1.1,
                              zorder=4)
                label_y = hi + 0.9
            else:
                ax_b.plot([x - bar_width / 2, x + bar_width / 2], [0, 0], color=color, lw=3, solid_capstyle="butt",
                          zorder=2)
                label_y = 1.3
            ax_b.text(x, label_y, format_percent(rate), ha="center", va="bottom", fontsize=9.3, fontweight="semibold",
                      bbox={"fc": PAPER, "ec": "none", "pad": 0.8}, zorder=2)
    ax_b.set_xticks(range(3), [DIFFICULTY_LABELS[d] for d in DIFFICULTIES], fontsize=10.5)
    ax_b.tick_params(axis="x", length=0, pad=6)
    ax_b.set_xlim(-0.5, 2.5)
    ax_b.set_ylim(0, 70)
    ax_b.yaxis.set_major_locator(MultipleLocator(10))
    ax_b.set_ylabel("Win rate or winnable seeds (%)")
    add_top_legend(ax_b, [Patch(color=c, label=name) for name, c, _ in methods], ncol=4, handlelength=1.0,
                   handleheight=1.0, columnspacing=1.5)

    add_panel_letter(ax_a, "A")
    add_panel_letter(ax_b, "B")
    return save_figure(fig, "fig2_winrate_heatmap.png")


# ---------------------------------------------------------------- Forest panels (Figures 3 and 4)


def lift_color(rate: float, baseline: float) -> str:
    return EMERALD if rate >= baseline else CRIMSON


def draw_forest(
    ax: Axes,
    rows: Sequence[tuple[str, float, float, float, str]],
    baseline: float,
    stems: bool = False,
    emphasized: frozenset[str] = frozenset(),
    header: str | None = None,
) -> None:
    """Ranked dot-and-whisker rows of (label, rate, lo, hi, annotation), all in percent.

    Open markers mean the 95% interval contains the baseline.
    """
    n = len(rows)
    ax.grid(axis="x")
    ax.axvline(baseline, color=INK, lw=1.1, ls=(0, (4, 2.5)), zorder=2)
    for i, (label, rate, lo, hi, annotation) in enumerate(rows):
        y = n - 1 - i
        color = lift_color(rate, baseline)
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color=IVORY, zorder=0, lw=0)
        if stems:
            ax.plot([baseline, rate], [y, y], color=color, lw=4.2, alpha=0.38, solid_capstyle="butt", zorder=3)
        ax.errorbar(rate, y, xerr=[[rate - lo], [hi - rate]], color=color, lw=1.5, capsize=3.2, capthick=1.5, zorder=4)
        spans_baseline = lo <= baseline <= hi
        ax.plot(rate, y, "o", ms=8, mfc=PAPER if spans_baseline else color, mec=color, mew=1.8, zorder=5)
        ax.text(0.985, y, annotation, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                fontweight="bold" if label in emphasized else "normal")
    ax.set_yticks(range(n), [row[0] for row in reversed(rows)])
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold" if tick.get_text() in emphasized else "normal")
    ax.set_ylim(-0.5, n - 0.5)
    if header is not None:
        add_column_header(ax, header, n)
    ax.tick_params(axis="y", length=0, pad=6, labelsize=9.5)
    ax.spines["left"].set_visible(False)


def add_column_header(ax: Axes, text: str, n_rows: int) -> None:
    """Name the right-hand value column in a slim band above the first row."""
    ax.set_ylim(-0.5, n_rows - 0.5 + 0.055 * n_rows)
    ax.text(0.985, n_rows - 0.5 + 0.0275 * n_rows, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=8.5, color=MUTED)


def forest_legend(ax: Axes, rows: Sequence[tuple[str, float, float, float, str]], baseline: float) -> None:
    handles = [Line2D([], [], marker="o", ls="", ms=7, mfc=EMERALD, mec=EMERALD, mew=1.6, label="Above")]
    if any(rate < baseline for _, rate, *_ in rows):
        handles.append(Line2D([], [], marker="o", ls="", ms=7, mfc=CRIMSON, mec=CRIMSON, mew=1.6, label="Below"))
    handles.append(Line2D([], [], marker="o", ls="", ms=7, mfc=PAPER, mec=STONE, mew=1.6, label="CI spans mean"))
    handles.append(Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 2.5)), label=f"Overall mean {baseline:.1f}%"))
    add_top_legend(ax, handles, ncol=4, handlelength=1.5, handletextpad=0.35, columnspacing=1.1)


def render_fig3() -> Path:
    report = load_json(RUN_DIR / "eval_report.json")
    discoveries = report["discoveries"]
    overall = rate_percent(report["overall"])[0]
    mean_4p = rate_percent(report["by_players"]["4p"])[0]

    fig = plt.figure(figsize=(16.5, 5.2))
    ax_a = add_axes_inches(fig, 1.75, 0.65, 3.45, 4.0)
    ax_b = add_axes_inches(fig, 8.0, 0.65, 3.05, 4.0)
    ax_c = add_axes_inches(fig, 12.4, 0.65, 3.85, 4.0)

    # A: investigators
    ranking = sorted(discoveries["investigator_ranking"], key=lambda r: -r["win_rate"])
    assert len(ranking) == len(INVESTIGATOR_NAMES)
    rows_a = []
    for r in ranking:
        rate, lo, hi = rate_percent(r)
        annotation = f"{format_percent(rate)} ({rate - overall:+.1f} pp)".replace("-", "−")
        rows_a.append((INVESTIGATOR_NAMES[r["investigator"]], rate, lo, hi, annotation))
    draw_forest(ax_a, rows_a, overall)
    forest_legend(ax_a, rows_a, overall)
    ax_a.set_xlim(12, 26.5)
    ax_a.set_xticks(range(12, 23, 2))
    ax_a.set_xlabel("Win rate (%)")

    # B: best and worst 4-investigator rosters
    top, bottom = discoveries["top_4p_rosters"][:5], discoveries["bottom_4p_rosters"][:5]
    gap = 0.5
    entries = [(9 + gap - i, r, EMERALD) for i, r in enumerate(top)]
    entries += [(4 - i, r, CRIMSON) for i, r in enumerate(reversed(bottom))]
    ax_b.grid(axis="x")
    ax_b.axvline(mean_4p, color=INK, lw=1.1, ls=(0, (4, 2.5)), zorder=5)
    ax_b.axhline(4.5 + gap / 2, color=STONE, lw=0.9, ls=(0, (2, 2.5)), zorder=1)
    short_order = list(ROSTER_SHORT_NAMES)
    labels = []
    for y, roster, color in entries:
        rate, lo, hi = rate_percent(roster)
        ax_b.barh(y, rate, height=0.62, color=color, zorder=3)
        ax_b.errorbar(rate, y, xerr=[[rate - lo], [hi - rate]], color=INK, lw=1.1, capsize=3, capthick=1.1, zorder=4)
        ax_b.text(0.985, y, f"{format_percent(rate)} (n={roster['games']})", transform=ax_b.get_yaxis_transform(),
                  ha="right", va="center", fontsize=9)
        members = sorted(roster["roster"], key=short_order.index)
        labels.append(" · ".join(ROSTER_SHORT_NAMES[m] for m in members))
    ax_b.set_yticks([y for y, *_ in entries], labels)
    ax_b.tick_params(axis="y", length=0, pad=6, labelsize=9)
    ax_b.set_ylim(-0.6, 9 + gap + 0.6)
    ax_b.set_xlim(0, 54)
    ax_b.set_xticks(range(0, 41, 10))
    ax_b.set_xlabel("4P win rate (%)")
    add_top_legend(
        ax_b,
        [Patch(color=EMERALD, label="Top 5"), Patch(color=CRIMSON, label="Bottom 5"),
         Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 2.5)), label=f"4P mean {mean_4p:.1f}%")],
        ncol=3, handlelength=1.4, handleheight=0.9,
    )

    # C: turn-1 opening actions
    openings = sorted((r for r in discoveries["opening_heuristics"] if r["games"] >= 20), key=lambda r: -r["win_rate"])
    total_games = report["total_games"]
    rows_c = []
    for r in openings:
        wins = round(r["win_rate"] * r["games"])  # the report stores rates only, so recover the count
        lo, hi = wilson_interval(wins, r["games"])
        rate = 100 * wins / r["games"]
        rows_c.append((ACTION_NAMES[r["first_action_type"]], rate, 100 * lo, 100 * hi,
                       f"{format_percent(rate)} ({format_percent(100 * r['games'] / total_games)})"))
    draw_forest(ax_c, rows_c, overall, emphasized=frozenset({"Give Clue", "Take Clue", "Walk"}), header="Win (share)")
    forest_legend(ax_c, rows_c, overall)
    ax_c.set_xlim(4, 38)
    ax_c.set_xticks(range(5, 30, 5))
    ax_c.set_xlabel("Win rate by Turn-1 action (%)")

    for ax, letter in ((ax_a, "A"), (ax_b, "B"), (ax_c, "C")):
        add_panel_letter(ax, letter)
    return save_figure(fig, "fig3_investigator_synergy.png")


# ---------------------------------------------------------------- Figure 4: losses, relics, phases


def render_fig4() -> Path:
    report = load_json(RUN_DIR / "eval_report.json")
    random_eval = load_json(RUN_DIR / "random_baseline_eval.json")
    pilot = load_json(PILOT_REPORT)
    overall = rate_percent(report["overall"])[0]

    fig = plt.figure(figsize=(16.8, 5.6))
    ax_a = add_axes_inches(fig, 1.3, 0.65, 3.95, 4.3)
    ax_b = add_axes_inches(fig, 7.0, 0.65, 3.6, 4.3)
    ax_c = add_axes_inches(fig, 12.0, 0.65, 4.55, 4.3)

    # A: loss-cause composition
    sources = [
        ("Random", random_eval["overall"]),
        ("Pilot (4070)", pilot["overall"]),
        ("GH200 · Expert", report["by_difficulty"]["expert"]),
        ("GH200 · Standard", report["by_difficulty"]["standard"]),
        ("GH200 · Intro", report["by_difficulty"]["introductory"]),
    ]
    known_causes = {key for key, *_ in LOSS_CAUSES}
    for i, (_, entry) in enumerate(sources):
        y = len(sources) - 1 - i
        shares = entry["loss_reason_breakdown"]
        assert set(shares) <= known_causes, f"Unmapped loss causes: {set(shares) - known_causes}"
        assert abs(sum(shares.values()) - 1.0) < 2e-3, "Loss shares must sum to 1"
        left = 0.0
        for key, _, color in LOSS_CAUSES:
            share = shares.get(key, 0.0) * 100
            ax_a.barh(y, share, left=left, height=0.66, color=color, edgecolor=PAPER, lw=1.2, zorder=3)
            if share >= 8:
                ax_a.text(left + share / 2, y, f"{share:.1f}%", ha="center", va="center", fontsize=8.7,
                          fontweight="semibold", color=readable_text_color(color), zorder=4)
            left += share
    ax_a.set_yticks(range(len(sources)), [name for name, _ in reversed(sources)])
    ax_a.tick_params(axis="y", length=0, pad=6, labelsize=9.5)
    ax_a.spines["left"].set_visible(False)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.5, len(sources) - 0.5)
    ax_a.set_xticks(range(0, 101, 20))
    ax_a.set_xlabel("Share of losses (%)")
    causes = [Patch(color=c, label=name) for _, name, c in LOSS_CAUSES]
    add_top_legend(ax_a, [causes[i] for i in (0, 3, 1, 4, 2)], ncol=3, handlelength=1.0, handleheight=1.0)

    # B: relic win rate when played
    relics = sorted(report["discoveries"]["relic_value_ranking"], key=lambda r: -r["win_rate_when_played"])
    assert len(relics) == len(RELIC_NAMES)
    rows_b = []
    for r in relics:
        rate, lo, hi = rate_percent(r, games_key="games_played")
        rows_b.append((RELIC_NAMES[r["relic"]], rate, lo, hi, f"{format_percent(rate)} (n={r['games_played']:,})"))
    draw_forest(ax_b, rows_b, overall, stems=True)
    forest_legend(ax_b, rows_b, overall)
    ax_b.set_xlim(15, 31)
    ax_b.set_xticks(range(15, 26, 2))
    ax_b.set_xlabel("Win rate when played (%)")

    # C: action mix by phase, ordered by the early-to-late change
    categories = {
        name: (key,) for key, name in ACTION_NAMES.items()
        if key in ("defeat_cultist", "walk", "play_relic", "take_bus", "defeat_shoggoth", "esotericist_move_cultist",
                   "seal_gate", "use_gate")
    }
    categories["Clue Trade"] = ("give_clue", "take_clue")
    phases = (("early", "Early (T1–5)", "#DDA04A"), ("mid", "Mid (T6–12)", EMERALD), ("late", "Late (T13+)", SLATE))
    shares_by_category = {
        name: [sum(report["phase_action_distribution"][p]["action_shares"][k] for k in keys) * 100
               for p, *_ in phases]
        for name, keys in categories.items()
    }
    ordered = sorted(shares_by_category, key=lambda name: shares_by_category[name][0] - shares_by_category[name][2])
    shifts = [shares_by_category[name][2] - shares_by_category[name][0] for name in ordered]
    ax_c.grid(axis="x")
    n = len(ordered)
    for i, name in enumerate(ordered):
        y = n - 1 - i
        if i % 2 == 0:
            ax_c.axhspan(y - 0.5, y + 0.5, color=IVORY, zorder=0, lw=0)
        for k, (share, (_, _, color)) in enumerate(zip(shares_by_category[name], phases)):
            ax_c.barh(y + (1 - k) * 0.26, share, height=0.235, color=color, zorder=3)
            ax_c.text(share + 0.35, y + (1 - k) * 0.26 - 0.01, f"{share:.1f}", ha="left", va="center", fontsize=7.3,
                      color=INK)
        ax_c.text(0.985, y, f"{shifts[i]:+.1f} pp".replace("-", "−"), transform=ax_c.get_yaxis_transform(),
                  ha="right", va="center", fontsize=9, fontweight="semibold")
    n_rising = sum(shift > 0 for shift in shifts)
    assert 0 < n_rising < n, "Expected both rising and falling categories"
    ax_c.axhline(n - 0.5 - n_rising, color=STONE, lw=0.9, ls=(0, (2, 2.5)), zorder=2)
    ax_c.set_yticks(range(n), list(reversed(ordered)))
    ax_c.tick_params(axis="y", length=0, pad=6, labelsize=9.5)
    ax_c.spines["left"].set_visible(False)
    add_column_header(ax_c, "Late − Early", n)
    ax_c.set_xlim(0, 34)
    ax_c.set_xticks(range(0, 26, 5))
    ax_c.set_xlabel("Share of actions (%)")
    add_top_legend(ax_c, [Patch(color=c, label=label) for _, label, c in phases], ncol=3, handlelength=1.0,
                   handleheight=1.0)

    for ax, letter in ((ax_a, "A"), (ax_b, "B"), (ax_c, "C")):
        add_panel_letter(ax, letter)
    return save_figure(fig, "fig4_loss_and_relics.png")


# ---------------------------------------------------------------- Figure 5: calibration and trajectories


def render_fig5() -> Path:
    report = load_json(RUN_DIR / "eval_report.json")
    calibration = report["calibration"]
    bins = calibration["reliability_bins"]
    assert len(bins) == 10 and all(b["count"] > 0 for b in bins)

    fig = plt.figure(figsize=(13.8, 5.4))
    ax_top = add_axes_inches(fig, 0.85, 1.9, 5.5, 3.2)
    ax_hist = add_axes_inches(fig, 0.85, 0.62, 5.5, 1.0, sharex=ax_top)
    ax_b = add_axes_inches(fig, 7.6, 0.62, 5.9, 4.48)

    # A: reliability diagram over the state-count histogram
    predicted = np.array([b["mean_pred"] for b in bins]) * 100
    observed = np.array([b["actual_win_rate"] for b in bins]) * 100
    counts = np.array([b["count"] for b in bins])
    ax_top.grid()
    ax_top.plot([0, 100], [0, 100], color=STONE, lw=1.3, ls=(0, (4, 2.5)), zorder=2)
    ax_top.plot(predicted, observed, color=SLATE, lw=1.8, zorder=3)
    sizes = 42 * (np.log10(counts) - 1.7) ** 1.5
    ax_top.scatter(predicted, observed, s=sizes, color=SLATE, edgecolor=PAPER, lw=1.4, zorder=4, clip_on=False)
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(0, 100)
    ax_top.yaxis.set_major_locator(MultipleLocator(20))
    ax_top.set_ylabel("Observed win rate (%)")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.text(
        0.965, 0.07,
        f"ECE = {calibration['ece']:.4f}\nBrier = {calibration['brier_score']:.4f}\nn = {calibration['samples']:,}",
        transform=ax_top.transAxes, ha="right", va="bottom", fontsize=9.5, linespacing=1.5, zorder=6,
        bbox={"boxstyle": "round,pad=0.5,rounding_size=0.25", "fc": IVORY, "ec": "#CFC5B4", "lw": 0.9},
    )
    add_top_legend(
        ax_top,
        [Line2D([], [], color=SLATE, lw=1.8, marker="o", ms=7, mec=PAPER, mew=1.0, label="GH200 policy"),
         Line2D([], [], color=STONE, lw=1.3, ls=(0, (4, 2.5)), label="Perfect calibration")],
        ncol=2, handlelength=2.3,
    )

    centers = np.array([(b["bin_low"] + b["bin_high"]) / 2 for b in bins]) * 100
    ax_hist.grid(axis="y")
    ax_hist.bar(centers, counts / 1e3, width=9.3, color=blend(SLATE, PAPER, 0.35), zorder=3)
    for x, count in zip(centers, counts):
        ax_hist.text(x, count / 1e3 + 1.2, f"{count / 1e3:.1f}k", ha="center", va="bottom", fontsize=8.2)
    ax_hist.set_ylim(0, 44)
    ax_hist.set_yticks([0, 20, 40])
    ax_hist.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}k" if v else "0"))
    ax_hist.xaxis.set_major_locator(MultipleLocator(20))
    ax_hist.set_ylabel("States")
    ax_hist.set_xlabel("Predicted win probability (%)")
    fig.align_ylabels([ax_top, ax_hist])

    # B: predicted win probability by turn for eventual wins and losses
    ax_b.grid(axis="y")
    ax_b.axhline(50, color=STONE, lw=1.2, ls=(0, (4, 2.5)), zorder=2)
    handles: list[Any] = []
    for key, name, color, marker in (("won", "Winning games", EMERALD, "o"), ("lost", "Losing games", CRIMSON, "s")):
        points = [p for p in report["turn_trajectories"][key] if p["turn"] <= 24 and p["count"] >= 25]
        turns = np.array([p["turn"] for p in points])
        p25, p50, p75 = (np.array([p[q] for p in points]) * 100 for q in ("p25", "p50", "p75"))
        ax_b.fill_between(turns, p25, p75, color=color, alpha=0.17, lw=0, zorder=3)
        for edge in (p25, p75):
            ax_b.plot(turns, edge, color=color, lw=0.7, alpha=0.5, zorder=3)
        line, = ax_b.plot(turns, p50, color=color, lw=2.6, marker=marker, ms=6, mec=PAPER, mew=1.0, zorder=5,
                          clip_on=False, label=name)
        handles.append(line)
    handles.append(Patch(color=STONE, alpha=0.3, lw=0, label="p25–p75"))
    ax_b.set_xlim(1, 24)
    ax_b.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax_b.set_ylim(0, 100)
    ax_b.yaxis.set_major_locator(MultipleLocator(20))
    ax_b.set_xlabel("Turn number")
    ax_b.set_ylabel("Predicted win probability (%)")
    add_top_legend(ax_b, handles, ncol=3, handlelength=1.9)

    add_panel_letter(ax_top, "A")
    add_panel_letter(ax_b, "B")
    return save_figure(fig, "fig5_calibration_and_trajectory.png")


# ---------------------------------------------------------------- Figure 6: architecture schematic

TOKEN_COLORS = {
    "role": SLATE,
    "loc": EMERALD,
    "town": "#86B79C",
    "old_one": PLUM,
    "relic": BRASS,
    "meta": STONE,
    "action_type": CRIMSON,
    "rel_player": "#D98A6A",
}
DENSE_COLOR = "#8FA9B5"
LATENT_COLOR = "#3F7387"
KEY_COLOR = AMBER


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
        if symbol == "+":
            arm = radius * 0.58
            for dx, dy in ((arm, 0), (0, arm)):
                self.ax.add_line(Line2D([x - dx, x + dx], [y - dy, y + dy], color=color, lw=1.7, zorder=11,
                                        solid_capstyle="butt"))
        else:
            assert symbol == "dot", f"Unknown operator {symbol}"
            self.ax.add_patch(Circle((x, y), radius * 0.27, fc=color, ec="none", zorder=11))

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


def render_fig6() -> Path:
    manifest = load_json(RUN_DIR / "web_export" / "elder_seals_policy.manifest.json")
    cfg = manifest["config"]
    d_role, d_loc, d_town = cfg["role_emb_dim"], cfg["loc_emb_dim"], cfg["town_emb_dim"]
    d_old, d_relic = cfg["old_one_emb_dim"], cfg["relic_emb_dim"]
    d_meta_total = 2 * cfg["meta_emb_dim"] + cfg["phase_emb_dim"]
    state_parts = [
        ("relic", 4 * d_relic), ("role", 4 * d_role), ("old_one", 7 * d_old), ("meta", d_meta_total),
        ("loc", 4 * d_loc), ("town", 4 * d_town),
    ]
    action_parts = [
        ("action_type", cfg["action_type_emb_dim"]), ("loc", d_loc), ("town", d_town),
        ("rel_player", cfg["rel_player_emb_dim"]), ("role", d_role), ("relic", d_relic), ("old_one", d_old),
        ("loc", d_loc),
    ]
    d_state_in = sum(width for _, width in state_parts) + cfg["state_dense_dim"]
    d_action_in = sum(width for _, width in action_parts) + cfg["action_dense_dim"]
    d_model, d_ff, d_ptr, d_value = cfg["d_model"], cfg["d_ff"], cfg["d_pointer"], cfg["d_value_hidden"]
    n_player_dense = 4 * cfg["player_block_stride"]
    n_global_dense = cfg["state_dense_dim"] - cfg["player_block_offset"] - n_player_dense
    assert (cfg["player_block_offset"], n_player_dense, n_global_dense) == (24 * 9, 4 * 22, 40)
    assert cfg["num_res_blocks"] == 4 and cfg["state_cat_dim"] == 18 and cfg["action_cat_dim"] == 7
    mono = {"family": ["Consolas", "DejaVu Sans Mono"]}

    s = Schematic(14.5, 6.0)
    y_state, y_action = 3.85, 1.0
    label_x, chip_x = 0.92, 1.15

    # Dense state: 24 x 9 board, 40 global, and 4 x 22 player blocks
    s.label(label_x, 5.42, "state_dense", 8.6, ha="right", **mono)
    s.label(label_x, 5.23, f"[{cfg['state_dense_dim']}]", 8.6, ha="right", **mono)
    s.slab(1.07, 5.12, 1.02, 0.42, [[DENSE_COLOR] * 24 for _ in range(9)], depth=0.08, texture=0.75, cell_edge=0.2)
    s.slab(2.3, 5.44, 0.96, 0.075, [[DENSE_COLOR] * 40], depth=0.06, texture=0.75, cell_edge=0.15)
    s.slab(2.3, 5.1, 0.96, 0.18, [[DENSE_COLOR] * 22 for _ in range(4)], depth=0.06, texture=0.75, cell_edge=0.2)
    s.label(1.62, 5.75, "24×9", 8)
    s.label(2.81, 5.72, f"{n_global_dense}", 8)
    s.label(3.03, 4.96, "4×22", 8)
    s.ax.add_patch(FancyBboxPatch((1.0, 4.85), 2.5, 1.02, boxstyle="round,pad=0,rounding_size=0.1",
                                  fc=blend(DENSE_COLOR, IVORY, 0.86), ec=DENSE_COLOR, lw=0.9, zorder=1))

    # Categorical chips; dashed chips are derived by the encoder rather than stored in state_cat
    chip_rows = [
        ("relic", "relic", 4, 4.42, True), ("role", "role", 4, 4.1, False), ("old_one", "old one", 7, 3.85, False),
        ("meta", "meta", 3, 3.6, False), ("loc", "loc", 4, 3.35, False), ("town", "town", 4, 3.03, True),
    ]
    chip_size, chip_pitch = 0.165, 0.2
    assert sum(count for *_, count, _, derived in chip_rows if not derived) == cfg["state_cat_dim"]
    for key, name, count, y, derived in chip_rows:
        s.label(label_x, y, f"{name} ×{count}", 8.6, ha="right")
        for i in range(count):
            s.chip(chip_x + i * chip_pitch, y, chip_size, TOKEN_COLORS[key], derived)
    row_end = chip_x + 3 * chip_pitch + chip_size / 2
    s.flow([(2.62, 5.08), (2.62, 4.42), (row_end + 0.05, 4.42)], color=BRASS, dashed=True, lw=1.1)
    s.flow([(row_end + 0.05, 3.35), (row_end + 0.24, 3.35), (row_end + 0.24, 3.03), (row_end + 0.05, 3.03)],
           color=EMERALD, dashed=True, lw=1.1, radius=0.1)
    bracket_x = 2.56
    s.ax.add_line(Line2D([bracket_x - 0.07, bracket_x, bracket_x, bracket_x - 0.07], [4.2, 4.2, 3.25, 3.25], color=INK,
                         lw=1.0, zorder=4))
    s.label(bracket_x + 0.12, y_state - 0.12, f"state_cat [{cfg['state_cat_dim']}]", 7.6, rotation=90, **mono)

    # Shared embedding table, one color band per vocabulary
    bands = ["role", "role", "loc", "loc", "loc", "town", "old_one", "old_one", "relic", "relic", "meta", "action_type",
             "rel_player"]
    emb_x, emb_w, emb_h = 3.15, 0.66, 1.15
    s.slab(emb_x, y_state - emb_h / 2, emb_w, emb_h, [[TOKEN_COLORS[b]] * 8 for b in bands], depth=0.14, texture=0.6)
    s.label(emb_x + emb_w / 2 + 0.07, y_state + emb_h / 2 + 0.28, "Shared Emb", 9.2, fontweight="bold")
    s.flow([(2.83, y_state), (emb_x - 0.02, y_state)])

    # Concatenate into h0, whose segments keep the token colors at true proportion
    concat_x = 4.48
    s.flow([(emb_x + emb_w + 0.15, y_state), (concat_x - 0.17, y_state)])
    s.flow([(3.5, 5.33), (concat_x, 5.33), (concat_x, y_state + 0.17)])
    s.operator(concat_x, y_state, "+", filled=True)
    s.label(concat_x, y_state - 0.3, "concat", 8)
    h0_x, h0_h = 4.95, 2.1
    h0_segments = [("dense", cfg["state_dense_dim"])] + state_parts
    s.slab(h0_x, y_state - h0_h / 2, 0.17, h0_h,
           [[DENSE_COLOR if k == "dense" else TOKEN_COLORS[k]] for k, _ in h0_segments], depth=0.1, texture=0.0,
           row_heights=[w for _, w in h0_segments], cell_edge=0.7)
    s.flow([(concat_x + 0.17, y_state), (h0_x - 0.02, y_state)])
    s.label(h0_x + 0.13, y_state + h0_h / 2 + 0.25, rf"$h_0$ [{d_state_in}]", 9.2)

    # Input projection and residual tower
    proj_x = 5.45
    s.flow([(h0_x + 0.24, y_state), (proj_x - 0.02, y_state)])
    s.trapezoid(proj_x, y_state, 0.42, 1.75, 1.0, SLATE)
    s.label(proj_x + 0.24, y_state - 1.05, f"{d_state_in}→{d_model}", 8.3)
    block_x0, block_w, block_pitch, block_h, block_d = 6.22, 0.24, 0.56, 1.12, 0.16
    previous_end = proj_x + 0.44
    for i in range(cfg["num_res_blocks"]):
        x = block_x0 + i * block_pitch
        s.flow([(previous_end, y_state), (x - 0.02, y_state)], lw=1.2)
        s.slab(x, y_state - block_h / 2, block_w, block_h, [[LATENT_COLOR] * 3 for _ in range(14)], depth=block_d,
               texture=0.65)
        previous_end = x + block_w + block_d + 0.02
    tower_mid = block_x0 + (3 * block_pitch + block_w + block_d) / 2
    s.label(tower_mid, y_state + block_h / 2 + 0.42, f"{cfg['num_res_blocks']}× ResMLP", 9.6, fontweight="bold")

    # Exploded residual block
    box = (6.02, 1.98, 2.62, 1.0)
    s.ax.add_patch(FancyBboxPatch((box[0], box[1]), box[2], box[3], boxstyle="round,pad=0,rounding_size=0.1",
                                  fc=blend(LATENT_COLOR, IVORY, 0.9), ec=LATENT_COLOR, lw=0.9, ls=(0, (3, 2)),
                                  zorder=2))
    last_x = block_x0 + 3 * block_pitch
    for x_from, x_to in ((last_x, box[0] + 0.06), (last_x + block_w, box[0] + box[2] - 0.06)):
        s.ax.add_line(Line2D([x_from, x_to], [y_state - block_h / 2, box[1] + box[3]], color=LATENT_COLOR, lw=0.7,
                             ls=(0, (3, 2)), alpha=0.75, zorder=1))
    y_in = 2.33
    s.flow([(6.08, y_in), (6.34, y_in)], lw=1.1)
    s.pill(6.5, y_in, 0.34, "LN", height=0.25, size=8.2)
    s.flow([(6.67, y_in), (6.83, y_in)], lw=1.1)
    s.trapezoid(6.84, y_in, 0.22, 0.26, 0.52, SLATE)
    s.label(6.95, y_in, f"{d_ff}", 7, rotation=90)
    s.flow([(7.06, y_in), (7.22, y_in)], lw=1.1)
    s.pill(7.44, y_in, 0.44, "SiLU", height=0.25, size=8.2)
    s.flow([(7.66, y_in), (7.82, y_in)], lw=1.1)
    s.trapezoid(7.83, y_in, 0.22, 0.52, 0.26, SLATE)
    s.label(7.94, y_in, f"{d_model}", 7, rotation=90)
    s.flow([(8.05, y_in), (8.2, y_in)], lw=1.1)
    s.operator(8.32, y_in, "+", radius=0.115)
    s.flow([(8.435, y_in), (8.6, y_in)], lw=1.1)
    s.flow([(6.16, y_in), (6.16, 2.83), (8.32, 2.83), (8.32, y_in + 0.125)], color=CRIMSON, radius=0.3, zorder=9)
    s.junction(6.16, y_in)

    # Latent state and its two branches
    z_x, z_h = 8.72, 1.12
    s.flow([(previous_end, y_state), (z_x - 0.02, y_state)])
    s.slab(z_x, y_state - z_h / 2, 0.15, z_h, [[LATENT_COLOR]] * 14, depth=0.1, texture=0.65)
    s.label(z_x + 0.12, y_state + z_h / 2 + 0.25, rf"$z$ [{d_model}]", 9.2)
    fork_x, y_policy, y_value = 9.24, 4.95, 2.75
    s.flow([(z_x + 0.27, y_state), (fork_x, y_state)], head=False)
    s.junction(fork_x, y_state)

    # Action stream: K legal actions as rows
    k_rows = 6
    cat_tokens = ["action_type", "loc", "town", "rel_player", "relic", "old_one", "loc"]
    assert len(cat_tokens) == cfg["action_cat_dim"]
    s.label(label_x, 1.66, "action_cat", 8.6, ha="right", **mono)
    s.label(label_x, 1.47, f"[K, {cfg['action_cat_dim']}]", 8.6, ha="right", **mono)
    s.slab(1.07, 1.27, 0.77, 0.6, [[TOKEN_COLORS[t] for t in cat_tokens] for _ in range(k_rows)], depth=0.09,
           texture=0.35, cell_edge=0.5)
    s.label(label_x, 0.56, "action_dense", 8.6, ha="right", **mono)
    s.label(label_x, 0.37, f"[K, {cfg['action_dense_dim']}]", 8.6, ha="right", **mono)
    s.slab(1.07, 0.17, 1.08, 0.6, [[DENSE_COLOR] * cfg["action_dense_dim"] for _ in range(k_rows)], depth=0.09,
           texture=0.75, cell_edge=0.3)
    tied_h = 0.6
    s.slab(emb_x, 1.27, emb_w, tied_h, [[blend(TOKEN_COLORS[b], PAPER, 0.25)] * 8 for b in bands[::2]], depth=0.1,
           texture=0.6)
    s.flow([(1.97, 1.57), (emb_x - 0.02, 1.57)])
    s.flow([(emb_x + emb_w / 2, y_state - emb_h / 2 - 0.02), (emb_x + emb_w / 2, 1.27 + tied_h + 0.12)], color=PLUM,
           dashed=True, lw=1.5)
    s.pill(emb_x + emb_w / 2, 2.6, 1.08, "shared weights", size=8.3, edge=PLUM)
    s.flow([(emb_x + emb_w + 0.12, 1.57), (concat_x, 1.57), (concat_x, y_action + 0.17)])
    s.flow([(2.28, 0.47), (concat_x, 0.47), (concat_x, y_action - 0.17)])
    s.operator(concat_x, y_action, "+", filled=True)
    s.label(concat_x - 0.22, y_action, "concat", 8, ha="right")
    act_x, act_w = 4.95, 0.95
    act_segments = [(TOKEN_COLORS[k], w) for k, w in action_parts] + [(DENSE_COLOR, cfg["action_dense_dim"])]
    s.flow([(concat_x + 0.17, y_action), (act_x - 0.02, y_action)])
    s.slab(act_x, y_action - 0.3, act_w, 0.6, [[c for c, _ in act_segments] for _ in range(k_rows)], depth=0.1,
           texture=0.3, col_widths=[w for _, w in act_segments], cell_edge=0.5)
    s.label(act_x + act_w / 2, y_action - 0.5, f"[K, {d_action_in}]", 8.8)
    mlp_x = 6.35
    s.flow([(act_x + act_w + 0.12, y_action), (mlp_x - 0.02, y_action)])
    s.trapezoid(mlp_x, y_action, 0.34, 0.5, 0.82, AMBER)
    s.trapezoid(mlp_x + 0.4, y_action, 0.34, 0.82, 0.4, AMBER)
    s.label(mlp_x + 0.37, y_action + 0.57, "MLP", 9.2, fontweight="bold")
    s.label(mlp_x + 0.37, y_action - 0.56, f"{d_action_in}→{d_model}→{d_ptr}", 8.3)
    key_x, key_w = 7.5, 0.85
    s.flow([(mlp_x + 0.76, y_action), (key_x - 0.02, y_action)])
    s.slab(key_x, y_action - 0.3, key_w, 0.6, [[KEY_COLOR] * 12 for _ in range(k_rows)], depth=0.1, texture=0.7)
    s.label(key_x + key_w / 2, y_action - 0.5, rf"$A$ [K, {d_ptr}]", 9.2)

    # Policy head: pointer query against action keys
    query_x, q_x, dot_x = 9.6, 10.25, 10.95
    s.flow([(fork_x, y_state), (fork_x, y_policy), (query_x - 0.02, y_policy)])
    s.trapezoid(query_x, y_policy, 0.32, 0.9, 0.5, SLATE)
    s.label(query_x + 0.16, y_policy - 0.6, f"{d_model}→{d_ptr}", 8.3)
    s.flow([(query_x + 0.33, y_policy), (q_x - 0.02, y_policy)])
    s.slab(q_x, y_policy - 0.33, 0.14, 0.66, [[LATENT_COLOR]] * 8, depth=0.09, texture=0.65)
    s.label(q_x + 0.11, y_policy + 0.6, rf"$q$ [{d_ptr}]", 9.2)
    s.flow([(q_x + 0.25, y_policy), (dot_x - 0.17, y_policy)])
    hop = 0.1
    s.flow([(key_x + key_w + 0.12, y_action), (dot_x, y_action), (dot_x, y_value - hop)], color=AMBER, lw=1.6,
           head=False)
    s.ax.add_patch(FancyArrowPatch(
        path=MplPath([(dot_x, y_value - hop), (dot_x + 0.14, y_value - hop), (dot_x + 0.14, y_value + hop),
                      (dot_x, y_value + hop)], [MplPath.MOVETO] + [MplPath.CURVE4] * 3),
        arrowstyle="-", lw=1.6, color=AMBER, zorder=4, fill=False,
    ))
    s.flow([(dot_x, y_value + hop), (dot_x, y_policy - 0.17)], color=AMBER, lw=1.6)
    s.operator(dot_x, y_policy, "dot")
    s.label(dot_x + 0.12, y_policy + 0.38, rf"$q \cdot A^{{\!\top}} / \sqrt{{{d_ptr}}}$", 10)
    s.flow([(dot_x + 0.17, y_policy), (11.38, y_policy)])
    s.pill(12.1, y_policy, 1.42, "mask −1e9 → softmax", size=8.4)
    pi_x, pi_h = 13.12, 0.96
    s.flow([(12.81, y_policy), (pi_x - 0.02, y_policy)])
    probabilities = np.array([0.1, 0.62, 0.0, 0.2, 0.0, 0.08])  # illustrative; zeros are masked slots
    assert len(probabilities) == k_rows and abs(probabilities.sum() - 1) < 1e-9
    s.slab(pi_x, y_policy - pi_h / 2, 0.17, pi_h,
           [[blend(CRIMSON, PAPER, 0.72 * (1 - p / 0.62))] if p > 0 else ["#E6E0D5"] for p in probabilities], depth=0.1,
           texture=0.0, cell_edge=0.8)
    row_h = pi_h / k_rows
    for i, p in enumerate(probabilities):
        y = y_policy + pi_h / 2 - (i + 0.5) * row_h
        if p > 0:
            s.ax.add_patch(Rectangle((pi_x + 0.34, y - 0.045), 0.75 * p, 0.09, fc=CRIMSON, ec="none", zorder=5))
        else:
            s.label(pi_x + 0.085, y, "×", 7.5, color=MUTED)
    s.ax.add_line(Line2D([pi_x + 0.34] * 2, [y_policy - pi_h / 2, y_policy + pi_h / 2], color=INK, lw=0.8, zorder=6))
    s.label(pi_x + 0.3, y_policy + pi_h / 2 + 0.3, r"$\pi(a\,|\,s)$ [K]", 10)

    # Value head: expected return and calibrated win probability
    value_x = 11.42
    s.flow([(fork_x, y_state), (fork_x, y_value), (value_x - 0.02, y_value)])
    s.trapezoid(value_x, y_value, 0.32, 0.9, 0.5, EMERALD)
    s.label(value_x + 0.16, y_value - 0.6, f"{d_model}→{d_value}", 8.3)
    s.label(value_x + 0.16, y_value + 0.6, "Value MLP", 9.2, fontweight="bold")
    split_x = 12.1
    s.flow([(value_x + 0.33, y_value), (split_x, y_value)], head=False)
    s.junction(split_x, y_value)
    y_return, y_win = y_value + 0.42, y_value - 0.42
    s.flow([(split_x, y_value), (split_x, y_return), (pi_x - 0.02, y_return)])
    s.flow([(split_x, y_value), (split_x, y_win), (12.36, y_win)])
    s.pill(12.6, y_win, 0.46, r"$\sigma(w)$", size=9)
    s.flow([(12.83, y_win), (pi_x - 0.02, y_win)])
    for y, text in ((y_return, r"$V(s)$"), (y_win, r"$P(\mathrm{win}\,|\,s)$")):
        s.slab(pi_x, y - 0.085, 0.17, 0.17, [[EMERALD]], depth=0.08, texture=0.0)
        s.label(pi_x + 0.36, y + 0.02, text, 10, ha="left")

    size_mb = manifest["binary_bytes"] / 2**20
    params = f"{manifest['total_params'] / 1e6:.2f}M params"
    s.pill(12.75, 0.72, 3.0, f"{params} · {size_mb:.2f} MB FP16 · {BROWSER_LATENCY_LABEL}", height=0.34, size=9,
           edge=BRASS)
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
