"""
Figures of the article (article.tex), drawn with matplotlib in the style of the pages of visualisations/résultats
(same palette, same colours of the models and of the phrases, direct labels rather than boxed legends), one PDF each in
articles/article2_groove/figures/:
  - song.pdf: the outputs of the readout along one test song of marron1, above its phrases and its spectrogram
    (visualisations/résultats/readout_le_long_du_chant/<SONG>.js, written by visualisations/outils/make_readout_chant.py);
  - canaries.pdf: the test accuracy of each model on the ten canaries, the gain of the audio with its interval from the
    test songs, and the gain with whole days in test (data/canaries.csv and data/splits.csv);
  - anticipation.pdf: the accuracy against the time before the end of the phrase, and the inputs compared at its end
    (data/anticipation.csv);
  - context.pdf: the dependence of the mean spectrum of a phrase on the phrases before and after it (data/context.csv);
  - branch_points.pdf: what each acoustic family adds to the annotations at the branch points (data/branch_points.csv);
  - errors.pdf: the kinds of errors of the audio network on marron1 (values of readout_le_long_du_chant.html);
  - states.pdf: the states during the phrase PHRASE of marron1 by next phrase, on the principal components of the phrase
    and in the subspace of the readout, and the first component of the readout scores against the time before the end
    (outputs/next_phrase/audio/analysis/<STATES>_phrase_<PHRASE>_day_gain_band_floor_pca_paths.csv, written by
    canopy.studies.next_phrase.analysis.phrase_states);
  - split.pdf: the targets and the transitions of the train and test songs of marron1 (data/targets.dat and
    data/transitions_*.dat, written by transition_matrices.py).
The tables of data/ are written by article_data.py and transition_matrices.py.
Usage (from the root of the repository): CANOPY_WITH_CALLS=1 python articles/article2_groove/figures.py
"""
import base64
import io
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from canopy.common import phrase_colors

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
FIGURES = Path(__file__).resolve().parent / "figures"
PAGES = ROOT / "visualisations" / "résultats"
SONG = 4  # (the test song shown: 17 prediction points, 3 errors)
STATES, PHRASE = "next_phrase_calls_leak_random_ei_500", "N"  # (the network of the error analysis, and the phrase shown)
WIDTH = 6.45  # (width of the text of the article, in inches)

# the palette of the pages (the light theme), the colours of the models (comparaison_canaris.html) and of the phrases
INK, INK2, MUTED, GRID, LINE, GAIN, GOOD, BAD = "#0b0b0b", "#52514e", "#898781", "#ecebe5", "#dcdad2", "#008300", "#0ca30c", "#d03b3b"
AUDIO, SYLLABLES, DURATIONS, LABELS, NGRAM = "#2E9E5B", "#D2552A", "#C98A12", "#E0B21B", "#5B5BC8"
WHOLE, CURRENT, SHUFFLED, PST = "#2F5D8A", "#6BAED6", "#999999", "#8E44AD"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{k}" for k in range(1, 7))]
CANARY_COLOURS = {"marron1": "#2E9E5B", "llb3": "#D2552A", "llb11": "#5B5BC8", "llb16": "#C98A12"}
SHORT = {"marron1": "marron1", "llb3": "llb3", "llb11": "llb11", "llb16": "llb16", **{f"markowitz{k}": f"mk{k}" for k in range(1, 7)}}
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 7.5, "pdf.fonttype": 42,
    "axes.edgecolor": LINE, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3, "text.color": INK, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150})
colours = {**phrase_colors(), "end": "#000000"}
FIGURES.mkdir(exist_ok=True)


def letter(ax, text, title="", x=0.0, y=1.04):
    """Bold letter of a panel above its top left corner, with its title."""
    ax.text(x, y, text, transform=ax.transAxes, weight="bold", size=9, va="bottom", ha="left")
    ax.text(x, y, "      " + title, transform=ax.transAxes, size=8, color=INK2, va="bottom", ha="left")


def chip(ax, x, y, label, colour, size=6, **kwargs):
    """Label of a phrase in white on a rounded box of its colour, as the chips of the pages."""
    return ax.text(x, y, label, color="white", size=size, weight="bold", ha="center", va="center",
                   bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.6", fc=colour, ec="none"), **kwargs)


# ---- song.pdf: the outputs of the readout along one test song, above its phrases and its spectrogram
text = (PAGES / "readout_le_long_du_chant" / f"{SONG}.js").read_text()
song = json.loads(text[text.index("{"):text.rindex("}") + 1])
times = np.arange(len(next(iter(song["outputs"].values())))) * song["frame"]
fig, (top, band, bottom) = plt.subplots(3, 1, figsize=(WIDTH, 3.9), sharex=True, gridspec_kw=dict(height_ratios=[2.6, 0.24, 1.5], hspace=0.06))
# (one curve per class, in the colour of its phrase; the end of the song in black)
for label, output in song["outputs"].items():
    top.plot(times, output, color=colours.get(label, MUTED), lw=1.2 if label == "END" else 0.6, alpha=0.95, zorder=3 if label == "END" else 2)
low, high = song["range"]
top.set_ylim(low, high + 0.38 * (high - low))
top.axhline(0, color=LINE, lw=0.6, zorder=1)
# (each prediction point: the class of the highest output, boxed in green when it is the true next phrase, in red
# otherwise with the true phrase under it)
previous, raised = -1.0, False
for point in song["points"]:
    right = point["predicted"] == point["true"]
    raised, previous = (not raised) and point["t"] - previous < 0.45, point["t"]  # (a label too close to the one before it goes up)
    for ax in (top, bottom):
        ax.axvline(point["t"], color=INK2 if ax is top else "white", lw=0.5, ls=(0, (1, 2)), alpha=0.8, zorder=1)
    top.text(point["t"], high + (0.29 if raised else 0.19) * (high - low), point["predicted"].replace("END", "end"), size=6, ha="center", va="center", color=GOOD if right else BAD,
             bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.5", fc="white", ec=GOOD if right else BAD, lw=0.7), zorder=5)
    if not right:
        top.text(point["t"], high + 0.075 * (high - low), "sang " + point["true"].replace("END", "end"), size=5.5, ha="center", va="center", color=INK2, zorder=5)
top.set_ylabel("readout output")
top.spines["bottom"].set_visible(False)
top.yaxis.grid(True)
top.set_axisbelow(True)
# (the annotated phrases)
for start, end, label in song["phrases"]:
    band.add_patch(Rectangle((start, 0), end - start, 1, fc=colours.get(label, MUTED), ec="white", lw=0.4))
    if end - start > 0.2:
        band.text((start + end) / 2, 0.47, label, color="white", size=6 if end - start > 0.4 else 4.5, weight="bold", ha="center", va="center")
band.set_ylim(0, 1)
band.axis("off")
image = Image.open(io.BytesIO(base64.b64decode(song["spectrogram"].split(",")[1])))
bottom.imshow(image, extent=[0, song["duration"], 0, song["image_hz"] / 1000], aspect="auto", interpolation="bilinear")
bottom.set_ylim(0, 10)
bottom.set_yticks([2, 4, 6, 8])
bottom.set_ylabel("frequency (kHz)")
bottom.set_xlabel("time (s)")
bottom.set_xlim(0, song["phrases"][-1][1] + 0.6)
for side in ("left", "bottom"):
    bottom.spines[side].set_visible(False)
fig.align_ylabels([top, bottom])
fig.savefig(FIGURES / "song.pdf", dpi=300)
plt.close(fig)

# ---- canaries.pdf: the accuracy of each model on each canary, the gain of the audio with its interval, and the gain
# with the test days unseen in training
canaries = pd.read_csv(DATA / "canaries.csv")
splits = pd.read_csv(DATA / "splits.csv") if (DATA / "splits.csv").exists() else pd.DataFrame()
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(WIDTH, 3.0), gridspec_kw=dict(width_ratios=[1.6, 0.9, 0.9], wspace=0.12))
models = [("ngram", "n-gram", NGRAM, "D", 14), ("pst", "PST", PST, "v", 16), ("labels", "labels", LABELS, "o", 14),
          ("durations", "labels + durations", DURATIONS, "o", 14), ("syllables", "syllables", SYLLABLES, "o", 14), ("audio", "audio", AUDIO, "o", 30)]
for row in canaries.itertuples():
    for ax in (left, middle, right):
        if row.x % 2 == 0:
            ax.axhspan(row.x - 0.5, row.x + 0.5, color="#f6f5f1", zorder=0)
    left.plot([row.best_other, row.audio], [row.x, row.x], color=GAIN, lw=3, alpha=0.4, solid_capstyle="round", zorder=1)
for key, name, colour, marker, size in models:
    left.scatter(canaries[key], canaries.x, s=size, marker=marker, color=colour, edgecolor="white", linewidth=0.5, zorder=3, label=name)
left.set_yticks(canaries.x, [SHORT[c] for c in canaries.canary])
left.set_ylim(len(canaries) - 0.5, -0.5)
left.set_xlim(50, 90)
left.set_xlabel("accuracy on the test songs (%)")
left.xaxis.grid(True)
left.set_axisbelow(True)
left.spines["left"].set_visible(False)
left.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=6.2, handletextpad=0.1, columnspacing=0.8, borderpad=0)
letter(left, "A", y=1.01)
# (B: the gain over the best model of the annotations; with the corrected boundaries and the interval of the test songs where
# the predictions are available, on all the points and on the transitions only)
for row in canaries.itertuples():
    middle.scatter(row.gain, row.x, s=22, color=GAIN, edgecolor="white", linewidth=0.5, zorder=3)
    if pd.notna(getattr(row, "corrected_gain", np.nan)):
        middle.plot([row.corrected_low, row.corrected_high], [row.x - 0.18, row.x - 0.18], color=AUDIO, lw=1.2, zorder=2)
        middle.scatter(row.corrected_gain, row.x - 0.18, s=12, color=AUDIO, zorder=3)
        middle.plot([row.corrected_low_internal, row.corrected_high_internal], [row.x + 0.18, row.x + 0.18], color=INK2, lw=1.2, zorder=2)
        middle.scatter(row.corrected_gain_internal, row.x + 0.18, s=12, color=INK2, marker="s", zorder=3)
middle.axvline(0, color=LINE, lw=0.8)
middle.set_ylim(len(canaries) - 0.5, -0.5)
middle.set_yticks([])
middle.set_xlim(-0.5, 12)
middle.set_xlabel("gain of the audio (points)")
middle.xaxis.grid(True)
middle.set_axisbelow(True)
middle.spines["left"].set_visible(False)
middle.scatter([], [], s=22, color=GAIN, label="10 seeds, annotated ends")
middle.plot([], [], color=AUDIO, lw=1.2, marker="o", ms=3, label="corrected ends, 95 % CI")
middle.plot([], [], color=INK2, lw=1.2, marker="s", ms=3, label="transitions only, 95 % CI")
middle.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), fontsize=6, borderpad=0, handletextpad=0.3, labelspacing=0.3)
letter(middle, "B", y=1.01)
# (C: the gain over the order-2 model of the labels with the songs, whole days or the last days in test)
styles = {"songs at random": (WHOLE, "o"), "days at random": (AUDIO, "D"), "last days": (SYLLABLES, "s")}
if len(splits):
    for (canary, split), group in splits.groupby(["canary", "split"]):
        x = int(canaries.set_index("canary").loc[canary, "x"])
        shift = {"songs at random": -0.22, "days at random": 0.0, "last days": 0.22}[split]
        colour, marker = styles[split]
        right.scatter(group.gain, np.full(len(group), x + shift), s=8, color=colour, marker=marker, alpha=0.5, linewidth=0, zorder=2)
        right.scatter(group.gain.mean(), x + shift, s=22, color=colour, marker=marker, edgecolor="white", linewidth=0.5, zorder=3)
    for split, (colour, marker) in styles.items():
        right.scatter([], [], s=22, color=colour, marker=marker, label=f"test: {split}")
right.axvline(0, color=LINE, lw=0.8)
right.set_ylim(len(canaries) - 0.5, -0.5)
right.set_yticks([])
right.set_xlim(-0.5, 18)
right.set_xlabel("gain over order 2 (points)")
right.xaxis.grid(True)
right.set_axisbelow(True)
right.spines["left"].set_visible(False)
right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), fontsize=6, borderpad=0, handletextpad=0.1, labelspacing=0.3)
letter(right, "C", y=1.01)
fig.savefig(FIGURES / "canaries.pdf")
plt.close(fig)

# ---- anticipation.pdf: the accuracy against the time before the end of the phrase, and the inputs at the end
anticipation = pd.read_csv(DATA / "anticipation.csv")
per = anticipation[anticipation.decoder == "per horizon"]
fig = plt.figure(figsize=(WIDTH, 4.6))
grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.62, wspace=0.32)
axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
HORIZON_TICKS = [0.5, 0.2, 0.1, 0.05, 0.025, 0.0]  # (equally spaced, from the earliest to the end of the phrase)
position = {h: k for k, h in enumerate(HORIZON_TICKS)}


def horizon_axis(ax):
    ax.set_xticks(range(len(HORIZON_TICKS)), [f"{1000 * h:g}" for h in HORIZON_TICKS])
    ax.set_xlim(-0.3, len(HORIZON_TICKS) - 0.7)
    ax.set_xlabel("time before the end of the phrase (ms)")


ax = axes[0]  # (A)
shown = [("whole song", "audio, whole song", AUDIO, "-"), ("phrase only", "audio, phrase alone", CURRENT, "-"),
         ("annotations + whole song", "annotations + audio", WHOLE, "--"), ("annotations", "annotations", LABELS, "-")]
marron1 = per[per.canary == "marron1"]
for condition, name, colour, style in shown:
    curve = marron1[marron1.condition == condition].sort_values("horizon")
    ax.plot([position[h] for h in curve.horizon], curve.accuracy_common, color=colour, ls=style, lw=1.4, marker="o", ms=3, mec="white", mew=0.5, label=name)
final = anticipation[(anticipation.canary == "marron1") & (anticipation.decoder == "final") & (anticipation.condition == "whole song")].sort_values("horizon")
end = marron1[(marron1.condition == "whole song") & (marron1.horizon == 0)].accuracy_common.iloc[0]
ax.plot([position[0.0]] + [position[h] for h in final.horizon], np.r_[end, final.accuracy_common], color=AUDIO, lw=0.9, ls=":", label="audio, readout of the end")
horizon_axis(ax)
ax.set_ylim(60, 90)
ax.set_ylabel("accuracy, phrases > 550 ms (%)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=5.6, borderpad=0, handlelength=1.6, labelspacing=0.3)
letter(ax, "A", "marron1")
ax = axes[1]
for canary, group in per.groupby("canary", sort=False):
    pivot = group.pivot_table(index="horizon", values="accuracy_common", columns="condition")
    gain = pivot["whole song"] - pivot["annotations"]
    ax.plot([position[h] for h in gain.index], gain.values, color=CANARY_COLOURS.get(canary, MUTED), lw=1.3, marker="o", ms=3, mec="white", mew=0.5)
    ax.text(position[0.0] + 0.15, gain.loc[0.0], SHORT[canary], color=CANARY_COLOURS.get(canary, MUTED), size=6, va="center", ha="left")
ax.axhline(0, color=LINE, lw=0.8)
horizon_axis(ax)
ax.set_xlim(-0.3, len(HORIZON_TICKS) - 0.3)
ax.set_ylabel("audio minus annotations (points)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
letter(ax, "B", "gain of the audio")
ax = axes[2]
conditions = [("annotations + mean mfcc", "annotations + mean MFCC"), ("annotations, whole phrase", "annotations + whole duration"),
              ("mean mfcc", "mean MFCC alone"), ("first 0.15 s", "first 150 ms alone"), ("last 0.15 s", "last 150 ms alone"),
              ("phrase only", "whole phrase alone"), ("whole song", "whole song"), ("annotations + whole song", "annotations + whole song")]
at_end = per[per.horizon == 0]
reference = at_end[at_end.condition == "annotations"].set_index("canary").accuracy_common
for k, (condition, name) in enumerate(conditions):
    values = at_end[at_end.condition == condition]
    for j, (canary, value) in enumerate(zip(values.canary, values.accuracy_common)):
        ax.scatter(value - reference[canary], k + (j - 1.5) * 0.12, s=14, color=CANARY_COLOURS.get(canary, MUTED), zorder=3, linewidth=0)
ax.axvline(0, color=LABELS, lw=1)
ax.text(0.2, -0.75, "annotations at the same moment", color=LABELS, size=6, va="bottom")
ax.set_yticks(range(len(conditions)), [name for _, name in conditions], fontsize=6)
ax.set_ylim(len(conditions) - 0.5, -0.9)
ax.set_xlabel("accuracy at the end of the phrase, minus that of the annotations (points)")
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
for canary, colour in CANARY_COLOURS.items():
    if canary in set(at_end.canary):
        ax.scatter([], [], s=14, color=colour, label=SHORT[canary])
ax.legend(loc="lower left", fontsize=6, ncol=4, borderpad=0, handletextpad=0.1, columnspacing=0.8)
letter(ax, "C", "inputs compared at the end of the phrase", y=1.02)
fig.savefig(FIGURES / "anticipation.pdf")
plt.close(fig)

# ---- errors.pdf: the kinds of errors of the audio network on marron1
# (readout_le_long_du_chant.html: isolated errors, then errors after an error)
fig = plt.figure(figsize=(WIDTH, 2.3))
grid = fig.add_gridspec(2, 1, hspace=0.25)
kinds = [("A", "286 isolated errors predict", [(72.7, "the most frequent successor of the last phrase", NGRAM, 0.85), (22.7, "another successor", NGRAM, 0.45), (4.5, "never seen", SYLLABLES, 0.8)]),
         ("B", "58 errors after an error", [(24.1, "repeat the error", SYLLABLES, 0.85), (12.1, "follow it", SYLLABLES, 0.45), (53.4, "follow only the phrase heard", NGRAM, 0.45), (10.3, "neither", MUTED, 0.5)])]
for k, (name, title, parts) in enumerate(kinds):
    ax, start = fig.add_subplot(grid[k, 0]), 0
    for share, label, colour, alpha in parts:
        ax.add_patch(FancyBboxPatch((start + 0.3, 0.0), share - 0.6, 1, boxstyle="round,pad=0,rounding_size=0.8", fc=colour, alpha=alpha, ec="none", mutation_aspect=0.12))
        # (the share in its part and the label under it; for a narrow part, both one line lower, aligned on the right end of the bar)
        if share > 9:
            ax.text(start + share / 2, 0.5, f"{int(share + 0.5)} %", color="white", size=7.5, weight="bold", ha="center", va="center")
        ax.text(start + share / 2 if share > 9 else 100, -0.22 if share > 9 else -0.62, label if share > 9 else f"{label}, {int(share + 0.5)} %", color=INK2, size=6.5,
                ha="center" if share > 9 else "right", va="top")
        start += share
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.15, 1.05)
    ax.axis("off")
    letter(ax, name, title, y=0.98)
fig.savefig(FIGURES / "errors.pdf")
plt.close(fig)

# ---- states.pdf: the states during one phrase by next phrase, and the readout score against the time before the end
paths = pd.read_csv(ROOT / "outputs" / "next_phrase" / "audio" / "analysis" / f"{STATES}_phrase_{PHRASE}_day_gain_band_floor_pca_paths.csv")
paths = paths[~paths.warm_up.astype(bool) & (paths.time >= 0)].assign(next=lambda p: p.next.astype(str))
explained = pd.read_csv(ROOT / "outputs" / "next_phrase" / "audio" / "analysis" / f"{STATES}_phrase_{PHRASE}_day_gain_band_floor_pca.csv")
followers = [g for g in paths.drop_duplicates("occurrence").next.value_counts().index if g != "END"][:2]  # (the two next phrases compared)
paths = paths[paths.next.isin(followers)]
ends = paths[paths.to_end == 0]
rng = np.random.default_rng(0)
drawn = {g: rng.choice(paths[paths.next == g].occurrence.unique(), 8, replace=False) for g in followers}
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.25), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=0.34))
spaces = [("A", "state space", "pc", "explained", "PC"), ("B", "readout subspace", "wout", "explained_wout", "readout PC")]
for ax, (name, title, space, column, axis_name) in zip(axes, spaces):
    for g in followers:
        for occurrence in drawn[g]:
            path = paths[paths.occurrence == occurrence]
            ax.plot(path[space + "1"], path[space + "2"], color=colours[g], lw=0.45, alpha=0.4, zorder=2)
        ax.scatter(ends[ends.next == g][space + "1"], ends[ends.next == g][space + "2"], s=5, marker="D", color=colours[g], alpha=0.55, linewidth=0, zorder=3)
    ax.set_xlabel(f"{axis_name} 1 ({100 * explained[column][0]:.0f} %)")
    ax.set_ylabel(f"{axis_name} 2 ({100 * explained[column][1]:.0f} %)", labelpad=1)
    # (the axes cut at the 1st and 99th percentiles of the states drawn, a few transients left out)
    for k, set_limits in ((1, ax.set_xlim), (2, ax.set_ylim)):
        low, high = np.percentile(paths[f"{space}{k}"], [0.5, 99.5])
        set_limits(low - 0.05 * (high - low), high + 0.05 * (high - low))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    letter(ax, name, title)
# (the first component of the readout scores, frame by frame over the last second: median and quartiles of each next phrase)
ax = axes[2]
step = paths.groupby("occurrence").time.diff().median()
last = paths[paths.to_end >= -0.8 - step / 2].assign(frame=lambda p: (p.to_end / step).round().astype(int))
for g in followers:
    for occurrence in drawn[g]:
        path = last[last.occurrence == occurrence]
        ax.plot(path.to_end, path.wout1, color=colours[g], lw=0.4, alpha=0.3, zorder=1)
    quartiles = last[last.next == g].groupby("frame").wout1.quantile([0.25, 0.5, 0.75]).unstack()
    ax.fill_between(quartiles.index * step, quartiles[0.25], quartiles[0.75], color=colours[g], alpha=0.25, linewidth=0, zorder=2)
    ax.plot(quartiles.index * step, quartiles[0.5], color=colours[g], lw=1.6, zorder=3)
    chip(ax, 0.045, quartiles[0.5].iloc[-1], f"{PHRASE} → {g}", colours[g], size=6).set_ha("left")
ax.set_xlim(-0.8, 0.0)
ax.set_xticks([-0.8, -0.6, -0.4, -0.2, 0])
ax.set_xlabel(f"time before the end of {PHRASE} (s)")
ax.set_ylabel("readout PC 1", labelpad=1)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
letter(ax, "C", "first readout axis in time")
fig.savefig(FIGURES / "states.pdf")
plt.close(fig)

# ---- context.pdf: the dependence of the mean spectrum of a phrase on the phrases before and after it, each canary
context = pd.read_csv(DATA / "context.csv")
sound = context[(context.source == "sound") & (context.order == 1)]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.3, 1, 1], wspace=0.35))
ax = axes[0]
present = [c for c in CANARIES if c in set(sound.canary)]
for k, canary in enumerate(present):
    for shift, direction, marker in ((-0.15, "past", "s"), (0.15, "future given past", "D")):
        row = sound[(sound.canary == canary) & (sound.direction == direction)].iloc[0]
        ax.plot([k + shift, k + shift], [5, row.permutation], color=LINE, lw=2.5, solid_capstyle="round", zorder=1)
        ax.scatter(k + shift, row.permutation, s=18, marker=marker, color=AUDIO if direction == "past" else WHOLE, edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(k + shift, row.permutation_day, s=18, marker=marker, facecolor="white", edgecolor=AUDIO if direction == "past" else WHOLE, linewidth=0.9, zorder=3)
ax.axhline(5, color=BAD, lw=0.8, ls=(0, (3, 2)))
ax.text(len(present) - 0.5, 6, "chance", color=BAD, size=6, ha="right", va="bottom")
ax.set_xticks(range(len(present)), [SHORT[c] for c in present])
ax.set_xlim(-0.6, len(present) - 0.4)
ax.set_ylim(0, 92)
ax.set_ylabel("MFCC tests with $p < 0.05$ (%)")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.scatter([], [], s=18, marker="s", color=AUDIO, label="previous phrase")
ax.scatter([], [], s=18, marker="D", color=WHOLE, label="next phrase, previous fixed")
ax.scatter([], [], s=18, marker="o", facecolor="white", edgecolor=INK2, label="permuted within days")
ax.legend(loc="upper right", fontsize=5.8, borderpad=0, handletextpad=0.1, labelspacing=0.3)
letter(ax, "A", "permutation between songs")
for ax, column, label, name in ((axes[1], "omega2", "median $\\omega^2$ of the MFCC", "B"), (axes[2], "decoding", "decoding above chance (points)", "C")):
    for k, canary in enumerate(present):
        for shift, direction, marker in ((-0.15, "past", "s"), (0.15, "future given past", "D")):
            row = sound[(sound.canary == canary) & (sound.direction == direction)].iloc[0]
            ax.scatter(k + shift, row[column], s=18, marker=marker, color=AUDIO if direction == "past" else WHOLE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.axhline(0, color=LINE, lw=0.8)
    ax.set_xticks(range(len(present)), [SHORT[c] for c in present], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(present) - 0.4)
    ax.set_ylabel(label)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    letter(ax, name, "effect size" if name == "B" else "context decoded from the MFCC")
fig.savefig(FIGURES / "context.pdf")
plt.close(fig)

# ---- branch_points.pdf: what each acoustic family adds to the annotations at the branch points
if (DATA / "branch_points.csv").exists():
    branch = pd.read_csv(DATA / "branch_points.csv")
    families = ["last frames", "first frames", "mean spectrum", "intensity", "spectral change", "rhythm", "all acoustics"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    groups = [(c, f) for c in CANARIES for f in ("raw MFCC", "corrected MFCC") if ((branch.canary == c) & (branch.features == f)).any()]
    for ax, reference, name in ((axes[0], "annotations", "A"), (axes[1], "annotations + day", "B")):
        for g, (canary, features) in enumerate(groups):
            rows = branch[(branch.canary == canary) & (branch.features == features) & (branch.reference == reference)]
            shift = (g - (len(groups) - 1) / 2) * 0.12
            for k, family in enumerate(families):
                row = rows[rows.family == family]
                if row.empty:
                    continue
                row = row.iloc[0]
                colour = CANARY_COLOURS.get(canary, MUTED)
                ax.plot([100 * row.low, 100 * row.high], [k + shift, k + shift], color=colour, lw=1, alpha=0.8)
                ax.scatter(100 * row.gain, k + shift, s=12, color=colour if features == "raw MFCC" else "white", edgecolor=colour, linewidth=0.8, zorder=3,
                           label=f"{SHORT[canary]}{' (corrected MFCC)' if features != 'raw MFCC' else ''}" if k == 0 else None)
        ax.axvline(0, color=LINE, lw=0.8)
        ax.set_yticks(range(len(families)), families)
        ax.set_ylim(len(families) - 0.5, -0.5)
        ax.set_xlabel("balanced accuracy gain (points)")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        letter(ax, name, f"over the {reference}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=len(labels), fontsize=6.2, borderpad=0, handletextpad=0.1, columnspacing=1.2)
    fig.savefig(FIGURES / "branch_points.pdf")
    plt.close(fig)

# ---- split.pdf: the targets and the transitions of the train and test songs of marron1
targets = pd.read_csv(DATA / "targets.dat", sep=" ")
labels = (DATA / "transitions_labels.tex").read_text()
rows, columns = (re.search(rf"\\def\\transition{name}\{{(.*?)\}}", labels).group(1).split(",") for name in ("rows", "columns"))
matrices = {name: pd.read_csv(DATA / f"transitions_{name}.dat", sep=" ").pivot(index="y", columns="x", values="p").to_numpy() for name in ("train", "difference")}
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.5), gridspec_kw=dict(width_ratios=[0.55, 1, 1], wspace=0.36))
ax = axes[0]
ax.barh(np.arange(len(targets)) - 0.2, targets.train, height=0.4, color="#9DB4CC", label="train")
ax.barh(np.arange(len(targets)) + 0.2, targets.test, height=0.4, color=WHOLE, label="test")
ax.set_yticks(np.arange(len(targets)), targets.label, fontsize=5)
ax.set_ylim(len(targets) - 0.4, -0.6)
ax.set_xlabel("share of the targets (%)")
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.legend(loc="lower right", fontsize=6.5, handlelength=1, borderpad=0)
letter(ax, "A", y=1.01)
blues = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
for ax, name, title, key, cmap, limits in [(axes[1], "B", "train songs", "train", blues, (0, 1)), (axes[2], "C", "test − train", "difference", "RdBu_r", (-1, 1))]:
    mesh = ax.imshow(matrices[key], cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="equal", interpolation="nearest")
    ax.set_xticks(np.arange(len(columns)), columns, fontsize=4.5, rotation=90)
    ax.set_yticks(np.arange(len(rows)), rows, fontsize=4.5)
    ax.set_xlabel("next phrase")
    ax.set_ylabel("current phrase", labelpad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.03, ticks=[limits[0], sum(limits) / 2, limits[1]])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6)
    letter(ax, name, title, y=1.01)
fig.savefig(FIGURES / "split.pdf")
plt.close(fig)
print("figures written in", FIGURES)
