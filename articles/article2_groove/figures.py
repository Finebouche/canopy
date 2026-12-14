"""
Figures of the article (article.tex), drawn with matplotlib in the style of the pages of visualisations/résultats
(same palette, same colours of the models and of the phrases, direct labels rather than boxed legends), one PDF each in
articles/article2_groove/figures/:
  - song.pdf: the outputs of the readout along one test song of marron1, above its phrases and its spectrogram
    (visualisations/résultats/readout_le_long_du_chant/<SONG>.js, written by visualisations/outils/make_readout_chant.py);
  - canaries.pdf: the test accuracy of each model on the ten canaries (data/canaries.dat) and the error by rank of the
    target phrase in the song on marron1 (arrays rankReservoir, rankNgram and testSongs of comparaison_models.html);
  - errors.pdf: the kinds of errors of the audio network on marron1 and the variance of its states explained by the
    current phrase, the next phrase and the position (values of readout_le_long_du_chant.html and attracteurs.html);
  - states.pdf: the states during the phrase PHRASE of marron1 by next phrase, on the principal components of the phrase
    and in the subspace of the readout, and the first component of the readout scores against the time before the end
    (outputs/next_phrase/audio/analysis/<STATES>_phrase_<PHRASE>_day_gain_band_floor_pca_paths.csv, written by
    canopy.studies.next_phrase.analysis.phrase_states);
  - hidden_states.pdf: the share of significant tests of the hidden states (data/hidden_states_*.dat);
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
WHOLE, CURRENT, SHUFFLED = "#2F5D8A", "#6BAED6", "#999999"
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

# ---- canaries.pdf: the accuracy of each model on each canary, and the error by rank of the target phrase on marron1
canaries = pd.read_csv(DATA / "canaries.dat", sep=" ")
fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.3))
models = [("ngram", "n-gram of the labels", NGRAM, "D", 16), ("labels", "labels", LABELS, "o", 16), ("durations", "labels and durations", DURATIONS, "o", 16),
          ("syllables", "syllables", SYLLABLES, "o", 16), ("audio", "audio", AUDIO, "o", 34)]
for row in canaries.itertuples():
    if row.x % 2 == 0:
        left.axhspan(row.x - 0.5, row.x + 0.5, color="#f6f5f1", zorder=0)
    # (the gain of the audio: from the best other model to the audio network)
    left.plot([row.best_other, row.audio], [row.x, row.x], color=GAIN, lw=3, alpha=0.4, solid_capstyle="round", zorder=1)
    left.text(row.audio + 0.9, row.x, f"+{row.gain:.1f}", color=GAIN, size=7, va="center", weight="bold")
for key, name, colour, marker, size in models:
    left.scatter(canaries[key], canaries.x, s=size, marker=marker, color=colour, edgecolor="white", linewidth=0.5, zorder=3, label=name)
left.set_yticks(canaries.x, [SHORT[c] for c in canaries.canary])
left.set_ylim(len(canaries) - 0.5, -0.5)
left.set_xlim(52, 91)
left.set_xlabel("accuracy of the next phrase on the test songs (%)")
left.xaxis.grid(True)
left.set_axisbelow(True)
left.spines["left"].set_visible(False)
left.legend(loc="lower center", bbox_to_anchor=(0.46, 1.08), ncol=5, fontsize=6.5, handletextpad=0.1, columnspacing=0.9, borderpad=0)
letter(left, "A", y=1.01)
page = (PAGES / "comparaison_models.html").read_text()
ranks = {name: np.array(json.loads(re.search(rf"const {name} = (\[.*?\])", page).group(1))) for name in ("rankReservoir", "rankNgram", "testSongs")}
shown = 40
# (the error at each rank, thin, and its mean over groups of ranks weighted by their numbers of test songs, thick)
groups = [(1, 2), (3, 10), (11, 20), (21, 30), (31, 40)]
for key, name, colour, marker in [("rankNgram", "n-gram of the labels", NGRAM, "D"), ("rankReservoir", "audio network", AUDIO, "o")]:
    right.plot(np.arange(1, shown + 1), ranks[key][:shown], color=colour, lw=0.6, alpha=0.35)
    means = [np.average(ranks[key][a - 1:b], weights=ranks["testSongs"][a - 1:b]) for a, b in groups]
    right.plot([(a + b) / 2 for a, b in groups], means, color=colour, lw=1.8, marker=marker, ms=4.5, mec="white", mew=0.6)
    right.text(41, means[-1], name.replace(" of the ", "\nof the ").replace("audio ", "audio\n"), color=colour, size=7, va="center", weight="bold")
right.set_xlim(0, 41)
right.set_ylim(0, 40)
right.set_xticks([1, 10, 20, 30, 40])
right.set_xlabel("rank of the target phrase in the song")
right.set_ylabel("error on the test songs (%)")
right.yaxis.grid(True)
right.set_axisbelow(True)
letter(right, "B", "marron1", y=1.01)
fig.savefig(FIGURES / "canaries.pdf")
plt.close(fig)

# ---- errors.pdf: the kinds of errors of the audio network on marron1, and what its states encode
# (readout_le_long_du_chant.html: isolated errors, then errors after an error; attracteurs.html: variance of the states)
fig = plt.figure(figsize=(WIDTH, 2.3))
grid = fig.add_gridspec(2, 2, width_ratios=[2.5, 1], hspace=0.25, wspace=0.1)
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
ax = fig.add_subplot(grid[:, 1])
for y, (name, value) in enumerate([("current phrase", 83.7), ("next phrase", 64.9), ("position in the song", 3.8)]):
    ax.barh(y, value, height=0.42, color=WHOLE, alpha=0.9)
    ax.text(value + 2.5, y, f"{value:.0f} %", size=7, va="center", color=INK, weight="bold")
    ax.text(0, y - 0.3, name, size=6.5, va="bottom", color=INK2)
ax.set_xlim(0, 112)
ax.set_ylim(2.6, -0.75)
ax.axis("off")
letter(ax, "C", "variance of the states", y=0.99)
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

# ---- hidden_states.pdf: the share of significant tests, by order on marron1 and at order 1 on each canary
signals = [("whole", "network on the whole song", WHOLE, "o", "-"), ("current", "network on the phrase alone", CURRENT, "o", "-"),
           ("mfcc", "mean MFCC of the phrase", AUDIO, "s", "-"), ("shuffled", "contexts permuted", SHUFFLED, None, (0, (4, 2)))]
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 2.1], wspace=0.16))
for ax, (name, title, file, label) in zip(axes, [("A", "past", "past", "phrases before the target"), ("B", "future", "future_given_past", "phrases after the target")]):
    table = pd.read_csv(DATA / f"hidden_states_{file}.dat", sep=" ")
    for key, signal, colour, marker, style in signals:
        ax.plot(table.order, table[key], color=colour, lw=1.4, ls=style, marker=marker, ms=4, mec="white", mew=0.6, label=signal)
    ax.set_xlim(0.7, 4.3)
    ax.set_ylim(0, 70)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel(label)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    letter(ax, name, title)
axes[0].set_ylabel("tests with $p < 0.05$ (%)")
axes[1].set_yticklabels([])
axes[1].legend(loc="upper right", fontsize=6, handlelength=1.6, borderpad=0, labelspacing=0.35)
hidden = pd.read_csv(DATA / "hidden_states_canaries.dat", sep=" ")
ax = axes[2]
for row in hidden.itertuples():
    if row.x % 2 == 0:
        ax.axvspan(row.x - 0.5, row.x + 0.5, color="#f6f5f1", zorder=0)
    # (what the sound of the phrase holds about the next phrase, above the permuted contexts)
    ax.plot([row.x + 0.16, row.x + 0.16], [row.future_shuffled, row.future_mfcc], color=GAIN, lw=3, alpha=0.4, solid_capstyle="round", zorder=1)
series = [("past_whole", -0.16, "network, past", WHOLE, "o", 22), ("past_mfcc", -0.16, "MFCC, past", AUDIO, "s", 18),
          ("future_mfcc", 0.16, "MFCC, future (past fixed)", AUDIO, "D", 18), ("future_shuffled", 0.16, "permuted, future (past fixed)", SHUFFLED, "_", 40)]
for key, shift, name, colour, marker, size in series:
    ax.scatter(hidden.x + shift, hidden[key], s=size, marker=marker, color=colour, edgecolor="white" if marker != "_" else colour, linewidth=0.5 if marker != "_" else 1.4, zorder=3, label=name)
ax.set_xticks(hidden.x, [SHORT[c] for c in hidden.canary], rotation=35, ha="right", rotation_mode="anchor")
ax.set_xlim(-0.5, len(hidden) - 0.5)
ax.set_ylim(0, 112)
ax.set_yticks([0, 20, 40, 60, 80])
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.yaxis.tick_right()
ax.spines["left"].set_visible(False)
ax.legend(loc="upper center", ncol=2, fontsize=6, borderpad=0.2, handletextpad=0.1, columnspacing=1.2, labelspacing=0.35)
letter(ax, "C", "one phrase away, each canary")
fig.savefig(FIGURES / "hidden_states.pdf")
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
