"""
Figures of the notebook "1. Exploration" (notebooks/): the MFCC of a song, an annotated song and the statistics of its
labels, the transitions between phrases, the instances of the Canary task of hag, the train / test split of the songs,
the readout of the next-phrase prediction along a song and its confusion matrix, and the 3D spaces of the phrases (UMAP,
t-SNE) with the players of the phrases and the trajectory of a song. The notebook keeps the loading of the data,
the computations, the training and the numbers, and calls one function of this module for each figure; the
interactive views (ipywidgets, plotly, anywidget) take from the notebook a function that computes the data of the
chosen song. The audio of the songs is denoised everywhere (denoised_song: the background noise subtracted, nothing
below 500 Hz, the short noises over all the frequencies removed, as on the pages of the canaries).

Usage (in the notebook, whose setup cell puts notebooks/ on the path):
    >>> from exploration_plots import song_annotations, transition_matrix
    >>> song_annotations(audio, sr, wave, phrases, segments, colors, SEGMENT_COLORS)
    >>> transition_matrix(transitions)
"""
import base64
import functools
import io

import anywidget
import ipywidgets as widgets
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import traitlets
from IPython.display import HTML, display
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, PercentFormatter
from plotly.subplots import make_subplots
from scipy.signal import resample_poly

from canopy.preprocessing.denoising import denoised, noise_profile

WIDTH = 1800  # px of the 3D figures and of the players (a plotly widget does not follow the width of the notebook)


def draw_spectrogram(ax, audio, rate, start=None):
    """Spectrogram of audio (dB relative to its maximum, 0 to 10 kHz) on ax; start: time in the song of the first
    sample, for an extract (None: the times of audio itself)."""
    S = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=1024, hop_length=256)), ref=np.max)
    librosa.display.specshow(S, sr=rate, hop_length=256, x_axis="time", y_axis="hz", ax=ax, cmap="magma",
                             **({} if start is None else dict(x_coords=start + np.arange(S.shape[1]) * 256 / rate)))
    ax.set_ylim(0, 10000)


def draw_phrase_band(ax, spans, colors, low=0.9, height=0.1, min_width=0, fontsize=8, bold=None):
    """The spans (start, end, label) on a band of a spectrogram (0 to 10 kHz) from low to low + height (fractions of
    its height), in the color of their label, with the label of those wider than min_width seconds (white on the dark
    colors, in bold for the span of index bold)."""
    for k, (start, end, label) in enumerate(spans):
        ax.axvspan(start, end, ymin=low, ymax=low + height, color=colors.get(label, "grey"))
        if end - start > min_width:
            dark = np.dot(to_rgb(colors.get(label, "grey")), [0.299, 0.587, 0.114]) < 0.5  # (white label on it)
            ax.text((start + end) / 2, (low + height / 2) * 10000, label, ha="center", va="center", fontsize=fontsize,
                    fontweight="bold" if k == bold else "normal", color="white" if dark else "black")


PLAYER_RATE = 22050  # (Hz, the audio of the MFCC explorer's player)
# denoising of the songs, the settings of the pages of the canaries (visualisations/outils/make_classes_canaris.py)
DENOISE_WINDOW, DENOISE_OVER, NOISE_QUANTILE = 0.023, 2.0, 0.1  # (s; noise subtracted twice; profile without silence)
SONG_BAND, LOW_BAND = (500, 8000), (150, 500)  # (Hz: nothing kept below the song; short noises detected below it)


@functools.lru_cache(maxsize=16)
def _denoised_song(path, segments):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    n_fft = int(2 ** round(np.log2(rate * DENOISE_WINDOW)))
    profile = noise_profile(audio, rate, segments, n_fft, median=True)
    if profile is None:  # (too few frames outside the phrases: a low quantile of the power of each frequency instead)
        profile = np.quantile(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2, NOISE_QUANTILE, axis=1) / np.log(2)
    return denoised(audio, profile, n_fft, over=DENOISE_OVER, min_frequency=SONG_BAND[0], rate=rate,
                    transient_bands=(LOW_BAND, SONG_BAND)).astype(np.float32), rate


def denoised_song(path, phrases):
    """(audio, rate) of the whole recording path (mono), denoised with the noise profile of its frames outside the
    phrases [(start, end, ...)] (the same as the pages of the canaries); the last songs kept in memory."""
    return _denoised_song(str(path), tuple((float(start), float(end)) for start, end, *_ in phrases))


def song_mfcc(mfcc, audio, rate, phrases, frame, colors, title):
    """Figure (not pyplot's current one) of a song: its spectrogram with its phrases (band at the top) and the heat map
    of its MFCC (frames, coefficients; colors from the 1st to the 99th percentile of the song; frame: duration of a
    frame, s)."""
    n_frames, n_mfcc = mfcc.shape
    fig = Figure(figsize=(18, 5.5))  # (a figure of its own, not pyplot's current one)
    axes = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 2.2]))
    fig.subplots_adjust(left=0.05, right=0.93, top=0.92, bottom=0.09, hspace=0.1)
    draw_spectrogram(axes[0], audio, rate)
    draw_phrase_band(axes[0], phrases, colors, min_width=0.008 * n_frames * frame, fontsize=7)
    axes[0].set_xlabel("")
    axes[0].set_title(title, loc="left", fontsize=11)

    low, high = np.nanpercentile(mfcc, [1, 99])  # (colors: 1st to 99th percentile of the song)
    image = axes[1].imshow(mfcc.T, aspect="auto", origin="lower", cmap="viridis", vmin=low, vmax=high,
                           interpolation="nearest", extent=(0, n_frames * frame, -0.5, n_mfcc - 0.5))
    axes[1].set_yticks(range(0, n_mfcc, 2))
    axes[1].set_ylabel("MFCC")
    axes[1].set_xlabel("time in the song (s)")
    axes[1].set_xlim(0, n_frames * frame)
    fig.colorbar(image, cax=axes[1].inset_axes([1.005, 0, 0.008, 1]))
    return fig


def mfcc_player(song, frame, colors, title):
    """The figure song_mfcc of a song (song: its mfcc, audio, rate and phrases) in a SpectrogramPlayer: a click on the
    figure plays the song from there (its audio at PLAYER_RATE: a lighter page)."""
    fig = song_mfcc(**song, frame=frame, colors=colors, title=title)
    return figure_player(fig, fig.axes[0], resample_poly(song["audio"], PLAYER_RATE, song["rate"]), PLAYER_RATE, 0.0)


def mfcc_explorer(load, datasets, dataset):
    """Lists of the dataset, of the song (test songs first) and of the features ("scaled" or "raw"), and the figure
    song_mfcc of the choice in a player (SpectrogramPlayer: a click on the figure plays the song from there), drawn
    again at each change. load(dataset): dict(mfcc_of_song, test_songs, train_songs,
    frame, colors), mfcc_of_song(wave, scale) giving the mfcc, audio, rate and phrases of song_mfcc; dataset: the one
    shown first."""
    dataset_choice = widgets.Dropdown(options=list(datasets), value=dataset, description="dataset",
                                      layout=widgets.Layout(width="230px"))
    song_choice = widgets.Dropdown(description="song", layout=widgets.Layout(width="560px"))
    scale_choice = widgets.ToggleButtons(options=["scaled", "raw"], description="features",
                                         style=widgets.ToggleButtonsStyle(button_width="80px"))
    view = widgets.Output()
    current = {}

    def show(change=None):
        if not song_choice.value:
            return
        data, wave, scale = current["data"], song_choice.value, scale_choice.value
        split = "train" if wave in set(data["train_songs"]) else "test"
        player = mfcc_player(data["mfcc_of_song"](wave, scale), data["frame"], data["colors"],
                             f"{dataset_choice.value}: {wave} ({split}), {scale} features")
        with view:
            view.clear_output(wait=True)
            display(player)

    def change_dataset(change=None):  # (its songs in the list, the first one shown)
        current["data"] = data = load(dataset_choice.value)
        song_choice.unobserve(show, names="value")
        song_choice.options = [(f"{w} (test)", w) for w in data["test_songs"]] + [(f"{w} (train)", w) for w in data["train_songs"]]
        song_choice.value = song_choice.options[0][1]
        song_choice.observe(show, names="value")
        show()

    dataset_choice.observe(change_dataset, names="value")
    scale_choice.observe(show, names="value")
    song_choice.observe(show, names="value")
    change_dataset()
    display(widgets.VBox([widgets.HBox([dataset_choice, song_choice, scale_choice]), view]))


def song_annotations(audio, sr, wave, phrases, segments, colors, segment_colors):
    """Spectrogram of the song wave with its phrases (top band) and its annotated segments (band below, those of
    segment_colors in their own color), the label of those wide enough to be read."""
    fig, ax = plt.subplots(figsize=(16, 4))
    draw_spectrogram(ax, audio, sr)
    for spans, low, palette in ((phrases, 0.93, colors), (segments, 0.86, {**colors, **segment_colors})):
        draw_phrase_band(ax, spans, palette, low=low, height=0.07, min_width=0.01 * len(audio) / sr)
    ax.set_xlabel("time in the song (s)")
    ax.set_title(f"Song {wave}: phrases (top band) and annotated segments, SIL and TRASH included (band below)")
    plt.tight_layout()
    plt.show()


def label_counts(next_counts, segment_counts, durations, colors):
    """Three bar charts by label, in the color of the label: next_counts (number of phrases followed by each label),
    segment_counts (number of annotated segments of each label, log scale), and the box plots of durations (label ->
    durations of its phrases, s)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 4))
    next_counts.plot.bar(ax=ax1, color=[colors[label] for label in next_counts.index])
    ax1.set_title("Phrases followed by each label (targets of the next-phrase prediction)")
    segment_counts.plot.bar(ax=ax2, color=[colors[label] for label in segment_counts.index],
                            logy=True)  # (SIL: many more segments)
    ax2.set_title("Annotated segments of each label (SIL and TRASH included, log scale)")
    boxes = ax3.boxplot(list(durations.values()), showfliers=False, patch_artist=True,
                        medianprops=dict(color="black"))
    for box, label in zip(boxes["boxes"], durations):
        box.set_facecolor(colors[label])
    ax3.set_xticks(range(1, len(durations) + 1), list(durations), rotation=90)
    ax3.set_title("Duration of the phrases (SIL and TRASH: of their segments) (s)")
    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
    ax2.set_xlabel("")
    plt.tight_layout()
    plt.show()


def transition_matrix(transitions):
    """Heat map of the transition probabilities P(next | current) (DataFrame: current phrases in rows, next phrases
    in columns)."""
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(transitions, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(transitions.columns)), transitions.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(transitions.index)), transitions.index, fontsize=7)
    ax.set_xlabel("next phrase", fontsize=9)
    ax.set_ylabel("current phrase", fontsize=9)
    ax.set_title("P(next | current) between phrases (repeated labels merged)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046).ax.tick_params(labelsize=7)
    plt.tight_layout()
    plt.show()


def canary_task_examples(X_train, X_train_band, train_pairs, sr, indices):
    """One row per training instance of indices of the Canary task of hag: its signal (X_train, at sr, with its current
    phrase and its target, train_pairs), its mel spectrogram, and the input of the reservoir (X_train_band: MFCC,
    deltas and delta-deltas scaled in (0, 1))."""
    fig, axes = plt.subplots(len(indices), 3, figsize=(18, 2.6 * len(indices)),
                             gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    for row, i in zip(np.atleast_2d(axes), indices):
        audio = X_train[i].ravel()
        current, target = train_pairs.loc[i, "current"], train_pairs.loc[i, "next"]

        row[0].plot(np.arange(len(audio)) / sr, audio, lw=0.5)
        row[0].set_title(f"#{i}  current: {current}  ->  target: {target}  ({len(audio) / sr:.2f} s)")
        row[0].set_xlabel("time (s)")

        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=512, hop_length=64, fmin=500,
                                                                 fmax=8000), ref=np.max)
        librosa.display.specshow(mel, sr=sr, hop_length=64, x_axis="time", y_axis="mel", fmin=500, fmax=8000,
                                 ax=row[1], cmap="magma")
        row[1].set_title("mel spectrogram")

        row[2].imshow(X_train_band[i].T, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
        row[2].axhline(12.5, color="w", lw=0.8)
        row[2].axhline(25.5, color="w", lw=0.8)
        row[2].set_yticks([6, 19, 32], ["MFCC", "Δ", "ΔΔ"])
        row[2].set_title(f"reservoir input: {X_train_band[i].shape[0]} frames x {X_train_band[i].shape[1]} features")
        row[2].set_xlabel("frame")
    plt.tight_layout()
    plt.show()


def next_phrase_shares(shares, colors):
    """Bars of the share of each class of the next phrase (DataFrame shares: classes in rows, columns train and test),
    in the color of the class, the test songs hatched."""
    fig, ax = plt.subplots(figsize=(16, 3.8))
    x = np.arange(len(shares))
    ax.bar(x - 0.2, shares["train"], width=0.4, color=[colors[label] for label in shares.index], label="train")
    ax.bar(x + 0.2, shares["test"], width=0.4, color=[colors[label] for label in shares.index], alpha=0.5, hatch="//",
           edgecolor="grey", label="test (hatched)")
    ax.set_xticks(x, shares.index)
    ax.set_ylabel("share of the next phrases")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"Classes of the next phrase in the train and test songs (largest difference of share: "
                 f"{(shares['train'] - shares['test']).abs().max():.1%})", fontsize=10)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def song_lengths(n_phrases, durations, days):
    """Histograms of the number of phrases and of the sung duration of the songs of each split (split -> values of its
    songs), and number of songs of each split recorded each day (DataFrame days: days in rows, splits in columns)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.6))
    for name in n_phrases:
        axes[0].hist(n_phrases[name], bins=np.arange(0, 60, 2), density=True, alpha=0.6,
                     label=f"{name} (median {np.median(n_phrases[name]):.0f})")
        axes[1].hist(durations[name], bins=np.arange(0, 45, 1.5), density=True, alpha=0.6,
                     label=f"{name} (median {np.median(durations[name]):.1f} s)")
    axes[0].set_xlabel("phrases per song (with calls)")
    axes[1].set_xlabel("sung duration of the song (s)")
    days.plot.bar(ax=axes[2], stacked=True, color=["#2a78d6", "#eb6834"], width=0.8)
    axes[2].set_xlabel("recording day")
    axes[2].set_ylabel("songs")
    for ax in axes[:2]:
        ax.set_ylabel("density")
        ax.legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Length and recording day of the train and test songs", x=0.01, ha="left")
    plt.tight_layout()
    plt.show()


def tvd_table(table):
    """The table of the TVD of each current phrase, its rows in red when less than 5 % of the random splits are at
    least as large."""
    display(table.style.format({"TVD": "{:.3f}", "random median TVD": "{:.3f}",
                                "random splits at least as large": "{:.0%}", "END (train)": "{:.2f}",
                                "END (test)": "{:.2f}"})
            .apply(lambda row: ["background-color: #fde2e1" if row["random splits at least as large"] < 0.05 else ""
                                for _ in row], axis=1))


def tvd_against_random_splits(observed, random_mean, tvd, random_tvd, n_test, labels):
    """Histogram of the mean TVD of the random splits (random_mean) with the one of our split (observed), and the TVD
    of each current phrase (tvd, labels) against the 5-95 % range of the random splits (random_tvd: splits x phrases),
    the phrases in decreasing order of their number of test transitions (n_test)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 4), gridspec_kw=dict(width_ratios=[1, 2.6]))
    ax1.hist(random_mean, bins=40, color="#9ab", edgecolor="white")
    ax1.axvline(observed, color="#c0392b", linewidth=2, label=f"our split ({observed:.3f})")
    ax1.set_xlabel("mean TVD (weighted by the test transitions)")
    ax1.set_ylabel("random splits")
    ax1.legend(frameon=False)
    order = np.argsort(-n_test)
    x = np.arange(len(order))
    low, high = np.nanpercentile(random_tvd[:, order], [5, 95], axis=0)
    ax2.vlines(x, low, high, color="#9ab", linewidth=6, label="random splits (5-95 %)")
    ax2.scatter(x, tvd[order], color="#c0392b", zorder=3, s=18, label="our split")
    ax2.set_xticks(x, [f"{labels[i]} ({int(n_test[i])})" for i in order], rotation=90)
    ax2.set_ylabel("TVD of the next phrase")
    ax2.set_title("Per current phrase (number of test transitions)", fontsize=10)
    ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Next-phrase distributions of the train and test songs", x=0.01, ha="left")
    plt.tight_layout()
    plt.show()


def song_selection(selection, per_song, model):
    """The table of the selected songs (selection: one row per song, with its accuracy), its caption giving the model
    and the accuracy per song over all the test songs (per_song)."""
    display(selection.style.format({"accuracy": "{:.0%}", "sung duration (s)": "{:.1f}"}, na_rep="(train song)")
            .set_caption(f"{model}: {len(per_song)} test songs, accuracy per song {per_song.accuracy.mean():.0%} on "
                         f"average (min {per_song.accuracy.min():.0%}, max {per_song.accuracy.max():.0%}); SONG = the "
                         "number of a row in the next cell"))


def readout_along_song(wave, outputs, predictions, phrases, audio, sr, frame, classes, colors, model):
    """The outputs of the readout (frames x classes, one curve per class in its color, frame: duration of a frame, s)
    above the spectrogram of the song wave with its phrases; at each prediction point (point, predicted, true) of
    predictions, a dotted line and the predicted phrase, framed in green if it is the true one, in red otherwise."""
    times = np.arange(len(outputs)) * frame  # (centered MFCC frames)
    fig, (ax_out, ax_spec) = plt.subplots(2, 1, figsize=(16, 7), sharex=True,
                                          gridspec_kw=dict(height_ratios=[1.4, 2]))
    for k, label in enumerate(classes):
        ax_out.plot(times, outputs[:, k], color=colors.get(label, "grey"), linewidth=1.2, label=label)
    for point, predicted, true in predictions:
        ax_out.axvline(times[point], color="grey", linewidth=0.6, linestyle=":")
        ax_out.text(times[point], 1.02, predicted, transform=ax_out.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7, color=colors.get(predicted, "grey"),
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="green" if predicted == true else "red"))
    # vertical range of the outputs from the first phrase on: before it, the readout (trained at the ends of the
    # phrases, almost without regularization) extrapolates far on the states of the start of the recording
    low, high = np.nanpercentile(outputs[int(phrases[0][0] / frame):], [0.5, 99.5])
    ax_out.set_ylim(low - 0.1 * (high - low), high + 0.1 * (high - low))
    ax_out.set_ylabel("readout output")
    ax_out.legend(fontsize=7, ncol=2, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax_out.grid(alpha=0.3)
    draw_spectrogram(ax_spec, audio, sr)
    # current phrase at the top of the spectrogram (the phrases of the prediction), its label when wide enough
    draw_phrase_band(ax_spec, phrases, colors, low=0.93, height=0.07, min_width=0.01 * times[-1])
    ax_spec.set_xlabel("time in the song (s)")
    accuracy = np.mean([predicted == true for _, predicted, true in predictions])
    fig.suptitle(f"{wave}: next-phrase readout of {model}\n{accuracy:.0%} of the next phrases predicted at the ends "
                 "of the phrases", x=0.01, ha="left")
    plt.tight_layout()
    plt.show()


def readout_explorer(selection, readout_of_song, frame, classes, colors, model):
    """A list of the songs of selection (one row per song, with its accuracy and its number of phrases) and the figure
    readout_along_song of the chosen song. readout_of_song(wave): dict of outputs, predictions, phrases, audio and sr
    (the arguments of readout_along_song)."""
    choice = widgets.Dropdown(options=[(f"{i}: {row.song} ({row.accuracy:.0%}, {row.phrases} phrases)", row.song)
                                       for i, row in selection.iterrows()],
                              description="song", layout=widgets.Layout(width="650px"))
    display(widgets.interactive(lambda wave: readout_along_song(wave, **readout_of_song(wave), frame=frame,
                                                                classes=classes, colors=colors, model=model),
                                wave=choice))


def next_phrase_confusion(counts, rates, classes, framed, accuracy, colors, model):
    """Confusion matrix rates (true classes in rows, predicted in columns, normalized per true class) with the
    percentages of the non-empty cells (counts), the row and the column of the class framed in red, and the color of
    each class between its labels and the matrix."""
    fig, ax = plt.subplots(figsize=(12, 10.5))
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if counts[i, j]:
                ax.text(j, i, f"{100 * rates[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if rates[i, j] > 0.5 else "black")
    k = list(classes).index(framed)
    ax.add_patch(Rectangle((-0.5, k - 0.5), len(classes), 1, fill=False, edgecolor="red", linewidth=1.5))
    ax.add_patch(Rectangle((k - 0.5, -0.5), 1, len(classes), fill=False, edgecolor="red", linewidth=1.5))
    ax.set_xticks(range(len(classes)), classes, rotation=90)
    ax.set_yticks(range(len(classes)), [f"{label} ({n})" for label, n in zip(classes, counts.sum(axis=1))])
    ax.tick_params(length=0, pad=16)
    ax.tick_params(axis="x", pad=22)
    for k, label in enumerate(classes):  # the color of each phrase, between its labels and the matrix
        ax.add_patch(Rectangle((-1.15, k - 0.35), 0.5, 0.7, color=colors.get(label, "grey"), clip_on=False))
        ax.add_patch(Rectangle((k - 0.35, len(classes) - 0.35), 0.7, 0.5, color=colors.get(label, "grey"),
                               clip_on=False))
    ax.set_xlabel("predicted next phrase")
    ax.set_ylabel("true next phrase (number of test points)")
    ax.set_title(f"Confusion matrix of the next phrase, {model}\ntest songs: % of each true class (accuracy "
                 f"{accuracy:.1%}, {framed} framed)", fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, format=lambda x, _: f"{x:.0%}")
    plt.tight_layout()
    plt.show()


class SpectrogramPlayer(anywidget.AnyWidget):
    """Spectrogram image and its audio: a cursor follows the playback (its time in the song sent back in position), a
    click on the image plays from there, the buttons play the phrase (with some context around it) or the whole
    extract; each new click on a point (clicks) plays its phrase."""
    _esm = """
    function render({ model, el }) {
      el.innerHTML = `
        <div style="position:relative;display:inline-block;max-width:100%">
          <img style="display:block;max-width:100%;cursor:pointer">
          <div class="cursor" style="position:absolute;top:0;bottom:0;width:2px;background:#4fc3f7;display:none;
                                      pointer-events:none"></div>
        </div>
        <div style="margin:4px 0;font:12px sans-serif;display:flex;align-items:center;gap:8px">
          <button class="phrase">&#9654; phrase</button><button class="all">&#9654; with neighbors</button>
          <audio controls style="height:32px"></audio>
          <span style="color:#777">(click on the spectrogram to play from there)</span>
        </div>`;
      const img = el.querySelector("img"), cursor = el.querySelector(".cursor"), audio = el.querySelector("audio");
      const [phraseButton, allButton] = [el.querySelector(".phrase"), el.querySelector(".all")];
      const [phraseText, allText] = model.get("buttons");  // (a single text: the second button hidden)
      phraseButton.textContent = "▶ " + phraseText;
      allButton.textContent = "▶ " + allText;
      if (allText === undefined) allButton.style.display = "none";
      let stopAt = null, sent = 0, pressed = false;
      // a button pressed elsewhere in the page (turning a 3D graph): no position sent until its release, plotly
      // putting back the camera of its layout at each update of a trace during the gesture
      const press = (e) => { pressed = !el.contains(e.target); }, release = () => { pressed = false; };
      document.addEventListener("pointerdown", press, true);
      for (const type of ["pointerup", "pointercancel"]) document.addEventListener(type, release, true);
      window.addEventListener("blur", release);
      const t0 = () => model.get("t0");
      const xOf = (t) => model.get("left")
        + (t - t0()) / (model.get("t1") - t0()) * (model.get("right") - model.get("left"));
      const tick = () => {
        const t = t0() + audio.currentTime;
        cursor.style.left = (100 * xOf(t)) + "%";
        cursor.style.display = "block";
        if (!pressed && performance.now() - sent > 50) {  // (the time in the song, for Python: 20 per second at most)
          model.set("position", t);
          model.save_changes();
          sent = performance.now();
        }
        if (stopAt !== null && t >= stopAt) { audio.pause(); stopAt = null; }
        if (!audio.paused) requestAnimationFrame(tick);
      };
      const playFrom = (t, until) => {
        audio.currentTime = Math.max(t - t0(), 0);
        stopAt = until;
        audio.play();
      };
      audio.addEventListener("play", () => requestAnimationFrame(tick));
      audio.addEventListener("seeked", tick);
      img.addEventListener("click", (e) => {
        const r = img.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
        const t = t0() + (f - model.get("left")) / (model.get("right") - model.get("left")) * (model.get("t1") - t0());
        if (t >= t0() && t <= model.get("t1")) playFrom(t, null);
      });
      phraseButton.addEventListener("click", () => playFrom(...model.get("phrase")));
      allButton.addEventListener("click", () => playFrom(t0(), null));
      const load = () => {
        img.src = model.get("image");
        audio.src = model.get("audio");
        cursor.style.display = "none";
      };
      model.on("change:clicks", () => { load(); playFrom(...model.get("phrase")); });
      load();
      if (model.get("autoplay")) playFrom(...model.get("phrase"));  // (a new player of a clicked phrase)
      return () => {  // (the view removed)
        audio.pause();
        document.removeEventListener("pointerdown", press, true);
        for (const type of ["pointerup", "pointercancel"]) document.removeEventListener(type, release, true);
        window.removeEventListener("blur", release);
      };
    }
    export default { render };
    """
    image = traitlets.Unicode("").tag(sync=True)  # data URL of the PNG
    audio = traitlets.Unicode("").tag(sync=True)  # data URL of the WAV
    t0 = traitlets.Float(0).tag(sync=True)  # time in the song of the start and of the end of the audio (s)
    t1 = traitlets.Float(1).tag(sync=True)
    left = traitlets.Float(0).tag(sync=True)  # fractions of the width of the image at t0 and t1
    right = traitlets.Float(1).tag(sync=True)
    phrase = traitlets.List([0, 0]).tag(sync=True)  # the clicked phrase (with some context around it), in the song
    clicks = traitlets.Int(0).tag(sync=True)
    buttons = traitlets.List(["phrase", "with neighbors"]).tag(sync=True)  # texts of the buttons (one: the first only)
    position = traitlets.Float(-1).tag(sync=True)  # time in the song of the playback (from the browser)
    autoplay = traitlets.Bool(False).tag(sync=True)  # the phrase played as soon as the player is shown


def figure_player(fig, ax, audio, rate, start, phrase=None, buttons=("song",), autoplay=False):
    """A SpectrogramPlayer of a matplotlib figure (its axes ax with the time in the song on x) and of the audio at
    rate whose first sample is at start in the song; phrase: the (start, end) played by the first button (default:
    all), autoplay: played as soon as the player is shown."""
    image, sound = io.BytesIO(), io.BytesIO()
    fig.savefig(image, format="png", dpi=100)
    sf.write(sound, audio, rate, format="WAV", subtype="PCM_16")
    end = start + len(audio) / rate
    return SpectrogramPlayer(image="data:image/png;base64," + base64.b64encode(image.getvalue()).decode(),
                             audio="data:audio/wav;base64," + base64.b64encode(sound.getvalue()).decode(),
                             t0=start, t1=end, left=ax.get_position().x0, right=ax.get_position().x1,
                             phrase=list(phrase or (start, end)), buttons=list(buttons), autoplay=autoplay)


def phrase_space_figure(embeddings, phrase_labels, hover, colors, title):
    """The plotly figure of the 3D spaces of the phrases side by side (embeddings: name -> positions (phrases, 3)), a
    color per label (phrase_labels; hover: the text of each point; customdata: the index of each point), a click on the
    legend hiding a label in all of them."""
    fig = go.Figure(make_subplots(rows=1, cols=len(embeddings), specs=[[{"type": "scene"}] * len(embeddings)],
                                  subplot_titles=list(embeddings), horizontal_spacing=0.01))
    for col, Y in enumerate(embeddings.values(), start=1):
        for label in sorted(set(phrase_labels)):
            mask = phrase_labels == label
            fig.add_trace(go.Scatter3d(x=Y[mask, 0], y=Y[mask, 1], z=Y[mask, 2], mode="markers", name=label,
                                       legendgroup=label, showlegend=col == 1, text=hover[mask], hoverinfo="text",
                                       customdata=np.flatnonzero(mask),  # (index of each point in phrases_info)
                                       marker=dict(size=6 if label == "TRASH" else 3,  # (TRASH: a few points)
                                                   color=to_hex(colors.get(label, "grey")), opacity=0.8)),
                          row=1, col=col)
    axis = dict(showticklabels=False, title="")
    fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=axis)
    fig.update_layout(width=WIDTH, height=750, margin=dict(l=0, r=0, t=60, b=0),
                      legend=dict(itemsizing="constant", font_size=10), title=title)
    return fig


def clicked_phrase(wave, j, phrases, wav_paths, colors, context, neighbors):
    """The phrase j of the song wave (phrases: its phrases (start, end, label)): the HTML of the sequence of the phrases
    of its song (the phrase framed, its neighbors normal, the others faded), and a SpectrogramPlayer of the spectrogram
    of the phrase with its neighbors phrases before and after, playing the phrase (with context seconds around it) as
    soon as it is shown."""
    start, end, label = phrases[j]
    first, last = max(j - neighbors, 0), min(j + neighbors, len(phrases) - 1)  # phrases of the spectrogram
    song, rate = denoised_song(wav_paths[wave], phrases)
    t0 = max(phrases[first][0] - context, 0)
    audio = song[int(t0 * rate):int((phrases[last][1] + context) * rate)]
    t1 = t0 + len(audio) / rate

    def pill(text, color, k):  # (the phrases of the song as colored pills)
        r, g, b, _ = to_rgba(color)
        text_color = "#1a1a1a" if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"  # (readable on the color)
        style = (f"background:{to_hex(color)};color:{text_color};padding:2px 9px;border-radius:11px;font:12px sans-serif;"
                 + ("font-weight:bold;outline:2px solid #1a1a1a;outline-offset:1px;" if k == j else "")
                 + ("opacity:0.35;" if k is not None and not first <= k <= last else ""))
        return f'<span style="{style}">{text}</span>'
    sequence = " ".join([pill("START", "#d0d0d0", None)]
                        + [pill(lab, colors.get(lab, "grey"), k) for k, (_, _, lab) in enumerate(phrases)]
                        + [pill("END", "black", None)])
    header = (f'<div style="font:13px sans-serif;margin:6px 0">{pill(label, colors.get(label, "grey"), j)}'
              f' phrase {j + 1} / {len(phrases)} of <b>{wave}</b>, {start:.2f}-{end:.2f} s ({end - start:.2f} s)</div>'
              f'<div style="line-height:2.1">{sequence}</div>')

    # spectrogram of the phrase and of its neighbors (a figure of its own, not pyplot's current one), the clicked
    # phrase in full light
    fig_clip = Figure(figsize=(WIDTH / 100, 2.8))
    ax = fig_clip.subplots()
    fig_clip.subplots_adjust(left=0.05, right=0.99, top=0.97, bottom=0.18)
    draw_spectrogram(ax, audio, rate, start=t0)
    draw_phrase_band(ax, phrases[first:last + 1], colors, fontsize=9, bold=j - first)
    ax.axvspan(t0, start, ymax=0.9, color="black", alpha=0.45)
    ax.axvspan(end, t1, ymax=0.9, color="black", alpha=0.45)
    ax.add_patch(Rectangle((start, 0), end - start, 9000, fill=False, edgecolor="white", linewidth=1.5))
    ax.set_xlim(t0, t1)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("time in the song (s)")
    player = figure_player(fig_clip, ax, audio, rate, t0, phrase=(max(start - context, t0), min(end + context, t1)),
                           buttons=("phrase", "with neighbors"), autoplay=True)
    return header, player


def phrase_space(embeddings, phrase_labels, hover, phrases_info, phrases_of, wav_paths, colors, title, context,
                 neighbors):
    """The 3D spaces of the phrases side by side (phrase_space_figure). A click on a point (phrases_info: (wave, index
    in its song) of each point; phrases_of: the phrases (start, end, label) of each song; wav_paths: the audio file of
    each song) shows below the sequence of the phrases of its song and the spectrogram of the phrase with its
    neighbors phrases before and after, and plays the phrase with context seconds around it (clicked_phrase)."""
    fig = go.FigureWidget(phrase_space_figure(embeddings, phrase_labels, hover, colors, title))
    below = widgets.VBox()

    def play(trace, points, selector):
        if points.point_inds:
            wave, j = phrases_info[int(trace.customdata[points.point_inds[0]])]
            header, player = clicked_phrase(wave, j, phrases_of[wave], wav_paths, colors, context, neighbors)
            below.children = [widgets.HTML(header), player]

    for trace in fig.data:
        trace.on_click(play)
    display(widgets.VBox([fig, below]))


def trajectory_figure(trajectory, times, phrases, cloud, phrase_labels, colors, title):
    """The plotly figure of the trajectory of a song (positions (frames, 3) at times, s) in a 3D space of the phrases
    (cloud: positions of the phrases, faded, a color per label of phrase_labels), in the color of its current phrase
    (thin grey in the silences), with the label of each phrase of 0.2 s or more, its start and its end; and the index
    of its trace "playback", a red sphere at its first position (moved during a playback)."""
    # phrase of each frame (None in the silences between the phrases), and the runs of frames of the same phrase
    current = [None] * len(times)
    for k, (p_start, p_end, _) in enumerate(phrases):
        for f in np.flatnonzero((times >= p_start) & (times < p_end)):
            current[f] = k
    runs = []  # (phrase index or None, first frame, end frame)
    for f, k in enumerate(current):
        if runs and runs[-1][0] == k:
            runs[-1] = (k, runs[-1][1], f + 1)
        else:
            runs.append((k, f, f + 1))

    fig = go.Figure()
    for label in sorted(set(phrase_labels)):  # the phrases of the space, faded
        mask = phrase_labels == label
        fig.add_trace(go.Scatter3d(x=cloud[mask, 0], y=cloud[mask, 1], z=cloud[mask, 2], mode="markers", name=label,
                                   legendgroup=label, hoverinfo="skip",
                                   marker=dict(size=2, color=to_hex(colors.get(label, "grey")), opacity=0.12)))
    for k, f0, f1 in runs:  # the trajectory, a segment per run (with the first point of the next one, for continuity)
        segment = trajectory[f0:min(f1 + 1, len(trajectory))]
        label = phrases[k][2] if k is not None else None
        fig.add_trace(go.Scatter3d(
            x=segment[:, 0], y=segment[:, 1], z=segment[:, 2], mode="lines", showlegend=False, hoverinfo="text",
            text=[f"{label or 'silence'}, {t:.2f} s" for t in times[f0:f0 + len(segment)]],
            line=dict(width=7 if label else 2, color=to_hex(colors.get(label, "grey")) if label else "#9a9a9a")))
    middles = [(k, (f0 + f1) // 2) for k, f0, f1 in runs if k is not None and phrases[k][1] - phrases[k][0] >= 0.2]
    fig.add_trace(go.Scatter3d(  # the label of each phrase of 0.2 s or more, at the middle of its run
        x=trajectory[[m for _, m in middles], 0], y=trajectory[[m for _, m in middles], 1],
        z=trajectory[[m for _, m in middles], 2], mode="text", showlegend=False, hoverinfo="skip",
        text=[phrases[k][2] for k, _ in middles], textfont=dict(size=14, color="#1a1a1a")))
    for f, name, color, symbol in ((0, "start", "#2e7d32", "diamond"), (len(trajectory) - 1, "end", "black", "square")):
        fig.add_trace(go.Scatter3d(x=[trajectory[f, 0]], y=[trajectory[f, 1]], z=[trajectory[f, 2]], mode="markers",
                                   name=name, marker=dict(size=7, color=color, symbol=symbol)))
    playback = len(fig.data)  # (index of the trace of the position of the playback)
    fig.add_trace(go.Scatter3d(x=[trajectory[0, 0]], y=[trajectory[0, 1]], z=[trajectory[0, 2]], mode="markers",
                               name="playback",
                               marker=dict(size=11, color="#e53935", line=dict(width=2, color="white"))))
    axis = dict(showticklabels=False, title="")
    fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=axis,
                      camera=dict(eye=dict(x=0.95, y=0.95, z=0.7)))  # (closer than plotly's default)
    fig.update_layout(width=WIDTH, height=750, margin=dict(l=0, r=0, t=50, b=0),
                      legend=dict(itemsizing="constant", font_size=10), title=title)
    return fig, playback


def song_trajectory(trajectory, times, phrases, cloud, phrase_labels, audio, rate, start, frame, colors, title):
    """The trajectory of a song (trajectory_figure) and the spectrogram of the song (audio at rate, its first sample at
    start in the song) with its phrases in a SpectrogramPlayer: during the playback, the red sphere follows its position
    on the trajectory (frame: duration of a frame, s). Returns the plotly FigureWidget and the player."""
    fig, playback = trajectory_figure(trajectory, times, phrases, cloud, phrase_labels, colors, title)
    fig = go.FigureWidget(fig)

    # the song below: its spectrogram with its phrases (a figure of its own, not pyplot's current one) and a player,
    # the position of the playback shown on the trajectory
    end = start + len(audio) / rate
    fig_spec = Figure(figsize=(WIDTH / 100, 3))
    ax = fig_spec.subplots()
    fig_spec.subplots_adjust(left=0.05, right=0.99, top=0.97, bottom=0.17)
    draw_spectrogram(ax, audio, rate, start=start)
    draw_phrase_band(ax, phrases, colors, min_width=0.01 * (end - start))
    ax.set_xlim(start, end)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.set_xlabel("time in the song (s)")
    player = figure_player(fig_spec, ax, audio, rate, start)
    first_frame = round(times[0] / frame)

    def follow(change):
        """The position of the playback on the trajectory (the frame of its time, within the sung part)."""
        f = int(np.clip(round(change["new"] / frame) - first_frame, 0, len(trajectory) - 1))
        with fig.batch_update():
            fig.data[playback].x, fig.data[playback].y, fig.data[playback].z = (
                [trajectory[f, 0]], [trajectory[f, 1]], [trajectory[f, 2]])

    player.observe(follow, names="position")
    return fig, player


def trajectory_explorer(trajectory_of_song, waves, phrases_of, embeddings, phrase_labels, wav_paths, frame, colors,
                        first_song, first_embedding, window, smooth):
    """Lists of the song (waves, first_song first) and of the space of the phrases (embeddings: name -> positions of
    the phrases, first_embedding first), and the view song_trajectory of the choice, drawn again at each change.
    trajectory_of_song(wave, embedding): the trajectory of the song in the space and the times of its frames;
    phrases_of: the phrases of each song; the audio of the song (wav_paths) from 0.3 s before its first phrase to
    0.3 s after its last one; window, smooth: the durations of its MFCC window and of its smoothing (in the title)."""
    song_choice = widgets.Dropdown(options=[(f"{w} ({len(phrases_of[w])} phrases)", w) for w in waves],
                                   value=first_song, description="song", layout=widgets.Layout(width="560px"))
    embedding_choice = widgets.Dropdown(options=list(embeddings), value=first_embedding, description="space",
                                        layout=widgets.Layout(width="220px"))
    view = widgets.VBox()

    def show(change=None):
        wave, embedding = song_choice.value, embedding_choice.value
        phrases = phrases_of[wave]
        trajectory, times = trajectory_of_song(wave, embedding)
        song, rate = denoised_song(wav_paths[wave], phrases)
        start = max(phrases[0][0] - 0.3, 0)
        audio = song[int(start * rate):int((phrases[-1][1] + 0.3) * rate)]
        view.children = song_trajectory(
            trajectory, times, phrases, embeddings[embedding], phrase_labels, audio, rate, start,
            frame, colors, title=f"{wave}: trajectory in the {embedding} of the phrases ({len(phrases)} phrases, MFCC "
                                 f"over {window} s, smoothed over {smooth} s)")

    for choice in (song_choice, embedding_choice):
        choice.observe(show, names="value")
    show()
    display(widgets.VBox([widgets.HBox([song_choice, embedding_choice]), view]))
