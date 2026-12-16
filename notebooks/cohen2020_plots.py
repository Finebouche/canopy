"""
Figures of the notebook "4. Neurones de HVC" (in notebooks/), on the calcium signals of the HVC neurons of Cohen et al.
2020 (canopy/datasets/data/cohen2020, downloaded by canopy.datasets.download_cohen2020): the df/f of every ROI along one
recording with its annotated phrases, the mean df/f of each ROI during each phrase type of a day, and the df/f of one
ROI around the onset of every occurrence of a phrase type, sorted by the phrase sung before.

The notebook reads the files and computes the tables; it calls a function of this module for each figure, which shows it. Its first
cell puts notebooks/ on sys.path, e.g.

    from cohen2020_plots import recording_figure
    recording_figure(dff, times, phrases, title)
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps


def label_colours(labels):
    """One colour per phrase label (20 colours, in the order of the sorted labels)."""
    return {label: colormaps["tab20"](k % 20) for k, label in enumerate(sorted(set(labels)))}


def recording_figure(dff, times, phrases, title, colours=None):
    """The df/f of every ROI along one recording: as an image (one row per ROI), then as traces (one per ROI, each one
    shifted down), with the phrases as coloured bands and their labels above. dff: (ROIs, frames); times: (frames,) in
    seconds; phrases: DataFrame with the columns label, start and end (seconds)."""
    colours = colours or label_colours(phrases.label)
    high = np.percentile(dff, 99.5)
    fig = plt.figure(figsize=(11, 1.6 + 0.42 * len(dff)), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1, 2.2])
    top.imshow(dff, aspect="auto", extent=[times[0], times[-1], len(dff) - 0.5, -0.5], cmap="magma", vmin=0, vmax=high, interpolation="nearest")
    top.set_ylabel("ROI")
    top.set_title(title, fontsize=10)
    for k, trace in enumerate(dff):
        bottom.plot(times, trace - k * high, lw=0.6, color="black")
    for phrase in phrases.itertuples():
        bottom.axvspan(phrase.start, phrase.end, color=colours[phrase.label], alpha=0.25, lw=0)
        bottom.text((phrase.start + phrase.end) / 2, 1.4 * high, str(phrase.label), ha="center", va="bottom", fontsize=7, color=colours[phrase.label])
    bottom.set_ylim(-len(dff) * high, 2.4 * high)
    bottom.set_yticks([-k * high for k in range(len(dff))], [str(k) for k in range(len(dff))])
    bottom.set_xlim(times[0], times[-1])
    bottom.set_xlabel("temps (s)")
    bottom.set_ylabel("df/f de chaque ROI")
    plt.show()


def activity_figure(activity, counts, title):
    """The mean df/f of each ROI (rows) during each phrase type (columns) of a day, with the number of occurrences of
    each type under its label. activity: DataFrame (ROIs, labels); counts: Series by label."""
    fig = plt.figure(figsize=(max(6, 0.45 * activity.shape[1] + 2), max(2.5, 0.3 * len(activity) + 1.4)), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(activity.to_numpy(), aspect="auto", cmap="magma", vmin=0, interpolation="nearest")
    ax.set_xticks(range(activity.shape[1]), [f"{label}\n{counts[label]}" for label in activity.columns], fontsize=7)
    ax.set_yticks(range(len(activity)), activity.index, fontsize=7)
    ax.set_xlabel("type de phrase, et nombre d'occurrences")
    ax.set_ylabel("ROI")
    ax.set_title(title, fontsize=10)
    fig.colorbar(image, ax=ax, label="df/f moyen pendant la phrase", fraction=0.03, pad=0.01)
    plt.show()


def raster_figure(traces, window, before, durations, title, colours=None):
    """The df/f of one ROI around the onset of every occurrence of a phrase type, one row per occurrence, sorted by the
    phrase sung before (the coloured strip on the left, with its label), then by duration; the white ticks mark the end
    of each occurrence. Below, the mean trace for each previous phrase. traces: (occurrences, frames); window: the times
    of the frames relative to the onset (seconds); before: the label of the previous phrase of each occurrence;
    durations: of each occurrence (seconds)."""
    colours = colours or label_colours(before)
    order = np.lexsort((durations, before))
    traces, before, durations = traces[order], np.asarray(before)[order], np.asarray(durations)[order]
    fig = plt.figure(figsize=(8.5, 3.4 + 0.06 * len(traces)), layout="constrained")
    strip, raster, _, mean = fig.subplots(2, 2, width_ratios=[1, 30], height_ratios=[max(1.6, 0.06 * len(traces)), 1.4]).ravel()
    raster.imshow(traces, aspect="auto", extent=[window[0], window[-1], len(traces), 0], cmap="magma", vmin=0, vmax=np.nanpercentile(traces, 99.5), interpolation="nearest")
    raster.axvline(0, color="white", lw=0.8, ls=(0, (2, 2)))
    raster.scatter(durations, np.arange(len(traces)) + 0.5, s=6, marker="|", color="white", linewidths=0.8)
    raster.set_xlim(window[0], window[-1])
    raster.set_yticks([])
    raster.set_xticklabels([])
    raster.set_title(title, fontsize=10)
    strip.imshow(np.array([colours[label] for label in before])[:, None, :], aspect="auto", extent=[0, 1, len(traces), 0], interpolation="nearest")
    for label in dict.fromkeys(before):
        rows = np.flatnonzero(before == label)
        strip.text(-0.3, rows.mean() + 0.5, str(label), ha="right", va="center", fontsize=7, color=colours[label])
        mean.plot(window, np.nanmean(traces[rows], axis=0), color=colours[label], lw=1.2, label=f"{label} ({len(rows)})")
    strip.set_xticks([])
    strip.set_yticks([])
    strip.set_ylabel("phrase précédente", labelpad=24, fontsize=8)
    _.axis("off")
    mean.axvline(0, color="gray", lw=0.8, ls=(0, (2, 2)))
    mean.set_xlim(window[0], window[-1])
    mean.set_xlabel("temps depuis le début de la phrase (s)")
    mean.set_ylabel("df/f moyen")
    mean.legend(title="phrase précédente", fontsize=7, title_fontsize=7, ncols=4, frameon=False, loc="upper left")
    plt.show()
