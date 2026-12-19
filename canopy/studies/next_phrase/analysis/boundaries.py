"""
The boundaries between the phrases and the input heard at the prediction points of the next phrase, on the ten
canaries (from their phrase tables, canopy.studies.next_phrase.analysis.annotations: no audio needed).

The prediction point of a phrase is the last MFCC frame whose window ends before a time t (the windows are centred,
canopy.studies.next_phrase.audio.task). Until 2026-12-19, t was the annotated end of the phrase. Some annotated phrases
overlap the next one: the first syllable of the next phrase starts before the last syllable of the current one ends
(annotations made syllable by syllable, or a new phrase that starts during the last note of the previous one). At those
transitions, the window of the point holds the start of the next phrase, the very thing to predict. The corrected
protocol (CANOPY_CLEAN_BOUNDARIES=1, canopy.preprocessing.preprocessing.prediction_times) takes the earliest of the end of the
phrase and the start of the next one, and starts each phrase after the end of the previous one (for the reservoirs run
on the current phrase alone).

For each canary: every transition between two phrases (the points before the first phrase and after the last one are
not concerned), whether the window of its point under the annotated protocol reaches into the next phrase, and by how
much, and the same under the corrected protocol (never, which the tests check: tests/test_boundaries.py).

Results, in outputs/next_phrase/audio/analysis/:
  - boundaries_transitions.csv.gz: one row per transition of the ten canaries (canary, wave, index, test, current, next,
    end, next_start, overlap: the end minus the start of the next phrase in s, positive when they overlap,
    window_end_annotated and window_end_clean: the end of the window of the point in s, leak_annotated and leak_clean:
    whether it goes beyond the start of the next phrase, leak_ms: by how many ms; next_window_start_annotated and
    next_window_start_clean, start_leak_annotated and start_leak_clean: the start of the window of the first frame of
    the next phrase for the reservoirs on the current phrase only, and whether it holds the end of this phrase);
  - boundaries_summary.csv: by canary, the transitions, those whose window reached into the next phrase (all songs and
    test songs), the median and largest overlap, and the phrases whose first frame (current phrase only) holds the end
    of the previous phrase (start_leaking, start_leaking_clean);
  - boundaries_pairs.csv: the same by canary and pair of phrase types (current, next), the pairs with at least one;
  - figures/boundaries_<canary>_<wave>.png (with the audio of the canary, python -m ... spectrograms): the spectrogram
    around a few overlapping transitions, with the annotated phrases, the annotated end and the corrected time.
Usage: python -m canopy.studies.next_phrase.analysis.boundaries [spectrograms]
"""
import sys

import numpy as np
import pandas as pd

from canopy.datasets.load import DATASETS
from canopy.preprocessing.preprocessing import frame_before, frame_from, prediction_times
from canopy.settings import outputs_dir
from canopy.studies.next_phrase.analysis.annotations import CANARIES, songs as table_songs

FOLDER = outputs_dir("next_phrase", "analysis")


def window(dataset):
    """(half-width of the MFCC window, hop) in s of a canary."""
    mfcc = DATASETS[dataset].mfcc
    return mfcc["win_length"] / 2 / mfcc["sr"], mfcc["hop_length"] / mfcc["sr"]


def transitions(dataset):
    """One row per transition between two phrases of a canary (see the docstring of the module)."""
    songs, train_songs, test_songs, _ = table_songs(dataset)
    delay, hop = window(dataset)
    test = set(test_songs)
    rows = []
    for w in train_songs + test_songs:
        phrases = songs[w]["next_phrases"]
        ends = {}
        for clean in (False, True):
            times, _ = prediction_times(phrases, clean)
            ends[clean] = frame_before(times, delay, hop) * hop + delay  # (the end of the window of each point)
        for k in range(len(phrases) - 1):
            (_, end, label), (next_start, _, next_label) = phrases[k], phrases[k + 1]
            # (the first frame of the next phrase for the reservoirs on the current phrase only: the frame of its
            # annotated start, whose window starts half a window earlier, or the first one after the end of this phrase)
            first_annotated = np.floor(next_start / hop) * hop - delay
            first_clean = frame_from(max(next_start, end), delay, hop) * hop - delay
            rows.append(dict(canary=dataset, wave=w, index=k + 1, test=w in test, current=label, next=next_label, end=end,
                             next_start=next_start, overlap=end - next_start,
                             window_end_annotated=ends[False][k + 1], window_end_clean=ends[True][k + 1],
                             next_window_start_annotated=first_annotated, next_window_start_clean=first_clean))
    rows = pd.DataFrame(rows)
    for protocol in ("annotated", "clean"):
        rows[f"leak_{protocol}"] = rows[f"window_end_{protocol}"] > rows.next_start + 1e-9
    rows["leak_ms"] = 1000 * np.maximum(rows.window_end_annotated - rows.next_start, 0)
    # (the reservoirs on the current phrase only: does the first window of the next phrase hold the end of this one?)
    for protocol in ("annotated", "clean"):
        rows[f"start_leak_{protocol}"] = rows[f"next_window_start_{protocol}"] < rows.end - 1e-9
    return rows


def summaries(rows):
    """(by canary, by canary and pair of phrase types) of the transitions of transitions()."""
    by_canary = rows.groupby("canary", sort=False).apply(lambda g: pd.Series(dict(
        transitions=len(g), overlapping=int((g.overlap > 0).sum()), leaking=int(g.leak_annotated.sum()),
        test_transitions=int(g.test.sum()), test_leaking=int(g[g.test].leak_annotated.sum()),
        leaking_share=g.leak_annotated.mean(), median_leak_ms=g.leak_ms[g.leak_annotated].median(),
        max_leak_ms=g.leak_ms.max(), leaking_clean=int(g.leak_clean.sum()),
        start_leaking=int(g.start_leak_annotated.sum()), start_leaking_clean=int(g.start_leak_clean.sum())))).reset_index()
    pairs = rows.groupby(["canary", "current", "next"], sort=False).apply(lambda g: pd.Series(dict(
        transitions=len(g), leaking=int(g.leak_annotated.sum()),
        median_leak_ms=g.leak_ms[g.leak_annotated].median() if g.leak_annotated.any() else 0.0))).reset_index()
    pairs = pairs[pairs.leaking > 0].sort_values(["canary", "leaking"], ascending=[True, False])
    pairs["leaking_share"] = pairs.leaking / pairs.transitions
    return by_canary, pairs


def spectrograms(dataset, wave, rows, around=0.6):
    """Spectrograms around the overlapping transitions of a song (figures/boundaries_<canary>_<wave>.png)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from librosa import amplitude_to_db, stft

    from canopy.datasets.load import recordings_of
    from canopy.studies.next_phrase.analysis.annotations import songs as phrase_songs
    audio, rate = sf.read(recordings_of(dataset)[wave], dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    phrases = phrase_songs(dataset)[0][wave]["next_phrases"]
    cases = rows[(rows.wave == wave) & rows.leak_annotated]
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 3.4), facecolor="#fcfcfb", squeeze=False)
    for ax, (_, case) in zip(axes[0], cases.iterrows()):
        a, b = max(case.next_start - around, 0), min(case.end + around, len(audio) / rate)
        segment = audio[int(a * rate):int(b * rate)]
        spectrum = amplitude_to_db(np.abs(stft(segment, n_fft=1024, hop_length=128)), ref=np.max)
        ax.imshow(spectrum, origin="lower", aspect="auto", cmap="Greys", vmin=-70, vmax=0,
                  extent=(a, b, 0, rate / 2 / 1000))
        ax.set_ylim(0, 10)
        for start, end, label in phrases:
            if end > a and start < b:
                ax.plot([max(start, a), min(end, b)], [9.3, 9.3] if label == case.current else [8.6, 8.6], lw=4,
                        color="#4a3aa7" if label == case.current else "#eb6834", solid_capstyle="butt")
                ax.text(max(start, a) + 0.01, 9.3 if label == case.current else 8.6, label, fontsize=8, va="bottom")
        ax.axvline(case.end, color="#c42d2d", lw=1, ls="--", label="annotated end")
        ax.axvline(case.next_start, color="#1baf7a", lw=1, label="start of the next phrase (corrected time)")
        ax.axvspan(case.window_end_annotated - 2 * window(dataset)[0], case.window_end_annotated, color="#c42d2d", alpha=0.15,
                   label="window of the point (annotated)")
        ax.set_title(f"{case.current} → {case.next}, overlap {1000 * case.overlap:.0f} ms", fontsize=9, loc="left")
        ax.set_xlabel("time in the song (s)", fontsize=8)
        ax.set_ylabel("kHz", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=6, loc="lower left", frameon=False)
    fig.tight_layout()
    folder = outputs_dir("next_phrase", "figures")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"boundaries_{dataset}_{wave.removesuffix('.wav')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    rows = pd.concat([transitions(dataset) for dataset in CANARIES], ignore_index=True)
    by_canary, pairs = summaries(rows)
    pd.set_option("display.width", 220)
    print(by_canary.round(4).to_string(index=False))
    print(pairs.groupby("canary", sort=False).head(5).round(3).to_string(index=False))
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows.to_csv(FOLDER / "boundaries_transitions.csv.gz", index=False)
    by_canary.to_csv(FOLDER / "boundaries_summary.csv", index=False)
    pairs.to_csv(FOLDER / "boundaries_pairs.csv", index=False)
    print("Saved to", FOLDER / "boundaries_summary.csv")
    if sys.argv[1:] == ["spectrograms"]:
        from canopy.datasets.load import recordings_of
        for dataset in CANARIES:
            try:
                available = recordings_of(dataset)
            except Exception:
                continue
            leaking = rows[(rows.canary == dataset) & rows.leak_annotated & rows.wave.isin(available)]
            if leaking.empty:
                continue
            # the test song with the most overlapping transitions, at most three of them shown
            wave = leaking[leaking.test].wave.value_counts().index[0] if leaking.test.any() else leaking.wave.iloc[0]
            if dataset == "marron1":
                wave = "176_marron1_May_27_2016_48919690.wav"  # (the example of the review: N then S)
            shown = rows[(rows.wave == wave) & rows.leak_annotated].head(3)
            print("Saved to", spectrograms(dataset, wave, shown))
