"""
Number of syllables of each phrase of a canary (CANOPY_DATASET, default marron1), for the reservoirs that read one
syllable per step (canopy.studies.next_phrase.syllable_labels.task).
  - marron1 and markowitz1 to 6 are annotated by phrase (repetitions of a syllable): the syllables of a phrase are found
    in the audio as for the GAN of the syllables (canopy.studies.syllable_generation.syllables: threshold crossings of
    the smoothed power of the song, the threshold relative to the level of the phrase), and a phrase where none is
    found counts one syllable;
  - llb3, llb11 and llb16, and cohen2020_1 to 3 (no audio), are annotated by syllable: the syllables of a phrase are its
    annotated segments.
Phrases: those of the next phrase (canopy.preprocessing.preprocessing.song_phrases: the ignored labels removed, SIL and TRASH for
marron1 with its calls, those of canopy.datasets.load for the others, and the repeated labels merged), in
their order in the song.

Result: outputs/next_phrase/syllable_labels/analysis/syllable_counts.csv (<dataset>_syllable_counts.csv for another canary),
one row per phrase: wave, phrase (index in the song), label, start and end (s), n_syllables, detected (syllables found
or annotated, before the minimum of one).

Usage: [CANOPY_DATASET=markowitz1] python -m canopy.studies.next_phrase.syllable_labels.segmentation
"""
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from canopy.datasets.load import (DATASETS as VOCALIZATIONS, DATASETS_DIR, annotations_of_songs,
                                  download_canary_if_needed)
from canopy.preprocessing.preprocessing import song_phrases
from canopy.settings import DATASET_NAME
from canopy.studies.next_phrase.syllable_labels.task import COUNTS
from canopy.studies.syllable_generation.syllables import SAMPLING_RATE, smoothed_power, syllable_bounds

IGNORED = ("SIL", "TRASH")  # (the phrases of the next phrase of marron1 with the calls)


def song_counts(path, phrases):
    """[(phrase index, label, start, end, syllables found)] of the phrases [(start, end, label)] of the song at path."""
    audio, rate = sf.read(path, dtype="float64", always_2d=True)  # (44.1 kHz for marron1, 48 kHz for markowitz1 to 6)
    power = smoothed_power(resample_poly(audio.mean(axis=1), SAMPLING_RATE // 100, rate // 100))
    rows = []
    for k, (start, end, label) in enumerate(phrases):
        # (a start slightly before 0 in a few annotations of markowitz1 and 4: from the start of the recording)
        first, last = max(int(start * SAMPLING_RATE), 0), min(int(end * SAMPLING_RATE), len(power))
        found = len(syllable_bounds(power[first:last])[0]) if last - first > 1 else 0
        rows.append((k, label, start, end, found))
    return rows


if __name__ == "__main__":
    if DATASET_NAME == "marron1":
        _, audio_dir = download_canary_if_needed()
        annotations, ignored = annotations_of_songs(), IGNORED
    else:  # (another canary: its recordings and their annotations in canopy/datasets/data/<dataset>, canopy.datasets.load)
        audio_dir = DATASETS_DIR / DATASET_NAME
        annotations = pd.concat([pd.read_csv(f, usecols=["wave", "start", "end", "syll"]) for f in sorted(audio_dir.glob("*.csv"))],
                                ignore_index=True)
        annotations["syll"] = annotations["syll"].astype(str)
        ignored = VOCALIZATIONS[DATASET_NAME].ignored_labels
    paths = {path.name: path for path in audio_dir.rglob("*.wav")}
    # (the annotated recordings with their audio; all of them for a canary of annotations without audio)
    waves = sorted(set(annotations["wave"]) & set(paths)) if VOCALIZATIONS[DATASET_NAME].mfcc is not None else sorted(set(annotations["wave"]))
    if DATASET_NAME.startswith(("llb", "cohen2020")):
        # annotated by syllable: the phrases of song_phrases (ignored labels removed, the consecutive segments of the
        # same label merged), each counting the segments merged into it
        by_song = []
        for w in waves:
            song = annotations[annotations["wave"] == w].sort_values("start")
            phrases = []  # ([phrase index, label, start, end, syllables])
            for start, end, label in song[~song["syll"].isin(ignored)][["start", "end", "syll"]].itertuples(index=False, name=None):
                if phrases and phrases[-1][1] == label:
                    phrases[-1][3], phrases[-1][4] = end, phrases[-1][4] + 1
                else:
                    phrases.append([len(phrases), label, start, end, 1])
            by_song.append([tuple(phrase) for phrase in phrases])
    else:  # annotated by phrase: the syllables found in the audio
        by_song = Parallel(n_jobs=-1)(delayed(song_counts)(paths[w], song_phrases(annotations, w, ignored)) for w in waves)
    table = pd.DataFrame([(w, *row) for w, rows in zip(waves, by_song) for row in rows],
                         columns=["wave", "phrase", "label", "start", "end", "detected"])
    table["n_syllables"] = table["detected"].clip(lower=1)
    COUNTS.parent.mkdir(parents=True, exist_ok=True)
    table[["wave", "phrase", "label", "start", "end", "n_syllables", "detected"]].to_csv(COUNTS, index=False)
    rates = table["detected"] / (table["end"] - table["start"])
    print(f"{len(waves)} songs, {len(table)} phrases, {table['n_syllables'].sum()} syllables "
          f"({table['n_syllables'].median():.0f} per phrase in median); no syllable found in {(table['detected'] == 0).sum()} "
          f"phrases; median rate {rates.median():.1f} syllables/s")
    print(table.groupby("label")["n_syllables"].median().sort_values().to_string())
    print("Saved to", COUNTS)
