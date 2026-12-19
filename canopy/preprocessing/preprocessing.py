"""
Preprocessing of the recordings and of their annotations, shared by all the datasets (canopy.datasets.load reads the
files and calls it; nothing here reads a file):
  - the MFCC of the canary songs (canary_mfcc_config, songs_mfcc: 13 MFCC, their deltas and delta-deltas, with an
    optional floor of the dB, fixed floor per mel band and gain per band);
  - the phrases of a song from its annotated segments (song_phrases, build_phrase_sequences) and the boundaries between
    them (phrase_boundaries);
  - the train/test split of the songs and the folds of the cross-validation of the studies, by song or by day of
    recording (recording_day, split_canary_songs, cv_folds; CANOPY_SPLIT_BY_DAY=1: by day);
  - the scaling of the MFCC on the train songs (scaled).
"""
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.preprocessing import MinMaxScaler

from hag.datasets.preprocessing import scale_data

# Fixed so that the HPO (train split) and the final evaluation (test split) always see the same songs
CANARY_SPLIT_SEED = 0
# CANOPY_SPLIT_BY_DAY=1: the train/test split and the folds of the studies by day of recording instead of by song
# (split_canary_songs, cv_folds; the studies then named "days_...", canopy.settings)
SPLIT_BY_DAY = os.environ.get("CANOPY_SPLIT_BY_DAY") == "1"
# labels removed from the phrases of the songs by default (song_phrases): silences, noises, calls
IGNORED_LABELS = ("SIL", "TRASH", "call")
SILENCE_GAP = 0.005  # s, phrases further apart than this are separated by a silence (phrase_boundaries)
# sampling rate of the whole songs of marron1 (canopy.datasets.load.load_songs): the native one of all the recordings (not resampled), as Trouvain &
# Hinaut (ICANN 2021), MFCC up to 8 kHz
SONGS_SAMPLING_RATE = 44100


def canary_mfcc_config(sampling_rate):
    """
    MFCC features used for canary songs by Trouvain & Hinaut (ICANN 2021, ReservoirPy tutorial 3), given at 44.1 kHz:
    23 ms window, 11.6 ms hop, 500-8000 Hz, 13 MFCC + delta + delta-delta. Window sizes are rescaled to sampling_rate.
    """
    scale = sampling_rate / 44100
    return dict(sr=sampling_rate, n_mfcc=13, win_length=round(1024 * scale), hop_length=round(512 * scale),
                n_fft=round(2048 * scale), fmin=500, fmax=min(8000, sampling_rate / 2), lifter=40, deltas=True)


def songs_mfcc(audios, config, nb_jobs=-1, band_gains=None):
    """
    (T, features) MFCC of each audio (1D) with config (canary_mfcc_config: librosa arguments of the mel spectrogram and
    of the MFCC, "deltas" to append the delta and delta-delta features, and "top_db": floor of the dB at top_db below
    the maximum of the whole audio, librosa's default 80, None: no floor, the maximum depending on the whole audio, its
    future included; "band_floor": (mel bands) fixed floor of the dB of each mel band, the same for all the audios, absent:
    none). band_gains (with "band_floor"): one (mel bands) gain in dB for each audio, taken from the cells above the floor
    only, before the floor. (hag.datasets.spectral_decomposition.generate_multivariate_dataset of the canary branch of hag.)
    """
    from librosa import power_to_db
    from librosa.feature import delta, melspectrogram, mfcc

    def song_mfcc(audio, band_gain):
        mel = dict(config)
        add_deltas = mel.pop("deltas", False)
        top_db, band_floor = mel.pop("top_db", 80.0), mel.pop("band_floor", None)
        mfcc_args = {key: mel.pop(key) for key in ("sr", "n_mfcc", "dct_type", "norm", "lifter") if key in mel}
        with warnings.catch_warnings():
            # audios shorter than n_fft are zero-padded by librosa, which is fine: don't warn for each of them
            warnings.filterwarnings("ignore", message="n_fft=.* is too large for input signal")
            S = power_to_db(melspectrogram(y=audio, sr=mfcc_args.get("sr", 22050), **mel), top_db=top_db)
        if band_floor is not None:
            floor = band_floor[:, None].astype(S.dtype)
            if band_gain is not None:  # (the gain on the cells above the floor only: the background stays at the floor)
                S = np.where(S > floor, S - np.asarray(band_gain)[:, None], floor).astype(S.dtype)
            S = np.maximum(S, floor)
        features = mfcc(S=S, **mfcc_args)
        if add_deltas:
            features = np.concatenate([features, delta(features, mode="wrap"), delta(features, order=2, mode="wrap")])
        return features.T

    return Parallel(n_jobs=nb_jobs)(delayed(song_mfcc)(audio, gain) for audio, gain in zip(audios, band_gains or [None] * len(audios)))


def build_phrase_sequences(annotations, ignored_labels=("SIL", "TRASH"), merge_repeats=False, end_label=None):
    """
    Turn the phrase annotations into (current phrase, next label) pairs, song by song.

    Parameters:
    - annotations: DataFrame with columns "wave", "start", "end", "syll" (one row per annotated segment).
    - ignored_labels: labels removed from the sequence before pairing (they are neither inputs nor targets),
      e.g. A -> SIL -> B becomes the pair (A, B).
    - merge_repeats: if True, consecutive segments with the same label are merged into one phrase
      (A -> A -> B becomes A -> B). If False, A -> A is kept as a valid transition.
    - end_label: if given (e.g. "END"), the last phrase of each song gets this target; otherwise it is dropped.

    Returns a DataFrame with one row per instance: "wave", "start", "end", "current", "next".
    """
    pairs = []
    for wave, song in annotations.groupby("wave", sort=True):
        song = song.sort_values("start")
        song = song[~song["syll"].isin(ignored_labels)]
        phrases = list(song[["start", "end", "syll"]].itertuples(index=False, name=None))

        if merge_repeats:
            merged = []
            for start, end, label in phrases:
                if merged and merged[-1][2] == label:
                    merged[-1] = (merged[-1][0], end, label)
                else:
                    merged.append((start, end, label))
            phrases = merged

        for k, (start, end, label) in enumerate(phrases):
            if k + 1 < len(phrases):
                next_label = phrases[k + 1][2]
            elif end_label is not None:
                next_label = end_label
            else:
                continue
            pairs.append((wave, start, end, label, next_label))

    return pd.DataFrame(pairs, columns=["wave", "start", "end", "current", "next"])


def song_phrases(annotations, wave, ignored_labels=IGNORED_LABELS, merge_repeats=True):
    """[(start, end, label)] of the phrases of a song: segments of ignored_labels removed, repeated labels merged
    (merge_repeats False: the segments themselves, e.g. the syllables of other species)."""
    song = annotations[annotations["wave"] == wave].sort_values("start")
    song = song[~song["syll"].isin(ignored_labels)]
    phrases = []
    for start, end, label in song[["start", "end", "syll"]].itertuples(index=False, name=None):
        if merge_repeats and phrases and phrases[-1][2] == label:
            phrases[-1] = (phrases[-1][0], end, label)
        else:
            phrases.append((start, end, label))
    return phrases


def prediction_times(phrases, clean=True, horizon=0.0):
    """
    (times, starts) of the prediction points of the next phrase of a song of phrases [(start, end, label)]: times, the
    time before which the input may be heard at each point (len(phrases) + 1: before the first phrase, then after each
    phrase); starts, the time from which the phrase that ends at each point may be heard (-inf for the point before the
    first phrase).

    clean=False: the annotated times (the protocol of the results before 2026-12-19): the end of each phrase, the start
    of the first phrase, and the start of each phrase. Some annotated phrases overlap the next one (their last syllable
    ends after the first syllable of the next phrase starts: 344 of the 12 450 transitions of marron1, 107 of its 299 N
    -> S), so the input heard up to the annotated end then contains the start of the next phrase, and the input heard
    from the annotated start contains the end of the previous phrase.
    clean=True: no input of the next phrase before a point, and none of the previous phrase in the current one: the time
    of a point is the earliest of the end of its phrase and the start of the next one, and the start of a phrase is
    the latest of its start and the end of the previous phrase (overlapping phrases: their overlap belongs to neither).
    horizon (s): the points that many seconds earlier (the information available before the end of the phrase); the
    point before the first phrase is not moved.
    """
    times = [phrases[0][0]] + [end for _, end, _ in phrases]
    starts = [-np.inf] + [start for start, _, _ in phrases]
    if clean:
        for k in range(len(phrases) - 1):
            times[k + 1] = min(times[k + 1], phrases[k + 1][0])
            starts[k + 2] = max(starts[k + 2], phrases[k][1])
    if horizon:
        times = [times[0]] + [t - horizon for t in times[1:]]
    return np.array(times), np.array(starts)


def frame_before(times, delay, frame):
    """Index of the last frame whose window ends at times or before (centred frames of half-width delay, hop frame),
    -1 before the first one."""
    return np.maximum(np.floor((np.asarray(times) - delay) / frame).astype(int), -1)  # (as the points before 2026-12-19)


def frame_from(times, delay, frame):
    """Index of the first frame whose window starts at times or after (centred frames of half-width delay, hop frame)."""
    return np.maximum(np.ceil((np.asarray(times) + delay) / frame - 1e-9).astype(int), 0)


def phrase_boundaries(phrases):
    """[(time, silence)] of the boundaries between the phrases [(start, end, label)] of a song: end of each phrase but
    the last, and whether a silence (more than SILENCE_GAP) separates it from the next one."""
    return [(prev[1], nxt[0] - prev[1] > SILENCE_GAP) for prev, nxt in zip(phrases[:-1], phrases[1:])]


# months of the names of the recordings of marron1 (..._May_27_2016_...)
MONTHS = {name: k for k, name in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                            "September", "October", "November", "December"], start=1)}


def recording_day(wave):
    """Day of recording of a song, "YYYY-MM-DD", from its name: ..._May_27_2016_... (marron1) or ..._2018_05_10_...
    (the other canaries: llb3, llb11, llb16, markowitz1 to 6)."""
    name = Path(str(wave)).name
    match = re.search(r"_([A-Z][a-z]+)_(\d{1,2})_(\d{4})_", name)
    if match and match.group(1) in MONTHS:
        return f"{match.group(3)}-{MONTHS[match.group(1)]:02d}-{int(match.group(2)):02d}"
    match = re.search(r"_((?:19|20)\d{2})_(\d{2})_(\d{2})(?=_|\.|$)", name)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    raise ValueError(f"{wave}: no day of recording in its name")


def split_canary_songs(waves, test_split=0.2, seed=CANARY_SPLIT_SEED, by_day=None):
    """
    Train/test split of the canary songs: by song (GroupShuffleSplit: test_split of the songs in the test set), or, with
    by_day (default SPLIT_BY_DAY), by day of recording (recording_day): the days, in a random order (seed), go to the
    test set as long as each one brings it closer to test_split of the songs, the songs of a day all in the same set
    (canopy.studies.next_phrase.analysis.splits: the reservoirs and their lead over the n-grams are the same with both).
    waves: song of each instance (or the song names). Returns the sorted train and test songs.
    """
    if not (SPLIT_BY_DAY if by_day is None else by_day):
        waves = np.asarray(waves)
        train_index, test_index = next(GroupShuffleSplit(n_splits=1, test_size=test_split, random_state=seed).split(waves, groups=waves))
        return sorted(set(waves[train_index])), sorted(set(waves[test_index]))
    songs = sorted(set(np.asarray(waves).tolist()))
    days = pd.Series({wave: recording_day(wave) for wave in songs})
    counts = days.value_counts().sort_index()
    target, test_days, n = test_split * len(songs), [], 0
    for day in np.random.default_rng(seed).permutation(counts.index.to_numpy()):
        if n >= target or (test_days and abs(n + counts[day] - target) >= abs(n - target)):
            break
        test_days.append(day)
        n += counts[day]
    test = set(days[days.isin(test_days)].index)
    return sorted(set(songs) - test), sorted(test)


def cv_folds(train_songs, n_folds, seed):
    """Folds of the cross-validation of the studies on the train songs: by song (KFold shuffled with seed), or, with
    SPLIT_BY_DAY, by day of recording (GroupKFold: the songs of a day in the same fold, the folds about as large).
    Returns [(indices of the fit songs, indices of the validation songs)] into train_songs."""
    if SPLIT_BY_DAY:
        return list(GroupKFold(n_folds).split(train_songs, groups=[recording_day(wave) for wave in train_songs]))
    return list(KFold(n_folds, shuffle=True, random_state=seed).split(train_songs))


def scaled(songs, train_songs):
    """The songs with their MFCC MinMax-scaled (0, 1) on the train songs."""
    other_songs = [w for w in songs if w not in set(train_songs)]
    train, _, other = scale_data([songs[w]["mfcc"] for w in train_songs], None,
                                 [songs[w]["mfcc"] for w in other_songs], MinMaxScaler(feature_range=(0, 1)), True)
    for wave, mfcc in zip(train_songs + other_songs, train + other):
        songs[wave]["mfcc"] = mfcc
    return songs
