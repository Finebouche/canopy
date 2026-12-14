"""
Loading of the datasets, one call for all of them: load_dataset(dataset=...) gives the recordings of a dataset of
DATASETS with their MFCC, their phrases and their train/test split. The data are in DATASETS_DIR
(canopy/datasets/data, apart from the code of this package), one folder per dataset.

marron1 (CANARY_DIR): the canary M1 of Giraudon et al. 2021 (M1-2016-spring, https://zenodo.org/records/6521932). Canary
songs are sequences of phrases (A -> A -> B -> C ...), annotated segment by segment (phrases, calls, silences SIL and
noises TRASH). Its annotations (ANNOTATIONS_DIR, tracked) are those of the Zenodo record corrected, and its audio is
downloaded from Zenodo into CANARY_DIR / "audio" (~855 MB, canopy.datasets.download_giraudon2021). Its MFCC are cached
in CANARY_DIR with their variants (FEATURES_CACHE and the caches after it: without floor of the dB, denoised, with a
fixed floor per mel band, with the gain of each day of recording).

The other datasets, each in its own folder of DATASETS_DIR (not tracked), hold their recordings (WAV) and their
annotations (a CSV for each recording, columns "wave", "start", "end", "syll", one row per annotated segment):
  - bengalese_gy6or6: songs of the Bengalese finch gy6or6 (32 kHz, 113 songs, 11 syllables);
  - kerguelen2014: blue and fin whale calls at Kerguelen in 2014 (250 Hz, 167 recordings of an hour, 3 calls);
  - llb3: songs of the canary llb3 (44.1 kHz, 2655 songs, 20 syllables, silences SIL);
  - llb11, llb16: songs of the canaries llb11 and llb16, of the same dataset as llb3 (Cohen 2022, Zenodo 5956980:
    canopy.datasets.convert_cohen2022 converts its archives to this format);
  - markowitz1 to markowitz6: songs of six Waterslager canaries annotated by phrase (Markowitz et al. 2013, 48 kHz,
    331 to 819 songs and 17 to 26 phrase types each, TRASH the unidentified phrases: canopy.datasets.convert_markowitz2013
    converts the folder shared by its authors to this format);
  - mouse_usv: ultrasonic vocalizations of mice (300 kHz, 51 recordings, a single label: no label to check).
Their features: 13 MFCC and their deltas and delta-deltas (songs_mfcc) without floor of the dB, with a window and a band
of frequencies suited to the species (DATASETS), cached in the folder of the dataset (mfcc_no_floor.pkl).

Besides load_dataset: the annotations and the recordings of a dataset (annotations_of, recordings_of), the phrases of a
song (song_phrases, build_phrase_sequences, phrase_boundaries), the train/test split and the folds of the studies
(split_canary_songs, cv_folds, by song or by day of recording), the MFCC (canary_mfcc_config, songs_mfcc) and their
corrections on marron1 (mel_band_floor, day_band_gains, day_gains), and two forms of marron1 with its audio: whole songs
(load_songs) and one instance per phrase whose target is the label of the next phrase (load_canary_dataset, the Canary
task of hag). Listening without the background noise: canopy.datasets.denoising.
"""
import os
import pickle
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder

from canopy.datasets import download_giraudon2021
from hag.datasets.preprocessing import scale_data

DATASETS_DIR = Path(__file__).resolve().parent / "data"  # (the data of all the datasets, apart from the code of this package)
CANARY_DIR = DATASETS_DIR / "marron1"  # (tracked: the annotations only)
# The annotations of the Zenodo record, corrected. The annotations of 5 songs (172, 290, 365, 418, 430) are late on
# their audio in the record (all their phrases sound like the label of a later one; their audio was probably cut at the
# start after the annotation): shifted by -0.810, -0.990, -1.715, -1.980 and -1.380 s, estimated by the alignment of
# their annotated segments (SIL and TRASH excepted) with the energy of the song between 500 and 8000 Hz, corrected by
# the bias of this alignment on 100 other songs (+0.030 s, standard deviation 0.012 s); a kNN of the MFCC of the
# phrases of the other songs agrees with 98-100 % of their labels after the shift (0-5 % before). Times clipped at 0,
# segments ending before 0 removed. And 21 phrases relabeled as the label they sound like (outliers in the UMAP and the
# t-SNE of the mean MFCC of the phrases, checked by ear: notebook "1. Exploration"), then 41 more segments relabeled
# by hand (2026-11, mostly A -> X, J2 -> B2 and J1 -> B1; same times).
ANNOTATIONS_DIR = CANARY_DIR / "annotations"

# Fixed so that the HPO (train split) and the final evaluation (test split) always see the same songs
CANARY_SPLIT_SEED = 0
# CANOPY_SPLIT_BY_DAY=1: the train/test split and the folds of the studies by day of recording instead of by song
# (split_canary_songs, cv_folds; the studies then named "days_...", canopy.settings)
SPLIT_BY_DAY = os.environ.get("CANOPY_SPLIT_BY_DAY") == "1"
# labels removed from the phrases of the songs by default (song_phrases): silences, noises, calls
IGNORED_LABELS = ("SIL", "TRASH", "call")
SILENCE_GAP = 0.005  # s, phrases further apart than this are separated by a silence (load_songs)
# sampling rate of the whole songs of load_songs: the native one of all the recordings (not resampled), as Trouvain &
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


@dataclass(frozen=True)
class Vocalizations:
    """Settings of a dataset: mfcc, the librosa arguments of its MFCC (songs_mfcc, at its
    sampling rate sr); merge_repeats, whether the consecutive segments of the same label are merged (canary phrases);
    spectrogram, (n_fft, hop_length, highest frequency in Hz) of the spectrograms shown; context, seconds of silence
    played before and after a segment, at most; speed, playback speed of the audio (sped up or slowed down to be
    audible and playable by a browser: infrasounds, ultrasounds); denoise, whether the audio listened to is denoised by
    default (canopy.datasets.denoising)."""
    mfcc: dict
    merge_repeats: bool = False
    spectrogram: tuple = (1024, 256, 10000)
    context: float = 0.2
    speed: float = 1.0
    ignored_labels: tuple = field(default=("SIL",))
    denoise: bool = False


# the datasets: marron1, the other canaries and the other species
DATASETS = {
    "marron1": Vocalizations(dict(canary_mfcc_config(SONGS_SAMPLING_RATE), top_db=None), merge_repeats=True),
    "bengalese_gy6or6": Vocalizations(dict(sr=32000, n_mfcc=13, n_fft=512, win_length=512, hop_length=128, fmin=500,
                                           fmax=10000, n_mels=40, lifter=40, deltas=True, top_db=None), spectrogram=(512, 64, 10000), context=0.1),
    "kerguelen2014": Vocalizations(dict(sr=250, n_mfcc=13, n_fft=256, win_length=256, hop_length=64, fmin=10, fmax=125,
                                        n_mels=32, lifter=40, deltas=True, top_db=None), spectrogram=(256, 16, 125), context=5.0, speed=16.0, denoise=True),
    "llb3": Vocalizations(dict(canary_mfcc_config(44100), top_db=None), merge_repeats=True),
    "llb11": Vocalizations(dict(canary_mfcc_config(44100), top_db=None), merge_repeats=True),
    "llb16": Vocalizations(dict(canary_mfcc_config(44100), top_db=None), merge_repeats=True),
    **{f"markowitz{bird}": Vocalizations(dict(canary_mfcc_config(48000), top_db=None), merge_repeats=True, ignored_labels=("SIL", "TRASH")) for bird in range(1, 7)},
    "mouse_usv": Vocalizations(dict(sr=300000, n_mfcc=13, n_fft=1024, win_length=1024, hop_length=256, fmin=20000,
                                    fmax=120000, n_mels=64, lifter=40, deltas=True, top_db=None), spectrogram=(1024, 128, 125000), context=0.05, speed=1 / 16),
}

# the caches of the MFCC of marron1, by variant
FEATURES_CACHE = CANARY_DIR / f"boundary_features_{SONGS_SAMPLING_RATE}.pkl"
# MFCC without the floor at 80 dB below the maximum of the whole song (load_dataset(top_db=None))
NO_FLOOR_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor.pkl")
# the same MFCC of the recordings denoised (load_dataset(top_db=None, denoise=True)), with the settings of the denoising
# of visualisations/outils/make_clusters_canaris.py: window (s), noise subtracted (in mean powers), band below the song
# where the short noises are detected (Hz)
DENOISED_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor_denoised.pkl")
DENOISE_WINDOW, DENOISE_OVER, DENOISE_LOW_BAND = 0.023, 2.0, (150, 500)
# the same MFCC with a fixed floor of the dB of each mel band (load_dataset(top_db=None, band_floor=True)): over the train
# recordings with MIN_BACKGROUND background frames at least (outside their annotated segments, BACKGROUND_MARGIN frames
# away), a percentile of the BAND_FLOOR_FRAMES_PERCENTILEth percentile of the dB of these frames: BAND_FLOOR_PERCENTILES[0]
# for the bands under BAND_FLOOR_SPLIT (Hz), where the noise of some days of recording is (the level of the noisiest
# recordings), BAND_FLOOR_PERCENTILES[1] above, where the background is the same every day (the level of a usual recording,
# which raises the song less)
BAND_FLOOR_FRAMES_PERCENTILE, BAND_FLOOR_PERCENTILES, BAND_FLOOR_SPLIT, BACKGROUND_MARGIN, MIN_BACKGROUND = 95, (95, 50), 1300, 2, 50
BAND_FLOOR_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor_band_floor_{BAND_FLOOR_FRAMES_PERCENTILE}"
                                                     f"_{BAND_FLOOR_PERCENTILES[0]}_{BAND_FLOOR_PERCENTILES[1]}_{BAND_FLOOR_SPLIT}.pkl")
# the single gain of a day (day_gains, for the analyses): the level of a phrase is the DAY_GAIN_PERCENTILEth percentile
# over its frames of the dB of each mel band, averaged over the DAY_GAIN_BANDS bands where its class is the loudest; the
# classes with DAY_GAIN_MIN_PHRASES phrases at least; level = level of the class + gain of the day, fitted by
# DAY_GAIN_ITERATIONS alternate medians. The MFCC with the fixed floor and the gain of each day by mel band on the cells
# above it (load_dataset(top_db=None, band_floor=True, day_gain=True)) are cached in the file of the floor with
# _band_gain after _no_floor
DAY_GAIN_PERCENTILE, DAY_GAIN_BANDS, DAY_GAIN_MIN_PHRASES, DAY_GAIN_ITERATIONS = 90, 15, 100, 20
# (the gain of a day by mel band, day_band_gains: dB of the mean peak of a class above the median background for the class to
# count in a band, phrases of a day in a band for its gain there, bands its gains are averaged over)
DAY_BAND_GAIN_LOUD, DAY_BAND_GAIN_MIN_PHRASES, DAY_BAND_GAIN_SMOOTH = 15.0, 30, 9


def download_canary_if_needed():
    """(directory of the annotations, directory of the audio), the audio downloaded from Zenodo if this directory holds
    no recording (canopy.datasets.download_giraudon2021)."""
    audio_dir = CANARY_DIR / "audio"
    if not any(audio_dir.rglob("*.wav")):
        download_giraudon2021.download(audio_dir)
    return ANNOTATIONS_DIR, audio_dir


def annotations_of_songs():
    """Annotations of all the songs: one row per annotated segment, columns "wave", "start", "end", "syll"."""
    annotations_dir, _ = download_canary_if_needed()
    return pd.concat([pd.read_csv(f, index_col=0) for f in sorted(annotations_dir.rglob("*.csv"))])


def annotations_of(name):
    """Annotations of the recordings of the dataset name: one row per annotated segment, columns "wave", "start", "end",
    "syll" (marron1: annotations_of_songs; the other datasets: the CSV of each recording, the labels as strings)."""
    if name == "marron1":
        return annotations_of_songs()
    annotations = pd.concat([pd.read_csv(f, usecols=["wave", "start", "end", "syll"]) for f in sorted((DATASETS_DIR / name).glob("*.csv"))], ignore_index=True)
    annotations["syll"] = annotations["syll"].astype(str)
    return annotations


def recordings_of(name):
    """{wave: path} of the recordings (WAV) of the dataset name (marron1: its audio, downloaded from Zenodo if needed)."""
    audio_dir = download_canary_if_needed()[1] if name == "marron1" else DATASETS_DIR / name
    return {path.name: path for path in audio_dir.rglob("*.wav")}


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


def recording_mfcc(path, config):
    """MFCC (frames, 39) of the recording at path, at the sampling rate of config."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != config["sr"]:
        raise ValueError(f"{path.name}: {rate} Hz, not the {config['sr']} Hz of the MFCC of its dataset")
    return songs_mfcc([audio.mean(axis=1)], config, nb_jobs=1)[0].astype(np.float32)


def mfcc_cache(name):
    """Path of the cache of the MFCC without floor of the dB of the dataset name."""
    return NO_FLOOR_FEATURES_CACHE if name == "marron1" else DATASETS_DIR / name / "mfcc_no_floor.pkl"


def mfcc_cached(name):
    """Whether the MFCC of the dataset name are cached."""
    return mfcc_cache(name).exists()


def dataset_mfcc(name):
    """({wave: MFCC (frames, 39)}, frame duration (s)) of the recordings of the dataset name (not marron1), from
    its cache, computed and cached if missing."""
    settings, audio_dir, cache = DATASETS[name], DATASETS_DIR / name, mfcc_cache(name)
    if cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    paths = sorted(audio_dir.glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"No recording in {audio_dir}: extract the archive of {name} there")
    print(f"MFCC of the {len(paths)} recordings of {name} (cached in {cache}) ...", flush=True)
    features = Parallel(n_jobs=-1)(delayed(recording_mfcc)(path, settings.mfcc) for path in paths)
    mfccs, frame = {path.name: x for path, x in zip(paths, features)}, settings.mfcc["hop_length"] / settings.mfcc["sr"]
    with open(cache, "wb") as f:
        pickle.dump((mfccs, frame), f)
    return mfccs, frame


def day_gains(audios, config):
    """(gain of each day of recording (dB, by recording_day), phrases) from the recordings audios
    {wave: audio at SONGS_SAMPLING_RATE} of marron1 (config: canary_mfcc_config). The level of a phrase (SIL and TRASH are
    not phrases): the DAY_GAIN_PERCENTILEth percentile over its frames of the dB of each mel band, averaged over the
    DAY_GAIN_BANDS bands where its class is the loudest; the classes with DAY_GAIN_MIN_PHRASES phrases at least. level =
    level of the class + gain of the day, fitted by DAY_GAIN_ITERATIONS alternate medians, the gains centred on their
    median. phrases (wave, day, label, level, gain): each phrase with its level over that of its class, centred likewise
    (the gain of a day is the median of those of its phrases)."""
    import librosa
    annotations = annotations_of_songs()
    mel = {key: config[key] for key in ("win_length", "hop_length", "n_fft", "fmin", "fmax")}
    hop = config["hop_length"] / SONGS_SAMPLING_RATE

    def phrase_peaks(wave):
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=audios[wave], sr=SONGS_SAMPLING_RATE, **mel), top_db=None).T
        return [(wave, recording_day(wave), label, np.percentile(S[int(start / hop):max(int(end / hop), int(start / hop) + 1)], DAY_GAIN_PERCENTILE, axis=0))
                for start, end, label in song_phrases(annotations, wave, ("SIL", "TRASH"))]

    phrases = pd.DataFrame([peak for peaks in Parallel(n_jobs=-1)(delayed(phrase_peaks)(wave) for wave in audios) for peak in peaks],
                           columns=["wave", "day", "label", "peak"])
    phrases = phrases[phrases.groupby("label").label.transform("size") >= DAY_GAIN_MIN_PHRASES].reset_index(drop=True)
    for label, group in phrases.groupby("label"):
        spectra = np.vstack(group.peak)
        phrases.loc[group.index, "level"] = spectra[:, np.argsort(spectra.mean(axis=0))[-DAY_GAIN_BANDS:]].mean(axis=1)
    gains = pd.Series(0.0, index=sorted(phrases.day.unique()))
    for _ in range(DAY_GAIN_ITERATIONS):
        levels = (phrases.level - phrases.day.map(gains)).groupby(phrases.label).median()
        phrases["gain"] = phrases.level - phrases.label.map(levels)
        phrases["gain"] -= phrases.groupby("day").gain.median().median()
        gains = phrases.groupby("day").gain.median()
    return gains, phrases.drop(columns="peak")


def day_band_gains(audios, config):
    """(days, mel bands) gain of each day of recording in each mel band (dB, DataFrame by recording_day)
    from the recordings audios {wave: audio at SONGS_SAMPLING_RATE} of marron1 (config: canary_mfcc_config): a place of the
    microphone or of the bird changes the shape of the spectrum, not only its level. The peak of a phrase in a band (as
    day_gains: the DAY_GAIN_PERCENTILEth percentile over its frames, the classes with DAY_GAIN_MIN_PHRASES phrases at
    least) = level of its class in this band + gain of its day in this band, fitted band by band by DAY_GAIN_ITERATIONS
    alternate medians over the phrases of the classes that are loud in the band (their mean peak DAY_BAND_GAIN_LOUD dB at
    least above the background: the median over the recordings with MIN_BACKGROUND background frames, BACKGROUND_MARGIN
    frames away from the phrases, of the median dB of these frames). A day with fewer than DAY_BAND_GAIN_MIN_PHRASES such
    phrases in a band takes the value interpolated from the neighbouring bands; the gains of a day are then averaged over
    DAY_BAND_GAIN_SMOOTH bands (the response of a microphone or of a room is smooth) and centred on their median over the days."""
    import librosa
    from scipy.ndimage import uniform_filter1d
    annotations = annotations_of_songs()
    mel = {key: config[key] for key in ("win_length", "hop_length", "n_fft", "fmin", "fmax")}
    hop = config["hop_length"] / SONGS_SAMPLING_RATE

    def band_levels(wave):
        # (the peak of each phrase by band, and the median background of the recording by band)
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=audios[wave], sr=SONGS_SAMPLING_RATE, **mel), top_db=None)
        phrases = song_phrases(annotations, wave, ("SIL", "TRASH"))
        outside = np.ones(S.shape[1], bool)
        for start, end, _ in phrases:
            outside[max(int(np.floor(start / hop)) - BACKGROUND_MARGIN, 0):int(np.ceil(end / hop)) + BACKGROUND_MARGIN + 1] = False
        return ([(recording_day(wave), label, np.percentile(S[:, int(start / hop):max(int(end / hop), int(start / hop) + 1)], DAY_GAIN_PERCENTILE, axis=1))
                 for start, end, label in phrases], np.median(S[:, outside], axis=1) if outside.sum() >= MIN_BACKGROUND else None)

    by_song = Parallel(n_jobs=-1)(delayed(band_levels)(wave) for wave in audios)
    peaks = pd.DataFrame([peak for peaks, _ in by_song for peak in peaks], columns=["day", "label", "peak"])
    peaks = peaks[peaks.groupby("label").label.transform("size") >= DAY_GAIN_MIN_PHRASES].reset_index(drop=True)
    spectra, quiet = np.vstack(peaks.peak), np.median([background for _, background in by_song if background is not None], axis=0)
    loud = {label: spectra[group.index].mean(axis=0) >= quiet + DAY_BAND_GAIN_LOUD for label, group in peaks.groupby("label")}
    days = sorted(peaks.day.unique())
    gains = np.full((len(days), spectra.shape[1]), np.nan)
    for band in range(spectra.shape[1]):
        kept = peaks[peaks.label.map(lambda label: loud[label][band])]
        if kept.label.nunique() < 2:
            continue
        level, gain = pd.Series(spectra[kept.index, band], index=kept.index), pd.Series(0.0, index=days)
        for _ in range(DAY_GAIN_ITERATIONS):
            levels = (level - kept.day.map(gain)).groupby(kept.label).median()
            gain = (level - kept.label.map(levels)).groupby(kept.day).median().reindex(days)
            gain = (gain - gain.median()).fillna(0.0)
        gains[:, band] = np.where(kept.groupby("day").size().reindex(days).fillna(0) >= DAY_BAND_GAIN_MIN_PHRASES, gain, np.nan)
    gains = uniform_filter1d(pd.DataFrame(gains).interpolate(axis=1, limit_direction="both").to_numpy(), DAY_BAND_GAIN_SMOOTH, axis=1, mode="nearest")
    return pd.DataFrame(gains - np.median(gains, axis=0), index=pd.Index(days, name="day"))


def mel_band_floor(audios, config):
    """(mel bands) fixed floor of the dB of each mel band of the MFCC (config: canary_mfcc_config), from the recordings
    audios {wave: audio at SONGS_SAMPLING_RATE} of marron1 (the train songs): over those with MIN_BACKGROUND background
    frames at least (outside their annotated segments, SIL and TRASH are not segments, BACKGROUND_MARGIN frames away), a
    percentile of the BAND_FLOOR_FRAMES_PERCENTILEth percentile of the dB of these frames: BAND_FLOOR_PERCENTILES[0] for the
    bands under BAND_FLOOR_SPLIT (Hz), BAND_FLOOR_PERCENTILES[1] above."""
    import librosa
    annotations = annotations_of_songs()
    mel = {key: config[key] for key in ("win_length", "hop_length", "n_fft", "fmin", "fmax")}
    hop = config["hop_length"] / SONGS_SAMPLING_RATE

    def background_level(wave):
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=audios[wave], sr=SONGS_SAMPLING_RATE, **mel), top_db=None)
        outside = np.ones(S.shape[1], bool)
        for start, end in annotations[(annotations.wave == wave) & ~annotations.syll.isin(["SIL", "TRASH"])][["start", "end"]].to_numpy():
            outside[max(int(np.floor(start / hop)) - BACKGROUND_MARGIN, 0):int(np.ceil(end / hop)) + BACKGROUND_MARGIN + 1] = False
        return np.percentile(S[:, outside], BAND_FLOOR_FRAMES_PERCENTILE, axis=1) if outside.sum() >= MIN_BACKGROUND else None

    levels = [level for level in Parallel(n_jobs=-1)(delayed(background_level)(wave) for wave in audios) if level is not None]
    # (the centre of each mel band: the triangular filters of librosa go from one of these frequencies to the second next one)
    centres = librosa.mel_frequencies(n_mels=len(levels[0]) + 2, fmin=config["fmin"], fmax=config["fmax"])[1:-1]
    return np.where(centres < BAND_FLOOR_SPLIT, *(np.percentile(levels, q, axis=0) for q in BAND_FLOOR_PERCENTILES))


def scaled(songs, train_songs):
    """The songs with their MFCC MinMax-scaled (0, 1) on the train songs."""
    other_songs = [w for w in songs if w not in set(train_songs)]
    train, _, other = scale_data([songs[w]["mfcc"] for w in train_songs], None,
                                 [songs[w]["mfcc"] for w in other_songs], MinMaxScaler(feature_range=(0, 1)), True)
    for wave, mfcc in zip(train_songs + other_songs, train + other):
        songs[wave]["mfcc"] = mfcc
    return songs


def load_canary_dataset(test_split=0.2, seed=CANARY_SPLIT_SEED, target_sampling_rate=16000, ignored_labels=("SIL", "TRASH"),
                        merge_repeats=False, end_label=None):
    """
    Load the canary dataset as a next-phrase classification problem (the Canary task of hag).

    The train/test split is done by song, so that phrases of the same song never end up on both sides.

    Returns:
    - sampling_rate: sampling rate of the returned audio.
    - X_train, X_test: lists of (T, 1) float arrays, raw audio of the current phrase.
    - Y_train, Y_test: one-hot encoded label of the next phrase.
    - groups: song id of each training instance (for StratifiedGroupKFold).
    - classes: label names, in the order of the one-hot columns.
    """
    _, audio_dir = download_canary_if_needed()

    annotations = annotations_of_songs()
    pairs = build_phrase_sequences(annotations, ignored_labels, merge_repeats, end_label)
    wav_paths = {path.name: path for path in audio_dir.rglob("*.wav")}

    X = []
    for wave, song_pairs in pairs.groupby("wave", sort=False):
        audio, sampling_rate = sf.read(wav_paths[wave], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)  # mono
        if target_sampling_rate is not None and target_sampling_rate != sampling_rate:
            import librosa
            audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sampling_rate)
            sampling_rate = target_sampling_rate
        for start, end in song_pairs[["start", "end"]].itertuples(index=False, name=None):
            X.append(audio[int(start * sampling_rate):int(end * sampling_rate)].reshape(-1, 1))
    # pairs are already contiguous per song, so X is in the same order as pairs

    X = np.array(X, dtype=object)
    groups = pairs["wave"].to_numpy()

    le = LabelEncoder()
    Y_encoded = le.fit_transform(pairs["next"])
    ohe = OneHotEncoder(sparse_output=False)
    Y_one_hot = ohe.fit_transform(Y_encoded.reshape(-1, 1))

    train_songs, test_songs = split_canary_songs(groups, test_split, seed)
    train_idx, test_idx = np.flatnonzero(np.isin(groups, train_songs)), np.flatnonzero(np.isin(groups, test_songs))

    print("Number of songs =", len(np.unique(groups)))
    print("Number of instances (train / test) =", len(train_idx), "/", len(test_idx))
    print("Number of classes =", len(le.classes_))

    return (sampling_rate, list(X[train_idx]), list(X[test_idx]), Y_one_hot[train_idx], Y_one_hot[test_idx],
            groups[train_idx], le.classes_)


def load_songs():
    """
    Whole songs with their train/test split by song (split_canary_songs, the same songs as load_canary_dataset), mono
    audio at SONGS_SAMPLING_RATE. Returns (songs, train_songs, test_songs): songs[wave] = dict(audio,
    phrases=[(start, end, label)] (song_phrases), boundaries=[(time, silence)]) (boundaries between the phrases, silent
    or not).
    """
    _, audio_dir = download_canary_if_needed()
    annotations = annotations_of_songs()
    train_songs, test_songs = split_canary_songs(build_phrase_sequences(annotations)["wave"])

    wav_paths = {path.name: path for path in audio_dir.rglob("*.wav")}
    songs = {}
    for wave in train_songs + test_songs:
        phrases = song_phrases(annotations, wave)
        boundaries = phrase_boundaries(phrases)

        audio, native_rate = sf.read(wav_paths[wave], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if native_rate != SONGS_SAMPLING_RATE:
            raise ValueError(f"{wave}: recorded at {native_rate} Hz, the songs are at {SONGS_SAMPLING_RATE} Hz")
        songs[wave] = dict(audio=audio, phrases=phrases, boundaries=boundaries)
    return songs, train_songs, test_songs


def load_dataset(top_db=80.0, dataset="marron1", denoise=False, band_floor=False, day_gain=False, all_recordings=False, max_songs=None, seed=0):
    """
    The recordings of a dataset of DATASETS with their MFCC, the same call for all the datasets: (songs, train songs,
    test songs, frame duration in s), songs[wave] = dict(mfcc (frames, 39: 13 MFCC, their deltas and delta-deltas),
    phrases [(start, end, label)], boundaries [(time, silence)]). The phrases and boundaries are those of the current
    annotations (the corrected files included), not those of a cache.

    By default, the songs of a canary for the studies (marron1, llb3, llb11, llb16, markowitz1 to 6): their phrases (the
    repeated labels merged; ignored: IGNORED_LABELS for marron1, the labels ignored by its dataset in DATASETS for
    another canary, whose songs without any phrase are left out), the train/test split by song of split_canary_songs
    (20 % of the songs in the test set, the same seed for all the canaries; by day of recording with
    CANOPY_SPLIT_BY_DAY), and the MFCC MinMax-scaled (0, 1) on the train songs.

    all_recordings (the analyses of the annotated segments, any dataset): every annotated recording, with its segments
    as its dataset defines them in DATASETS (labels ignored, repeated labels merged or not). marron1 keeps its split
    and its scaled MFCC; the other datasets are not split (all their recordings in the train songs, no test song) and
    their MFCC are those of their cache, not scaled. max_songs: at most this number of recordings, drawn with seed (the
    large datasets). The annotations and the recordings themselves: annotations_of and recordings_of.

    The MFCC of marron1 are cached in FEATURES_CACHE (no audio kept), and their variants in the caches after it; those
    of another dataset are cached without floor of the dB only (mfcc_cache: top_db=None, no band_floor, no day_gain).
    top_db: floor of the dB of the mel spectrogram below the maximum of the whole song (librosa's default, 80); None:
    no floor (NO_FLOOR_FEATURES_CACHE), for the next-phrase prediction, since this maximum depends on the future of
    each frame. denoise (marron1, top_db=None only): the MFCC of the recordings denoised
    (canopy.datasets.denoising.denoised, cached in DENOISED_FEATURES_CACHE): the noise of each recording is the median
    power of its frames outside its annotated segments (SIL and TRASH are not segments), subtracted DENOISE_OVER times;
    a recording without enough such frames is kept as it is. band_floor (marron1, top_db=None, not denoised, cached in
    BAND_FLOOR_FEATURES_CACHE): the dB of each mel band at least a fixed floor, just above the background of the train
    recordings (BAND_FLOOR_PERCENTILES, lower above BAND_FLOOR_SPLIT): the bands with the background only take the same
    value in all the recordings, whatever their noise, the song above the floor is unchanged, and no frame depends on
    its future. day_gain (marron1, top_db=None, with band_floor, not denoised, split by song only): after the floor,
    the dB of each mel band minus the gain of the day of recording in this band (day_band_gains on the train recordings
    as they are), on the cells above the floor only: the song has the same level and spectrum every day, wherever the
    bird and the microphone were (a path between them that changes the spectrum of all the classes alike), and the
    background, the same every day, stays at the floor.
    """
    settings = DATASETS[dataset]
    if dataset != "marron1":
        if top_db is not None or band_floor or day_gain:
            raise ValueError(f"{dataset}: its MFCC are cached without floor of the dB (top_db=None, no band_floor, no day_gain) only")
        mfccs, frame = dataset_mfcc(dataset)
        annotations = annotations_of(dataset)
        annotated = set(annotations["wave"])
        songs = {w: {"mfcc": x} for w, x in mfccs.items() if w in annotated}
        train_songs, test_songs = sorted(songs), []
    else:
        if denoise and top_db is not None:
            raise ValueError("denoise: the MFCC of marron1 without floor of the dB (top_db=None) only")
        if band_floor and (top_db is not None or denoise):
            raise ValueError("band_floor: the MFCC of marron1 without floor of the dB (top_db=None), not denoised, only")
        if day_gain and (top_db is not None or denoise or not band_floor or SPLIT_BY_DAY):
            raise ValueError("day_gain: the MFCC of marron1 without floor of the dB (top_db=None), with band_floor, not denoised, "
                             "split by song (the gain of a day comes from its train recordings)")
        if top_db not in (80.0, None):
            raise ValueError(f"top_db={top_db}: only 80 (FEATURES_CACHE) and None (NO_FLOOR_FEATURES_CACHE) are cached")
        cache = (BAND_FLOOR_FEATURES_CACHE if band_floor else DENOISED_FEATURES_CACHE if denoise
                 else FEATURES_CACHE if top_db is not None else NO_FLOOR_FEATURES_CACHE)
        if day_gain:
            cache = cache.with_name(cache.name.replace("_no_floor", "_no_floor_band_gain"))
        if cache.exists():
            with open(cache, "rb") as f:
                songs, train_songs, test_songs, frame = pickle.load(f)
        else:
            songs, train_songs, test_songs = load_songs()
            config = dict(canary_mfcc_config(SONGS_SAMPLING_RATE), top_db=top_db)
            audios = [song["audio"] for song in songs.values()]
            if denoise:
                from canopy.datasets.denoising import denoised, noise_profile
                annotations = annotations_of_songs()
                n_fft = int(2 ** round(np.log2(SONGS_SAMPLING_RATE * DENOISE_WINDOW)))

                def clean(wave, audio):
                    segments = annotations[(annotations.wave == wave) & ~annotations.syll.isin(["SIL", "TRASH"])][["start", "end"]].to_numpy()
                    profile = noise_profile(audio, SONGS_SAMPLING_RATE, segments, n_fft, median=True)
                    return audio if profile is None else denoised(
                        audio, profile, n_fft, over=DENOISE_OVER, min_frequency=config["fmin"], rate=SONGS_SAMPLING_RATE,
                        transient_bands=(DENOISE_LOW_BAND, (config["fmin"], config["fmax"])))

                audios = Parallel(n_jobs=-1)(delayed(clean)(wave, audio) for wave, audio in zip(songs, audios))
            band_gains = None
            if band_floor:
                config["band_floor"] = mel_band_floor({wave: audio for wave, audio in zip(songs, audios) if wave in set(train_songs)}, config)
            if day_gain:
                gains = day_band_gains({wave: songs[wave]["audio"] for wave in train_songs}, config)
                missing = sorted({recording_day(wave) for wave in songs} - set(gains.index))
                if missing:
                    raise ValueError(f"day_gain: no phrase of the train recordings on {missing}")
                band_gains = [gains.loc[recording_day(wave)].to_numpy() for wave in songs]
            mfccs = songs_mfcc(audios, config, band_gains=band_gains)
            for song, features in zip(songs.values(), mfccs):
                song["mfcc"] = features
                del song["audio"]
            frame = config["hop_length"] / SONGS_SAMPLING_RATE
            with open(cache, "wb") as f:
                pickle.dump((songs, train_songs, test_songs, frame), f)
        # (the split of split_canary_songs, by song or by day of recording (CANOPY_SPLIT_BY_DAY), not that of the cache)
        train_songs, test_songs = split_canary_songs(sorted(songs))
        annotations = annotations_of_songs()
        songs = scaled(songs, train_songs)
    if all_recordings:
        if max_songs is not None and len(songs) > max_songs:
            kept = set(np.random.default_rng(seed).choice(sorted(songs), max_songs, replace=False))
            train_songs, test_songs = [w for w in train_songs if w in kept], [w for w in test_songs if w in kept]
            songs = {w: songs[w] for w in train_songs + test_songs}
        by_song = dict(tuple(annotations.groupby("wave")))
        for wave in train_songs + test_songs:
            songs[wave]["phrases"] = song_phrases(by_song[wave], wave, settings.ignored_labels, settings.merge_repeats) if wave in by_song else []
            songs[wave]["boundaries"] = phrase_boundaries(songs[wave]["phrases"])
        return songs, train_songs, test_songs, frame
    if dataset == "marron1":
        for wave, song in songs.items():
            song["phrases"] = song_phrases(annotations, wave)
            song["boundaries"] = phrase_boundaries(song["phrases"])
        return songs, train_songs, test_songs, frame
    # (another canary: its songs with a phrase at least, in the order of their split, scaled on their train songs)
    by_song = dict(tuple(annotations.groupby("wave")))
    phrases = {w: song_phrases(by_song[w], w, settings.ignored_labels, settings.merge_repeats) for w in songs}
    train_songs, test_songs = split_canary_songs(sorted(w for w in songs if phrases[w]))
    songs = {w: dict(mfcc=songs[w]["mfcc"], phrases=phrases[w], boundaries=phrase_boundaries(phrases[w])) for w in train_songs + test_songs}
    return scaled(songs, train_songs), train_songs, test_songs, frame
