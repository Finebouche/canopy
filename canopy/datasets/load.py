"""
Loading of the datasets, one call for all of them: load_dataset(dataset=...) gives the recordings of a dataset of
DATASETS with their MFCC, their phrases and their train/test split. This module reads the files (annotations, audio,
caches of the MFCC); what it computes from them is in canopy.preprocessing.preprocessing (MFCC, phrases, split, scaling) and
in canopy.preprocessing.denoising (denoising and corrections of the drift of the recordings). The data are in DATASETS_DIR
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
Their features: 13 MFCC and their deltas and delta-deltas without floor of the dB, with a window and a band of
frequencies suited to the species (DATASETS), cached in the folder of the dataset (mfcc_no_floor.pkl).

Besides load_dataset: the annotations and the recordings of a dataset (annotations_of, recordings_of), and two forms of
marron1 with its audio: whole songs (load_songs) and one instance per phrase whose target is the label of the next
phrase (load_canary_dataset, the Canary task of hag).
"""
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from canopy.datasets import download_giraudon2021
from canopy.preprocessing import denoising
from canopy.preprocessing.preprocessing import (CANARY_SPLIT_SEED, SONGS_SAMPLING_RATE, SPLIT_BY_DAY, build_phrase_sequences,
                                              canary_mfcc_config, phrase_boundaries, recording_day, scaled, song_phrases, songs_mfcc,
                                              split_canary_songs)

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



@dataclass(frozen=True)
class Vocalizations:
    """Settings of a dataset: mfcc, the librosa arguments of its MFCC (canopy.preprocessing.preprocessing.songs_mfcc, at its
    sampling rate sr), None for a dataset of annotations without audio; merge_repeats, whether the consecutive segments of the same label are merged (canary phrases);
    spectrogram, (n_fft, hop_length, highest frequency in Hz) of the spectrograms shown; context, seconds of silence
    played before and after a segment, at most; speed, playback speed of the audio (sped up or slowed down to be
    audible and playable by a browser: infrasounds, ultrasounds); denoise, whether the audio listened to is denoised by
    default (canopy.preprocessing.denoising)."""
    mfcc: dict | None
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
    # (the canaries imaged by Cohen et al. 2020, canopy.datasets.convert_cohen2020: annotations by syllable, no audio; ignored:
    # the label -1, written TRASH, and 100 to 103, the labels left out as noises by canopy.studies.next_phrase.analysis.context_tests)
    **{f"cohen2020_{bird}": Vocalizations(None, merge_repeats=True, ignored_labels=("SIL", "TRASH", "100", "101", "102", "103")) for bird in range(1, 4)},
    "mouse_usv": Vocalizations(dict(sr=300000, n_mfcc=13, n_fft=1024, win_length=1024, hop_length=256, fmin=20000,
                                    fmax=120000, n_mels=64, lifter=40, deltas=True, top_db=None), spectrogram=(1024, 128, 125000), context=0.05, speed=1 / 16),
}

# the caches of the MFCC of marron1, by variant
FEATURES_CACHE = CANARY_DIR / f"boundary_features_{SONGS_SAMPLING_RATE}.pkl"
# MFCC without the floor at 80 dB below the maximum of the whole song (load_dataset(top_db=None))
NO_FLOOR_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor.pkl")
# the same MFCC of the recordings denoised (load_dataset(top_db=None, denoise=True))
DENOISED_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor_denoised.pkl")
# the same MFCC with a fixed floor of the dB of each mel band (load_dataset(top_db=None, band_floor=True)), in a file named
# after the settings of this floor (canopy.preprocessing.denoising); with the gain of each day by mel band too (day_gain=True):
# the file of the floor with _band_gain after _no_floor
BAND_FLOOR_FEATURES_CACHE = FEATURES_CACHE.with_name(f"boundary_features_{SONGS_SAMPLING_RATE}_no_floor_band_floor_{denoising.BAND_FLOOR_FRAMES_PERCENTILE}"
                                                     f"_{denoising.BAND_FLOOR_PERCENTILES[0]}_{denoising.BAND_FLOOR_PERCENTILES[1]}_{denoising.BAND_FLOOR_SPLIT}.pkl")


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
    if settings.mfcc is None:
        raise ValueError(f"{name}: annotations without audio, no MFCC")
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
    CANOPY_SPLIT_BY_DAY), and the MFCC MinMax-scaled (0, 1) on the train songs. A canary of annotations without audio
    (cohen2020_1 to 3, for the models of the labels): its songs with their phrases, their boundaries and their split, no
    MFCC, and None as frame duration.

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
    (canopy.preprocessing.denoising.denoised, cached in DENOISED_FEATURES_CACHE): the noise of each recording is the median
    power of its frames outside its annotated segments (SIL and TRASH are not segments), subtracted DENOISE_OVER times
    (the settings of canopy.preprocessing.denoising);
    a recording without enough such frames is kept as it is. band_floor (marron1, top_db=None, not denoised, cached in
    BAND_FLOOR_FEATURES_CACHE): the dB of each mel band at least a fixed floor, just above the background of the train
    recordings (BAND_FLOOR_PERCENTILES, lower above BAND_FLOOR_SPLIT): the bands with the background only take the same
    value in all the recordings, whatever their noise, the song above the floor is unchanged, and no frame depends on
    its future. day_gain (marron1, top_db=None, with band_floor, not denoised, split by song only): after the floor,
    the dB of each mel band minus the gain of the day of recording in this band (canopy.preprocessing.denoising.day_band_gains on the train recordings
    as they are), on the cells above the floor only: the song has the same level and spectrum every day, wherever the
    bird and the microphone were (a path between them that changes the spectrum of all the classes alike), and the
    background, the same every day, stays at the floor.
    """
    settings = DATASETS[dataset]
    if settings.mfcc is None:  # (annotations without audio: the phrases of the songs and their split, no MFCC)
        if all_recordings or denoise or band_floor or day_gain:
            raise ValueError(f"{dataset}: annotations without audio, only its songs for the studies of the labels")
        by_song = dict(tuple(annotations_of(dataset).groupby("wave")))
        phrases = {w: song_phrases(rows, w, settings.ignored_labels, settings.merge_repeats) for w, rows in by_song.items()}
        train_songs, test_songs = split_canary_songs(sorted(w for w in phrases if phrases[w]))
        return {w: dict(phrases=phrases[w], boundaries=phrase_boundaries(phrases[w])) for w in train_songs + test_songs}, train_songs, test_songs, None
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
            audios, annotations = [song["audio"] for song in songs.values()], annotations_of_songs()
            if denoise:
                n_fft = int(2 ** round(np.log2(SONGS_SAMPLING_RATE * denoising.DENOISE_WINDOW)))

                def clean(wave, audio):
                    segments = annotations[(annotations.wave == wave) & ~annotations.syll.isin(["SIL", "TRASH"])][["start", "end"]].to_numpy()
                    profile = denoising.noise_profile(audio, SONGS_SAMPLING_RATE, segments, n_fft, median=True)
                    return audio if profile is None else denoising.denoised(
                        audio, profile, n_fft, over=denoising.DENOISE_OVER, min_frequency=config["fmin"], rate=SONGS_SAMPLING_RATE,
                        transient_bands=(denoising.DENOISE_LOW_BAND, (config["fmin"], config["fmax"])))

                audios = Parallel(n_jobs=-1)(delayed(clean)(wave, audio) for wave, audio in zip(songs, audios))
            band_gains = None
            if band_floor:
                config["band_floor"] = denoising.mel_band_floor({wave: audio for wave, audio in zip(songs, audios) if wave in set(train_songs)}, config, annotations)
            if day_gain:
                gains = denoising.day_band_gains({wave: songs[wave]["audio"] for wave in train_songs}, config, annotations)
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
