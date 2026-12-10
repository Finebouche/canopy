"""
Songs of the canary tasks (canopy.tasks): MFCC features of the songs of canopy.datasets.songs.load_songs (cached in
FEATURES_CACHE, with their train/test split and their phrases) and HAG pretraining phrases. load_dataset(dataset="llb3"):
the songs of another canary, llb3, llb11 or llb16 (canopy.datasets.vocalizations), in the same form.
"""
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from canopy.datasets.songs import (CANARY_DIR, SONGS_SAMPLING_RATE, SPLIT_BY_DAY, annotations_of_songs, build_phrase_sequences,
                                   canary_mfcc_config, load_songs, phrase_boundaries, recording_day, song_phrases, songs_mfcc,
                                   split_canary_songs)
from hag.datasets.preprocessing import scale_data

RIDGES = 10.0 ** np.arange(-14, 3)
NB_PRETRAIN_PHRASES = 500
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # (one folder per study, canopy.settings.outputs_dir)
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


def label_colors(labels):
    """Color of each label, the same in all the figures: a distinct color for each one (in their order), those of
    tab20, Dark2 and three dark ones of tab20b, without their greys (kept for the silences and the unknown labels)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    greys = {"#7f7f7f", "#c7c7c7", "#666666"}
    palette = [c for c in map(to_hex, list(plt.cm.tab20.colors) + list(plt.cm.Dark2.colors)) if c not in greys]
    palette += [to_hex(plt.cm.tab20b.colors[k]) for k in (0, 4, 12)]  # (dark blue, olive, dark red)
    return {label: palette[k % len(palette)] for k, label in enumerate(labels)}


def phrase_colors():
    """Color of each phrase label of the canary songs (calls included) and of END (black) (label_colors)."""
    pairs = build_phrase_sequences(annotations_of_songs())
    return {**label_colors(sorted(set(pairs["current"]) | set(pairs["next"]))), "END": "#000000"}


def pretrain_phrases(songs, train_songs, frame):
    """MFCC of NB_PRETRAIN_PHRASES phrases of the train songs (HAG's pretraining instances), drawn with numpy's RNG."""
    phrases = [songs[w]["mfcc"][int(start / frame):int(end / frame) + 1]
               for w in train_songs for start, end, _ in songs[w]["phrases"]]
    phrases = [p for p in phrases if len(p) > 1]
    indices = np.random.choice(len(phrases), min(NB_PRETRAIN_PHRASES, len(phrases)), replace=False)
    return np.array(phrases, dtype=object)[indices]


def load_other_canary(name):
    """(songs, train songs, test songs, frame) of the canary name of canopy.datasets.vocalizations (llb3, llb11, llb16, markowitz1 to 6), in the form
    of load_dataset: its MFCC without floor of the dB (the cache of the dataset, no audio needed), its phrases (its
    segments, SIL ignored, the repeated labels merged), their boundaries and the train/test split by song of marron1
    (split_canary_songs: 20 % of the songs in the test set, the same seed)."""
    from canopy.datasets.vocalizations import load_vocalizations
    data = load_vocalizations(name)
    train_songs, test_songs = split_canary_songs(sorted(w for w, phrases in data["phrases"].items() if phrases))
    songs = {w: dict(mfcc=data["songs"][w]["mfcc"], phrases=data["phrases"][w],
                     boundaries=phrase_boundaries(data["phrases"][w])) for w in train_songs + test_songs}
    return songs, train_songs, test_songs, data["frame"]


def load_dataset(top_db=80.0, dataset="marron1", denoise=False, band_floor=False, day_gain=False):
    """
    Songs of the tasks: songs[wave] = dict(mfcc (MFCC + deltas, MinMax-scaled (0, 1) on the train songs), phrases,
    boundaries), train and test songs, frame duration. The MFCC of all the songs are cached in FEATURES_CACHE (no
    audio kept). top_db: floor of the dB of the mel spectrogram below the maximum of the whole song (librosa's
    default, 80); None: no floor (cached in NO_FLOOR_FEATURES_CACHE), for the next-phrase prediction, since this
    maximum depends on the future of each frame. The phrases and boundaries are those of the current annotations
    (annotations_of_songs, the corrected files included), not those of the cache. dataset: "marron1", or another canary
    (load_other_canary: its MFCC are cached without floor, top_db=None only). denoise (marron1, top_db=None only): the MFCC
    of the recordings denoised (canopy.datasets.vocalizations.denoised, cached in DENOISED_FEATURES_CACHE): the noise of
    each recording is the median power of its frames outside its annotated segments (SIL and TRASH are not segments),
    subtracted DENOISE_OVER times; a recording without enough such frames is kept as it is. band_floor (marron1, top_db=None,
    not denoised, cached in BAND_FLOOR_FEATURES_CACHE): the dB of each mel band at least a fixed floor, just above the
    background of the train recordings (BAND_FLOOR_PERCENTILES, lower above BAND_FLOOR_SPLIT): the bands with the background only take the same value
    in all the recordings, whatever their noise, the song above the floor is unchanged, and no frame depends on its future.
    day_gain (marron1, top_db=None, with band_floor, not denoised, split by song only): after the floor, the dB of each
    mel band minus the gain of the day of recording in this band (day_band_gains on the train recordings as they are), on
    the cells above the floor only: the song has the same level and spectrum every day, wherever the bird and the
    microphone were (a path between them that changes the spectrum of all the classes alike), and the background, the
    same every day, stays at the floor.
    """
    import pickle
    if dataset != "marron1":
        if top_db is not None or band_floor or day_gain:
            raise ValueError(f"{dataset}: its MFCC are cached without floor of the dB (top_db=None, no band_floor, no day_gain) only")
        songs, train_songs, test_songs, frame = load_other_canary(dataset)
        return scaled(songs, train_songs), train_songs, test_songs, frame
    if denoise and (dataset != "marron1" or top_db is not None):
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
            from joblib import Parallel, delayed

            from canopy.datasets.vocalizations import denoised, noise_profile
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
    for wave, song in songs.items():
        song["phrases"] = song_phrases(annotations, wave)
        song["boundaries"] = phrase_boundaries(song["phrases"])
    return scaled(songs, train_songs), train_songs, test_songs, frame


def day_gains(audios, config):
    """(gain of each day of recording (dB, by canopy.datasets.songs.recording_day), phrases) from the recordings audios
    {wave: audio at SONGS_SAMPLING_RATE} of marron1 (config: canary_mfcc_config). The level of a phrase (SIL and TRASH are
    not phrases): the DAY_GAIN_PERCENTILEth percentile over its frames of the dB of each mel band, averaged over the
    DAY_GAIN_BANDS bands where its class is the loudest; the classes with DAY_GAIN_MIN_PHRASES phrases at least. level =
    level of the class + gain of the day, fitted by DAY_GAIN_ITERATIONS alternate medians, the gains centred on their
    median. phrases (wave, day, label, level, gain): each phrase with its level over that of its class, centred likewise
    (the gain of a day is the median of those of its phrases)."""
    import librosa
    import pandas as pd
    from joblib import Parallel, delayed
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
    """(days, mel bands) gain of each day of recording in each mel band (dB, DataFrame by canopy.datasets.songs.recording_day)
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
    import pandas as pd
    from joblib import Parallel, delayed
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
    from joblib import Parallel, delayed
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
