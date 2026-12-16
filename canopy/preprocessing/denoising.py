"""
Denoising of a recording by spectral subtraction (Wiener gain), for listening and for the MFCC of the denoised songs
(canopy.datasets.load.load_dataset with denoise=True, the pages of visualisations/résultats on the classes and the clusters of
the canaries): the noise of each frequency is measured in the parts of the recording without annotated segment
(noise_profile), and each bin of the spectrogram attenuated by the share of this noise in its power (denoised). The
faint whale calls of kerguelen2014 are near the level of the noise: their band, 15-80 Hz, has the chorus of distant
whales. The frequencies below those of the vocalizations can be removed as well (min_frequency: the hum of the canary
recordings), and the short noises over all the frequencies subtracted (transient_bands: the knocks of the cage).

Corrections of the drift of the recordings of marron1, whose noise and level change from one day of recording to the
next (the MFCC variants of canopy.datasets.load.load_dataset): a fixed floor of the dB of each mel band, just above the
background of the train recordings (mel_band_floor), and the gain of each day of recording, in each mel band
(day_band_gains, taken from the song above the floor) or as a single level (day_gains, for the analyses).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter, uniform_filter1d

from canopy.preprocessing.preprocessing import SONGS_SAMPLING_RATE, recording_day, song_phrases

MIN_NOISE_FRAMES = 20  # frames of the STFT without segment, at least, for a noise profile
GAIN_FLOOR = 0.05  # lowest gain of the denoising (-26 dB: some background left, fewer artifacts)
POWER_SMOOTHING = (3, 5)  # (frequency bins, frames) of the smoothing of the power of the extract (denoising)
TRANSIENT_LEVEL = 4.0  # level below the vocalizations of a frame with a short noise, at least (1: the noise profile)
TRANSIENT_RATIO = 0.2  # ... and its ratio to the level of the frame in the band of the vocalizations, at least
TRANSIENT_WIDTH = 3000  # Hz of the median over the frequencies that gives the spectrum of a short noise
# the denoising of the MFCC of load_dataset(denoise=True), with the settings of visualisations/outils/make_clusters_canaris.py:
# window (s), noise subtracted (in mean powers), band below the song where the short noises are detected (Hz)
DENOISE_WINDOW, DENOISE_OVER, DENOISE_LOW_BAND = 0.023, 2.0, (150, 500)
# the fixed floor of the dB of each mel band (mel_band_floor, load_dataset(band_floor=True)): over the train recordings
# with MIN_BACKGROUND background frames at least (outside their annotated segments, BACKGROUND_MARGIN frames away), a
# percentile of the BAND_FLOOR_FRAMES_PERCENTILEth percentile of the dB of these frames: BAND_FLOOR_PERCENTILES[0] for the
# bands under BAND_FLOOR_SPLIT (Hz), where the noise of some days of recording is (the level of the noisiest recordings),
# BAND_FLOOR_PERCENTILES[1] above, where the background is the same every day (the level of a usual recording, which
# raises the song less)
BAND_FLOOR_FRAMES_PERCENTILE, BAND_FLOOR_PERCENTILES, BAND_FLOOR_SPLIT, BACKGROUND_MARGIN, MIN_BACKGROUND = 95, (95, 50), 1300, 2, 50
# the single gain of a day (day_gains, for the analyses): the level of a phrase is the DAY_GAIN_PERCENTILEth percentile
# over its frames of the dB of each mel band, averaged over the DAY_GAIN_BANDS bands where its class is the loudest; the
# classes with DAY_GAIN_MIN_PHRASES phrases at least; level = level of the class + gain of the day, fitted by
# DAY_GAIN_ITERATIONS alternate medians
DAY_GAIN_PERCENTILE, DAY_GAIN_BANDS, DAY_GAIN_MIN_PHRASES, DAY_GAIN_ITERATIONS = 90, 15, 100, 20
# (the gain of a day by mel band, day_band_gains, load_dataset(day_gain=True): dB of the mean peak of a class above the
# median background for the class to count in a band, phrases of a day in a band for its gain there, bands its gains are
# averaged over)
DAY_BAND_GAIN_LOUD, DAY_BAND_GAIN_MIN_PHRASES, DAY_BAND_GAIN_SMOOTH = 15.0, 30, 9


def noise_profile(audio, rate, segments, n_fft, median=False):
    """Mean power of each frequency of the STFT of audio (a whole recording, at rate; window n_fft, hop n_fft / 4) over
    its frames outside the segments [(start, end, ...)] (their windows included): its background noise; None with fewer
    than MIN_NOISE_FRAMES such frames. median: their median power divided by ln 2 instead, the mean power of a steady
    noise whatever the loud sounds outside the segments (calls, other birds, phrases left without annotation)."""
    import librosa
    power = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    times = np.arange(power.shape[1]) * (n_fft // 4) / rate  # (centers of the frames)
    half = n_fft / 2 / rate
    noise = np.ones(len(times), bool)
    for start, end, *_ in segments:
        noise &= (times < start - half) | (times > end + half)
    if noise.sum() < MIN_NOISE_FRAMES:
        return None
    return np.median(power[:, noise], axis=1) / np.log(2) if median else power[:, noise].mean(axis=1)


def denoised(audio, profile, n_fft, floor=GAIN_FLOOR, smoothing=POWER_SMOOTHING, over=1.0, min_frequency=0.0, rate=None, transient_bands=None):
    """audio (an extract of a recording) denoised by spectral subtraction (Wiener gain): each bin of its STFT multiplied
    by 1 - over * noise power / its power (profile of noise_profile; the power smoothed over smoothing (frequency bins,
    frames), against the musical noise), at least floor. over: more than 1 subtracts more than the mean noise (2: the
    bins of the noise alone, whose power varies around its mean, nearly all fall to floor). min_frequency (Hz, with the
    sampling rate of audio): the bins below this frequency are removed (gain 0, a high-pass filter: a hum far louder
    than the song and whose level varies, which the floor leaves audible).

    transient_bands ((low, high) in Hz of the frequencies below the vocalizations, (low, high) of those of the
    vocalizations, with rate): the short noises over all the frequencies (knocks of the cage, wings) are subtracted too.
    The level of a frame in a band: the median over its frequencies of its power divided by the profile, over ln 2 (1
    for a steady noise at the level of the profile). A frame has a short noise if its level below the vocalizations is
    at least TRANSIENT_LEVEL and at least TRANSIENT_RATIO times its level in the band of the vocalizations (a loud song
    leaves less than that below it; a short noise under a loud song is thus left). Its noise is then, at each
    frequency, the median of its power over the TRANSIENT_WIDTH Hz around (the spectrum of the short noise, without the
    narrow lines of the song), over ln 2, where it exceeds the profile."""
    import librosa
    S = librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)
    raw = np.abs(S) ** 2
    power = uniform_filter(raw, size=smoothing, mode="nearest")
    frequencies = librosa.fft_frequencies(sr=rate, n_fft=n_fft) if rate is not None else None
    noise = profile[:, None]
    if transient_bands is not None:
        below, band = ((frequencies >= low) & (frequencies < high) & (profile > 0) for low, high in transient_bands)
        if below.any() and band.any():  # (a profile at 0: digital silence outside the segments, no level)
            level_below, level_band = (np.median(raw[bins] / profile[bins, None], axis=0) / np.log(2) for bins in (below, band))
            # the frames of the short noises, widened and their noise smoothed over the frames as the power
            transient = maximum_filter1d((level_below >= TRANSIENT_LEVEL) & (level_below >= TRANSIENT_RATIO * level_band), smoothing[1])
            spectra = np.zeros_like(raw)
            spectra[:, transient] = median_filter(raw[:, transient], size=(int(TRANSIENT_WIDTH / (rate / n_fft)) | 1, 1), mode="nearest") / np.log(2)
            noise = np.maximum(noise, uniform_filter1d(spectra, smoothing[1], axis=1, mode="nearest"))
    gain = np.clip(1 - over * noise / np.maximum(power, 1e-30), floor, 1)
    if min_frequency > 0:
        gain[frequencies < min_frequency] = 0
    return librosa.istft(S * gain, hop_length=n_fft // 4, length=len(audio)).astype(np.float32)


def mel_band_floor(audios, config, annotations):
    """(mel bands) fixed floor of the dB of each mel band of the MFCC (config: canary_mfcc_config), from the recordings
    audios {wave: audio at SONGS_SAMPLING_RATE} of marron1 (the train songs) and their annotations (canopy.datasets.load.annotations_of_songs): over those with MIN_BACKGROUND background
    frames at least (outside their annotated segments, SIL and TRASH are not segments, BACKGROUND_MARGIN frames away), a
    percentile of the BAND_FLOOR_FRAMES_PERCENTILEth percentile of the dB of these frames: BAND_FLOOR_PERCENTILES[0] for the
    bands under BAND_FLOOR_SPLIT (Hz), BAND_FLOOR_PERCENTILES[1] above."""
    import librosa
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


def day_band_gains(audios, config, annotations):
    """(days, mel bands) gain of each day of recording in each mel band (dB, DataFrame by recording_day)
    from the recordings audios {wave: audio at SONGS_SAMPLING_RATE} of marron1 and their annotations (config: canary_mfcc_config): a place of the
    microphone or of the bird changes the shape of the spectrum, not only its level. The peak of a phrase in a band (as
    day_gains: the DAY_GAIN_PERCENTILEth percentile over its frames, the classes with DAY_GAIN_MIN_PHRASES phrases at
    least) = level of its class in this band + gain of its day in this band, fitted band by band by DAY_GAIN_ITERATIONS
    alternate medians over the phrases of the classes that are loud in the band (their mean peak DAY_BAND_GAIN_LOUD dB at
    least above the background: the median over the recordings with MIN_BACKGROUND background frames, BACKGROUND_MARGIN
    frames away from the phrases, of the median dB of these frames). A day with fewer than DAY_BAND_GAIN_MIN_PHRASES such
    phrases in a band takes the value interpolated from the neighbouring bands; the gains of a day are then averaged over
    DAY_BAND_GAIN_SMOOTH bands (the response of a microphone or of a room is smooth) and centred on their median over the days."""
    import librosa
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


def day_gains(audios, config, annotations):
    """(gain of each day of recording (dB, by recording_day), phrases) from the recordings audios
    {wave: audio at SONGS_SAMPLING_RATE} of marron1 and their annotations (config: canary_mfcc_config). The level of a phrase (SIL and TRASH are
    not phrases): the DAY_GAIN_PERCENTILEth percentile over its frames of the dB of each mel band, averaged over the
    DAY_GAIN_BANDS bands where its class is the loudest; the classes with DAY_GAIN_MIN_PHRASES phrases at least. level =
    level of the class + gain of the day, fitted by DAY_GAIN_ITERATIONS alternate medians, the gains centred on their
    median. phrases (wave, day, label, level, gain): each phrase with its level over that of its class, centred likewise
    (the gain of a day is the median of those of its phrases)."""
    import librosa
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
