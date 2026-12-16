"""
Level of the song of marron1 by day of recording: does the gain of the recordings drift from one day to another?

The level of a phrase is that of canopy.preprocessing.denoising.day_gains: the 90th percentile over its frames of the dB of each mel band
of the MFCC, averaged over the 15 bands where its class is the loudest, and level = level of the class + gain of the
day. It is measured on the recordings denoised as for canopy.datasets.load.load_dataset(denoise=True) (the noise of each
recording subtracted: the level is that of the song alone), on all the songs, and compared with:
  - the same on the recordings as they are (the denoising hardly moves the peaks of the song);
  - the gain from the train songs as they are, the one that load_dataset(day_gain=True) divides the recordings by;
  - the gain of each class of phrase alone (a gain of the recording moves all the classes together);
  - the background of the recordings as they are (the median dB of their frames outside the phrases, BACKGROUND_MARGIN
    frames away, averaged over the mel bands under and above BAND_FLOOR_SPLIT): a gain of the recording moves the
    background too, the distance or the loudness of the bird does not.

The gain of each day by mel band (canopy.preprocessing.denoising.day_band_gains, on the train songs as recorded, BAND_GAIN_BAND Hz): a
place of the microphone or of the bird changes the shape of the spectrum, not only its level.

The gain of each class of phrase by mel band (all the songs as recorded, the bands of the MFCC), each period of
CLASS_PERIODS against CLASS_REFERENCE: does every class lose the same dB at the same frequencies (the path between the
bird and the microphone changed) or not (the bird sings some classes louder)? The peak of a phrase in a band is the
DAY_GAIN_PERCENTILEth percentile over its frames of the dB of the band; the gain of a class in a band is its median peak
in the period minus that in the reference, for the classes with CLASS_MIN_PHRASES phrases at least in both and on the
bands where the class is loud in both (its median peak CLASS_LOUD dB at least above the median background of the period).

Results, in outputs/next_phrase/audio/analysis/:
  - day_gain_days.csv: one row per day (gain: median over its phrases of their level over that of their class, denoised;
    q25, q75: quartiles of these phrases; phrases, recordings; gain_recorded: the same as recorded; gain_train: from the
    train songs as recorded; background_low, background_high: median over its recordings, minus that over the days;
    saturated: share of its phrases with a sample at FULL_SCALE of the largest value at least, a sound too loud for
    the recorder; silent_recordings: its recordings with a frame of digital silence, exact zeros, whose dB are the
    lowest of the MFCC and set their MinMax scale);
  - day_gain_classes.csv: one row per class and day (median over its phrases, denoised, and their number);
  - day_gain_recordings.csv: one row per recording (median over its phrases, denoised, and their number);
  - day_gain_bands.csv: one row per day, one column per mel band (its centre in Hz): the gain of the day in the band (dB);
  - day_gain_class_bands.csv: one row per period, class and mel band where the class is loud (hz: the centre of the band;
    gain: dB, the period minus the reference; phrases: those of the class in the period).
Usage: PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.day_gain
"""
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from canopy.preprocessing.denoising import (BACKGROUND_MARGIN, BAND_FLOOR_SPLIT, DAY_GAIN_PERCENTILE, DENOISE_LOW_BAND,
                                          DENOISE_OVER, DENOISE_WINDOW, MIN_BACKGROUND, day_band_gains, day_gains,
                                          denoised, noise_profile)
from canopy.datasets.load import annotations_of_songs, load_songs
from canopy.preprocessing.preprocessing import SONGS_SAMPLING_RATE, canary_mfcc_config, recording_day, song_phrases
from canopy.settings import outputs_dir

BAND_GAIN_BAND = (500, 10000)  # (Hz: the band of the gain by mel band)
# the gain of each class by mel band: first and last day of each period and of the reference, phrases of a class in both,
# dB of its median peak above the background for a band to count
CLASS_PERIODS = dict(may_22_23=("2016-05-22", "2016-05-23"), may_24_28=("2016-05-24", "2016-05-28"), may_29_31=("2016-05-29", "2016-05-31"))
CLASS_REFERENCE, CLASS_MIN_PHRASES, CLASS_LOUD = ("2016-06-06", "2016-06-16"), 30, 15.0
FULL_SCALE = 0.999  # (of the largest value of a sample, 1: a sample there is saturated)

if __name__ == "__main__":
    songs, train_songs, test_songs = load_songs()
    annotations = annotations_of_songs()
    config = canary_mfcc_config(SONGS_SAMPLING_RATE)
    mel = {key: config[key] for key in ("win_length", "hop_length", "n_fft", "fmin", "fmax")}
    hop = config["hop_length"] / SONGS_SAMPLING_RATE
    n_fft = int(2 ** round(np.log2(SONGS_SAMPLING_RATE * DENOISE_WINDOW)))
    centres = librosa.mel_frequencies(n_mels=config.get("n_mels", 128) + 2, fmin=config["fmin"], fmax=config["fmax"])[1:-1]

    def measure(wave):
        # the recording denoised (a recording without enough background frames is kept as it is); as it is, its background
        # by mel band (None with fewer than MIN_BACKGROUND background frames) and the peak of each of its phrases by mel band
        audio = songs[wave]["audio"]
        segments = annotations[(annotations.wave == wave) & ~annotations.syll.isin(["SIL", "TRASH"])][["start", "end"]].to_numpy()
        profile = noise_profile(audio, SONGS_SAMPLING_RATE, segments, n_fft, median=True)
        clean = audio if profile is None else denoised(audio, profile, n_fft, over=DENOISE_OVER, min_frequency=config["fmin"], rate=SONGS_SAMPLING_RATE,
                                                       transient_bands=(DENOISE_LOW_BAND, (config["fmin"], config["fmax"])))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_fft=.* is too large for input signal")
            S = librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=SONGS_SAMPLING_RATE, **mel), top_db=None)
        outside, peaks = np.ones(S.shape[1], bool), []
        for start, end, label in song_phrases(annotations, wave, ("SIL", "TRASH")):
            outside[max(int(np.floor(start / hop)) - BACKGROUND_MARGIN, 0):int(np.ceil(end / hop)) + BACKGROUND_MARGIN + 1] = False
            peaks.append((label, np.percentile(S[:, int(start / hop):max(int(end / hop), int(start / hop) + 1)], DAY_GAIN_PERCENTILE, axis=1),
                          bool((np.abs(audio[int(start * SONGS_SAMPLING_RATE):int(end * SONGS_SAMPLING_RATE)]) >= FULL_SCALE).any())))
        # (the frames of digital silence: every mel band at the lowest dB that librosa gives, a sound of exact zeros)
        return clean, np.median(S[:, outside], axis=1) if outside.sum() >= MIN_BACKGROUND else None, peaks, int((S.max(axis=0) <= S.min()).sum()) if S.min() <= -100 else 0

    measured = dict(zip(songs, Parallel(n_jobs=-1)(delayed(measure)(wave) for wave in songs)))
    gains, phrases = day_gains({wave: clean for wave, (clean, *_) in measured.items()}, config, annotations_of_songs())
    recorded, _ = day_gains({wave: songs[wave]["audio"] for wave in songs}, config, annotations_of_songs())
    train, _ = day_gains({wave: songs[wave]["audio"] for wave in train_songs}, config, annotations_of_songs())
    backgrounds = pd.DataFrame([(recording_day(wave), background[centres < BAND_FLOOR_SPLIT].mean(), background[centres >= BAND_FLOOR_SPLIT].mean())
                                for wave, (_, background, *_) in measured.items() if background is not None], columns=["day", "background_low", "background_high"])
    backgrounds = backgrounds.groupby("day").median()

    # ---- the gain of each day by mel band, from the train songs as recorded
    bands = day_band_gains({wave: songs[wave]["audio"] for wave in train_songs}, dict(config, fmin=BAND_GAIN_BAND[0], fmax=BAND_GAIN_BAND[1]), annotations_of_songs())
    band_centres = librosa.mel_frequencies(n_mels=bands.shape[1] + 2, fmin=BAND_GAIN_BAND[0], fmax=BAND_GAIN_BAND[1])[1:-1]
    bands.columns = band_centres.round(1)

    # ---- the gain of each class by mel band, each period against the reference, from all the songs as recorded
    period_of = lambda day: next(name for name, (first, last) in dict(CLASS_PERIODS, reference=CLASS_REFERENCE).items() if first <= day <= last)
    peaks = pd.DataFrame([(recording_day(wave), period_of(recording_day(wave)), label, peak, saturated) for wave, (_, _, phrase_peaks, _) in measured.items()
                          for label, peak, saturated in phrase_peaks], columns=["day", "period", "label", "peak", "saturated"])
    spectra = np.vstack(peaks.peak)
    quiet = {period: np.median([background for wave, (_, background, *_) in measured.items() if background is not None and period_of(recording_day(wave)) == period], axis=0)
             for period in peaks.period.unique()}
    class_bands = []
    for period in CLASS_PERIODS:
        for label, group in peaks.groupby("label"):
            here, there = group.index[group.period == period], group.index[group.period == "reference"]
            if min(len(here), len(there)) < CLASS_MIN_PHRASES:
                continue
            level, reference = np.median(spectra[here], axis=0), np.median(spectra[there], axis=0)
            loud = (level >= quiet[period] + CLASS_LOUD) & (reference >= quiet["reference"] + CLASS_LOUD)
            class_bands += [dict(period=period, label=label, hz=round(centres[band], 1), gain=level[band] - reference[band], phrases=len(here)) for band in np.flatnonzero(loud)]
    class_bands = pd.DataFrame(class_bands)

    days = pd.concat([gains.rename("gain"), phrases.groupby("day").gain.quantile(0.25).rename("q25"), phrases.groupby("day").gain.quantile(0.75).rename("q75"),
                      phrases.groupby("day").size().rename("phrases"), phrases.groupby("day").wave.nunique().rename("recordings"),
                      recorded.rename("gain_recorded"), train.rename("gain_train"), backgrounds - backgrounds.median(),
                      peaks.groupby("day").saturated.mean().rename("saturated"),
                      pd.Series({wave: silent for wave, (*_, silent) in measured.items()}).gt(0).groupby(recording_day).sum().rename("silent_recordings")],
                     axis=1).rename_axis("day").reset_index()
    classes = phrases.groupby(["label", "day"]).gain.agg(["median", "size"]).reset_index()
    recordings = phrases.groupby(["wave", "day"]).gain.agg(["median", "size"]).reset_index()
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    for table, name in [(days, "days"), (classes, "classes"), (recordings, "recordings")]:
        table.to_csv(folder / f"day_gain_{name}.csv", index=False)
    bands.round(3).to_csv(folder / "day_gain_bands.csv")
    class_bands.round(3).to_csv(folder / "day_gain_class_bands.csv", index=False)
    print(days.round(2).to_string(index=False))
    # (one gain for all the classes? the standard deviation between the classes of their gain of a day, against the range of the days)
    wide = classes[classes["size"] >= 10].pivot(index="day", columns="label", values="median")
    print(f"{len(phrases)} phrases of {phrases.label.nunique()} classes, {len(days)} days: the gain goes from {days.gain.min():.1f} to {days.gain.max():.1f} dB; "
          f"between the classes of a day, standard deviation {wide.std(axis=1).median():.1f} dB (median over the days)")
    print(f"correlation over the days of the gain with the background above {BAND_FLOOR_SPLIT} Hz: {days.gain.corr(days.background_high):.2f} "
          f"(range of this background: {days.background_high.max() - days.background_high.min():.1f} dB), under: {days.gain.corr(days.background_low):.2f}; "
          f"largest gap between the gain as recorded and denoised: {(days.gain_recorded - days.gain).abs().max():.2f} dB, "
          f"between the gain of the train songs and of all the songs as recorded: {(days.gain_train - days.gain_recorded).abs().max():.2f} dB")
    print(f"gain by band ({len(band_centres)} bands, {BAND_GAIN_BAND[0]}-{BAND_GAIN_BAND[1]} Hz): from {bands.to_numpy().min():.1f} to {bands.to_numpy().max():.1f} dB; "
          f"over the bands of a day, largest minus smallest gain: {(bands.max(axis=1) - bands.min(axis=1)).median():.1f} dB (median over the days)")
    print(f"gain by class and band: {class_bands.groupby('period').label.nunique().to_dict()} classes, from {class_bands.gain.min():.1f} to {class_bands.gain.max():.1f} dB")
    print(f"saturated phrases: {peaks.saturated.mean():.1%}, by day from {days.saturated.min():.1%} to {days.saturated.max():.1%}; "
          f"recordings with a frame of digital silence: {int(days.silent_recordings.sum())}")
