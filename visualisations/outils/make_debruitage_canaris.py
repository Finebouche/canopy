"""
Writes visualisations/résultats/debruitage_des_canaris.html: the background noise of the recordings of the canaries (a
fridge or a fan near the cage: a steady noise, strong below 1 kHz, whose level changes from one recording to another)
and its removal, shown before and after on a few recordings.

Denoising (canopy.preprocessing.denoising.noise_profile and denoised): the noise of a recording is, for each frequency,
the median power of its frames outside the phrases (SIL and TRASH are not phrases) divided by ln 2: the mean power of a
steady noise, whatever the loud sounds outside the phrases (calls, other birds). Each bin of the spectrogram of the
recording is then multiplied by 1 - OVER * noise power / its power (spectral subtraction, Wiener gain), at least
GAIN_FLOOR (-26 dB), and the bins below BAND[0] Hz (the lowest frequency of the MFCC) are removed: the hum below 300 Hz
is far louder than the song and its level varies, so the subtraction leaves it audible. The short noises over all the
frequencies (knocks of the cage, wings) are subtracted as well (transient_bands of denoised): a frame has such a noise
if its level between LOW_BAND[0] and LOW_BAND[1] Hz, below the song, is at least 4 times that of the noise profile and
a fifth of its level in the band of the MFCC (a loud song leaves less than that below it); its noise is then the median
of its power over 3 kHz around each frequency, which follows the spectrum of the short noise and not the narrow lines
of the song. A short noise under a loud song, or without power below the song, is left. Window of WINDOW seconds, a quarter of
it between two frames.

Examples: for each canary of CANARIES, among SAMPLED recordings drawn at random with enough frames outside the phrases,
the one with the most noise between 500 and 8000 Hz (the band of the MFCC) relative to its song, and the median one
(noise: the median power of each frequency outside the phrases, summed over the band; song: the mean power inside).
Each example is an extract of SECONDS seconds starting LEAD seconds before its first phrase, before and after the
denoising, at the same gain (the peak of the extract before): <canary>_<k>_before.ogg, _after.ogg (Ogg Vorbis, RATE Hz)
and their spectrograms .webp (0 to MAX_HZ Hz, dB relative to the maximum of the extract before, DB_RANGE dB shown), in
visualisations/résultats/debruitage_des_canaris/. The page gives, for the whole recording, the level of the noise
(outside the phrases) and of the song (inside), from 500 to 8000 Hz, before and after.

The current treatment of the drift between the days of marron1, for the next-phrase prediction
(canopy.datasets.load.load_dataset(band_floor=True, day_gain=True)), is heard on two recordings, the first ones in the order of
their names of each day of FLOOR_DAYS (May 26: a low noise added from May 23 to 28; June 11: without it). Each receives
the fixed floor of each mel band of the MFCC (canopy.preprocessing.denoising.mel_band_floor on the train recordings), then, on the cells
above the floor, the gain of its day of recording in each band (canopy.preprocessing.denoising.day_band_gains on the train recordings):
the same extract before and after, marron1_gain_<k>_before.ogg, _after.ogg and their spectrograms. What the reservoir receives of the floor, in the sound: the MinMax scaling of the MFCC removes a constant floor, so only
how far each mel band is above its floor is left. In each frame of the spectrogram of the MFCC, a band at its floor is
made silent and a band above it keeps its excess, over a floor brought to the same level in all the bands (the median of
the floors above BAND_FLOOR_SPLIT; the gain of a bin: the mean of those of its bands, weighted by the mel filters,
FLOOR_PASSES passes), the bins outside the band of the MFCC are removed and the phases are kept.

The level of the song of marron1 by day of recording (canopy.studies.next_phrase.analysis.day_gain, whose files
day_gain_days.csv, day_gain_classes.csv and day_gain_recordings.csv of outputs/next_phrase/audio/analysis/ are read): the
figure marron1_day_gain.webp (the level of the denoised song of each day over that of the classes of its phrases, with
its recordings; the same class by class, those with DAY_GAIN_MIN_PHRASES phrases at least that day; the song against the
background of the recordings as they are, under and above 1.3 kHz; the days whose background under 1.3 kHz is
LOW_NOISE dB above its median are shaded, a dotted line marks the days without recording), and the figure
marron1_day_gain_bands.webp, from day_gain_bands.csv (the gain of each day by mel band: all the days against the
frequency, and the same against the frequency for each period of GAIN_PERIODS, with the single gain of the train songs
of day_gain_days.csv as a dotted line). The figure marron1_day_gain_class_bands.webp, from day_gain_class_bands.csv: the
gain of each class of phrase by mel band, each period of CLASS_PERIODS against June 6-16, their median, and the share of
the variance of these gains that the profile common to the classes carries.

The treatments of the drift between the days of marron1 compared (DRIFT_METHODS, by family): the figure
marron1_drift_methods.webp and the table of the page, from day_drift_methods.csv (one row per treatment) and
day_drift_methods_phrases.csv (one row per treatment, phrase and block of days) of outputs/next_phrase/audio/analysis/. For
every treatment, the same reservoir (random_ei, 500 neurons, the best trial of its study on the MFCC as recorded) and the
same measures: the accuracy of the ridge readout on the test songs (10 seeds, the readout trained again on the treated
train songs; also on the songs of May 23-28 only), and, for each of 27 phrase types (seed 0, all the songs), the block
of days (May 23-28: the low noise; May 24-31: the low level of the song) decoded from the mean state of each occurrence
on its first six principal components (balanced accuracy, logistic regression, folds by song) and the two k-means groups
of the first three against the block (adjusted Rand index). These two files are written by
canopy.studies.next_phrase.analysis.day_drift_methods, which defines each treatment.
The mel spectrogram of the two recordings above under each treatment, marron1_drift_spectrogram_<treatment>.webp, from
day_drift_spectrograms.npz (canopy.studies.next_phrase.analysis.drift_spectrograms): the page shows one treatment at a
time. Their sounds, marron1_drift_spectrogram_<treatment>_<k>.ogg: the recording with, in each frame, the mel bands of
the treatment (the bins of its spectrogram multiplied, those outside the band of the treatment removed, the phases kept).
A treatment with a floor is shown and heard as what the reservoir receives, as above: the excess of each band over its
floor (<treatment>_floor of the file), the cells at the floor black and silent.

The recordings must be in canopy/datasets/data.
Run from the root of canopy, after the analysis:
    PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.day_gain
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.day_drift_methods
    PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.drift_spectrograms
    PYTHONPATH=$PWD python visualisations/outils/make_debruitage_canaris.py
"""
import json
import time
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from canopy.preprocessing.denoising import BAND_FLOOR_SPLIT, day_band_gains, denoised, mel_band_floor, noise_profile
from canopy.datasets.load import DATASETS_DIR, annotations_of_songs, download_canary_if_needed, load_songs
from canopy.preprocessing.preprocessing import SONGS_SAMPLING_RATE, canary_mfcc_config, recording_day, song_phrases

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "debruitage_des_canaris.html"
ASSETS = PAGE.with_suffix("")  # (visualisations/résultats/debruitage_des_canaris/)
CANARIES = ["marron1", "llb3", "llb11", "llb16", "markowitz1", "markowitz3", "markowitz5"]
SAMPLED, SEED = 60, 0
WINDOW, OVER = 0.023, 2.0  # (s: 1024 samples at 44.1 kHz; noise subtracted: twice its mean power)
SECONDS, LEAD = 6.0, 1.5
RATE, N_FFT, HOP, MAX_HZ, DB_RANGE = 22050, 512, 128, 10000, 80
BAND = (500, 8000)  # (Hz: the band of the MFCC; nothing is kept below it)
LOW_BAND = (150, 500)  # (Hz, below the song: the band where the short noises over all the frequencies are detected)
# (periods of the figure of the gain by band: name, first day, last day, colour)
GAIN_PERIODS = [("22 mai", "2016-05-22", "2016-05-22", "#111827"), ("23–25 mai", "2016-05-23", "2016-05-25", "#f4a230"), ("26–31 mai", "2016-05-26", "2016-05-31", "#f47230"),
                ("6–8 juin", "2016-06-06", "2016-06-08", "#10a37f"), ("9–16 juin", "2016-06-09", "2016-06-16", "#257de0")]
# (periods of the gain of each class by band, as in day_gain_class_bands.csv, and their names; classes for a band to be shown)
CLASS_PERIODS, CLASS_MIN_CLASSES = dict(may_22_23="22–23 mai", may_24_28="24–28 mai", may_29_31="29–31 mai"), 4
LOW_LEVEL = 2.0  # (dB under the usual level of the song for a day to count as a day of low level)
DAY_GAIN_MIN_PHRASES, LOW_NOISE = 10, 5.0  # (phrases of a class on a day for its line; dB of the low background of the shaded days)
# (families of the treatments of the drift: name, colour; then each treatment: its name in day_drift_methods.csv, family,
# name on the page, what it changes, what it is estimated from, an option of canopy.datasets.load.load_dataset or not)
DRIFT_FAMILIES = [("Référence", "#111827"), ("Retirer le bruit de fond", "#f47230"), ("Bruit de fond et niveau ensemble", "#10a37f")]
DRIFT_METHODS = [
    ("raw", 0, "MFCC bruts, 500–8 000 Hz", "rien", "rien", True),
    ("denoised", 1, "Débruitage (soustraction spectrale)", "le son", "le fond de chaque enregistrement", True),
    ("floor", 1, "Plancher fixe par bande", "les dB des bandes mel", "le fond des enregistrements d'entraînement", True),
    ("highpass", 1, "Bande réduite à 1 300–8 000 Hz", "la bande des MFCC", "rien", False),
    ("background", 1, "Fond de chaque enregistrement soustrait", "les dB des bandes mel", "le fond de chaque enregistrement", False),
    ("gain_floor", 2, "Gain du jour + plancher", "le son, puis les dB", "les phrases du jour, le fond", False),
    ("floor_gain", 2, "Plancher + gain du jour sur le chant", "les dB des bandes mel", "le fond, les phrases du jour", False),
    ("band_gain_floor", 2, "Gain par bande + plancher", "les dB des bandes mel", "les phrases du jour, le fond", False),
    ("floor_band_gain", 2, "Plancher + gain par bande sur le chant", "les dB des bandes mel", "le fond, les phrases du jour", True)]
# (contrasts of day_drift_methods.csv shown: name there, title, the two periods; their controls: two periods of June without
  # known defect; dB taken from the test songs for the accuracy lost)
DRIFT_CONTRASTS = [("noise", "Bruit grave seul", "24–28 mai / 29–31 mai"), ("level", "Niveau du chant seul", "29–31 mai / 6–16 juin")]
DRIFT_CONTROLS = [("control_ends", "6–8 / 14–16 juin"), ("control_halves", "6–10 / 11–16 juin")]
DRIFT_ATTENUATION = 5
# (spectrograms of the treatments: size of a figure, percentiles of the dB at the ends of the colours, frequencies marked)
SPECTROGRAM_SIZE, SPECTROGRAM_PERCENTILES, SPECTROGRAM_TICKS = (14, 3.9), (1, 99.9), (500, 1000, 1300, 2000, 3000, 4000, 6000, 8000)
SOUND_PASSES = 5  # (passes of the gain of the bins that gives to a sound the mel bands of a treatment)
FLOOR_DAYS, FLOOR_PASSES = {"May_26_2016": "26 mai 2016", "June_11_2016": "11 juin 2016"}, 3  # (days of the recordings with the floor of each mel band)

VERSION = int(time.time())  # (in the addresses of the images and of the sounds: a browser reads them again after each run)
rng = np.random.default_rng(SEED)
ASSETS.mkdir(parents=True, exist_ok=True)
examples = []
for canary in CANARIES:
    # the annotations and the recordings of the canary (the large folders of llb: SAMPLED files of annotations read)
    if canary == "marron1":
        annotations = annotations_of_songs()
        paths = {p.name: p for p in download_canary_if_needed()[1].rglob("*.wav")}
    else:
        files = sorted((DATASETS_DIR / canary).glob("*.csv"))
        annotations = pd.concat([pd.read_csv(files[k], usecols=["wave", "start", "end", "syll"]) for k in rng.choice(len(files), min(4 * SAMPLED, len(files)), replace=False)], ignore_index=True)
        annotations["syll"] = annotations["syll"].astype(str)
        paths = {p.name: p for p in (DATASETS_DIR / canary).glob("*.wav")}
    by_song = dict(tuple(annotations.groupby("wave")))
    waves = sorted(set(by_song) & set(paths))
    measured = []  # (noise - song in the band before the denoising (dB), recording)
    for wave in [waves[k] for k in rng.choice(len(waves), min(SAMPLED, len(waves)), replace=False)]:
        audio, rate = sf.read(paths[wave], dtype="float32", always_2d=True)
        audio, n_fft = audio.mean(axis=1), int(2 ** round(np.log2(rate * WINDOW)))
        phrases = song_phrases(by_song[wave], wave, ("SIL", "TRASH"), True)
        profile = noise_profile(audio, rate, phrases, n_fft, median=True)
        if profile is None or not phrases:
            continue
        # levels in the band, outside and inside the phrases, before and after the denoising
        times, half = np.arange(1 + len(audio) // (n_fft // 4)) * (n_fft // 4) / rate, n_fft / 2 / rate
        inside = np.zeros(len(times), bool)
        outside = np.ones(len(times), bool)
        for start, end, _ in phrases:
            inside |= (times > start + half) & (times < end - half)
            outside &= (times < start - half) | (times > end + half)
        band = (librosa.fft_frequencies(sr=rate, n_fft=n_fft) >= BAND[0]) & (librosa.fft_frequencies(sr=rate, n_fft=n_fft) < BAND[1])
        clean = denoised(audio, profile, n_fft, over=OVER, min_frequency=BAND[0], rate=rate, transient_bands=(LOW_BAND, BAND))
        levels = {}
        for name, signal in (("before", audio), ("after", clean)):
            power = np.abs(librosa.stft(signal, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
            levels[name] = [float(10 * np.log10(np.median(power[band][:, outside[:power.shape[1]]], axis=1).mean() + 1e-20)),
                            float(10 * np.log10(power[band][:, inside[:power.shape[1]]].mean() + 1e-20))]
        measured.append((levels["before"][0] - levels["before"][1], wave, rate, phrases, levels))
    measured.sort(key=lambda m: m[0])
    for k, (title, (_, wave, rate, phrases, levels)) in enumerate([("le plus bruité", measured[-1]), ("médian", measured[len(measured) // 2])]):
        audio, _ = sf.read(paths[wave], dtype="float32", always_2d=True)
        audio, n_fft = audio.mean(axis=1), int(2 ** round(np.log2(rate * WINDOW)))
        clean = denoised(audio, noise_profile(audio, rate, phrases, n_fft, median=True), n_fft, over=OVER, min_frequency=BAND[0], rate=rate, transient_bands=(LOW_BAND, BAND))
        first = max(0, int((phrases[0][0] - LEAD) * rate))
        clips = [resample_poly(signal[first:first + int(SECONDS * rate)], RATE, rate).astype(np.float32) for signal in (audio, clean)]
        gain = 0.9 / max(np.abs(clips[0]).max(), 1e-9)  # (the same gain before and after: the levels can be compared)
        top = None
        for name, clip in zip(("before", "after"), clips):
            sf.write(ASSETS / f"{canary}_{k}_{name}.ogg", np.clip(gain * clip, -1, 1), RATE, format="OGG", subtype="VORBIS")
            power = np.abs(librosa.stft(clip, n_fft=N_FFT, hop_length=HOP)) ** 2
            bins = int(MAX_HZ / (RATE / N_FFT)) + 1
            top = power[:bins].max() if top is None else top  # (the maximum of the extract before, for both spectrograms)
            db = 10 * np.log10(power[:bins] / top + 1e-12)
            db = db[: bins // 2 * 2].reshape(bins // 2, 2, -1).mean(axis=1)
            plt.imsave(ASSETS / f"{canary}_{k}_{name}.webp", np.flipud(db), cmap="magma", vmin=-DB_RANGE, vmax=0, format="webp", pil_kwargs={"quality": 75})
        examples.append(dict(canary=canary, title=title, wave=wave, file=f"debruitage_des_canaris/{canary}_{k}", version=VERSION, start=round(first / rate, 2), sampled=len(measured),
                             noise=[round(levels["before"][0], 1), round(levels["after"][0], 1)], song=[round(levels["before"][1], 1), round(levels["after"][1], 1)]))
        print(f"{canary}, {title}: {wave}; noise {levels['before'][0]:.1f} -> {levels['after'][0]:.1f} dB, song {levels['before'][1]:.1f} -> {levels['after'][1]:.1f} dB ({len(measured)} recordings measured)")

# ---- the current treatment of the drift, in the sound of a recording of marron1 of each day of FLOOR_DAYS: the fixed
# floor of each mel band of the train recordings, then the gain of the day by band on the cells above it
# (as canopy.datasets.load.load_dataset(band_floor=True, day_gain=True))
songs, train_songs, _ = load_songs()
config = canary_mfcc_config(SONGS_SAMPLING_RATE)
gains = day_band_gains({wave: songs[wave]["audio"] for wave in train_songs}, config, annotations_of_songs())
floor = mel_band_floor({wave: songs[wave]["audio"] for wave in train_songs}, config, annotations_of_songs())
stft_args = dict(n_fft=config["n_fft"], hop_length=config["hop_length"], win_length=config["win_length"])
filters = librosa.filters.mel(sr=SONGS_SAMPLING_RATE, n_fft=config["n_fft"], fmin=config["fmin"], fmax=config["fmax"])
weights = filters / np.maximum(filters.sum(axis=0), 1e-12)  # (of the bands in each bin: 0 outside the band of the MFCC)
mel_db = lambda signal: 10 * np.log10(filters @ np.abs(librosa.stft(signal, **stft_args)) ** 2 + 1e-20)
# (the level of a floor made flat: the median of the floors of the bands above BAND_FLOOR_SPLIT, where the floor is low)
flat_floor = np.median(floor[librosa.mel_frequencies(n_mels=len(floor) + 2, fmin=config["fmin"], fmax=config["fmax"])[1:-1] >= BAND_FLOOR_SPLIT])
gain_examples = []
for k, day in enumerate(FLOOR_DAYS):
    wave = sorted(w for w in songs if f"_{day}_" in w and songs[w]["phrases"])[0]
    audio, phrases = songs[wave]["audio"], songs[wave]["phrases"]
    S = librosa.stft(audio, **stft_args)
    # what the reservoir receives: how far each band is above its floor, once the cells above it corrected by the gain of the
    # day in the band (the MinMax scaling of the MFCC removes a constant floor). In the sound: a band at its floor is silent,
    # a band above keeps its excess, over a floor at the same level in all the bands
    recorded = mel_db(audio)
    treated = np.maximum(np.where(recorded > floor[:, None], recorded - gains.loc[recording_day(wave)].to_numpy()[:, None], floor[:, None]), floor[:, None])
    power, gain, over = np.abs(S) ** 2, np.ones(S.shape), treated > floor[:, None]
    target = treated - floor[:, None] + flat_floor
    for _ in range(FLOOR_PASSES):  # (the gain of each band, 0 at the floor, then that of each bin)
        gain *= weights.T @ np.where(over, 10 ** ((target - 10 * np.log10(filters @ (gain * power) + 1e-20)) / 10), 0)
    floored = librosa.istft(np.sqrt(gain) * S, hop_length=config["hop_length"], win_length=config["win_length"], n_fft=config["n_fft"], length=len(audio))
    # (check: the dB of the mel bands of the sound against the excess over the floor, on the cells above it)
    error = np.abs(mel_db(floored) - target)[over]
    # levels in the band of the MFCC, outside and inside the phrases, of the recording as it is and treated (as for the denoising)
    times, half = np.arange(S.shape[1]) * config["hop_length"] / SONGS_SAMPLING_RATE, config["win_length"] / 2 / SONGS_SAMPLING_RATE
    inside, outside = np.zeros(len(times), bool), np.ones(len(times), bool)
    for start, end, _ in phrases:
        inside |= (times > start + half) & (times < end - half)
        outside &= (times < start - half) | (times > end + half)
    band = filters.sum(axis=0) > 0
    levels = {}
    for name, signal in (("before", audio), ("after", floored)):
        p = np.abs(librosa.stft(signal, **stft_args)) ** 2
        levels[name] = [float(10 * np.log10(np.median(p[band][:, outside], axis=1).mean() + 1e-20)), float(10 * np.log10(p[band][:, inside].mean() + 1e-20))]
    first = max(0, int((phrases[0][0] - LEAD) * SONGS_SAMPLING_RATE))
    clips = [resample_poly(signal[first:first + int(SECONDS * SONGS_SAMPLING_RATE)], RATE, SONGS_SAMPLING_RATE).astype(np.float32) for signal in (audio, floored)]
    volume = 0.9 / max(max(np.abs(clip).max() for clip in clips), 1e-9)  # (the same gain before and after, the louder of the two below 1)
    top = None
    for name, clip in zip(("before", "after"), clips):
        sf.write(ASSETS / f"marron1_gain_{k}_{name}.ogg", volume * clip, RATE, format="OGG", subtype="VORBIS")
        p = np.abs(librosa.stft(clip, n_fft=N_FFT, hop_length=HOP)) ** 2
        bins = int(MAX_HZ / (RATE / N_FFT)) + 1
        top = p[:bins].max() if top is None else top
        db = 10 * np.log10(p[:bins] / top + 1e-12)
        db = db[: bins // 2 * 2].reshape(bins // 2, 2, -1).mean(axis=1)
        plt.imsave(ASSETS / f"marron1_gain_{k}_{name}.webp", np.flipud(db), cmap="magma", vmin=-DB_RANGE, vmax=0, format="webp", pil_kwargs={"quality": 75})
    gain_examples.append(dict(canary="marron1", title=FLOOR_DAYS[day], wave=wave, file=f"debruitage_des_canaris/marron1_gain_{k}", version=VERSION, start=round(first / SONGS_SAMPLING_RATE, 2),
                     gain=round(float(gains.loc[recording_day(wave)].mean()), 1), gains=[round(float(gains.loc[recording_day(wave)].min()), 1), round(float(gains.loc[recording_day(wave)].max()), 1)], noise=[round(levels["before"][0], 1), round(levels["after"][0], 1)],
                     song=[round(levels["before"][1], 1), round(levels["after"][1], 1)]))
    print(f"{day}: {wave}; gain of the day by band, mean {gains.loc[recording_day(wave)].mean():.1f} dB; noise {levels['before'][0]:.1f} -> {levels['after'][0]:.1f} dB, "
          f"song {levels['before'][1]:.1f} -> {levels['after'][1]:.1f} dB; mel bands of the sound against the MFCC with the floor: "
          f"{np.median(error):.2f} dB (median), {np.percentile(error, 95):.2f} dB (95 %)")

# ---- the level of the song of marron1 by day of recording (canopy.studies.next_phrase.analysis.day_gain)
analysis = ROOT / "outputs" / "next_phrase" / "audio" / "analysis"
days, by_class, by_recording = [pd.read_csv(analysis / f"day_gain_{name}.csv") for name in ("days", "classes", "recordings")]
position = {day: k for k, day in enumerate(days.day)}
dates = pd.to_datetime(days.day)
noisy = np.flatnonzero(days.background_low > LOW_NOISE)  # (the days of the low noise)
breaks = [k + 0.5 for k in range(len(days) - 1) if (dates[k + 1] - dates[k]).days > 1]  # (days without recording)
figure, axes = plt.subplots(1, 3, figsize=(18, 4.8))
jitter = np.random.default_rng(SEED).uniform(-0.25, 0.25, len(by_recording))
kept = (by_recording["size"] >= 5).to_numpy()
axes[0].scatter(by_recording.day.map(position)[kept] + jitter[kept], by_recording["median"][kept], s=8, color="#257de0", alpha=0.35, linewidths=0, label="un enregistrement")
axes[0].fill_between(range(len(days)), days.q25, days.q75, color="#257de0", alpha=0.15, lw=0, label="moitié centrale des phrases")
axes[0].plot(range(len(days)), days.gain, color="#111827", lw=1.8, marker="o", ms=3.5, label="médiane du jour")
for k, gain in enumerate(days.gain):
    axes[0].text(k, days.q75[k] + 0.35 if gain >= 0 else days.q25[k] - 0.9, f"{gain:+.1f}".replace(".", ",").replace("-", "−"), ha="center", fontsize=6.5, color="#111827")
for label, group in by_class[by_class["size"] >= DAY_GAIN_MIN_PHRASES].groupby("label"):
    axes[1].plot(group.day.map(position), group["median"], color="#257de0", lw=0.7, alpha=0.45)
axes[1].plot(range(len(days)), days.gain, color="#111827", lw=1.8, label="toutes les classes")
axes[1].plot([], [], color="#257de0", lw=0.7, label=f"une classe de phrase ({DAY_GAIN_MIN_PHRASES} phrases au moins ce jour)")
axes[2].plot(range(len(days)), days.gain, color="#111827", lw=1.8, marker="o", ms=3.5, label="niveau du chant débruité")
axes[2].plot(range(len(days)), days.background_high, color="#10a37f", lw=1.6, marker="o", ms=3, label="fond au-dessus de 1,3 kHz (enregistré)")
axes[2].plot(range(len(days)), days.background_low, color="#f47230", lw=1.6, marker="o", ms=3, label="fond sous 1,3 kHz (enregistré)")
for ax, title, limits, corner in [(axes[0], f"Niveau du chant débruité de chaque jour\n(écart au niveau de la classe de chaque phrase, {f'{days.phrases.sum():,}'.replace(',', ' ')} phrases)", (-11, 9), "lower right"),
                                  (axes[1], "Le même écart, classe par classe\n(un gain de l'enregistrement déplace toutes les classes ensemble)", (-11, 9), "lower right"),
                                  (axes[2], "Chant et fond de chaque jour, autour de leur médiane\n(un gain de l'enregistrement déplace aussi le fond)", (-11, 12), "upper right")]:
    if len(noisy):
        ax.axvspan(noisy.min() - 0.5, noisy.max() + 0.5, color="#f47230", alpha=0.08, lw=0)
    for x in breaks:
        ax.axvline(x, color="#9ca3af", lw=0.8, ls=":")
    ax.axhline(0, color="#9ca3af", lw=0.8, ls="--")
    ax.set_xticks(range(len(days)), [f"{date.day}/{date.month}" for date in dates], fontsize=7, rotation=60)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylabel("dB", fontsize=9)
    ax.set_ylim(*limits)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc=corner)
    ax.spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(ASSETS / "marron1_day_gain.webp", dpi=140, pil_kwargs={"quality": 85})
plt.close(figure)
# (the gain of each day by mel band: all the days, then each period against the frequency, with its single gain)
bands = pd.read_csv(analysis / "day_gain_bands.csv", index_col=0)
centres, band_dates = bands.columns.astype(float).to_numpy(), pd.to_datetime(bands.index)
figure, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
image = axes[0].imshow(bands.to_numpy().T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-8, vmax=8)
shown = [500, 1000, 1300, 2000, 3000, 4000, 6000, 8000, 10000]
axes[0].set_yticks([np.argmin(np.abs(centres - f)) for f in shown], [f"{f:,}".replace(",", " ") for f in shown], fontsize=8)
axes[0].set_xticks(range(len(band_dates)), [f"{date.day}/{date.month}" for date in band_dates], fontsize=7, rotation=60)
axes[0].set_ylabel("fréquence (Hz)", fontsize=9)
axes[0].set_title("Gain du chant de chaque jour, par bande de fréquence (dB)\n(écart au niveau habituel des classes dans la bande)", fontsize=9.5)
figure.colorbar(image, ax=axes[0], pad=0.02).ax.tick_params(labelsize=8)
single = days.set_index("day").gain_train.reindex(bands.index).to_numpy()
for name, first, last, colour in GAIN_PERIODS:
    period = np.asarray((band_dates >= first) & (band_dates <= last))
    for row in bands.to_numpy()[period]:
        axes[1].plot(centres, row, color=colour, lw=0.7, alpha=0.5)
    axes[1].plot(centres, np.median(bands.to_numpy()[period], axis=0), color=colour, lw=2.2, label=name)
    axes[1].plot(centres, np.full(len(centres), np.median(single[period])), color=colour, lw=1, ls="--")
axes[1].set_xscale("log")
axes[1].set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1 000", "2 000", "4 000", "8 000"], fontsize=8)
axes[1].axhline(0, color="#9ca3af", lw=0.8)
axes[1].set_xlabel("fréquence (Hz)", fontsize=9)
axes[1].set_ylabel("dB", fontsize=9)
axes[1].set_title("Le même gain selon la fréquence, par période\n(trait fin : un jour ; trait épais : médiane ; pointillé : gain unique)", fontsize=9.5)
axes[1].legend(fontsize=8, frameon=False, ncol=2)
axes[1].tick_params(axis="y", labelsize=8)
axes[1].spines[["top", "right"]].set_visible(False)
figure.tight_layout()
figure.savefig(ASSETS / "marron1_day_gain_bands.webp", dpi=140, pil_kwargs={"quality": 85})
plt.close(figure)
# (the gain of each class of phrase by mel band, each period against June 6-16: one thin line per class, their median, and
# the share of the variance of these gains of the profile common to the classes, of a level of its own for each class
# (its median gap to the profile) and of a shape of its own (the remainder); the bands where CLASS_MIN_CLASSES classes count)
class_bands = pd.read_csv(analysis / "day_gain_class_bands.csv")
figure, axes = plt.subplots(1, len(CLASS_PERIODS) + 1, figsize=(17, 4.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1] * len(CLASS_PERIODS) + [0.62]))
class_periods = []
for ax, (period, name) in zip(axes, CLASS_PERIODS.items()):
    wide = class_bands[class_bands.period == period].pivot(index="hz", columns="label", values="gain")
    wide = wide[wide.notna().sum(axis=1) >= CLASS_MIN_CLASSES]
    profile = wide.median(axis=1)
    between = wide.sub(profile, axis=0).to_numpy()
    offsets = np.nanmedian(between, axis=0)
    filled = lambda values: np.where(np.isnan(wide.to_numpy()), np.nan, values)
    parts = np.array([np.nanvar(filled(profile.to_numpy()[:, None])), np.nanvar(filled(offsets[None, :])), np.nanvar(between - offsets)])
    class_periods.append(dict(name=name, classes=wide.shape[1], profile=[round(float(profile.min()), 1), round(float(profile.max()), 1)], gap=round(float(np.nanstd(between)), 1),
                              shares=[round(float(v)) for v in 100 * parts / parts.sum()]))
    for label in wide:
        ax.plot(wide.index, wide[label], color="#257de0", lw=0.8, alpha=0.35)
    ax.plot(wide.index, profile, color="#111827", lw=2.2)
    ax.axhline(0, color="#9ca3af", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(500, 8200)
    ax.set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1 000", "2 000", "4 000", "8 000"], fontsize=8)
    ax.minorticks_off()
    ax.set_ylim(-24, 12)
    ax.set_xlabel("fréquence (Hz)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(f"{name} contre 6–16 juin\n{wide.shape[1]} classes ; écart au profil commun : " + f"{np.nanstd(between):.1f} dB".replace(".", ","), fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("niveau de la classe dans la bande,\npériode moins juin (dB)", fontsize=9)
axes[0].plot([], [], color="#257de0", lw=0.8, alpha=0.6, label="une classe de phrase")
axes[0].plot([], [], color="#111827", lw=2.2, label="médiane des classes")
axes[0].legend(fontsize=8, frameon=False, loc="lower left")
bottom = np.zeros(len(class_periods))
for k, (name, colour) in enumerate([("profil commun à toutes les classes", "#111827"), ("niveau propre à la classe", "#f4a230"), ("forme propre à la classe", "#f47230")]):
    share = np.array([period["shares"][k] for period in class_periods])
    axes[-1].bar(range(len(share)), share, bottom=bottom, color=colour, width=0.6, label=name)
    for x, (value, base) in enumerate(zip(share, bottom)):
        if value > 6:
            axes[-1].text(x, base + value / 2, f"{value:.0f} %", ha="center", va="center", color="#fff", fontsize=8.5)
    bottom += share
axes[-1].set_xticks(range(len(class_periods)), [period["name"] for period in class_periods], fontsize=8)
axes[-1].set_ylim(0, 100)
axes[-1].tick_params(axis="y", labelsize=8)
axes[-1].set_title("Part de la variance des écarts\n(classe × bande)", fontsize=9.5)
axes[-1].spines[["top", "right"]].set_visible(False)
axes[-1].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
figure.savefig(ASSETS / "marron1_day_gain_class_bands.webp", dpi=130, pil_kwargs={"quality": 85})
plt.close(figure)
spread = by_class[by_class["size"] >= DAY_GAIN_MIN_PHRASES].pivot(index="day", columns="label", values="median").std(axis=1).median()
french = lambda day: f"{pd.Timestamp(day).day} {['mai', 'juin'][pd.Timestamp(day).month - 5]}"
day_gain = dict(file="debruitage_des_canaris/marron1_day_gain.webp", bands_file="debruitage_des_canaris/marron1_day_gain_bands.webp", version=VERSION,
                class_bands_file="debruitage_des_canaris/marron1_day_gain_class_bands.webp", class_periods=class_periods,
                bands=[round(float(bands.to_numpy().min()), 1), round(float(bands.to_numpy().max()), 1), round(float((bands.max(axis=1) - bands.min(axis=1)).median()), 1)], days=len(days), phrases=int(days.phrases.sum()),
                lowest=[round(float(days.gain.min()), 1), french(days.day[days.gain.idxmin()])], highest=[round(float(days.gain.max()), 1), french(days.day[days.gain.idxmax()])],
                spread=round(float(spread), 1), background=round(float(days.background_high.max() - days.background_high.min()), 1),
                noisy=[french(days.day[noisy.min()]), french(days.day[noisy.max()])] if len(noisy) else None,
                # (saturated phrases: the largest share of a day, and the share over the days of a level LOW_LEVEL dB under the usual one)
                saturated=[round(100 * float(days.saturated.max()), 1), french(days.day[days.saturated.idxmax()]), round(100 * float(days.saturated[days.gain < -LOW_LEVEL].mean()), 1),
                           french(days.day[days.gain < -LOW_LEVEL].min()), french(days.day[days.gain < -LOW_LEVEL].max())],
                silent=int(days.silent_recordings.sum()))
print(f"level of the song: from {day_gain['lowest']} to {day_gain['highest']} dB; between classes {day_gain['spread']} dB; background above 1.3 kHz within {day_gain['background']} dB")

# ---- the treatments of the drift between the days compared on the same measures (rows: the treatments, by family)
measures = pd.read_csv(analysis / "day_drift_methods.csv").set_index("method")
by_phrase = pd.read_csv(analysis / "day_drift_methods_phrases.csv")
rows = len(DRIFT_METHODS) - 1 - np.arange(len(DRIFT_METHODS)) - np.array([0.6 * family for _, family, *_ in DRIFT_METHODS])  # (a gap between two families)
colours = [DRIFT_FAMILIES[family][1] for _, family, *_ in DRIFT_METHODS]
keys = [key for key, *_ in DRIFT_METHODS]
figure, axes = plt.subplots(1, 4, figsize=(17, 0.42 * len(DRIFT_METHODS) + 2.6), sharey=True, gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1]))
# (the gap of accuracy to the MFCC as recorded and the accuracy lost with quieter test songs, with their intervals)
for ax, column, title in [(axes[0], "gap_raw", f"Écart de précision aux MFCC bruts (points)\n{int(measures.seeds.max())} graines ; intervalle à 95 %\npar tirage des chants de test"),
                          (axes[1], f"loss_{DRIFT_ATTENUATION}", f"Précision perdue quand le chant de test\nbaisse de {DRIFT_ATTENUATION} dB (points)\ngraine 0 ; même intervalle")]:
    value, low, high = (100 * measures[name][keys].to_numpy() for name in (column, column + "_low", column + "_high"))
    ax.errorbar(value, rows, xerr=[value - low, high - value], fmt="none", ecolor="#9ca3af", elinewidth=1.4, capsize=2.5)
    ax.scatter(value, rows, s=46, c=colours, zorder=3)
    ax.axvline(0, color="#9ca3af", lw=0.9, ls=":")
    ax.axvline(value[keys.index("raw")], color="#111827", lw=0.9, ls="--")  # (the MFCC as recorded)
    ax.set_title(title, fontsize=9.5)
# (each contrast: the period decoded from the states, by phrase, and the two controls of the same treatment as grey marks)
for ax, (contrast, title, periods) in zip(axes[2:], DRIFT_CONTRASTS):
    for y, colour, key in zip(rows, colours, keys):
        values = 100 * by_phrase[(by_phrase.method == key) & (by_phrase.contrast == contrast)].decoded.to_numpy()
        ax.plot(np.percentile(values, [25, 75]), [y, y], color=colour, lw=3.2, alpha=0.3, solid_capstyle="round")
        ax.scatter(np.median(values), y, s=46, color=colour, zorder=3)
        ax.scatter([100 * measures[f"decoded_{control}"][key] for control, _ in DRIFT_CONTROLS], [y, y], s=90, marker="|", color="#6b7280", zorder=2)
    ax.axvline(50, color="#9ca3af", lw=0.9, ls=":")
    ax.axvline(100 * measures[f"decoded_{contrast}"]["raw"], color="#111827", lw=0.9, ls="--")
    ax.set_title(f"{title} ({periods}) :\npériode retrouvée depuis les états (%)\ntraits gris : les deux témoins de juin", fontsize=9.5)
for ax in axes:
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_yticks(rows, [f"{number}. {name}" for number, (_, _, name, *_) in enumerate(DRIFT_METHODS, 1)], fontsize=8.5)
for label, colour in zip(axes[0].get_yticklabels(), colours):
    label.set_color(colour)
for family, (family_name, colour) in enumerate(DRIFT_FAMILIES):  # (the name of each family above its first treatment)
    axes[0].text(-0.02, max(y for y, (_, f, *_) in zip(rows, DRIFT_METHODS) if f == family) + 0.62, family_name, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                 fontsize=8.5, fontweight="bold", color=colour)
axes[0].set_ylim(rows.min() - 0.7, rows.max() + 1.1)
figure.tight_layout()
figure.savefig(ASSETS / "marron1_drift_methods.webp", dpi=140, pil_kwargs={"quality": 88})
plt.close(figure)
# ---- the mel spectrogram of the two recordings above under each treatment (canopy.studies.next_phrase.analysis.drift_spectrograms):
# one figure per treatment, the dB with the same colours in all of them
spectrograms = np.load(analysis / "day_drift_spectrograms.npz")
assert list(spectrograms["waves"]) == [e["wave"] for e in gain_examples] and np.allclose(spectrograms["starts"], [e["start"] for e in gain_examples], atol=0.01)
shown = [key for key, *_ in DRIFT_METHODS if f"{key}_0" in spectrograms]
panels = {}
# (a treatment with a floor is shown and heard as what the reservoir receives, as the examples above: how far each band is
# above its floor, over a floor made flat; the cells at the floor are masked: black and silent)
received = {}
for key in shown:
    for k in range(2):
        received[key, k] = np.ma.masked_invalid(spectrograms[f"{key}_{k}"].astype(float))
        if f"{key}_floor" in spectrograms:
            band_floor = spectrograms[f"{key}_floor"]
            above = librosa.mel_frequencies(n_mels=len(band_floor) + 2, fmin=spectrograms[f"{key}_band"][0], fmax=spectrograms[f"{key}_band"][1])[1:-1] >= BAND_FLOOR_SPLIT
            received[key, k] = np.ma.masked_where(spectrograms[f"{key}_{k}"] <= band_floor[:, None], received[key, k] - band_floor[:, None].astype(float) + np.median(band_floor[above].astype(float)))
limits = np.percentile(np.concatenate([received[key, k].compressed() for key in shown for k in range(2)]), SPECTROGRAM_PERCENTILES)
for number, (key, family, name, *_) in enumerate(DRIFT_METHODS, 1):
    if key not in shown:
        continue
    fmin, fmax = spectrograms[f"{key}_band"]
    figure, axes = plt.subplots(1, 2, figsize=SPECTROGRAM_SIZE, sharey=True, constrained_layout=True)
    for k, (ax, example) in enumerate(zip(axes, gain_examples)):
        S = received[key, k]
        image = ax.imshow(S, origin="lower", aspect="auto", cmap=plt.get_cmap("magma").with_extremes(bad="black"), interpolation="nearest", extent=(0, S.shape[1] * float(spectrograms["hop"]), 0, len(S)),
                          vmin=limits[0], vmax=limits[1])
        ax.set_title(f"Enregistrement du {example['title']}", fontsize=9.5)
        ax.set_xlabel("temps (s)", fontsize=8.5)
        ax.tick_params(labelsize=8)
    # (the centre of the band b, at the height b + 0.5, is the (b + 1)th of the len(S) + 2 frequencies evenly spaced in mel from fmin to fmax)
    ticks = [f for f in SPECTROGRAM_TICKS if fmin <= f <= fmax]
    mel = librosa.hz_to_mel(np.array([fmin, fmax, *ticks], float))
    axes[0].set_yticks(np.clip((mel[2:] - mel[0]) / (mel[1] - mel[0]) * (len(S) + 1) - 0.5, 0, len(S)), [f"{f / 1000:g}".replace(".", ",") for f in ticks])
    axes[0].set_ylabel("fréquence (kHz), bandes mel", fontsize=8.5)
    figure.colorbar(image, ax=axes, pad=0.01, aspect=18).set_label("dB", fontsize=8.5)
    figure.suptitle(f"{number}. {name}", x=0.005, ha="left", fontsize=10.5, fontweight="bold", color=DRIFT_FAMILIES[family][1])
    figure.savefig(ASSETS / f"marron1_drift_spectrogram_{key}.webp", dpi=120, pil_kwargs={"quality": 85})
    # (the place of each spectrogram in the figure, % from its left and its top: left, top, width, height)
    panels[key] = [[round(100 * v, 2) for v in (box.x0, 1 - box.y1, box.width, box.height)] for box in (ax.get_position() for ax in axes)]
    plt.close(figure)
# the sound of each spectrogram: each bin of the spectrogram of the recording multiplied so that the mel bands of the sound are
# those of the treatment (the gain of a bin: the mean of those of its bands, weighted by the mel filters, SOUND_PASSES passes),
# the bins outside its band removed, the phases kept
clips = {}
for k, (wave, start) in enumerate(zip(spectrograms["waves"], spectrograms["starts"])):
    first = int(start / float(spectrograms["hop"]))
    S = librosa.stft(songs[wave]["audio"], **stft_args)[:, first:first + spectrograms[f"raw_{k}"].shape[1]]
    power = np.abs(S) ** 2
    for key in shown:
        bank = librosa.filters.mel(sr=SONGS_SAMPLING_RATE, n_fft=config["n_fft"], fmin=spectrograms[f"{key}_band"][0], fmax=spectrograms[f"{key}_band"][1])
        share = bank / np.maximum(bank.sum(axis=0), 1e-12)
        target, silent = received[key, k].filled(0.0), np.ma.getmaskarray(received[key, k])
        gain = np.ones(power.shape)
        for _ in range(SOUND_PASSES):
            gain *= share.T @ np.where(silent, 0, 10 ** ((target - 10 * np.log10(bank @ (gain * power) + 1e-20)) / 10))
        clips[key, k] = librosa.istft(np.sqrt(gain) * S, hop_length=config["hop_length"], win_length=config["win_length"], n_fft=config["n_fft"])
        error = np.abs(10 * np.log10(bank @ np.abs(librosa.stft(clips[key, k], **stft_args))[:, :target.shape[1]] ** 2 + 1e-20) - target)[:, 2:-2][~silent[:, 2:-2]]
        print(f"sound of {key}, {wave}: mel bands of the sound against those of the treatment: {np.median(error):.2f} dB (median), {np.percentile(error, 95):.2f} dB (95 %)")
# (the same gain for all the sounds, the loudest below 1: a treatment that amplifies a recording is heard louder)
volume = 0.9 / max(np.abs(clip).max() for clip in clips.values())
for (key, k), clip in clips.items():
    sf.write(ASSETS / f"marron1_drift_spectrogram_{key}_{k}.ogg", volume * clip, SONGS_SAMPLING_RATE, format="OGG", subtype="VORBIS")
print(f"spectrograms of {len(shown)} treatments, dB from {limits[0]:.0f} to {limits[1]:.0f}")
triple = lambda column, key: [round(100 * float(measures[name][key]), 2) for name in (column, column + "_low", column + "_high")]  # (points: value and ends of its interval)
drift = dict(file="debruitage_des_canaris/marron1_drift_methods.webp", spectrograms="debruitage_des_canaris/marron1_drift_spectrogram_", version=VERSION,
             phrases=int(max(measures[f"phrases_{contrast}"].max() for contrast, *_ in DRIFT_CONTRASTS)), seeds=int(measures.seeds.max()), attenuation=DRIFT_ATTENUATION,
             families=[dict(name=name, colour=colour) for name, colour in DRIFT_FAMILIES], contrasts=[dict(name=title, periods=periods) for _, title, periods in DRIFT_CONTRASTS],
             controls=[periods for _, periods in DRIFT_CONTROLS],
             methods=[dict(key=key, family=family, name=name, acts=acts, uses=uses, repository=repository, panels=panels.get(key), accuracy=round(100 * float(measures.accuracy[key]), 2),
                           gap=triple("gap_raw", key), loss=triple(f"loss_{DRIFT_ATTENUATION}", key),
                           decoded=[round(100 * float(measures[f"decoded_{contrast}"][key]), 1) for contrast, *_ in DRIFT_CONTRASTS],
                           rand=[round(float(measures[f"rand_{contrast}"][key]), 2) for contrast, *_ in DRIFT_CONTRASTS],
                           separated=[int(measures[f"separated_{contrast}"][key]) for contrast, *_ in DRIFT_CONTRASTS],
                           controls=[round(100 * float(measures[f"decoded_{control}"][key]), 1) for control, _ in DRIFT_CONTROLS])
                      for key, family, name, acts, uses, repository in DRIFT_METHODS])
print(f"treatments of the drift: {len(drift['methods'])} compared, {drift['phrases']} phrases")

PAGE.write_text(Path(__file__).with_name("debruitage_canaris_template.html").read_text().replace("/*EXAMPLES*/", json.dumps(examples, ensure_ascii=False))
                .replace("/*GAIN_EXAMPLES*/", json.dumps(gain_examples, ensure_ascii=False))
                .replace("/*DAY_GAIN*/", json.dumps(day_gain, ensure_ascii=False))
                .replace("/*DRIFT*/", json.dumps(drift, ensure_ascii=False)))
print(f"{PAGE}: {len(examples)} examples, {len(gain_examples)} with the gain of the day and the floor, the level of the song of {len(days)} days, {len(drift['methods'])} treatments of the drift")
