"""
Writes visualisations/résultats/debruitage_des_canaris.html: the background noise of the recordings of the canaries (a
fridge or a fan near the cage: a steady noise, strong below 1 kHz, whose level changes from one recording to another)
and its removal, shown before and after on a few recordings.

Denoising (canopy.datasets.vocalizations.noise_profile and denoised): the noise of a recording is, for each frequency,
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

The recordings must be in canopy/datasets.
Run from the root of canopy: PYTHONPATH=$PWD python visualisations/outils/make_debruitage_canaris.py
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

from canopy.datasets.songs import DATASETS_DIR, annotations_of_songs, download_canary_if_needed, song_phrases
from canopy.datasets.vocalizations import denoised, noise_profile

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

PAGE.write_text(Path(__file__).with_name("debruitage_canaris_template.html").read_text().replace("/*EXAMPLES*/", json.dumps(examples, ensure_ascii=False)))
print(f"{PAGE}: {len(examples)} examples")
