"""
Writes visualisations/résultats/phrases_des_classes.html: all the phrases of a class of a canary at once, one small
spectrogram per phrase in a grid, the canary and the class chosen in lists (the ten canaries of the page "Classes de
phrases des canaris", their classes with their family of classes_des_canaris/groupes.json). The thumbnails share the
same scales (PX_PER_SECOND pixels per second, phrases cut to MAX_SECONDS; 0 to MAX_HZ Hz in HEIGHT bands; dB relative
to the maximum of the phrase, DB_RANGE dB shown), computed on the recording denoised as in the page "Débruitage des
canaris" (canopy.preprocessing.denoising.denoised: noise of the recording, the median power of each frequency outside
its phrases, subtracted OVER times, nothing kept below BAND[0] Hz, the short noises over all the frequencies detected
between LOW_BAND[0] and LOW_BAND[1] Hz; a recording with too few frames outside its phrases: the QUANTILE of the power
of each frequency instead). Above the grid, the mean thumbnail of the class (the mean dB of its phrases aligned on
their start).

The phrases are sorted by their distance to the typical phrase of their class (the typical ones first, the atypical or
mislabeled ones last; the page also sorts them by duration or in the order of the recordings): the mean dB of each
band over the phrase and the log of its duration, z-scored over the class, and the Euclidean distance to their median.
A click on a thumbnail plays the phrase denoised (by default; the audio of its class, cut to MAX_SECONDS with CONTEXT
seconds before and after, resampled to AUDIO_RATE Hz and normalized to the same peak) or as recorded (its recording in
canopy/datasets/data, from its start to its end: the page plays it only on this machine).

Phrases: the annotated segments, silences (SIL) and noises (TRASH) ignored, the consecutive segments of the same label
merged (canopy.preprocessing.preprocessing.song_phrases); the calls of marron1 are a class.

Written in visualisations/résultats/phrases_des_classes/ (not tracked: about 100 000 thumbnails): <canary>.js (the
phrases of its classes, read by the page with a script tag: the page works opened as a file), <canary>/<class>.webp
(the thumbnails of the class, COLUMNS per row, in the order of their distance), <canary>/<class>_mean.webp and
<canary>/<class>.ogg (the denoised phrases of the class one after the other, Ogg Vorbis). The
recordings must be in canopy/datasets/data (marron1: downloaded from Zenodo if needed; llb: canopy.datasets.convert_cohen2022).
Several minutes per canary (each recording denoised once).

Run from the root of canopy: PYTHONPATH=$PWD python visualisations/outils/make_phrases_classes.py [canaries]
(all the canaries by default; the page is written again each time, with the canaries already written)
"""
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from canopy.datasets.load import DATASETS_DIR, annotations_of_songs, download_canary_if_needed
from canopy.preprocessing.preprocessing import song_phrases
from canopy.preprocessing.denoising import denoised, noise_profile

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "phrases_des_classes.html"
ASSETS = PAGE.with_suffix("")
GROUPS_FILE = ROOT / "visualisations" / "résultats" / "classes_des_canaris" / "groupes.json"
BIRDS = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
PX_PER_SECOND, MAX_SECONDS, HEIGHT, MAX_HZ, DB_RANGE, COLUMNS = 40, 3.0, 32, 10000, 70, 16
WIDTH = int(PX_PER_SECOND * MAX_SECONDS)  # (pixels of a thumbnail)
AUDIO_RATE, CONTEXT, COMPRESSION = 22050, 0.1, 0.9  # (Hz of the denoised audio, s kept before and after each phrase,
# compression of the Vorbis encoding: about 30 kbps, 500 MB for the nine canaries other than marron1)
# denoising, as in make_classes_canaris.py: window (s), noise subtracted (mean powers), quantile of the power for the
# noise of a recording without frames outside its phrases, band (Hz) where the short noises are detected, band kept
WINDOW, OVER, QUANTILE, LOW_BAND, BAND = 0.023, 2.0, 0.1, (150, 500), (500, 8000)


def natural(label):
    """Sort key of a label: its numbers as numbers ("B2" before "B10", "2" before "10")."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(label))]


def phrases_of(bird):
    """({wave: [(start, end, label)]} of the phrases of a canary, {wave: path of its recording})."""
    if bird == "marron1":
        annotations, paths = annotations_of_songs(), {p.name: p for p in download_canary_if_needed()[1].rglob("*.wav")}
    else:
        folder = DATASETS_DIR / bird
        annotations = pd.concat([pd.read_csv(f, usecols=["wave", "start", "end", "syll"]) for f in sorted(folder.glob("*.csv"))],
                                ignore_index=True)
        annotations["syll"] = annotations["syll"].astype(str)
        paths = {p.name: p for p in folder.glob("*.wav")}
    return {wave: song_phrases(song, wave, ("SIL", "TRASH")) for wave, song in annotations.groupby("wave") if wave in paths}, paths


def write_bird(bird, families):
    """The thumbnails of the phrases of a canary, class by class, and its file <canary>.js."""
    started = time.time()
    songs, paths = phrases_of(bird)
    waves = sorted(songs)
    thumbnails = defaultdict(list)  # {label: [(dB image (HEIGHT, WIDTH) with NaN after the phrase, wave index, start, end,
    # offset and duration of its denoised audio in the audio of its class)]}
    folder = ASSETS / bird
    folder.mkdir(parents=True, exist_ok=True)
    # the denoised audio of each class written as it comes (16-bit samples in a temporary file, encoded at the end):
    # the audio of all the phrases of a canary would not fit in memory
    pcm, written = {}, defaultdict(int)  # (the temporary file and the number of samples written of each class)
    for w, wave in enumerate(waves):
        audio, rate = sf.read(paths[wave], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        n_fft = int(2 ** round(np.log2(rate * WINDOW)))
        profile = noise_profile(audio, rate, songs[wave], n_fft, median=True)
        if profile is None:  # (too few frames outside the phrases: a low quantile of the power of each frequency)
            profile = np.quantile(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2, QUANTILE, axis=1) / np.log(2)
        clean = denoised(audio, profile, n_fft, over=OVER, min_frequency=BAND[0], rate=rate, transient_bands=(LOW_BAND, BAND))
        power = np.abs(librosa.stft(clean, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
        # the power summed into HEIGHT bands of frequency (0 to MAX_HZ) and into the columns of the thumbnails (frames
        # grouped by pixel of time)
        bands = np.minimum((librosa.fft_frequencies(sr=rate, n_fft=n_fft) / MAX_HZ * HEIGHT).astype(int), HEIGHT)
        banded = np.zeros((HEIGHT + 1, power.shape[1]))
        np.add.at(banded, bands, power)
        banded = banded[:HEIGHT]
        pixel = (np.arange(power.shape[1]) * (n_fft // 4) / rate * PX_PER_SECOND).astype(int)  # (pixel of each frame)
        for start, end, label in songs[wave]:
            first, last = int(start * PX_PER_SECOND), int(min(end, start + MAX_SECONDS) * PX_PER_SECOND)
            frames = (pixel >= first) & (pixel <= last)
            if not frames.any():
                continue
            image = np.full((HEIGHT, WIDTH), np.nan)
            columns = np.zeros((HEIGHT, last - first + 1))
            counts = np.bincount(pixel[frames] - first, minlength=last - first + 1)
            np.add.at(columns.T, pixel[frames] - first, banded[:, frames].T)
            columns = columns[:, counts > 0] / counts[counts > 0]
            db = 10 * np.log10(columns / max(columns.max(), 1e-20) + 1e-12)
            image[:, :min(db.shape[1], WIDTH)] = np.clip(db, -DB_RANGE, 0)[:, :WIDTH]
            first_sample, last_sample = max(0, int((start - CONTEXT) * rate)), int((min(end, start + MAX_SECONDS) + CONTEXT) * rate)
            clip = resample_poly(clean[first_sample:last_sample], AUDIO_RATE, rate)
            clip = (0.9 * 32767 * clip / max(np.abs(clip).max(), 1e-9)).astype(np.int16)
            label = str(label)
            if label not in pcm:
                pcm[label] = open(folder / f"_{re.sub(r'[^A-Za-z0-9_-]', '_', label)}.pcm", "wb")
            pcm[label].write(clip.tobytes())
            thumbnails[label].append((image, w, round(float(start), 3), round(float(end), 3),
                                      round(written[label] / AUDIO_RATE, 3), round(len(clip) / AUDIO_RATE, 3)))
            written[label] += len(clip)
    colormap = (plt.cm.magma(np.linspace(0, 1, 256)) * 255).astype(np.uint8)
    classes = {}
    for label in sorted(thumbnails, key=natural):
        items = thumbnails[label]
        images = np.array([image for image, *_ in items])
        # distance to the typical phrase: mean dB of each band and log of the duration, z-scored over the class
        features = np.column_stack([np.nanmean(images, axis=2), np.log([end - start for _, _, start, end, *_ in items])])
        z = (features - features.mean(axis=0)) / np.maximum(features.std(axis=0), 1e-9)
        distance = np.linalg.norm(z - np.median(z, axis=0), axis=1) / np.sqrt(z.shape[1])
        order = np.argsort(distance)
        rows = -(-len(items) // COLUMNS)
        atlas = np.zeros((rows * HEIGHT, COLUMNS * WIDTH, 4), np.uint8)  # (transparent after the end of each phrase)
        for k, i in enumerate(order):
            image = images[i][::-1]  # (low frequencies at the bottom)
            rgba = colormap[np.nan_to_num((image + DB_RANGE) / DB_RANGE * 255, nan=0).astype(int).clip(0, 255)]
            rgba[np.isnan(image), 3] = 0
            r, c = divmod(k, COLUMNS)
            atlas[r * HEIGHT:(r + 1) * HEIGHT, c * WIDTH:(c + 1) * WIDTH] = rgba
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", label)
        plt.imsave(folder / f"{safe}.webp", atlas, format="webp", pil_kwargs={"quality": 80})
        mean = np.nanmean(images, axis=0)[::-1]  # (the columns that no phrase reaches stay transparent)
        rgba = colormap[np.nan_to_num((mean + DB_RANGE) / DB_RANGE * 255, nan=0).astype(int).clip(0, 255)]
        rgba[np.isnan(mean), 3] = 0
        plt.imsave(folder / f"{safe}_mean.webp", rgba, format="webp", pil_kwargs={"quality": 90})
        pcm[label].close()
        raw = folder / f"_{safe}.pcm"
        samples = np.fromfile(raw, dtype=np.int16).astype(np.float32) / 32767
        with sf.SoundFile(folder / f"{safe}.ogg", "w", AUDIO_RATE, 1, format="OGG", subtype="VORBIS", compression_level=COMPRESSION) as ogg:
            for block in range(0, len(samples), 1 << 15):  # (in blocks: libsndfile crashes on long Vorbis writes)
                ogg.write(samples[block:block + (1 << 15)])
        raw.unlink()
        classes[label] = dict(file=safe, family=families.get((bird, label), ""),
                              phrases=[[items[i][1], items[i][2], items[i][3], round(float(distance[i]), 2), items[i][4], items[i][5]] for i in order])
    data = dict(waves=[os.path.relpath(paths[wave], PAGE.parent).replace(os.sep, "/") for wave in waves], classes=classes)
    (ASSETS / f"{bird}.js").write_text(f"window.PHRASES[{json.dumps(bird)}] = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n")
    print(f"{bird}: {sum(len(c['phrases']) for c in classes.values())} phrases of {len(classes)} classes, {len(waves)} recordings, "
          f"{time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    groups = json.loads(GROUPS_FILE.read_text())
    families = {(bird, label): family["name"] for family in groups for bird, labels in family["classes"].items() for label in labels}
    for bird in sys.argv[1:] or BIRDS:
        if bird not in BIRDS:
            raise ValueError(f"Unknown canary {bird}: one of {BIRDS}")
        write_bird(bird, families)
    settings = dict(birds=BIRDS, written=[bird for bird in BIRDS if (ASSETS / f"{bird}.js").exists()], width=WIDTH, height=HEIGHT,
                    columns=COLUMNS, px_per_second=PX_PER_SECOND, max_seconds=MAX_SECONDS, max_hz=MAX_HZ, db_range=DB_RANGE,
                    version=int(time.time()))
    PAGE.write_text(Path(__file__).with_name("phrases_classes_template.html").read_text().replace("/*SETTINGS*/", json.dumps(settings)))
    print(f"{PAGE}: {len(settings['written'])} canaries")
