"""
Writes visualisations/résultats/readout_le_long_du_chant.html: the output neurons of the readout of the next phrase
(canopy.studies.next_phrase.task) along test songs of marron1, above their spectrogram and their annotated phrases, as
the cell "Activations du readout le long d'un chant" of the notebook "notebooks/1. Exploration.ipynb".

The model: MODEL with SIZE neurons, studies VARIANT (the best on the test songs by default: the hybrid
var_hag+random_ei at 1000 neurons, its parts of 500 neurons optimized alone, with leak), its reservoir built with the
parameters of its studies (canopy.studies.common.conditions) and the seed SEED, its readout trained on the train songs
with the ridge of its final evaluation (outputs/next_phrase/performances/<VARIANT>_hpo.csv). The songs shown: NB_SONGS
test songs spread from the lowest to the highest accuracy at their prediction points (the ends of their phrases). For
each one, the output of each class at every frame of the song (the reservoir run on the whole song), the phrase
predicted at each prediction point (the highest output) against the true next phrase, and the annotated phrases.

Written in visualisations/résultats/readout_le_long_du_chant/: <k>.js (the outputs of the song k, read by the page
with a script tag: the page works opened as a file), <k>.webp (its spectrogram, 0 to MAX_HZ Hz, dB relative to its
maximum, DB_RANGE dB shown) and <k>.ogg (its audio, RATE Hz). The studies (outputs/next_phrase/hpo/marron1_db.sqlite3,
not tracked) and the recordings of marron1 must be on this machine.

Run from the root of canopy (about a minute, the reservoir and the readout are trained):
    PYTHONPATH=$PWD python visualisations/outils/make_readout_chant.py
"""
import contextlib
import io
import json
import os
import time
from pathlib import Path

VARIANT = "next_phrase_calls_leak"  # (the 13 MFCC, the calls are phrases too, leak rate of each reservoir in the search)
# options of the variant, read by canopy.settings when it is imported: set before the imports of canopy
os.environ.update(CANOPY_LEAKY_RESERVOIRS="1" if VARIANT.endswith("_leak") else "0",
                  CANOPY_WITH_CALLS="1" if "_calls" in VARIANT else "0", CANOPY_RESET_EACH_PHRASE="0")

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from canopy.common import phrase_colors, pretrain_phrases
from canopy.datasets.songs import download_canary_if_needed
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir
from canopy.studies.common import conditions
from canopy.studies.next_phrase.study import choose_ridge
from canopy.studies.next_phrase.task import END, fit_readout, load_task_dataset, point_states

MODEL, SIZE, SEED, NB_SONGS = "var_hag+random_ei", 1000, 0, 12
N_FFT, HOP, MAX_HZ, DB_RANGE, RATE = 1024, 256, 10000, 80, 22050
ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "readout_le_long_du_chant.html"
ASSETS = PAGE.with_suffix("")

prefix = PREFIXES["next_phrase"]
if prefix != f"{VARIANT}_":
    raise ValueError(f"Variant {VARIANT}: the options give the studies {prefix}*")
# parameters of the model (a hybrid: those of its parts optimized alone with SIZE / 2 neurons), and the ridge and the
# accuracy over the seeds of its final evaluation
with contextlib.redirect_stdout(io.StringIO()):  # (the conditions without study)
    available = {condition[0]: condition for condition in conditions(SIZE, "next_phrase")}
if MODEL not in available:
    raise FileNotFoundError(f"No study for {MODEL} ({SIZE} neurons, {VARIANT}) in outputs/next_phrase/hpo/")
_, _, params, ridge, _ = available[MODEL]
evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query("condition == @MODEL and network_size == @SIZE")
songs, train_songs, test_songs, frame, classes = load_task_dataset()
if ridge is None:
    ridge = float(evaluated.ridge.iloc[0]) if len(evaluated) else choose_ridge(MODEL, params, SIZE, songs, train_songs, frame, classes)[0]

# the reservoir and the readout trained on the train songs, and the accuracy of each test song at its prediction points
np.random.seed(SEED)
reservoirs = build(MODEL, params, SIZE, pretrain_phrases(songs, train_songs, frame))
readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes, ridge)
Wout = np.vstack([readout.Wout, readout.bias[None]])
test_states = point_states(reservoirs, songs, test_songs)
accuracy = {}
for wave in test_songs:
    predicted, kept = classes[(test_states[wave] @ Wout[:-1] + Wout[-1]).argmax(axis=1)], songs[wave]["points"] >= 0
    accuracy[wave] = float(np.mean(predicted[kept] == songs[wave]["next"][kept]))
ranked = sorted(accuracy, key=accuracy.get)
shown = [ranked[i] for i in np.linspace(0, len(ranked) - 1, NB_SONGS).round().astype(int)]

# each song shown: its outputs at every frame, its prediction points, its phrases, its spectrogram and its audio
colors = phrase_colors()
_, audio_dir = download_canary_if_needed()
paths = {p.name: p for p in audio_dir.rglob("*.wav")}
ASSETS.mkdir(parents=True, exist_ok=True)
index = []
for k, wave in enumerate(shown):
    (_, (states,)), = state_chunks(reservoirs, songs, [wave])
    outputs = np.asarray(states, dtype=np.float64) @ Wout[:-1] + Wout[-1]
    points = [dict(t=round(float(point * frame), 3), predicted=str(classes[outputs[point].argmax()]), true=str(true))
              for point, true in zip(songs[wave]["points"], songs[wave]["next"]) if point >= 0]
    # vertical range from the first phrase on: before it, the readout extrapolates far on the states of the start
    low, high = np.percentile(outputs[int(songs[wave]["next_phrases"][0][0] / frame):], [0.5, 99.5])
    audio, rate = sf.read(paths[wave], dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    power = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP)) ** 2
    bins = int(MAX_HZ / (rate / N_FFT)) + 1
    plt.imsave(ASSETS / f"{k}.webp", np.flipud(10 * np.log10(power[:bins] / power[:bins].max() + 1e-12)), cmap="magma",
               vmin=-DB_RANGE, vmax=0, format="webp", pil_kwargs={"quality": 80})
    clip = resample_poly(audio, RATE, rate).astype(np.float32)
    sf.write(ASSETS / f"{k}.ogg", 0.9 * clip / max(np.abs(clip).max(), 1e-9), RATE, format="OGG", subtype="VORBIS")
    data = dict(frame=frame, duration=round(len(audio) / rate, 3), image_hz=round(bins * rate / N_FFT, 1),
                range=[round(float(low), 3), round(float(high), 3)], points=points,
                phrases=[[round(float(s), 3), round(float(e), 3), str(label)] for s, e, label in songs[wave]["next_phrases"]],
                outputs={str(label): np.round(outputs[:, c], 2).tolist() for c, label in enumerate(classes)})
    (ASSETS / f"{k}.js").write_text(f"window.SONG_DATA[{k}] = {json.dumps(data, separators=(',', ':'))};\n")
    index.append(dict(wave=wave, accuracy=round(100 * accuracy[wave], 1), phrases=len(songs[wave]["next_phrases"]),
                      correct=sum(p["predicted"] == p["true"] for p in points), predicted=len(points)))
    print(f"{k}: {wave}, {accuracy[wave]:.0%} of {len(points)} next phrases", flush=True)

model = dict(name=MODEL, size=SIZE, variant=VARIANT, seed=SEED, test_songs=len(test_songs),
             mean=round(100 * float(np.mean(list(accuracy.values()))), 1),
             seeds=[round(100 * float(evaluated.accuracy.mean()), 1), int(evaluated.seed.nunique())] if len(evaluated) else None)
page = (Path(__file__).with_name("readout_chant_template.html").read_text()
        .replace("/*SONGS*/", json.dumps(index, ensure_ascii=False)).replace("/*MODEL*/", json.dumps(model))
        .replace("/*CLASSES*/", json.dumps([str(c) for c in classes])).replace("/*COLORS*/", json.dumps({str(c): colors.get(str(c), "#888888") for c in classes}))
        .replace("/*VERSION*/", str(int(time.time()))))  # (in the addresses of the files: read again after each run)
PAGE.write_text(page)
print(f"{PAGE}: {len(index)} songs")
