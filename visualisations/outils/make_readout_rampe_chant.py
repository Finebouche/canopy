"""
Writes the data of the readouts with ramp targets (canopy.studies.next_phrase.ramp) for the page
visualisations/résultats/readout_le_long_du_chant.html (visualisations/outils/make_readout_chant.py, run first): their
outputs along its test songs of marron1 and their targets, chosen in the page with the switch "Readout". Three readouts:
  - "all": the ramps of all the classes (each next phrase along the phrase being sung, END along the song), one ridge
    readout trained at every frame;
  - "end": the ramp of END alone (CANOPY_RAMP_END_ONLY=1); the outputs of the phrases are trained on the one-hot next
    label at the prediction points, as the audio task;
  - "all_last": as "all", with the ramp of END along the last phrase of the song only (CANOPY_RAMP_END_LAST_PHRASE=1).
Each one has its own reservoir: the best trial of its study (MODEL with SIZE neurons, studies
next_phrase_ramp_[end_][last_]calls_leak_<model>_<size> in outputs/next_phrase/ramp/hpo/marron1_db.sqlite3, on the MFCC as
recorded), drawn with SEED, its readout trained on the train songs with the ridge coefficients of that trial.

Written in visualisations/résultats/readout_rampe_le_long_du_chant/: index.js (the songs, in the order of the page, and
for each readout its study and its scores at the prediction points of the test songs for this seed), and <k>.js, for the
song k of the page: for each readout its outputs at every frame and, at each prediction point, the class of the largest
output ("predicted") and the phrase of the largest output, END left out ("phrase"), and the
targets of the song: the ramp of each prediction point [time of its start, time of the point, next label], the time
where that of END ends, and the time where the last phrase starts (the start of the ramp of END along the last phrase).

Run from the root of canopy (about three minutes, three reservoirs and their readouts are trained), after
make_readout_chant.py whenever it has drawn other songs:
    PYTHONPATH=$PWD python visualisations/outils/make_readout_rampe_chant.py
"""
import json
import os
import re
from pathlib import Path

# options of the studies, read by canopy.settings when it is imported: set before the imports of canopy
os.environ.update(CANOPY_LEAKY_RESERVOIRS="1", CANOPY_WITH_CALLS="1", CANOPY_RESET_EACH_PHRASE="0", CANOPY_FLOOR_BAND_GAIN="0",
                  CANOPY_DELTAS_ONLY="0", CANOPY_MFCC_AND_DELTAS="0", CANOPY_RAMP_END_ONLY="0", CANOPY_RAMP_END_LAST_PHRASE="0")

import numpy as np

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, normal_equations, ridge_readout, state_chunks
from canopy.settings import study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import END, fit_readout, metrics, point_states
from canopy.studies.next_phrase.ramp.task import load_task_dataset

MODEL, SIZE, SEED = "random_ei", 500, 0
ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "readout_le_long_du_chant.html"  # (the page whose songs are shown)
ASSETS = PAGE.with_name("readout_rampe_le_long_du_chant")

shown = [song["wave"] for song in json.loads(re.search(r"const SONGS = (\[.*?\]), MODEL = ", PAGE.read_text()).group(1))]
# (the songs with the ramp of END along the song, and with that ramp along the last phrase: the rest is the same)
songs, train_songs, test_songs, frame, classes = load_task_dataset(end_last_phrase=False)
songs_last = load_task_dataset(end_last_phrase=True)[0]
true = np.concatenate([songs[w]["next"] for w in test_songs])
phrase = true != END  # (END is the last class)

# each readout: the reservoir of the best trial of its study, its readout (W stacked on its bias, one column per class)
# trained on the train songs, its outputs along the songs shown and its scores at the prediction points of the test songs
versions = {}
for version in ("all", "end", "all_last"):
    name = study_name("next_phrase_ramp", MODEL, SIZE).replace("next_phrase_ramp_", "next_phrase_ramp_" + "end_" * version.startswith("end") + "last_" * version.endswith("last"))
    targets = songs_last if version.endswith("last") else songs  # (the songs with the targets of this readout)
    trial = best_trial("next_phrase_ramp", name)
    if trial is None:
        raise FileNotFoundError(f"No study {name} in outputs/next_phrase/ramp/hpo/")
    np.random.seed(SEED)
    reservoirs = build(MODEL, trial.params, SIZE, pretrain_phrases(songs, train_songs, frame))
    if version.startswith("all"):
        Wout = ridge_readout(normal_equations(reservoirs, targets, train_songs, "ramp"), trial.user_attrs["ridge"])
    else:  # (the phrases at the prediction points, as the audio task; the ramp of END at every frame)
        readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes, trial.user_attrs["ridge"])
        Wend = ridge_readout(normal_equations(reservoirs, targets, train_songs, "ramp_end"), trial.user_attrs["ridge_end"])
        Wout = np.column_stack([np.vstack([readout.Wout, readout.bias[None]])[:, :-1], Wend])
    states_of = point_states(reservoirs, songs, test_songs)
    at_points = np.vstack([states_of[w] for w in test_songs]) @ Wout[:-1] + Wout[-1]
    scores = metrics(at_points, true, classes)
    outputs = {}
    for part, part_states in state_chunks(reservoirs, songs, shown):
        for x, w in zip(part_states, part):
            outputs[w] = np.asarray(x, dtype=np.float64) @ Wout[:-1] + Wout[-1]
    versions[version] = dict(outputs=outputs, study=name, value=trial.value, ridges={key: value for key, value in trial.user_attrs.items() if key.startswith("ridge")},
                             scores={key: round(100 * float(scores[key]), 1) for key in ("accuracy", "accuracy_no_end", "end_recall")})
    print(f"{version}: {name}, best trial {trial.number} ({trial.value:.4f}), test {versions[version]['scores']}, median output of END at the last points "
          f"{np.median(at_points[~phrase, -1]):.2f} (largest phrase there {np.median(at_points[~phrase, :-1].max(axis=1)):.2f}), at the other points {np.median(at_points[phrase, -1]):.2f}", flush=True)

ASSETS.mkdir(parents=True, exist_ok=True)
for k, wave in enumerate(shown):
    s = songs[wave]
    data = dict(versions={}, end_ramp=round(float(s["points"][-1] * frame), 3), end_start=round(float((0 if len(s["points"]) == 1 else s["starts"][-1]) * frame), 3),
                # (the ramp of each prediction point followed by a phrase: from the first frame of the phrase being sung, or of
                # the song before the first phrase, to the point)
                ramps=[[round(float((0 if j == 0 else s["starts"][j]) * frame), 3), round(float(point * frame), 3), str(label)]
                       for j, (point, label) in enumerate(zip(s["points"], s["next"])) if label != END and point >= 0])
    for version, v in versions.items():
        out = v["outputs"][wave]
        low, high = np.percentile(out[int(s["next_phrases"][0][0] / frame):], [0.5, 99.5])
        data["versions"][version] = dict(
            range=[round(float(min(low, 0)), 3), round(float(max(high, 1)), 3)],
            points=[dict(t=round(float(point * frame), 3), predicted=str(classes[out[point].argmax()]), phrase=str(classes[out[point, :-1].argmax()]), true=str(label))
                    for point, label in zip(s["points"], s["next"]) if point >= 0],
            outputs={str(label): np.round(out[:, c], 2).tolist() for c, label in enumerate(classes)})
    (ASSETS / f"{k}.js").write_text(f"window.RAMP_DATA[{k}] = {json.dumps(data, separators=(',', ':'))};\n")

model = dict(songs=shown, name=MODEL, size=SIZE, seed=SEED, points=len(true),
             versions={version: {key: v[key] for key in ("study", "value", "ridges", "scores")} for version, v in versions.items()})
(ASSETS / "index.js").write_text(f"window.RAMP_MODEL = {json.dumps(model, separators=(',', ':'))};\n")
print(f"{ASSETS}: {len(shown)} songs")
