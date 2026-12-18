"""
Can a readout of the reservoir of the next phrase tell when the phrase being sung will end? At every frame inside a
phrase, the target is the time left before the end of the phrase (s), where the readout of the task predicts the next
phrase: a ridge regression of this time on the state of the reservoir, trained on the train songs.

The reservoir is that of the best trial of the study of the next phrase of MODEL and SIZE, drawn with SEED, as
canopy.studies.next_phrase.analysis.phrase_states: it is optimized for the next phrase, not for this target. The
frames of the first WARM_UP s of each song are left out (the reservoir starts from a null state). The ridge is chosen
among RIDGES on one train song in VALIDATION_STEP (the lowest squared error), then the readout is fitted on all the
train songs.

Compared on the same frames of the test songs, each one a prediction of the time left:
  - "reservoir": the ridge readout of the state;
  - "mfcc": the same ridge readout of the MFCC of the frame alone (the sound of the moment, without memory);
  - "phrase and elapsed time": the mean time left in the train songs for the phrase type of the frame and the time
    since the start of the phrase, by bins of ELAPSED_BIN s (what the annotations of the phrase being sung give: its
    type and its start, which the reservoir is not given);
  - "elapsed time": the same without the phrase type;
  - "constant": the mean time left in the train songs.
Scores: r2 (share of the variance of the time left explained), mae (mean absolute error, s) and, for each horizon of
HORIZONS, auc_<horizon>: the area under the ROC curve of "the phrase ends within this horizon" read from the
prediction (0.5: no information).

Results, in outputs/next_phrase/audio/analysis/, <prefix of the study><model>_<size>[_day_gain][_band_floor]_:
transition_time_summary.csv (one row per model: model, ridge, r2, mae, auc_<horizon>, frames),
transition_time_curve.csv (by bins of CURVE_BIN s of the true time left: time_left, frames, and the mean prediction
of each model) and transition_time_by_phrase.csv (phrase type, frames, phrases, and the r2 and the mae of the
reservoir and of "phrase and elapsed time" on its frames).
With --band-floor and --day-gain: the MFCC corrected as in phrase_states.
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.transition_time [model] [size] [--band-floor] [--day-gain]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import load_task_dataset

MODEL, SIZE = "random_ei", 500
SEED = 0
WARM_UP = 1.0  # (s, the start of each song left out)
RIDGES = 10.0 ** np.arange(-4, 5)
VALIDATION_STEP = 5  # (one train song in this many chooses the ridge)
ELAPSED_BIN, CURVE_BIN = 0.05, 0.1  # (s)
HORIZONS = (0.1, 0.2, 0.5)  # (s)

if __name__ == "__main__":
    band_floor, day_gain = "--band-floor" in sys.argv, "--day-gain" in sys.argv
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = arguments[0] if len(arguments) > 0 else MODEL
    size = int(arguments[1]) if len(arguments) > 1 else SIZE
    songs, train_songs, test_songs, frame, classes = load_task_dataset(band_floor=band_floor, day_gain=day_gain)
    prefix = PREFIXES["next_phrase"]
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    warm = int(round(WARM_UP / frame))
    validation = set(train_songs[::VALIDATION_STEP])

    # one run of the reservoir on all the songs. For each kind of features (the state, the MFCC of the frame), with a
    # constant 1 as last feature: the moments X'X, X'y and y'y of the frames inside the phrases of the train songs, kept
    # apart for the songs that choose the ridge, and the features of the frames of the test songs. For every frame kept:
    # its song, its phrase (number and type), the time since the start of the phrase and the time left before its end
    moments = {features: {part: [0.0, 0.0, 0.0] for part in ("fit", "validation")} for features in ("reservoir", "mfcc")}
    test_features, frames_of = {"reservoir": [], "mfcc": []}, []
    for part, part_states in state_chunks(reservoirs, songs, train_songs + test_songs):
        for x, w in zip(part_states, part):
            s = songs[w]
            inside = []  # (frame, phrase number, phrase type, first frame, last frame)
            for k in range(1, len(s["points"])):
                first, last = int(s["starts"][k]), int(s["points"][k])
                if 0 <= first <= last:
                    inside += [(f, k, str(s["next"][k - 1]), first, last) for f in range(max(first, warm), last + 1)]
            if not inside:
                continue
            index = np.array([f for f, *_ in inside])
            left = np.array([(last - f) * frame for f, _, _, _, last in inside])
            frames_of.append(pd.DataFrame(dict(wave=w, test=w in test_songs, phrase=[k for _, k, *_ in inside], label=[label for _, _, label, *_ in inside],
                                               elapsed=[(f - first) * frame for f, _, _, first, _ in inside], left=left)))
            for features, values in (("reservoir", np.asarray(x, dtype=np.float64)[index]), ("mfcc", np.asarray(s["mfcc"], dtype=np.float64)[index])):
                X = np.column_stack([values, np.ones(len(values))])
                if w in test_songs:
                    test_features[features].append(X.astype(np.float32))
                else:
                    m = moments[features]["validation" if w in validation else "fit"]
                    m[0], m[1], m[2] = m[0] + X.T @ X, m[1] + X.T @ left, m[2] + left @ left
    frames_of = pd.concat(frames_of, ignore_index=True)
    train, test = frames_of[~frames_of.test], frames_of[frames_of.test].reset_index(drop=True)
    truth = test.left.to_numpy()
    print(f"{len(train)} train frames and {len(test)} test frames inside the phrases; time left: median {np.median(truth):.2f} s, mean {truth.mean():.2f} s")

    # the ridge readouts: (X'X + ridge I) w = X'y, the constant not penalized; the ridge with the lowest squared error
    # on the validation songs, w'X'Xw - 2 w'X'y + y'y from their moments; then fitted on all the train songs
    predictions, ridge_of = {}, {}
    for features in ("reservoir", "mfcc"):
        (A, b, _), (Av, bv, cv) = moments[features]["fit"], moments[features]["validation"]
        penalty = np.eye(len(A))
        penalty[-1, -1] = 0
        errors = []
        for ridge in RIDGES:
            w = np.linalg.solve(A + ridge * penalty, b)
            errors.append(w @ Av @ w - 2 * w @ bv + cv)
        ridge_of[features] = float(RIDGES[int(np.argmin(errors))])
        w = np.linalg.solve(A + Av + ridge_of[features] * penalty, b + bv)
        predictions[features] = np.vstack(test_features[features]).astype(np.float64) @ w
    # the references from the annotations: the mean time left in the train songs by phrase type and bin of elapsed time
    # (the phrase type alone, then all the frames, when a bin has no train frame), by bin of elapsed time, and overall
    bin_of = lambda frames: (frames.elapsed / ELAPSED_BIN).round().astype(int)
    by_label_bin = train.assign(bin=bin_of(train)).groupby(["label", "bin"]).left.mean()
    by_label, by_bin, overall = train.groupby("label").left.mean(), train.assign(bin=bin_of(train)).groupby("bin").left.mean(), train.left.mean()
    keys = pd.MultiIndex.from_arrays([test.label, bin_of(test)])
    predictions["phrase and elapsed time"] = pd.Series(by_label_bin.reindex(keys).to_numpy()).fillna(pd.Series(test.label.map(by_label).to_numpy())).fillna(overall).to_numpy()
    predictions["elapsed time"] = pd.Series(by_bin.reindex(bin_of(test)).to_numpy()).fillna(overall).to_numpy()
    predictions["constant"] = np.full(len(test), overall)

    r2 = lambda guess, rows=slice(None): float(1 - ((truth[rows] - guess[rows]) ** 2).sum() / ((truth[rows] - truth[rows].mean()) ** 2).sum())
    mae = lambda guess, rows=slice(None): float(np.abs(truth[rows] - guess[rows]).mean())
    summary = pd.DataFrame([dict(model=name, ridge=ridge_of.get(name, np.nan), r2=r2(guess), mae=mae(guess),
                                 **{f"auc_{horizon}": roc_auc_score(truth <= horizon, -guess) if name != "constant" else 0.5 for horizon in HORIZONS}, frames=len(test))
                            for name, guess in predictions.items()])
    curve = pd.DataFrame(dict(time_left=(truth / CURVE_BIN).round() * CURVE_BIN, **predictions)).groupby("time_left")
    curve = curve.mean().assign(frames=curve.size()).reset_index()
    rows = []
    for label, group in test.groupby("label"):
        index = group.index.to_numpy()
        if len(index) > 1 and truth[index].std() > 0:
            rows.append(dict(phrase=label, frames=len(index), phrases=int(group.groupby(["wave", "phrase"]).ngroups),
                             **{f"{score}_{key}": function(predictions[name], index) for name, key in (("reservoir", "reservoir"), ("phrase and elapsed time", "annotations"))
                                for score, function in (("r2", r2), ("mae", mae))}))
    by_phrase = pd.DataFrame(rows)

    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}{model}_{size}{'_day_gain' if day_gain else ''}{'_band_floor' if band_floor else ''}_transition_time_"
    for table, suffix in [(summary, "summary"), (curve, "curve"), (by_phrase, "by_phrase")]:
        table.round(5).to_csv(folder / f"{name}{suffix}.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(curve[curve.time_left <= 2].iloc[::2].round(2).to_string(index=False))
    print(by_phrase.sort_values("frames", ascending=False).head(12).round(2).to_string(index=False))
