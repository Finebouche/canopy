"""
The hyperplane that separates, at the end of a phrase type, its two most frequent next phrases in the principal
components of the states, compared with the hyperplane of the readout between the same two classes: does the readout
cut the states where the data would be cut in the views of visualisations/résultats/attracteurs.html?

For a phrase type (by default N, whose two most frequent next phrases are A and S), the states of the reservoir at the
end of each occurrence (the prediction point), in three spaces, those of canopy.studies.next_phrase.analysis.phrase_states:
"pc" (the principal components of the states during the phrase), "all" (of all the states of all the songs) and "end"
(of the states at the end of the phrase), each on its first k components (DIMENSIONS), and "states" (the whole state of the reservoir).
The coordinates of a state x are z = (x - centre) V_k', centre the mean state at the end of the phrase. Two hyperplanes:
  - "data": a logistic regression of the next phrase (A or B) on z, fitted on the occurrences of the train songs;
  - "readout": the readout of the task (trained on the train songs, ridge of the final evaluation) prefers A to B when
    x (w_A - w_B) + b_A - b_B > 0; on the k components, the others at their mean at the end of the phrase (as the map of
    the readout of the page), its normal is V_k (w_A - w_B) and its offset centre (w_A - w_B) + b_A - b_B;
  - "projected": the same score of the readout on the whole state, x (w_A - w_B) + b_A - b_B, regressed on z by least
    squares over the occurrences of the train songs: what the readout decides as far as the k components show it,
    where the plane "readout" ignores what the other components add to the score.
The three are oriented towards A. They are compared on the occurrences of the test songs followed by A or B: the balanced
accuracy of each one, the share of the occurrences that the data and the readout put on the same side (agreement;
agreement_projected for the data and the projected readout), the share that each plane of the readout puts on the
side that the readout chooses from the whole state (fidelity_readout, fidelity_projected: how faithful each plane is to
the decisions of the readout), the share of the variance of the score d(x) = x (w_A - w_B) + b_A - b_B of the readout
that the score of each plane reproduces (score_r2_readout, score_r2_projected: 1 - sum (d - plane)^2 / sum (d - mean)^2,
negative when the plane does worse than a constant), the standard deviation of the part of the score that comes from
outside the k components, (x - centre - z V_k) (w_A - w_B), over that of the part inside, z V_k (w_A - w_B)
(outside_ratio), and the angle between their normals (angle, angle_projected), in the coordinates of the components (the angle seen in the page) and with each component divided by its
standard deviation at the end of the phrase (angle_standardized: a component of small variance counts as much as the
first one). In the space of the units, angle_patterns is the angle between the patterns C n of the two normals (Haufe
et al. 2014, C the covariance of the states at the end of the phrase): the directions of the states that each
hyperplane reads, where the angle of the weights depends on the directions of small variance that the ridge uses.

The reservoir is that of the best trial of the study of MODEL and SIZE, drawn with SEED, as phrase_states; the frames of
the first WARM_UP s of each song are left out of the principal components.

Result: outputs/next_phrase/audio/analysis/<prefix of the study><model>_<size>[_day_gain][_band_floor]_separating_planes.csv,
one row per phrase, space and number of components: next_a, next_b, train and test (occurrences followed by A or B),
accuracy_data, accuracy_readout, accuracy_projected, agreement, agreement_projected, fidelity_readout,
fidelity_projected, score_r2_readout, score_r2_projected, outside_ratio, angle, angle_standardized,
angle_projected, angle_patterns (degrees) and, with three components, the three planes in the coordinates of the page
(data_offset + data1 z1 + data2 z2 + data3 z3 = 0, the same with readout_ and projected_, z the columns pc1..3, all1..3 or end1..3 of <...>_phrase_<phrase>_pca_paths.csv: when
this file of phrase_states exists, each axis takes its sign there, and path_correlation is the smallest correlation
between the coordinates of the ends in the two files, 1 when the axes are the same).
phrase: one phrase type, several separated by commas, or "all" (those whose two most frequent next phrases follow them
MIN_NEXT times at least).
With --band-floor and --day-gain: the MFCC corrected as in phrase_states (the same reservoir, its readout trained on
these MFCC).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.separating_planes [phrase] [model] [size] [--band-floor] [--day-gain]
"""
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

PHRASE, MODEL, SIZE = "N", "random_ei", 500
SEED = 0
WARM_UP = 1.0  # (s, the start of each song left out of the principal component analyses)
MIN_NEXT = 20  # (occurrences of each of the two next phrases, at least, for a phrase to be studied)
MIN_TEST = 5  # (occurrences of each of the two next phrases in the test songs, at least)
DIMENSIONS = (2, 3, 5, 10, 20, 50)  # (principal components of each space)
C_COMPONENTS, C_UNITS = 1.0, 0.1  # (inverse regularization of the logistic regression: on the components, on the units as phrase_states)

if __name__ == "__main__":
    band_floor, day_gain = "--band-floor" in sys.argv, "--day-gain" in sys.argv
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    requested = arguments[0] if len(arguments) > 0 else PHRASE
    model = arguments[1] if len(arguments) > 1 else MODEL
    size = int(arguments[2]) if len(arguments) > 2 else SIZE
    songs, train_songs, test_songs, frame, classes = load_task_dataset(band_floor=band_floor, day_gain=day_gain)
    prefix = PREFIXES["next_phrase"]
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query(
        "condition == @model and network_size == @size")
    readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes,
                          float(evaluated.ridge.iloc[0]))
    Wout, bout = np.asarray(readout.Wout, dtype=np.float64), np.ravel(np.asarray(readout.bias)).astype(np.float64)

    # the phrases studied: those whose two most frequent next phrases follow them MIN_NEXT times at least in all the
    # songs (point k: the phrase k - 1 ends there, starts[k] its first frame)
    waves = train_songs + test_songs
    successors = {}
    for w in waves:
        for k in range(1, len(songs[w]["points"])):
            if 0 <= songs[w]["starts"][k] <= songs[w]["points"][k]:
                successors.setdefault(str(songs[w]["next"][k - 1]), Counter())[str(songs[w]["next"][k])] += 1
    compared_of = {phrase: [g for g, _ in counter.most_common(2)] for phrase, counter in successors.items()
                   if len(counter) > 1 and counter.most_common(2)[1][1] >= MIN_NEXT}
    phrases = sorted(compared_of) if requested == "all" else requested.split(",")
    print(f"{len(phrases)} phrases: " + ", ".join(f"{p} ({', '.join(compared_of[p])})" for p in phrases), flush=True)

    # one run of the reservoir on all the songs: number, sum and Gram matrix of the frames of all the songs and of the
    # frames of each phrase (after the first WARM_UP s of the song), and the state at the end of each occurrence
    warm = int(round(WARM_UP / frame))
    def add(moments, frames):
        moments[0], moments[1], moments[2] = moments[0] + len(frames), moments[1] + frames.sum(axis=0), moments[2] + frames.T @ frames
    moments_all = [0, 0.0, 0.0]
    moments_of, ends_of = {phrase: [0, 0.0, 0.0] for phrase in phrases}, {phrase: [] for phrase in phrases}
    for part, part_states in state_chunks(reservoirs, songs, waves):
        for x, w in zip(part_states, part):
            x64 = np.asarray(x, dtype=np.float64)
            add(moments_all, x64[warm:])
            s = songs[w]
            for k in range(1, len(s["points"])):
                phrase, start, end = str(s["next"][k - 1]), int(s["starts"][k]), int(s["points"][k])
                if phrase not in ends_of or not 0 <= start <= end:
                    continue
                add(moments_of[phrase], x64[max(start, warm):end + 1])
                ends_of[phrase].append((x64[end], w in test_songs, str(s["next"][k]), end >= warm))

    # (the principal axes of frames given by their number, sum and Gram matrix, the largest variance first)
    def axes_of(moments):
        center = moments[1] / moments[0]
        vectors = np.linalg.eigh(moments[2] / moments[0] - np.outer(center, center))[1]
        return vectors[:, ::-1].T, center
    V_all, center_all = axes_of(moments_all)

    folder = outputs_dir("next_phrase", "analysis")
    suffix = f"{'_day_gain' if day_gain else ''}{'_band_floor' if band_floor else ''}"
    balanced = lambda truth, guess: float(np.mean([np.mean(guess[truth == side] == side) for side in (True, False)]))
    angle = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))
    rows = []
    for phrase in phrases:
        a, b = compared_of[phrase]
        ends = np.array([x for x, *_ in ends_of[phrase]])
        test, following, settled = (np.array(column) for column in zip(*[(t, g, ok) for _, t, g, ok in ends_of[phrase]]))
        center_end = ends[settled].mean(axis=0)
        V_pc, center_pc = axes_of(moments_of[phrase])
        V_end = np.linalg.svd(ends[settled] - center_end, full_matrices=False)[2]
        # (the signs of the axes of phrase_states: its coordinates of the last frame of each occurrence, for those sampled at
        # their end (one frame in STEP is written), against those of the ends here)
        spaces, correlation_of = [("pc", V_pc, center_pc), ("all", V_all.copy(), center_all), ("end", V_end, center_end)], {}
        paths = folder / f"{prefix}{model}_{size}_phrase_{phrase}{suffix}_pca_paths.csv"
        if paths.exists():
            last = pd.read_csv(paths).groupby("occurrence").last()
            if len(last) == len(ends):
                for space, V, center in spaces:
                    if f"{space}1" not in last:  # (a file written before this space was added)
                        continue
                    mine = (ends - center) @ V[:3].T
                    at_end = (last.to_end == 0).to_numpy()
                    correlation = np.array([np.corrcoef(mine[at_end, j], last[f"{space}{j + 1}"][at_end])[0, 1] for j in range(3)])
                    V[:3] *= np.sign(correlation)[:, None]
                    correlation_of[space] = float(np.abs(correlation).min())
        compared = np.isin(following, (a, b))
        fit, held = compared & ~test, compared & test
        if min((following[held] == g).sum() for g in (a, b)) < MIN_TEST:
            print(f"{phrase}: fewer than {MIN_TEST} test occurrences followed by {a} or {b}, left out")
            continue
        is_a = following == a
        difference = Wout[:, list(classes).index(a)] - Wout[:, list(classes).index(b)]
        readout_offset = center_end @ difference + bout[list(classes).index(a)] - bout[list(classes).index(b)]
        covariance = np.cov((ends[settled] - center_end).T)
        for space, V, center in spaces + [("states", np.eye(ends.shape[1]), center_end)]:
            for k in (DIMENSIONS if space != "states" else (ends.shape[1],)):
                if k > len(V):
                    continue
                Z = (ends - center_end) @ V[:k].T
                # (the hyperplane of the data: the logistic regression on the standardized coordinates, brought back to the
                # coordinates, n = coefficients / scale and offset = intercept - mean n, then oriented towards A)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = make_pipeline(StandardScaler(), LogisticRegression(C=C_UNITS if space == "states" else C_COMPONENTS, max_iter=5000, class_weight="balanced")).fit(Z[fit], is_a[fit])
                scaler, logistic = fitted.named_steps["standardscaler"], fitted.named_steps["logisticregression"]
                data_normal = logistic.coef_[0] / scaler.scale_
                data_offset = logistic.intercept_[0] - scaler.mean_ @ data_normal
                readout_normal = V[:k] @ difference
                # (the score of the readout on the whole state, regressed on the coordinates over the train occurrences)
                solution = np.linalg.lstsq(np.column_stack([Z[fit], np.ones(fit.sum())]), (ends[fit] - center_end) @ difference + readout_offset, rcond=None)[0]
                projected_normal, projected_offset = solution[:-1], solution[-1]
                deviation = Z[settled].std(axis=0) + 1e-12
                score = (ends[held] - center_end) @ difference + readout_offset  # (the score of the readout on the whole state)
                decided, inside = score > 0, Z[held] @ readout_normal
                r2 = lambda plane: float(1 - ((score - plane) ** 2).sum() / ((score - score.mean()) ** 2).sum())
                row = dict(phrase=phrase, next_a=a, next_b=b, space=space, components=k, train=int(fit.sum()), test=int(held.sum()),
                           accuracy_data=balanced(is_a[held], Z[held] @ data_normal + data_offset > 0),
                           accuracy_readout=balanced(is_a[held], Z[held] @ readout_normal + readout_offset > 0),
                           accuracy_projected=balanced(is_a[held], Z[held] @ projected_normal + projected_offset > 0),
                           agreement=float(np.mean((Z[held] @ data_normal + data_offset > 0) == (Z[held] @ readout_normal + readout_offset > 0))),
                           agreement_projected=float(np.mean((Z[held] @ data_normal + data_offset > 0) == (Z[held] @ projected_normal + projected_offset > 0))),
                           fidelity_readout=float(np.mean((Z[held] @ readout_normal + readout_offset > 0) == decided)),
                           fidelity_projected=float(np.mean((Z[held] @ projected_normal + projected_offset > 0) == decided)),
                           score_r2_readout=r2(inside + readout_offset), score_r2_projected=r2(Z[held] @ projected_normal + projected_offset),
                           outside_ratio=float((score - readout_offset - inside).std() / (inside.std() + 1e-12)),
                           angle=angle(data_normal, readout_normal), angle_standardized=angle(data_normal * deviation, readout_normal * deviation),
                           angle_projected=angle(data_normal, projected_normal))
                if space == "states":
                    row["angle_patterns"] = angle(covariance @ data_normal, covariance @ readout_normal)
                if k == 3:  # (the planes in the coordinates of the page, z_page = z + (centre of the ends - centre of the space) V')
                    shift = (center_end - center) @ V[:3].T
                    row.update(path_correlation=correlation_of.get(space, np.nan), data_offset=data_offset - data_normal @ shift, **{f"data{j + 1}": data_normal[j] for j in range(3)},
                               readout_offset=readout_offset - readout_normal @ shift, **{f"readout{j + 1}": readout_normal[j] for j in range(3)},
                               projected_offset=projected_offset - projected_normal @ shift, **{f"projected{j + 1}": projected_normal[j] for j in range(3)})
                rows.append(row)
    planes = pd.DataFrame(rows)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prefix}{model}_{size}{suffix}_separating_planes.csv"
    planes.to_csv(path, index=False)
    print(path)
    print(planes[["phrase", "next_a", "next_b", "space", "components", "test", "accuracy_data", "accuracy_readout", "accuracy_projected", "agreement", "agreement_projected", "angle", "angle_projected", "angle_patterns"]].round(3).to_string(index=False))
