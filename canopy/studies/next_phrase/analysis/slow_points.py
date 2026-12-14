"""
Slow points of a reservoir of the next phrase (Sussillo and Barak 2013, "Opening the black box: low-dimensional dynamics
in high-dimensional recurrent neural networks", Neural Computation 25: 626-649), and how the states leave the attractor
of a phrase according to the phrase that follows it. The reservoir runs as x(t+1) = F(x(t), u(t)) = (1 - lr) x(t) +
lr tanh(W x(t) + Win u(t) + bias) (reservoirpy's Reservoir), here in NumPy, checked against its own run on a test song.

1. The slow points of each phrase class A: with the constant input u_A, the mean MFCC of the frames of A in the train
songs, the minima of q(x) = |F(x, u_A) - x|^2 / 2 (L-BFGS, exact gradient) from the states of the test songs at the
end of a phrase A and from states drawn uniformly in [-1, 1]. The minima closer than POINT_GAP are one point: a fixed
point if q < FIXED_Q, a slow point if q < SLOW_Q. For each one: q, the spectral radius of the Jacobian of F there and
its time constant -frame / log(radius), and the phrase that the readout predicts there. The attractor of A that the
song really visits is also given: the end of the limit cycle of A, the state at the last frame of its occurrence of
median length in the train songs, played in a loop for LOOP_SECONDS from a zero state (the end of the phrase, where the
readout predicts).

2. The states at the end of A in the test songs, against the end of the cycle of A: their distance to it (divided by the
mean distance between the ends of the cycles of two classes), and, among the classes A with MIN_OCCURRENCES points at
least, the share of the variance of their deviations from the cycle explained by the next phrase B and by the phrase
before A (between-class variance over total variance, the classes with MIN_GROUP points at least, minus its mean over
SHUFFLES permutations of the labels: what the history and the next phrase leave in the state at the readout).

3. The transitions: from the end of the cycle of each A, its occurrence of median length of each phrase B that follows A
in the train songs (MIN_PAIR times at least) played once. At the end of B: the distance to the end of the cycle of B
divided by the distance between the ends of the two cycles (what remains of A), and the phrase predicted there, against
the one predicted at the end of the cycle of B. On the test points where A then B were heard: the accuracy of these two
predictions, of the readout on the real states, and of the most frequent next phrase after B and after (A, B) in the
train songs (orders 1 and 2).

The reservoir is that of the best trial of the study of MODEL and SIZE (CANOPY_WITH_CALLS and CANOPY_LEAKY_RESERVOIRS as
for the studies), drawn with SEED; its readout is trained on the train songs with the ridge of its final evaluation
(outputs/next_phrase/audio/performances/<prefix>hpo.csv).

Results, in outputs/next_phrase/audio/analysis/: <prefix of the study><model>_<size>_slow_points.csv (1: one row per class and
point), ..._end_states.csv (2: one row per class), ..._transitions.csv (3: one row per pair A, B) and
..._transitions_accuracy.csv (3: the accuracy of each prediction on the test points), and ..._test_points.csv (the
test points after a phrase, with the phrase before, the phrase heard, the next one and the one the readout predicts).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.slow_points [model] [size]
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

MODEL, SIZE = "random_ei", 500
SEED = 0
STARTS, RANDOM_STARTS = 30, 10  # (1: initial states of the search, from the test songs and drawn at random)
FIXED_Q, SLOW_Q = 1e-12, 1e-6  # (1: q below which a minimum is a fixed point, a slow point)
POINT_GAP = 1e-3  # (1: largest distance between the minima of one point)
LOOP_SECONDS = 10.0  # (duration of a phrase played in a loop to reach its cycle, s: about 25 time constants)
MIN_OCCURRENCES, MIN_GROUP, SHUFFLES = 20, 5, 200  # (2)
MIN_PAIR = 3  # (3: occurrences of A then B in the train songs)

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    size = int(sys.argv[2]) if len(sys.argv) > 2 else SIZE
    if "+" in model or model == "mfcc":
        raise ValueError(f"{model}: a single reservoir is needed")
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    prefix = PREFIXES["next_phrase"]
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    if reservoirs.input_gains[0] is not None:
        raise ValueError(f"{model}: gains on the inputs are not handled here")
    reservoir = reservoirs[0]
    W = reservoir.W.toarray() if sparse.issparse(reservoir.W) else np.asarray(reservoir.W, dtype=np.float64)
    Win = reservoir.Win.toarray() if sparse.issparse(reservoir.Win) else np.asarray(reservoir.Win, dtype=np.float64)
    bias, lr = np.ravel(np.asarray(reservoir.bias, dtype=np.float64)), float(reservoir.lr)
    step = lambda x, u: (1 - lr) * x + lr * np.tanh(x @ W.T + u @ Win.T + bias)  # (x: (n, N), u: (D,) or (n, D))

    # the readout, trained on the train songs, and the states at the prediction points of all the songs
    evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query(
        "condition == @model and network_size == @size")
    if not len(evaluated):
        raise FileNotFoundError(f"No final evaluation of {model} ({size} neurons) in {prefix}hpo.csv")
    at_points = point_states(reservoirs, songs, train_songs + test_songs)
    readout = fit_readout(at_points, songs, train_songs, classes, float(evaluated.ridge.iloc[0]))
    predict = lambda x: classes[(np.atleast_2d(x) @ np.asarray(readout.Wout) + np.ravel(readout.bias)).argmax(axis=1)]

    # (check of step: the states of the first test song at its points, from a zero state)
    w = test_songs[0]
    x, replay = np.zeros((1, W.shape[0])), []
    for u in songs[w]["mfcc"]:
        x = step(x, u)
        replay.append(x[0])
    replay = np.vstack([np.zeros(W.shape[0]), replay])[songs[w]["points"] + 1]
    gap = float(np.abs(replay - at_points[w]).max())
    print(f"{model} {size}: {W.shape[0]} units, leak rate {lr:.3f}, frame {1000 * frame:.1f} ms; step against the "
          f"reservoir's run: largest gap {gap:.1e}")
    if gap > 1e-3:
        raise RuntimeError("The NumPy step does not give the states of the reservoir")

    # the points of all the songs: the phrase before the one heard, the one heard (A), the next one (B), the state
    points = pd.DataFrame([dict(wave=w, k=k, before=(["START", "START", *map(str, songs[w]["next"])])[k],
                                heard=(["START", *map(str, songs[w]["next"])])[k], next=str(songs[w]["next"][k]),
                                test=w in test_songs, after_phrase=bool(songs[w]["points"][k] >= 0))
                           for w in train_songs + test_songs for k in range(len(songs[w]["points"]))])
    states_of = np.vstack([at_points[w] for w in train_songs + test_songs])
    # the occurrences of the phrases in the train songs (first frame, length) and the occurrence of median length of each
    occurrences = pd.DataFrame([dict(wave=w, label=str(songs[w]["next"][k - 1]), start=int(songs[w]["starts"][k]),
                                     length=int(songs[w]["points"][k] - songs[w]["starts"][k] + 1))
                                for w in train_songs for k in range(1, len(songs[w]["points"]))
                                if songs[w]["points"][k] > songs[w]["starts"][k] >= 0])
    median_phrase = {}
    for label, group in occurrences.groupby("label"):
        o = group.sort_values("length").iloc[len(group) // 2]
        median_phrase[label] = songs[o.wave]["mfcc"][o.start:o.start + o.length]
    labels = sorted(median_phrase)
    # (the end of the cycle of each phrase: the state at the last frame of the phrase played in a loop)
    cycle_end = {}
    for label in labels:
        x = np.zeros((1, W.shape[0]))
        for u in np.tile(median_phrase[label], (int(np.ceil(LOOP_SECONDS / (len(median_phrase[label]) * frame))), 1)):
            x = step(x, u)
        cycle_end[label] = x[0]
    between_cycles = np.mean([np.linalg.norm(cycle_end[a] - cycle_end[b]) for a in labels for b in labels if a < b])
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ---- 1. the slow points of each phrase with its mean input
    rows = []
    for label in labels:
        u = np.vstack([songs[o.wave]["mfcc"][o.start:o.start + o.length]
                       for o in occurrences[occurrences.label == label].itertuples()]).mean(axis=0)
        drive = Win @ u + bias

        def q_and_gradient(x):
            # q = |F(x) - x|^2 / 2 = lr^2 |tanh(z) - x|^2 / 2, z = W x + drive: gradient lr^2 (W^T (r (1 - tanh(z)^2)) - r)
            t = np.tanh(W @ x + drive)
            r = t - x
            return 0.5 * lr ** 2 * r @ r, lr ** 2 * (W.T @ (r * (1 - t ** 2)) - r)

        ends = states_of[(points.heard == label).to_numpy() & points.test.to_numpy()]
        starts = np.vstack([ends[rng.choice(len(ends), min(STARTS, len(ends)), replace=False)],
                            rng.uniform(-1, 1, (RANDOM_STARTS, W.shape[0]))])
        minima = [minimize(q_and_gradient, x0, jac=True, method="L-BFGS-B",
                           options=dict(maxiter=5000, gtol=1e-14, ftol=1e-20)) for x0 in starts]
        found = []  # [[minimum, ...] of one point]
        for m in minima:
            for group in found:
                if np.linalg.norm(m.x - group[0].x) < POINT_GAP:
                    group.append(m)
                    break
            else:
                found.append([m])
        for group in found:
            point, q = np.mean([m.x for m in group], axis=0), min(m.fun for m in group)
            derivative = 1 - np.tanh(W @ point + drive) ** 2
            radius = float(np.abs(np.linalg.eigvals((1 - lr) * np.eye(len(point)) + lr * derivative[:, None] * W)).max())
            rows.append(dict(label=label, kind="fixed" if q < FIXED_Q else ("slow" if q < SLOW_Q else "none"),
                             starts=len(group), q=q, jacobian_radius=radius,
                             time_constant=-frame / np.log(radius) if radius < 1 else np.inf,
                             predicted=predict(point)[0], cycle_predicted=predict(cycle_end[label])[0],
                             to_cycle=float(np.linalg.norm(point - cycle_end[label]) / between_cycles),
                             usual=Counter(points[(points.heard == label) & ~points.test].next).most_common(1)[0][0]))
    slow = pd.DataFrame(rows)
    slow.to_csv(folder / f"{prefix}{model}_{size}_slow_points.csv", index=False)
    print(slow.round(4).to_string(index=False))

    # ---- 2. the states at the end of A in the test songs against the end of the cycle of A
    rows = []
    for label in labels:
        chosen = ((points.heard == label) & points.test).to_numpy()
        deviations, after = states_of[chosen] - cycle_end[label], points[chosen]
        row = dict(label=label, n=len(after), distance=float(np.linalg.norm(deviations, axis=1).mean() / between_cycles),
                   readout_accuracy=float(np.mean(predict(states_of[chosen]) == after.next.to_numpy())))
        if len(after) >= MIN_OCCURRENCES:
            for factor in ("next", "before"):
                # (eta2 of the deviations: between-group over total scatter, the groups of MIN_GROUP points at least)
                kept = after[factor].map(after[factor].value_counts()) >= MIN_GROUP
                if after[factor][kept].nunique() < 2:
                    continue
                d, groups = deviations[kept.to_numpy()], after[factor][kept].to_numpy()
                eta2 = lambda g: float(sum((g == c).sum() * ((d[g == c].mean(axis=0) - d.mean(axis=0)) ** 2).sum()
                                           for c in np.unique(g)) / ((d - d.mean(axis=0)) ** 2).sum())
                row[f"eta2_{factor}"] = eta2(groups)
                row[f"eta2_{factor}_excess"] = eta2(groups) - np.mean([eta2(rng.permutation(groups))
                                                                       for _ in range(SHUFFLES)])
                row[f"groups_{factor}"] = int(np.unique(groups).size)
        rows.append(row)
    end_states = pd.DataFrame(rows)
    end_states.to_csv(folder / f"{prefix}{model}_{size}_end_states.csv", index=False)
    print(end_states.round(3).to_string(index=False))

    # ---- 3. the transitions from the cycle of A through one phrase B
    pairs = Counter(zip(points[~points.test].heard, points[~points.test].next))
    rows = []
    for (a, b), count in sorted(pairs.items()):
        if count < MIN_PAIR or a not in cycle_end or b not in cycle_end:
            continue
        x = cycle_end[a][None]
        for u in median_phrase[b]:
            x = step(x, u)
        rows.append(dict(before=a, heard=b, count=count,
                         remaining=float(np.linalg.norm(x[0] - cycle_end[b]) / np.linalg.norm(cycle_end[a] - cycle_end[b])),
                         predicted=predict(x[0])[0], cycle_predicted=predict(cycle_end[b])[0]))
    transitions = pd.DataFrame(rows)
    transitions.to_csv(folder / f"{prefix}{model}_{size}_transitions.csv", index=False)
    # (the test points where A then B were heard, A then B seen at least MIN_PAIR times in the train songs)
    order1 = {b: Counter(g.next).most_common(1)[0][0] for b, g in points[~points.test].groupby("heard")}
    order2 = {key: Counter(g.next).most_common(1)[0][0] for key, g in points[~points.test].groupby(["before", "heard"])}
    by_pair = transitions.set_index(["before", "heard"])
    chosen = (points.test & pd.Series([key in by_pair.index for key in zip(points.before, points.heard)])).to_numpy()
    tested = points[chosen]
    predictions = {
        "readout on the real states": predict(states_of[chosen]),
        "end of the cycle of B": tested.heard.map(by_pair.cycle_predicted.groupby(level="heard").first()).to_numpy(),
        "A then B from the cycle of A": by_pair.predicted.loc[list(zip(tested.before, tested.heard))].to_numpy(),
        "most frequent after B (order 1)": tested.heard.map(order1).to_numpy(),
        "most frequent after A, B (order 2)": [order2[key] for key in zip(tested.before, tested.heard)],
    }
    accuracy = pd.DataFrame([dict(prediction=name, points=len(tested),
                                  accuracy=float(np.mean(np.asarray(p) == tested.next.to_numpy())))
                             for name, p in predictions.items()])
    accuracy.to_csv(folder / f"{prefix}{model}_{size}_transitions_accuracy.csv", index=False)
    print(f"{len(transitions)} pairs, {(transitions.predicted != transitions.cycle_predicted).sum()} where A changes the "
          f"prediction; remaining of A after B: median {transitions.remaining.median():.3f}")
    print(accuracy.round(4).to_string(index=False))
    # (the test points after a phrase, the point -1 of the zero state left out, with the prediction of the readout)
    chosen = (points.test & points.after_phrase).to_numpy()
    points[chosen].drop(columns=["test", "after_phrase"]).assign(predicted=predict(states_of[chosen])).to_csv(
        folder / f"{prefix}{model}_{size}_test_points.csv", index=False)
