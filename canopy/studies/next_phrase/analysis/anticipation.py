"""
When does the information about the next phrase appear in the sound of the current one, and what does the sound add to
the annotations? The network on the audio of the next phrase (canopy.studies.next_phrase.audio.task: random_ei of SIZE
units with leak, the hyperparameters and the ridge of the best trial of its study, the annotated protocol) is read at
the prediction points moved earlier, HORIZONS seconds before the end of the phrase, with the corrected boundaries
(canopy.preprocessing.preprocessing.prediction_times: no input of the next phrase, the overlaps of annotated phrases
removed). For each seed of SEEDS, the reservoir is drawn as in canopy.studies.next_phrase.audio.task.evaluate.

Inputs ("condition"), each read by a ridge readout of the one-hot next phrase:
  - "whole song": the state of the reservoir run on the whole song, at the frame of the point;
  - "phrase only": the state of the same reservoir run from a zero state on the frames of the current phrase alone,
    from its corrected start to the point;
  - "first <PORTION> s": the same, on the first PORTION s of the current phrase only (points where the phrase has that
    much audio before the point);
  - "last <PORTION> s": the same, on the last PORTION s before the point only (horizons LAST_HORIZONS);
  - "mean mfcc": the mean and the standard deviation of the 13 MFCC of the current phrase up to the point (no reservoir);
  - "annotations": what the annotations tell at the time of the point (annotation_features: the last three labels and
    their pairs and triples seen in the train songs, the time since the start of the current phrase and its products
    with the label of this phrase, the duration of the previous phrase, the silence before the current one, the index of
    the phrase and the time since the start of the song); "annotations, whole phrase" adds what is known only at the
    end of the phrase (horizon 0: its duration and its number of syllables, and their products with its label);
  - "annotations + whole song", "annotations + mean mfcc": both inputs side by side (standardized on the train songs).
Readouts ("decoder"): "per horizon", trained at each horizon, its ridge chosen by a 3-fold cross-validation by song on
the train songs (READOUT_RIDGES, the folds of the studies; solved by the normal equations, fit_readout_cv); "final", the readout trained at horizon 0 (the end of the phrase)
read at the earlier points, as the readout of the task is read along the phrase. At horizon 0, "whole song" with the
readout of the study is also scored on the annotated points ("annotated end", the protocol of the results before
2026-12-19) and on the corrected ones ("corrected end"), the ridge of the study and reservoirpy's Ridge, as the
evaluation of the task: the effect of the correction, seed by seed.

Points: those of the test songs. A point is eligible at a horizon if the corrected duration of its phrase is longer
than the horizon (the point before the first phrase never: it is not moved); "common" marks the internal points
(between two phrases) whose phrase lasts more than LONG s, eligible at every horizon, so that the curves along the
horizons are on the same points.

Results (outputs/next_phrase/audio/analysis/<prefix of the study><model>_<size>_anticipation_...):
  - ..._songs.csv.gz: for each seed, condition, decoder, horizon and test song, the eligible points, those of "common"
    and their correct predictions (the paired bootstraps on the songs: canopy.studies.next_phrase.analysis.comparisons);
  - ..._points.csv.gz: the predictions of every test point at horizon 0 for each seed (annotated and corrected ends,
    and each condition with its readout per horizon), with wave, index, current, next, kind;
  - ..._summary.csv: the accuracy by condition, decoder and horizon, mean and standard deviation over the seeds, on the
    eligible points and on the common points.
Usage: CANOPY_DATASET=llb3 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.anticipation [nb_seeds]
       (CANOPY_WITH_CALLS=1 for marron1; each seed is saved in ..._parts/ and reused when the run is resumed)
"""
import sys
import time

import numpy as np
import pandas as pd

from canopy.common import RIDGES, pretrain_phrases
from canopy.models.reservoirs import build, state_chunks, states
from canopy.preprocessing.preprocessing import cv_folds, prediction_times
from canopy.settings import FOLD_SEED, N_FOLDS, PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import END, START, fit_readout, load_task_dataset, point_frames

MODEL, SIZE = "random_ei", 1000
SEEDS = 3
HORIZONS = (0.0, 0.025, 0.05, 0.1, 0.2, 0.5)  # (s before the end of the phrase)
LONG = 0.55  # (s: the phrases of the common points, longer than the largest horizon)
PORTION = 0.15  # (s: the first or the last part of the phrase heard alone)
LAST_HORIZONS = (0.0, 0.1)  # (the horizons of the reservoir on the last part of the phrase alone)
RESERVOIR_SEEDS = 1  # (the seeds with the runs on the phrases alone, the first ones; the others: the whole song only)
PHRASES_PER_RUN = 256
FRAMES_PER_RUN = 60_000  # (padded frames of the segments run together, at most: the memory of a run)
FOLDER = outputs_dir("next_phrase", "analysis")


# ---- readouts: ridge regression of the one-hot next phrase, centred, every coefficient from one eigendecomposition of
# the scatter matrix of the states (the normal equations: the states of a fold are those of all the train points minus
# those of its validation songs)
READOUT_RIDGES = RIDGES[RIDGES >= 1e-10]  # (smaller coefficients are not resolved by the normal equations in float64)


def scatter(X, Y):
    """(X^T X, X^T Y, sum of X, sum of Y, rows) of the rows X, Y."""
    return X.T @ X, X.T @ Y, X.sum(axis=0), Y.sum(axis=0), len(X)


def ridge_fits(statistics, ridges):
    """{ridge: (W, b)} of the centred ridge regressions from the uncentred statistics of scatter."""
    XX, XY, sx, sy, n = statistics
    x_mean, y_mean = sx / n, sy / n
    C = XX - np.outer(sx, x_mean)
    values, vectors = np.linalg.eigh((C + C.T) / 2)
    projected = vectors.T @ (XY - np.outer(sx, y_mean))
    fits = {}
    for ridge in ridges:
        W = vectors @ (projected / (np.maximum(values, 0) + ridge)[:, None])
        fits[ridge] = (W, y_mean - x_mean @ W)
    return fits


def fit_readout_cv(X, Y, groups, train_songs):
    """(W, b, ridge) of the readout on all the rows, its coefficient of READOUT_RIDGES chosen by the best out-of-fold
    accuracy in the 3-fold cross-validation by song of the studies on the train songs (groups: the song of each row)."""
    total = scatter(X, Y)
    correct = np.zeros(len(READOUT_RIDGES))
    for _, val_index in cv_folds(train_songs, N_FOLDS, FOLD_SEED):
        val = np.isin(groups, [train_songs[i] for i in val_index])
        fold = tuple(a - b for a, b in zip(total, scatter(X[val], Y[val])))
        for r, (W, b) in enumerate(ridge_fits(fold, READOUT_RIDGES).values()):
            correct[r] += ((X[val] @ W + b).argmax(axis=1) == Y[val].argmax(axis=1)).sum()
    ridge = float(READOUT_RIDGES[int(np.argmax(correct))])
    W, b = ridge_fits(total, [ridge])[ridge]
    return W, b, ridge


def standardized(train, *others):
    """The columns standardized on the train rows (constant columns left at zero)."""
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return [(x - mean) / std for x in (train, *others)]


# ---- the points of the songs at each horizon
def horizon_frames(songs, frame, n_frames_of):
    """{wave: {horizon: (points, starts)}} frames of the corrected points of each song at each horizon
    (canopy.studies.next_phrase.audio.task.point_frames)."""
    return {w: {h: point_frames(song["next_phrases"], frame, n_frames_of[w], clean=True, horizon=h) for h in HORIZONS}
            for w, song in songs.items()}


def point_table(songs, waves, frame, syllables):
    """One row per point of the songs waves: wave, index, current, previous, before (the label before the previous
    one), next, kind, the corrected start and end of the current phrase (s), its duration, its number of syllables
    (syllables: {(wave, phrase index): n}), the silence before it, the duration of the previous phrase, the time of the
    start of the phrase in the song, eligible_<h> and common."""
    rows = []
    for w in waves:
        phrases = songs[w]["next_phrases"]
        times, starts = prediction_times(phrases, True)
        labels = [START] + [label for _, _, label in phrases]
        for k, nxt in enumerate(songs[w]["next"]):
            start, end = (starts[k], times[k]) if k else (np.nan, np.nan)
            previous_duration = (times[k - 1] - starts[k - 1]) if k >= 2 else np.nan
            silence = (phrases[k - 1][0] - phrases[k - 2][1]) if k >= 2 else np.nan
            rows.append(dict(wave=w, index=k, current=labels[k], previous=labels[k - 1] if k else START,
                             before=labels[k - 2] if k >= 2 else START, next=nxt,
                             kind="start" if k == 0 else "end" if nxt == END else "internal",
                             start=start, end=end, duration=end - start if k else np.nan,
                             syllables=syllables.get((w, k - 1), np.nan) if k else np.nan,
                             silence=max(silence, 0.0) if k >= 2 else np.nan, previous_duration=previous_duration,
                             song_time=phrases[k - 1][0] - phrases[0][0] if k else 0.0))
    table = pd.DataFrame(rows)
    for h in HORIZONS:
        table[f"eligible_{h:g}"] = (table["index"] > 0) & (table.duration > h + frame)
    table["common"] = (table.kind == "internal") & (table.duration > LONG)
    return table


def annotation_features(table, horizon, vocabulary, whole_phrase=False):
    """(points, features) of what the annotations tell at the points of table, horizon s before the end of the phrase
    (see the docstring of the module); vocabulary: (labels, pairs, triples) of the train songs."""
    labels, pairs, triples = vocabulary
    one_hot = lambda values, names: (np.asarray(values, dtype=object)[:, None] == np.asarray(names, dtype=object)[None, :]).astype(float)
    current = one_hot(table.current, labels)
    elapsed = np.log(np.maximum(table.duration.fillna(0).to_numpy() - horizon, 0) + 0.01)
    columns = [current, one_hot(table.previous, labels), one_hot(table.before, labels),
               one_hot(joined(table.previous, table.current), pairs) if pairs else np.zeros((len(table), 0)),
               one_hot(joined(table.before, table.previous, table.current), triples) if triples else np.zeros((len(table), 0)),
               elapsed[:, None], current * elapsed[:, None],
               np.log(table.previous_duration.fillna(1.0).to_numpy() + 0.01)[:, None],
               np.log(table.silence.fillna(0).to_numpy() + 0.01)[:, None],
               np.log1p(table["index"].to_numpy())[:, None], table.song_time.to_numpy()[:, None]]
    if whole_phrase:
        duration = np.log(table.duration.fillna(0).to_numpy() + 0.01)
        syllables = np.log1p(table.syllables.fillna(0).to_numpy())
        columns += [duration[:, None], current * duration[:, None], syllables[:, None], current * syllables[:, None]]
    return np.hstack([np.asarray(c, dtype=float) for c in columns])


def joined(*columns):
    """The labels of several columns joined into one string per row (a pair or a triple of labels)."""
    return ["|".join(map(str, labels)) for labels in zip(*columns)]


def vocabulary_of(train_table, min_count=5):
    """(labels, pairs, triples) of the train points: every label, and the pairs and triples of labels seen min_count
    times at least."""
    labels = sorted(set(train_table.current) | set(train_table.previous) | set(train_table.before), key=str)
    pairs = [p for p, n in pd.Series(joined(train_table.previous, train_table.current)).value_counts().items() if n >= min_count]
    triples = [t for t, n in pd.Series(joined(train_table.before, train_table.previous, train_table.current)).value_counts().items() if n >= min_count]
    return labels, pairs, triples


# ---- one seed
def segment_states(reservoirs, songs, segments, reads=None, bucket=32):
    """[states (reads, units) of the reservoirs run from a zero state on the frames a:b of the MFCC of the song w, at the
    frames reads[j] of the run (default: its last frame)] of the segments [(row, w, a, b)]: runs of PHRASES_PER_RUN
    segments of similar lengths, each padded with zeros after its end to a multiple of bucket frames (fewer shapes for JAX
    to compile; the states before the padding are unchanged)."""
    result = [None] * len(segments)
    order = sorted(range(len(segments)), key=lambda i: segments[i][3] - segments[i][2])
    chunks, chunk = [], []
    for i in order:  # (at most PHRASES_PER_RUN segments and FRAMES_PER_RUN padded frames per run: the long phrases of llb3)
        length = int(np.ceil((segments[i][3] - segments[i][2]) / bucket) * bucket)
        if chunk and (len(chunk) == PHRASES_PER_RUN or (len(chunk) + 1) * length > FRAMES_PER_RUN):
            chunks.append(chunk)
            chunk = []
        chunk.append(i)
    chunks += [chunk] if chunk else []
    for chunk in chunks:
        length = int(np.ceil(max(segments[j][3] - segments[j][2] for j in chunk) / bucket) * bucket)
        inputs = []
        for j in chunk:
            _, w, a, b = segments[j]
            x = songs[w]["mfcc"][a:b]
            inputs.append(np.vstack([x, np.zeros((length - len(x), x.shape[1]), dtype=x.dtype)]))
        for j, x in zip(chunk, states(reservoirs, inputs)):
            at = [segments[j][3] - segments[j][2] - 1] if reads is None else reads[j]
            result[j] = np.asarray(x, dtype=np.float32)[at]
    return result


def inputs_of(seed, songs, train_songs, waves, frame, trial, table, frames, rows_of, is_train):
    """Generator of (condition, horizon, inputs (points, features) in the rows of table, valid points or None, whether
    the inputs are standardized on the train points before the readout), the reservoir drawn as in the evaluation of the
    task; last, ("annotated end", 0, states at the annotated points, None, False)."""
    np.random.seed(seed)
    reservoirs = build(MODEL, trial.params, SIZE, pretrain_phrases(songs, train_songs, frame))
    whole = {h: [None] * len(table) for h in HORIZONS}
    annotated = [None] * len(table)
    for part, part_states in state_chunks(reservoirs, songs, waves):
        for w, x in zip(part, part_states):
            x = np.vstack([np.zeros((1, x.shape[1]), dtype=np.float32), np.asarray(x, dtype=np.float32)])
            for h in HORIZONS:
                for row, state in zip(rows_of[w], x[frames[w][h][0] + 1]):
                    whole[h][row] = state
            for row, state in zip(rows_of[w], x[songs[w]["points"] + 1]):
                annotated[row] = state
    whole = {h: np.array(whole[h]) for h in HORIZONS}
    vocabulary = vocabulary_of(table[is_train])
    index = table["index"].to_numpy()
    for h in HORIZONS:
        # (mean and standard deviation of the MFCC of the current phrase up to the point)
        mean_mfcc = np.zeros((len(table), 2 * songs[waves[0]]["mfcc"].shape[1]))
        for w, rows in rows_of.items():
            points, starts = frames[w][h]
            for row, k in zip(rows, index[rows]):
                if k and starts[k] <= points[k]:
                    segment = songs[w]["mfcc"][starts[k]:points[k] + 1]
                    mean_mfcc[row] = np.concatenate([segment.mean(axis=0), segment.std(axis=0)])
        annotations = annotation_features(table, h, vocabulary)
        yield "whole song", h, whole[h], None, False
        yield "mean mfcc", h, mean_mfcc, None, True
        yield "annotations", h, annotations, None, True
        if h == 0.0:
            yield "annotations, whole phrase", h, annotation_features(table, h, vocabulary, whole_phrase=True), None, True
        for name, other in (("annotations + whole song", whole[h]), ("annotations + mean mfcc", mean_mfcc)):
            yield name, h, np.hstack([standardized(annotations[is_train], annotations)[1], standardized(other[is_train], other)[1]]), None, False
    if seed < RESERVOIR_SEEDS:  # (the reservoir on parts of the current phrase alone)
        portion = int(round(PORTION / frame))
        n_units = whole[0.0].shape[1]
        # "phrase only": one run per phrase, from its corrected start to its point at horizon 0, read at each horizon
        segments = [(row, w, frames[w][0.0][1][k], frames[w][0.0][0][k] + 1) for w, rows in rows_of.items()
                    for row, k in zip(rows, index[rows]) if k and frames[w][0.0][1][k] <= frames[w][0.0][0][k]]
        reads = [[max(frames[w][h][0][index[row]] - a, 0) for h in HORIZONS] for row, w, a, _ in segments]
        runs = segment_states(reservoirs, songs, segments, reads)
        for i, h in enumerate(HORIZONS):
            result, valid = np.zeros((len(table), n_units), dtype=np.float32), np.zeros(len(table), bool)
            for (row, w, a, _), x in zip(segments, runs):
                if frames[w][h][0][index[row]] - a >= 0:
                    result[row], valid[row] = x[i], True
            yield "phrase only", h, result, valid, False
        del runs
        # "first": the first PORTION s of the phrase alone, valid at a horizon if the phrase has that much audio before its point
        segments = [(row, w, a, a + portion) for row, w, a, b in segments if b - a >= portion]
        runs = segment_states(reservoirs, songs, segments)
        for h in HORIZONS:
            result, valid = np.zeros((len(table), n_units), dtype=np.float32), np.zeros(len(table), bool)
            for (row, w, a, b), x in zip(segments, runs):
                if b - 1 <= frames[w][h][0][index[row]]:
                    result[row], valid[row] = x[0], True
            yield f"first {PORTION:g} s", h, result, valid, False
        del runs
        # "last": the last PORTION s before the point alone (horizons LAST_HORIZONS)
        for h in LAST_HORIZONS:
            segments = [(row, w, max(frames[w][h][1][k], frames[w][h][0][k] + 1 - portion), frames[w][h][0][k] + 1)
                        for w, rows in rows_of.items() for row, k in zip(rows, index[rows])
                        if k and frames[w][h][1][k] <= frames[w][h][0][k]]
            runs = segment_states(reservoirs, songs, segments)
            result, valid = np.zeros((len(table), n_units), dtype=np.float32), np.zeros(len(table), bool)
            for (row, *_), x in zip(segments, runs):
                result[row], valid[row] = x[0], True
            yield f"last {PORTION:g} s", h, result, valid, False
    yield "annotated end", 0.0, np.array(annotated), None, False


def run_seed(seed, songs, train_songs, test_songs, frame, classes, trial, syllables):
    """(per-song counts, per-point predictions at horizon 0, the table of the test points) of one seed (see the
    docstring of the module)."""
    waves = train_songs + test_songs
    frames = horizon_frames({w: songs[w] for w in waves}, frame, {w: len(songs[w]["mfcc"]) for w in waves})
    table = point_table(songs, waves, frame, syllables)
    rows_of = {w: rows for w, rows in table.groupby("wave", sort=False).indices.items()}
    is_train = table.wave.isin(train_songs).to_numpy()
    test_rows = ~is_train
    groups, true = table.wave.to_numpy(), table.next.to_numpy()
    Y = (true[:, None] == classes[None, :]).astype(float)
    index = table["index"].to_numpy()
    common_rows = table.common.to_numpy()
    counts, predictions, final = [], [], {}

    def record(condition, decoder, h, scores, valid, ridge):
        predicted = classes[np.asarray(scores).argmax(axis=1)]
        correct = predicted == true
        eligible = test_rows & valid & (table[f"eligible_{h:g}"].to_numpy() if h > 0 else True)
        common = eligible & common_rows
        per_song = pd.DataFrame(dict(wave=groups, eligible=eligible, common=common, correct=correct & eligible,
                                     correct_common=correct & common))[test_rows].groupby("wave").sum().reset_index()
        counts.append(per_song.assign(seed=seed, condition=condition, decoder=decoder, horizon=h, ridge=ridge))
        if h == 0.0 and decoder in ("per horizon", "study"):
            predictions.append(pd.DataFrame(dict(seed=seed, condition=condition, decoder=decoder, row=np.flatnonzero(test_rows),
                                                 predicted=predicted[test_rows], valid=valid[test_rows])))

    for condition, h, X, valid, scale in inputs_of(seed, songs, train_songs, waves, frame, trial, table, frames, rows_of, is_train):
        valid = np.ones(len(table), bool) if valid is None else valid
        X = np.asarray(X, dtype=np.float64)
        if condition == "annotated end":  # (the protocol before 2026-12-19, and the corrected one, as the evaluation of the task)
            for name, states_at in (("annotated end", X), ("corrected end", final["whole song"][3])):
                readout = fit_readout({w: states_at[rows] for w, rows in rows_of.items()}, songs, train_songs, classes, trial.user_attrs["ridge"])
                record(name, "study", 0.0, readout.run(states_at), valid, trial.user_attrs["ridge"])
            continue
        train = is_train & valid & ((h == 0.0) | (index == 0) | table[f"eligible_{h:g}"].to_numpy())
        if scale:
            reference = final[condition][2] if h > 0 and condition in final else X[train]
            mean, std = reference.mean(axis=0), np.where(reference.std(axis=0) > 0, reference.std(axis=0), 1.0)
        else:
            mean, std = 0.0, 1.0
        Z = (X - mean) / std
        W, b, ridge = fit_readout_cv(Z[train], Y[train], groups[train], train_songs)
        record(condition, "per horizon", h, Z @ W + b, valid, ridge)
        if h == 0.0:
            final[condition] = (W, b, X[train] if scale else None, X if condition == "whole song" else None)
        elif condition in final:
            W0, b0, reference, _ = final[condition]
            if scale:  # (the standardization of the final readout: that of horizon 0)
                mean, std = reference.mean(axis=0), np.where(reference.std(axis=0) > 0, reference.std(axis=0), 1.0)
            record(condition, "final", h, ((X - mean) / std) @ W0 + b0, valid, ridge)
    points = table[test_rows].reset_index(names="row")
    return pd.concat(counts, ignore_index=True), pd.concat(predictions, ignore_index=True), points


def summary_of(counts):
    """Accuracy by condition, decoder and horizon (mean and standard deviation over the seeds), on the eligible and on
    the common points."""
    by_seed = counts.groupby(["condition", "decoder", "horizon", "seed"])[["eligible", "correct", "common", "correct_common"]].sum()
    by_seed["accuracy"] = by_seed.correct / by_seed.eligible
    by_seed["accuracy_common"] = by_seed.correct_common / by_seed.common
    return by_seed.groupby(["condition", "decoder", "horizon"]).agg(
        seeds=("accuracy", "size"), points=("eligible", "first"), common_points=("common", "first"),
        accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        accuracy_common=("accuracy_common", "mean"), accuracy_common_sd=("accuracy_common", "std")).reset_index()


if __name__ == "__main__":
    nb_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else SEEDS
    name = f"{PREFIXES['next_phrase']}{MODEL}_{SIZE}_anticipation"
    parts = FOLDER / f"{name}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    trial = best_trial("next_phrase", study_name("next_phrase", MODEL, SIZE))
    from canopy.studies.next_phrase.syllable_labels.task import COUNTS
    counts_table = pd.read_csv(COUNTS, dtype={"label": str})
    syllables = {(w, k): n for w, k, n in zip(counts_table.wave, counts_table.phrase, counts_table.n_syllables)}
    print(f"{name}: {len(train_songs)} train / {len(test_songs)} test songs, {len(classes)} classes, "
          f"ridge of the study {trial.user_attrs['ridge']:g}", flush=True)
    for seed in range(nb_seeds):
        if (parts / f"seed_{seed}_counts.csv.gz").exists():
            continue
        started = time.time()
        counts, predictions, points = run_seed(seed, songs, train_songs, test_songs, frame, classes, trial, syllables)
        counts.to_csv(parts / f"seed_{seed}_counts.csv.gz", index=False)
        predictions.to_csv(parts / f"seed_{seed}_predictions.csv.gz", index=False)
        points.to_csv(parts / "points.csv.gz", index=False)
        s = summary_of(counts)
        print(f"seed {seed} ({time.time() - started:.0f} s):", flush=True)
        print(s[s.decoder != "final"].round(4).to_string(index=False), flush=True)
    counts = pd.concat([pd.read_csv(path) for path in sorted(parts.glob("seed_*_counts.csv.gz"))], ignore_index=True)
    predictions = pd.concat([pd.read_csv(path) for path in sorted(parts.glob("seed_*_predictions.csv.gz"))], ignore_index=True)
    points = pd.read_csv(parts / "points.csv.gz")
    predictions = predictions.merge(points, on="row")
    counts.to_csv(FOLDER / f"{name}_songs.csv.gz", index=False)
    predictions.to_csv(FOLDER / f"{name}_points.csv.gz", index=False)
    summary = summary_of(counts)
    summary.to_csv(FOLDER / f"{name}_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary.round(4).to_string(index=False))
    print("Saved to", FOLDER / f"{name}_summary.csv")
