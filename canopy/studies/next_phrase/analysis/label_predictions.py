"""
The predictions, point by point, of the models of the annotations of the next phrase on the test songs of a canary, for
the paired comparisons with the network on the audio (canopy.studies.next_phrase.analysis.comparisons). They run from the
phrase tables (canopy.studies.next_phrase.analysis.annotations), without the audio, on the ten canaries:
  - "labels", "labels and durations", "syllables": the reservoirs random_ei of SIZE units with leak reading the labels of
    the phrases (canopy.studies.next_phrase.phrase_labels.task, with CANOPY_LABELS_WITH_DURATIONS=1 their durations and the
    silences before them) or one step per syllable with the readout of the phrases
    (canopy.studies.next_phrase.syllable_labels.task, CANOPY_SYLLABLE_READOUT=phrases), with the hyperparameters and the
    ridge of the best trial of their studies, SEEDS seeds drawn as in their evaluations;
  - "n-gram": the n-gram of the labels of the phrases chosen by the cross-validation
    (outputs/next_phrase/syllable_labels/performances/<prefix>next_syllable_[calls_]ngrams.csv, input "phrases");
  - "pst": the probabilistic suffix tree of the labels with the p_min and r chosen by its cross-validation
    (outputs/next_phrase/phrase_labels/performances/<prefix>next_phrase_[calls_]pst.csv).
The accuracies are those of the evaluations of these models (checked against their CSV when the run ends).

Result: outputs/next_phrase/phrase_labels/performances/<prefix>next_phrase_label_models_points.csv.gz, one row per model,
seed and test point: wave, index (of the point in the song), kind (start, internal, end), current, next, predicted.
Usage: python -m canopy.studies.next_phrase.analysis.label_predictions <canary> [nb_seeds]   (all: the ten canaries)
"""
import sys

import numpy as np
import optuna
import pandas as pd

from canopy.models.reservoirs import build, states
from canopy.settings import outputs_dir
from canopy.studies.next_phrase.analysis.annotations import CANARIES, END, START, points, prefix, songs as table_songs
from canopy.studies.next_phrase.audio.task import fit_readout, metrics
from canopy.studies.next_phrase.phrase_labels import ngrams as phrase_ngrams, pst
from canopy.studies.next_phrase.phrase_labels.task import SILENCE_FLOOR

MODEL, SIZE, SEEDS = "random_ei", 1000, 10
CHUNK = 64  # (songs run together)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def best(dataset, study, name):
    """(params, ridge) of the best trial of the Optuna study name of the study (folder of outputs) of a canary."""
    path = outputs_dir(study, "hpo") / f"{dataset}_db.sqlite3"
    trial = optuna.load_study(study_name=prefix(dataset) + name, storage=f"sqlite:///{path}").best_trial
    return trial.params, trial.user_attrs["ridge"]


def label_inputs(songs, train_songs, classes, durations):
    """{wave: (points, features)} inputs of the reservoirs on the labels of the phrases (as
    canopy.studies.next_phrase.phrase_labels.task.load_task_dataset)."""
    tokens = np.array([START] + [label for label in classes if label != END], dtype=object)
    inputs, timing = {}, {}
    for w, song in songs.items():
        phrases = song["next_phrases"]
        labels = np.array([START] + [label for _, _, label in phrases], dtype=object)
        inputs[w] = (labels[:, None] == tokens[None, :]).astype(np.float64)
        ends = [phrases[0][0]] + [end for _, end, _ in phrases[:-1]]
        timing[w] = np.log([[end - start, max(start - previous, 0) + SILENCE_FLOOR] for (start, end, _), previous in zip(phrases, ends)])
    if durations:
        train = np.vstack([timing[w] for w in train_songs])
        mean, std = train.mean(axis=0), train.std(axis=0)
        inputs = {w: np.hstack([x, np.vstack([np.zeros((1, 2)), (timing[w] - mean) / std])]) for w, x in inputs.items()}
    return inputs


def syllable_inputs(songs, classes):
    """({wave: (steps, features)}, {wave: steps of the prediction points}) of the reservoirs that read one syllable per
    step (as canopy.studies.next_phrase.syllable_labels.task.load_task_dataset)."""
    tokens = np.array([START] + [label for label in classes if label != END], dtype=object)
    inputs, steps = {}, {}
    for w, song in songs.items():
        labels = [label for _, _, label in song["next_phrases"]]
        sequence = np.array([START] + [label for label, k in zip(labels, song["syllables"]) for _ in range(k)], dtype=object)
        inputs[w] = (sequence[:, None] == tokens[None, :]).astype(np.float64)
        steps[w] = np.concatenate([[0], np.cumsum(song["syllables"])])
    return inputs, steps


def reservoir_predictions(dataset, songs, train_songs, test_songs, classes, kind, seeds):
    """{seed: predicted labels at the test points} of a reservoir on the labels (kind: "labels", "labels and durations"
    or "syllables")."""
    calls = "calls_" if dataset == "marron1" else ""
    if kind == "syllables":
        params, ridge = best(dataset, "next_syllable", f"next_syllable_{calls}phrases_leak_{MODEL}_{SIZE}")
        inputs, steps = syllable_inputs(songs, classes)
    else:
        durations = kind == "labels and durations"
        params, ridge = best(dataset, "next_phrase_labels", f"next_phrase_labels_{calls}{'durations_' * durations}leak_{MODEL}_{SIZE}")
        inputs, steps = label_inputs(songs, train_songs, classes, durations), None
    waves = train_songs + test_songs
    result = {}
    for seed in range(seeds):
        np.random.seed(seed)
        reservoirs = build(MODEL, params, SIZE, np.array([inputs[w] for w in train_songs], dtype=object))
        states_of = {}
        for i in range(0, len(waves), CHUNK):  # (by chunks of songs: only the states of the prediction points are kept)
            part = waves[i:i + CHUNK]
            for w, x in zip(part, states(reservoirs, [inputs[w] for w in part])):
                states_of[w] = np.asarray(x, dtype=np.float64)[steps[w]] if steps else np.asarray(x, dtype=np.float64)
        readout = fit_readout(states_of, songs, train_songs, classes, ridge)
        scores = readout.run(np.vstack([states_of[w] for w in test_songs]))
        result[seed] = classes[np.asarray(scores).argmax(axis=1)]
    return result


def ngram_predictions(dataset, songs, train_songs, test_songs, classes):
    """Predicted labels at the test points of the n-gram of the labels chosen by the cross-validation."""
    calls = "calls_" if dataset == "marron1" else ""
    table = pd.read_csv(outputs_dir("next_syllable", "performances") / f"{prefix(dataset)}next_syllable_{calls}ngrams.csv")
    table = table[table.input == "phrases"]
    chosen = table.loc[table.cv_accuracy.idxmax()]
    order, max_order = (None, int(chosen.max_order)) if chosen.order == "adaptive" else (int(chosen.order), None)
    counts = phrase_ngrams.fit([phrase_ngrams.phrase_sequence(songs[w]) for w in train_songs], order, max_order)
    predicted = []
    for w in test_songs:
        tokens, positions, _ = phrase_ngrams.phrase_sequence(songs[w])
        scores, _ = phrase_ngrams.predict(counts, tokens, positions, classes)
        predicted.append(classes[scores.argmax(axis=1)])
    return np.concatenate(predicted), float(chosen.test_accuracy)


def pst_predictions(dataset, songs, train_songs, test_songs, classes):
    """Predicted labels at the test points of the PST of the labels with the parameters chosen by its cross-validation."""
    calls = "calls_" if dataset == "marron1" else ""
    chosen = pd.read_csv(outputs_dir("next_phrase_labels", "performances") / f"{prefix(dataset)}next_phrase_{calls}pst.csv").iloc[0]
    sequences = {w: phrase_ngrams.phrase_sequence(songs[w]) for w in songs}
    tree = pst.fit([sequences[w] for w in train_songs], classes, chosen.p_min, chosen.r)
    scores = np.vstack([pst.predict(tree, *sequences[w][:2])[0] for w in test_songs])
    return classes[scores.argmax(axis=1)], float(chosen.accuracy)


def run(dataset, seeds):
    songs, train_songs, test_songs, classes = table_songs(dataset)
    table = points(songs, test_songs)
    true = table.next.to_numpy()
    rows, checks = [], []
    for kind in ("labels", "labels and durations", "syllables"):
        for seed, predicted in reservoir_predictions(dataset, songs, train_songs, test_songs, classes, kind, seeds).items():
            rows.append(table.assign(model=kind, seed=seed, predicted=predicted))
        accuracy = np.mean([np.mean(r.predicted.to_numpy() == true) for r in rows[-seeds:]])
        checks.append((kind, accuracy))
    for kind, function in (("n-gram", ngram_predictions), ("pst", pst_predictions)):
        predicted, reference = function(dataset, songs, train_songs, test_songs, classes)
        rows.append(table.assign(model=kind, seed=0, predicted=predicted))
        checks.append((kind, np.mean(predicted == true), reference))
    result = pd.concat(rows, ignore_index=True)
    path = outputs_dir("next_phrase_labels", "performances") / f"{prefix(dataset)}next_phrase_label_models_points.csv.gz"
    result.to_csv(path, index=False)
    print(dataset, *(f"{c[0]} {100 * c[1]:.2f}" + (f" (CSV {100 * c[2]:.2f})" if len(c) > 2 else "") for c in checks), sep="\n  ", flush=True)
    print("Saved to", path)
    return result


if __name__ == "__main__":
    nb_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else SEEDS
    for dataset in (CANARIES if sys.argv[1] == "all" else [sys.argv[1]]):
        run(dataset, nb_seeds)
