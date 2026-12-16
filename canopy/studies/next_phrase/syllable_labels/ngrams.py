"""
References of the reservoirs that read the labels (canopy.studies.next_phrase.syllable_labels and the labels of the phrases of
canopy.studies.next_phrase.phrase_labels): n-grams of the same inputs, scored at the same prediction points of the next phrase
(START and the last syllable of each phrase) with the accuracy, in the 3-fold cross-validation by song on the train
songs of the studies (out-of-fold accuracy, same folds) and on the test songs (counted on all the train songs). The
n-gram's hyperparameters are its order and, for the adaptive one, the length of its longest context: the
cross-validation chooses among the CONFIGURATIONS, as the studies choose the reservoirs.

The n-gram is that of canopy.studies.next_phrase.phrase_labels.ngrams (context, fit: the counts, predict: the back-off and the
scores): fixed order n (then order 0, the most frequent label, for an unseen context) for each order of ORDERS, and
adaptive (every order from m down to 0) for each longest context m of MAX_ORDERS. Only its inputs (sequence) and the
reading of its scores (accuracy) are those of this study:
  - "phrases": the labels of the phrases, one token per phrase; the n-gram counts the next phrase after the n last
    labels (canopy.studies.next_phrase.phrase_labels.ngrams, recounted here in the cross-validation);
  - "syllables": the labels of the syllables, one token per syllable; the n-gram counts the next syllable after the n
    last syllables, at all the steps, and is read at the prediction points as is (the most frequent next syllable);
  - "syllables_change": the same counts, read knowing that the phrase changes (the most frequent next syllable other
    than the current one, canopy.studies.next_phrase.syllable_labels.task.changed);
  - "syllables_phrases": the n last syllables, the next phrase counted at the prediction points only.
unseen_context: the share of the points whose context was not seen (order 0 then).

Results: outputs/next_phrase/syllable_labels/performances/next_syllable_calls_ngrams.csv (<dataset>_next_syllable_ngrams.csv
for another canary, CANOPY_DATASET, without calls; input, order: the fixed order or
"adaptive", max_order: the longest context of the adaptive n-gram, cv_accuracy, cv_unseen_context, test_accuracy,
test_unseen_context).
Usage: CANOPY_WITH_CALLS=1 python -m canopy.studies.next_phrase.syllable_labels.ngrams (or CANOPY_DATASET=llb3 python -m ...)
"""
import numpy as np
import pandas as pd

from canopy.preprocessing.preprocessing import cv_folds
from canopy.settings import CALLS, DATASET_PREFIX, FOLD_SEED, N_FOLDS, outputs_dir
from canopy.studies.next_phrase.phrase_labels.ngrams import fit, phrase_sequence, predict
from canopy.studies.next_phrase.syllable_labels.task import START, changed, load_task_dataset

ORDERS = [*range(1, 11), 15, 20, 30, 50]  # (the fixed orders tried)
MAX_ORDERS = [*range(2, 11), 15, 20, 30, 50]  # (the longest contexts of the adaptive n-grams tried)
CONFIGURATIONS = [(order, None) for order in ORDERS] + [(None, m) for m in MAX_ORDERS]  # ((order, max_order) of the HPO)
INPUTS = ("phrases", "syllables", "syllables_change", "syllables_phrases")


def sequence(song, kind):
    """((tokens, positions, labels) counted by the n-gram of the input kind, the positions of the prediction points of
    the next phrase) of a song."""
    if kind == "phrases":
        tokens, positions, labels = phrase_sequence(song)
        return (tokens, positions, labels), positions
    tokens = [START] + list(song["next_syllable"][:-1])  # (START, then each syllable)
    points = song["phrase_steps"]  # (START and the last syllable of each phrase)
    if kind == "syllables_phrases":  # (the next phrase, counted at the prediction points only)
        return (tokens, points, song["next"]), points
    return (tokens, np.arange(len(tokens)), song["next_syllable"]), points  # (the next syllable, at every step)


def accuracy(songs, fit_songs, eval_songs, kind, order, max_order, classes):
    """(correct predictions, points, points of unseen context) of the n-gram of order (None: adaptive, with contexts of
    max_order tokens at most) of the input kind, counted on fit_songs and read at the prediction points of eval_songs."""
    counts = fit([sequence(songs[w], kind)[0] for w in fit_songs], order, max_order)  # (training)
    correct = points = unseen = 0
    for w in eval_songs:
        (tokens, _, _), at = sequence(songs[w], kind)
        scores, orders = predict(counts, tokens, at, classes)  # (prediction)
        # (reading of the scores: the most frequent label, or knowing that the phrase changes)
        predicted = changed(scores, songs[w]["current"], classes) if kind == "syllables_change" else classes[scores.argmax(axis=1)]
        correct += int((predicted == songs[w]["next"]).sum())
        points += len(at)
        unseen += int((orders == 0).sum())
    return correct, points, unseen


if __name__ == "__main__":
    songs, train_songs, test_songs, classes = load_task_dataset()
    folds = list(cv_folds(train_songs, N_FOLDS, FOLD_SEED))
    rows = []
    for kind in INPUTS:
        for order, max_order in CONFIGURATIONS:
            cv = np.zeros(3, dtype=int)
            for fit_index, val_index in folds:
                cv += accuracy(songs, [train_songs[i] for i in fit_index], [train_songs[i] for i in val_index], kind, order, max_order, classes)
            correct, points, unseen = accuracy(songs, train_songs, test_songs, kind, order, max_order, classes)
            rows.append(dict(input=kind, order="adaptive" if order is None else order, max_order=max_order,
                             cv_accuracy=cv[0] / cv[1],
                             cv_unseen_context=cv[2] / cv[1], test_accuracy=correct / points,
                             test_unseen_context=unseen / points))
            print(rows[-1], flush=True)
    results = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(results.round(4).to_string(index=False))
    folder = outputs_dir("next_syllable", "performances")
    folder.mkdir(parents=True, exist_ok=True)
    file_name = folder / f"{DATASET_PREFIX}next_syllable_{'calls_' * CALLS}ngrams.csv"
    results.to_csv(file_name, index=False)
    print("Saved to", file_name)
