"""
Reference of the prediction of the next phrase (canopy.studies.next_phrase.audio.task): a probabilistic suffix tree
(PST, Ron, Singer and Tishby 1996, the model of the syntax of canary songs of Markowitz et al. 2013) on the true labels
of the previous phrases, scored at the test points with the metrics of the reservoirs
(canopy.studies.next_phrase.audio.task.metrics), next to the n-grams of canopy.studies.next_phrase.phrase_labels.ngrams.

The PST is a variable-order Markov model: unlike the adaptive n-gram, which backs off to shorter contexts only when a
context was not seen, it keeps a longer context only if it was seen often enough and changes the prediction.
  - fit: the tree grown from the empty context. A context s (the labels just before a position, oldest first, at most
    max_order labels, START at the beginning of the song) is a candidate if its share of the positions of the train
    songs is at least p_min. It enters the tree, with all its suffixes, if for a next label σ, P(σ|s) ≥ (1 + alpha)
    gamma_min and P(σ|s) / P(σ|suffix of s) ≥ r or ≤ 1 / r, its suffix being s without its oldest label. Each
    candidate shorter than max_order is extended by one older label.
  - predict: the distribution of the next label after the longest suffix of the history in the tree, smoothed:
    (1 - |classes| gamma_min) P(σ|s) + gamma_min.
p_min and r are chosen on the train songs, by the cross-validation of the studies (canopy.preprocessing.preprocessing.cv_folds,
N_FOLDS folds by song), as the pair of P_MINS × RATIOS with the best mean accuracy; then the tree is grown on all the
train songs and scored on the test songs.

Results: outputs/next_phrase/phrase_labels/performances/<prefix>next_phrase_[calls_]pst.csv (one row: the chosen
parameters, the size and depth of the tree, the metrics) and <prefix>next_phrase_[calls_]pst_selection.csv (the mean
validation accuracy of each pair). <prefix>: canopy.settings.DATASET_PREFIX, from CANOPY_DATASET.
Usage: [CANOPY_DATASET=llb3] [CANOPY_WITH_CALLS=1] python -m canopy.studies.next_phrase.phrase_labels.pst
"""
from collections import Counter

import numpy as np
import pandas as pd

from canopy.preprocessing.preprocessing import cv_folds
from canopy.settings import CALLS, DATASET_PREFIX, FOLD_SEED, N_FOLDS, outputs_dir
from canopy.studies.next_phrase.audio.task import load_task_dataset, metrics
from canopy.studies.next_phrase.phrase_labels.ngrams import phrase_sequence

MAX_ORDER = 10  # (the longest context, as the longest fixed order of the n-grams)
P_MINS = (0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)  # (the minimal share of the positions of a context, chosen by cross-validation)
RATIOS = (1.05, 1.2, 1.6, 2.0)  # (the minimal ratio r of P(σ|s) to P(σ|suffix of s), chosen by cross-validation)
ALPHA = 0.0
GAMMA_MIN = 0.001  # (the smoothing: every next label keeps at least this probability)


def fit(sequences, classes, p_min, r, max_order=MAX_ORDER, alpha=ALPHA, gamma_min=GAMMA_MIN):
    """PST of the (tokens, positions, labels) of the train songs (canopy.studies.next_phrase.phrase_labels.ngrams.
    phrase_sequence): {context in the tree: smoothed probabilities of the next labels (classes,)}, the empty context
    () included."""
    # counts of the next labels after every context of 0 to max_order tokens, without going before the start of a song
    counts = {}
    for tokens, positions, labels in sequences:
        for position, label in zip(positions, labels):
            for n in range(min(max_order, position + 1) + 1):
                counts.setdefault(tuple(tokens[position + 1 - n:position + 1]), Counter())[label] += 1
    total = sum(counts[()].values())
    index = {label: i for i, label in enumerate(classes)}
    probability = {}
    for s, counter in counts.items():
        probability[s] = np.zeros(len(classes))
        for label, count in counter.items():
            probability[s][index[label]] = count
        probability[s] /= probability[s].sum()
    alphabet = sorted({s[0] for s in counts if len(s) == 1}, key=str)
    tree = {()}
    candidates = [(token,) for token in alphabet if sum(counts[(token,)].values()) / total >= p_min]
    while candidates:
        s = candidates.pop()
        p, p_suffix = probability[s], probability[s[1:]]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = p / p_suffix
        if np.any((p >= (1 + alpha) * gamma_min) & ((ratio >= r) | (ratio <= 1 / r))):
            tree.update(s[k:] for k in range(len(s)))  # (s and its suffixes)
        if len(s) < max_order:
            candidates += [(token,) + s for token in alphabet
                           if (token,) + s in counts and sum(counts[(token,) + s].values()) / total >= p_min]
    return {s: (1 - len(classes) * gamma_min) * probability[s] + gamma_min for s in tree}


def predict(tree, tokens, positions):
    """Probabilities of the next labels (positions, classes) after the longest suffix of the history in the tree, and
    the length of this suffix. The tree holds the suffixes of its contexts: the first missing length ends the search."""
    scores, depths = [], []
    for position in positions:
        n = 0
        while n <= position and tuple(tokens[position - n:position + 1]) in tree:
            n += 1
        scores.append(tree[tuple(tokens[position + 1 - n:position + 1])])
        depths.append(n)
    return np.array(scores), np.array(depths)


if __name__ == "__main__":
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    sequences = {w: phrase_sequence(songs[w]) for w in songs}
    # choice of p_min and r by the cross-validation of the studies on the train songs
    selection = []
    for p_min in P_MINS:
        for r in RATIOS:
            accuracies = []
            for fit_index, val_index in cv_folds(train_songs, N_FOLDS, FOLD_SEED):
                tree = fit([sequences[train_songs[i]] for i in fit_index], classes, p_min, r)
                scores = np.vstack([predict(tree, *sequences[train_songs[i]][:2])[0] for i in val_index])
                true = np.concatenate([songs[train_songs[i]]["next"] for i in val_index])
                accuracies.append(np.mean(classes[scores.argmax(axis=1)] == true))
            selection.append(dict(p_min=p_min, r=r, validation_accuracy=np.mean(accuracies)))
    selection = pd.DataFrame(selection)
    best = selection.loc[selection.validation_accuracy.idxmax()]
    # the tree of the chosen parameters on all the train songs, scored on the test songs
    tree = fit([sequences[w] for w in train_songs], classes, best.p_min, best.r)
    scores, depths = zip(*(predict(tree, *sequences[w][:2]) for w in test_songs))
    scores, depths = np.vstack(scores), np.concatenate(depths)
    true = np.concatenate([songs[w]["next"] for w in test_songs])
    results = pd.DataFrame([dict(condition="pst", p_min=best.p_min, r=best.r, validation_accuracy=best.validation_accuracy,
                                 contexts=len(tree), max_depth=max(map(len, tree)), mean_depth=depths.mean(),
                                 **metrics(scores, true, classes))])
    pd.set_option("display.width", 200)
    print(selection.round(4).to_string(index=False))
    print(results.round(4).to_string(index=False))
    directory = outputs_dir("next_phrase_labels", "performances")
    directory.mkdir(parents=True, exist_ok=True)
    file_name = directory / f"{DATASET_PREFIX}next_phrase_{'calls_' * CALLS}pst.csv"
    results.to_csv(file_name, index=False)
    selection.to_csv(directory / f"{DATASET_PREFIX}next_phrase_{'calls_' * CALLS}pst_selection.csv", index=False)
    print("Saved to", file_name)
