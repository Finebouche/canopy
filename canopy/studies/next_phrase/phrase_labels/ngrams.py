"""
References of the prediction of the next phrase (canopy.studies.next_phrase.audio.task): n-grams of the true labels of the
previous phrases, scored at the test points with the metrics of the reservoirs (canopy.studies.next_phrase.audio.task.metrics),
and the share of the points whose context was not seen in the train songs (unseen_context: the most frequent next label
then).

The n-gram, in three parts (also used by canopy.studies.next_phrase.syllable_labels.ngrams, on other inputs):
  - context: the context of order n at a position, the n last tokens up to it (START before the song);
  - fit: the training, the counts of the labels that follow each context in the train songs;
  - predict: the prediction, from the counts of the longest context seen (the back-off: shorter and shorter contexts,
    down to the empty context of order 0, the most frequent label).
Fixed order n (the context of order n, then order 0 if it was not seen) for each order of ORDERS, and adaptive (every
order from MAX_ADAPTIVE_ORDER down to 0).

Results: outputs/next_phrase/phrase_labels/performances/next_phrase_ngrams.csv (next_phrase_calls_ngrams.csv with
CANOPY_WITH_CALLS=1). With the argument "all", the n-grams are counted on all the songs and scored on these same songs
(no train and test songs): their accuracy when they know every song, the share of the next phrases that the n previous
labels determine in this dataset (results: ..._ngrams_all_songs.csv). With "all_test", they are counted on all the
songs and scored on the test songs only (results: ..._ngrams_all_songs_test.csv). These two also score the long orders
LONG_ORDERS.
Usage: python -m canopy.studies.next_phrase.phrase_labels.ngrams [all|all_test]
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd

from canopy.settings import CALLS, DATASET_PREFIX, outputs_dir
from canopy.studies.next_phrase.audio.task import START, load_task_dataset, metrics

ORDERS = range(0, 11)  # (the fixed orders scored)
LONG_ORDERS = (15, 20, 30, 50)  # (also scored when the n-grams are counted on all the songs)
MAX_ADAPTIVE_ORDER = 5  # (the longest context that the adaptive n-gram tries: the one chosen on the labels of the phrases by the HPO of canopy.studies.next_phrase.syllable_labels.ngrams)


def context(tokens, position, n):
    """Context of order n at a position: the n last tokens up to the position (included), START before the song."""
    start = position + 1 - n
    return tuple([START] * max(0, -start) + list(tokens[max(0, start):position + 1])) if n else ()


def fit(sequences, order, max_order=MAX_ADAPTIVE_ORDER):
    """Training of the n-gram of order (None: adaptive, with contexts of max_order tokens at most): {n: {context of
    order n: Counter of the labels that follow it}} for each order that it tries. sequences: the (tokens, positions,
    labels) of the train songs, the label of each position being the one that follows its context."""
    # orders of the contexts tried, longest first: the order then 0 (an unseen context), or for the adaptive n-gram
    # every order from max_order down to 0
    orders = list(range(max_order, -1, -1)) if order is None else sorted({order, 0}, reverse=True)
    counts = {n: {} for n in orders}
    for tokens, positions, labels in sequences:
        for position, label in zip(positions, labels):
            for n in counts:
                counts[n].setdefault(context(tokens, position, n), Counter())[label] += 1
    return counts


def predict(counts, tokens, positions, classes):
    """Prediction of the n-gram at the positions of a song: (scores (positions, classes), the counts of the labels
    after the longest context seen, and the order of this context, 0 when no longer context was seen)."""
    index = {label: i for i, label in enumerate(classes)}
    scores, orders = np.zeros((len(positions), len(classes))), np.zeros(len(positions), dtype=int)
    for i, position in enumerate(positions):
        # back-off: the longest order whose context was seen in the train songs (order 0, the empty context, always is)
        orders[i] = next(n for n in counts if context(tokens, position, n) in counts[n])
        for label, count in counts[orders[i]][context(tokens, position, orders[i])].items():
            scores[i, index[label]] = count
    return scores, orders


def phrase_sequence(song):
    """(tokens, positions, labels) of a song for the n-gram of the labels of the phrases: START then the label of each
    phrase, and at each position (START and each phrase) the next phrase."""
    return [START] + [label for _, _, label in song["next_phrases"]], np.arange(len(song["next"])), song["next"]


if __name__ == "__main__":
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    mode = sys.argv[1] if len(sys.argv) > 1 else ""  # ("all": counted and scored on all the songs; "all_test": counted on
    # all the songs, scored on the test songs)
    if mode not in ("", "all", "all_test"):
        raise ValueError(f"Unknown argument {mode!r}: all or all_test")
    train_songs, test_songs = (train_songs + test_songs, train_songs + test_songs) if mode == "all" else (
        (train_songs + test_songs, test_songs) if mode == "all_test" else (train_songs, test_songs))
    true = np.concatenate([songs[w]["next"] for w in test_songs])
    rows = []
    for order in [*ORDERS, *(LONG_ORDERS if mode else ()), None]:
        counts = fit([phrase_sequence(songs[w]) for w in train_songs], order)  # (training)
        scores, orders = zip(*(predict(counts, *phrase_sequence(songs[w])[:2], classes) for w in test_songs))
        scores, orders = np.vstack(scores), np.concatenate(orders)  # (prediction)
        rows.append(dict(condition="ngram_adaptive" if order is None else f"ngram_{order}", order=order,
                         unseen_context=float(np.mean(orders == 0)) if order != 0 else 0.0,
                         **metrics(scores / scores.sum(axis=1, keepdims=True), true, classes)))
    results = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(results.round(4).to_string(index=False))
    outputs_dir("next_phrase_labels", "performances").mkdir(parents=True, exist_ok=True)
    file_name = outputs_dir("next_phrase_labels", "performances") / f"{DATASET_PREFIX}next_phrase_{'calls_' * CALLS}ngrams{dict(all='_all_songs', all_test='_all_songs_test').get(mode, '')}.csv"
    results.to_csv(file_name, index=False)
    print("Saved to", file_name)
