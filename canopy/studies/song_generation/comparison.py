"""
Comparison of the songs of the generator (canopy.studies.song_generation.generator) with marron1 (compare): number of
phrases per song, songs ended by END, and total variation distances of the distributions of the n-grams of the labels
(n = 1, 2, 3, with START before the first phrase and END after the last one) from those of the test songs, for the
generated songs, the train songs (the floor of the sampling noise) and the songs of a Markov chain of order 1 fitted on
the train songs (markov_songs: what the generator must beat on the 3-grams if it uses more than the last phrase);
novel_2grams: the part of the 2-grams of the songs that the train songs do not have.

Used by the generator, which writes its results: no output file, not run directly.
"""
from collections import Counter

import numpy as np
import pandas as pd

from canopy.studies.next_phrase.audio.task import END, START


def sequences_of(phrases):
    """[(labels of the phrases of the song, ended by END)] of the songs of a DataFrame of generate."""
    return [([label for label in song.label if label != END], bool((song.label == END).any()))
            for _, song in phrases.groupby("song", sort=True)]


def real_sequences(songs, waves):
    """[(labels of the phrases, True)] of the songs (songs[w]["next"]: the labels and END)."""
    return [(list(songs[w]["next"][:-1]), True) for w in waves]


def markov_songs(train, nb_songs, max_phrases, seed=0):
    """[(labels, ended)] of nb_songs songs of a Markov chain of order 1 (START, the labels, END) fitted on the
    sequences train."""
    rng = np.random.default_rng(seed)
    transitions = {}
    for labels, _ in train:
        padded = [START] + labels + [END]
        for a, b in zip(padded, padded[1:]):
            transitions.setdefault(a, Counter())[b] += 1
    result = []
    for _ in range(nb_songs):
        labels, current = [], START
        while len(labels) < max_phrases:
            nexts, counts = zip(*transitions[current].items())
            current = nexts[rng.choice(len(nexts), p=np.array(counts) / sum(counts))]
            if current == END:
                break
            labels.append(current)
        result.append((labels, current == END))
    return result


def ngrams(sequences, n):
    """Distribution (Counter normalized) of the n-grams of the labels of the songs, START before and END after (n = 1:
    the labels and END)."""
    counts = Counter()
    for labels, ended in sequences:
        padded = ([START] if n > 1 else []) + labels + ([END] if ended else [])
        counts.update(tuple(padded[i:i + n]) for i in range(len(padded) - n + 1))
    total = sum(counts.values())
    return {gram: c / total for gram, c in counts.items()}


def total_variation(p, q):
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def compare(generated, train, test, nb_songs, max_phrases, seed=0):
    """DataFrame of the statistics of the songs generated, train and of the Markov chain of order 1 (markov_songs),
    their n-grams compared with those of the test songs (total variation distances tv_1, tv_2, tv_3)."""
    sources = dict(generated=generated, train=train, markov_order1=markov_songs(train, nb_songs, max_phrases, seed),
                   test=test)
    seen = set(ngrams(train, 2))
    rows = []
    for name, sequences in sources.items():
        lengths = np.array([len(labels) for labels, _ in sequences])
        bigrams = Counter()
        for labels, ended in sequences:
            padded = [START] + labels + ([END] if ended else [])
            bigrams.update(zip(padded, padded[1:]))
        rows.append(dict(source=name, songs=len(sequences), phrases_mean=lengths.mean(), phrases_sd=lengths.std(),
                         ended=np.mean([ended for _, ended in sequences]),
                         novel_2grams=sum(c for g, c in bigrams.items() if g not in seen) / sum(bigrams.values()),
                         **{f"tv_{n}": total_variation(ngrams(sequences, n), ngrams(test, n)) for n in (1, 2, 3)}))
    return pd.DataFrame(rows)
