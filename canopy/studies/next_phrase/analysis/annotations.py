"""
The phrases of the songs of a canary without its audio, for the analyses of the annotations that must run on the ten
canaries (canopy.studies.next_phrase.analysis.boundaries, .predictions, .anticipation): the phrase tables of
canopy.studies.next_phrase.syllable_labels.segmentation (outputs/next_phrase/syllable_labels/analysis/<prefix>syllable_counts.csv,
tracked: one row per phrase, wave, phrase index, label, start, end, number of syllables), which hold the phrases of the
next phrase (canopy.preprocessing.preprocessing.song_phrases, with the calls for marron1) of every song of the canary.
The audio of markowitz1 to 6 is not public (shared by its authors) and that of the other canaries is not tracked: these
tables let the models of the labels, the n-grams, the PST and the checks of the boundaries run anywhere.

songs(dataset): {wave: dict(next_phrases [(start, end, label)], next (labels of the next phrase at each point, END
after the last), syllables (number of syllables of each phrase))}, with the train/test split of the studies
(canopy.preprocessing.preprocessing.split_canary_songs on the sorted songs, as canopy.datasets.load.load_dataset), and the
classes (the labels and END, in the order of canopy.studies.next_phrase.audio.task.prepare).
"""
import numpy as np
import pandas as pd

from canopy.preprocessing.preprocessing import split_canary_songs
from canopy.settings import outputs_dir

START, END = "START", "END"
CANARIES = ("marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7)))


def prefix(dataset):
    """Prefix of the results of a canary (canopy.settings.DATASET_PREFIX)."""
    return "" if dataset == "marron1" else f"{dataset}_"


def phrase_table(dataset):
    """The phrase table of a canary (one row per phrase, its labels as text)."""
    return pd.read_csv(outputs_dir("next_syllable", "analysis") / f"{prefix(dataset)}syllable_counts.csv", dtype={"label": str})


def songs(dataset):
    """(songs, train songs, test songs, classes) of a canary from its phrase table (see the docstring of the module)."""
    table = phrase_table(dataset).sort_values(["wave", "phrase"])
    result = {}
    for wave, rows in table.groupby("wave", sort=True):
        phrases = list(zip(rows.start.to_numpy(float), rows.end.to_numpy(float), rows.label.astype(str)))
        result[wave] = dict(next_phrases=phrases, next=np.array([label for _, _, label in phrases] + [END], dtype=object),
                            syllables=rows.n_syllables.to_numpy(int))
    train_songs, test_songs = split_canary_songs(sorted(result))
    classes = np.array(sorted({label for song in result.values() for label in song["next"]} - {END}) + [END], dtype=object)
    return result, train_songs, test_songs, classes


def points(songs_of, waves):
    """One row per prediction point of the songs waves: wave, index (0 before the first phrase, k after the phrase k - 1),
    current (the label of the phrase that ends there, START at the first point), previous (the label before it), next,
    kind ("start", "internal" or "end": the point before the first phrase, between two phrases, after the last one)."""
    rows = []
    for w in waves:
        labels = [START] + [label for _, _, label in songs_of[w]["next_phrases"]]
        for k, nxt in enumerate(songs_of[w]["next"]):
            rows.append(dict(wave=w, index=k, current=labels[k], previous=labels[k - 1] if k else "", next=nxt,
                             kind="start" if k == 0 else "end" if nxt == END else "internal"))
    return pd.DataFrame(rows)
