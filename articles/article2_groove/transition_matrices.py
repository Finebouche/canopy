"""
Data of the transition matrices of the figure "The training and test songs of marron1 have the same syntax" of the
article (article.tex): for the train songs and the test songs of
marron1 (with calls), the probability of each next phrase knowing the current label, P(next | current), and their
difference (test - train). Rows: the start of the song, then the phrases and the call; columns: the next phrases, the
call and the end of the song, both sorted by their frequency as targets in the train songs.

Results: data/transitions_{train,test,difference}.dat (x: column, y: row, p: value), data/transitions_labels.tex
(the labels of the rows and of the columns, read by figures.py) and data/targets.dat (the share of each target among
the prediction points of the train songs and of the test songs, in %), in this folder.
Usage (from the root of the repository): CANOPY_WITH_CALLS=1 python articles/article2_groove/transition_matrices.py
"""
from pathlib import Path

import pandas as pd

from canopy.studies.next_phrase.phrase_labels.ngrams import phrase_sequence
from canopy.studies.next_phrase.syllable_labels.task import load_task_dataset

songs, train_songs, test_songs, classes = load_task_dataset()
# (split, current label, next label) at each prediction point: the start of the song and the end of each phrase
rows = [(split, str(tokens[position]).replace("START", "start"), str(label).replace("END", "end"))
        for split, split_songs in [("train", train_songs), ("test", test_songs)]
        for tokens, positions, labels in (phrase_sequence(songs[w]) for w in split_songs)
        for position, label in zip(positions, labels)]
data = pd.DataFrame(rows, columns=["split", "current", "next"])
columns = data[data.split == "train"]["next"].value_counts().index.tolist()  # (next labels, most frequent first)
row_labels = ["start"] + [label for label in columns if label != "end"]
probabilities = {}
for split, group in data.groupby("split"):
    # P(next | current): the counts of each transition, divided by the count of the current label
    counts = pd.crosstab(group.current, group["next"]).reindex(index=row_labels, columns=columns, fill_value=0)
    probabilities[split] = counts.div(counts.sum(axis=1), axis=0).fillna(0)
probabilities["difference"] = probabilities["test"] - probabilities["train"]

folder = Path(__file__).resolve().parent / "data"
folder.mkdir(exist_ok=True)
for name, matrix in probabilities.items():
    # one line per cell, row by row (pgfplots matrix plot*, mesh/cols = number of columns)
    lines = [f"{x} {y} {matrix.iat[y, x]:.4f}" for y in range(len(row_labels)) for x in range(len(columns))]
    (folder / f"transitions_{name}.dat").write_text("x y p\n" + "\n".join(lines) + "\n")
# the share of each target (next label) among the prediction points of the train songs and of the test songs, in %
shares = pd.crosstab(data["next"], data.split, normalize="columns").reindex(columns)[["train", "test"]] * 100
shares.rename_axis("label").reset_index().to_csv(folder / "targets.dat", sep=" ", index=False, float_format="%.2f")
(folder / "transitions_labels.tex").write_text(
    f"\\def\\transitionrows{{{','.join(row_labels)}}}\n\\def\\transitioncolumns{{{','.join(columns)}}}\n"
    f"\\def\\transitionnrows{{{len(row_labels)}}}\n\\def\\transitionncolumns{{{len(columns)}}}\n")
print(len(row_labels), "rows,", len(columns), "columns; test transitions per row:",
      data[data.split == "test"].current.value_counts().reindex(row_labels).to_dict())
