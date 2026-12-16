"""
Shared parts of the studies that are not the loading of the datasets (canopy.datasets.load): the ridge coefficients
tried by the readouts (RIDGES), the folder of the outputs (OUTPUTS), the colors of the labels in the figures
(label_colors, phrase_colors) and the phrases used to pretrain the HAG reservoirs (pretrain_phrases).
"""
from pathlib import Path

import numpy as np

from canopy.datasets.load import annotations_of_songs
from canopy.preprocessing.preprocessing import build_phrase_sequences

RIDGES = 10.0 ** np.arange(-14, 3)
NB_PRETRAIN_PHRASES = 500
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"  # (one folder per study, canopy.settings.outputs_dir)


def label_colors(labels):
    """Color of each label, the same in all the figures: a distinct color for each one (in their order), those of
    tab20, Dark2 and three dark ones of tab20b, without their greys (kept for the silences and the unknown labels)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    greys = {"#7f7f7f", "#c7c7c7", "#666666"}
    palette = [c for c in map(to_hex, list(plt.cm.tab20.colors) + list(plt.cm.Dark2.colors)) if c not in greys]
    palette += [to_hex(plt.cm.tab20b.colors[k]) for k in (0, 4, 12)]  # (dark blue, olive, dark red)
    return {label: palette[k % len(palette)] for k, label in enumerate(labels)}


def phrase_colors():
    """Color of each phrase label of the canary songs (calls included) and of END (black) (label_colors)."""
    pairs = build_phrase_sequences(annotations_of_songs())
    return {**label_colors(sorted(set(pairs["current"]) | set(pairs["next"]))), "END": "#000000"}


def pretrain_phrases(songs, train_songs, frame):
    """MFCC of NB_PRETRAIN_PHRASES phrases of the train songs (HAG's pretraining instances), drawn with numpy's RNG."""
    phrases = [songs[w]["mfcc"][int(start / frame):int(end / frame) + 1]
               for w in train_songs for start, end, _ in songs[w]["phrases"]]
    phrases = [p for p in phrases if len(p) > 1]
    indices = np.random.choice(len(phrases), min(NB_PRETRAIN_PHRASES, len(phrases)), replace=False)
    return np.array(phrases, dtype=object)[indices]
