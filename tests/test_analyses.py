"""
Quick tests of the analyses of the next phrase that run without audio (a few seconds): the phrase tables of the ten
canaries, the readouts of canopy.studies.next_phrase.analysis.anticipation, what the annotations tell before the end of a
phrase, and the paired bootstrap of the comparisons.
Usage: python -m pytest tests/
"""
import numpy as np
import pandas as pd
import pytest

from canopy.studies.next_phrase.analysis import anticipation, comparisons
from canopy.studies.next_phrase.analysis.annotations import CANARIES, END, START, points, songs as table_songs


@pytest.mark.parametrize("canary", CANARIES)
def test_phrase_tables_hold_every_song_with_its_split(canary):
    songs, train_songs, test_songs, classes = table_songs(canary)
    assert set(train_songs).isdisjoint(test_songs) and set(train_songs) | set(test_songs) == set(songs)
    assert 0.15 < len(test_songs) / len(songs) < 0.25
    assert classes[-1] == END
    for song in songs.values():
        assert len(song["next"]) == len(song["next_phrases"]) + 1 and song["next"][-1] == END
        assert all(start <= end + 1e-9 for start, end, _ in song["next_phrases"])


def test_points_of_a_song():
    songs, _, test_songs, _ = table_songs("marron1")
    table = points(songs, test_songs[:3])
    assert (table.groupby("wave").kind.first() == "start").all() and (table.groupby("wave").kind.last() == "end").all()
    assert (table[table.kind == "start"].current == START).all()


def test_ridge_by_normal_equations_matches_least_squares():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(300, 20)) + 3.0, np.eye(4)[rng.integers(4, size=300)]
    W, b = anticipation.ridge_fits(anticipation.scatter(X, Y), [1e-6])[1e-6]
    reference, *_ = np.linalg.lstsq(np.hstack([X, np.ones((300, 1))]), Y, rcond=None)
    assert np.allclose(W, reference[:-1], atol=1e-5) and np.allclose(b, reference[-1], atol=1e-4)


def test_annotations_do_not_hold_the_duration_before_the_end():
    """Before the end of the phrase, the annotations hold the time elapsed, not the duration of the whole phrase."""
    table = pd.DataFrame(dict(current=["A", "A"], previous=[START, START], before=[START, START], duration=[1.0, 2.0],
                              previous_duration=[np.nan, np.nan], silence=[np.nan, np.nan], index=[1, 1], song_time=[0.0, 0.0],
                              syllables=[4, 8]))
    vocabulary = (["A", START], [], [])
    early = anticipation.annotation_features(table, 0.5, vocabulary)
    whole = anticipation.annotation_features(table, 0.0, vocabulary, whole_phrase=True)
    assert whole.shape[1] > early.shape[1]
    elapsed = early[:, 6]  # (after the one-hot current, previous and before labels, two each: the log of the time elapsed)
    assert np.allclose(np.exp(elapsed) - 0.01, [0.5, 1.5])


def test_paired_bootstrap_of_the_songs():
    rng = np.random.default_rng(0)
    songs = np.repeat(np.arange(40), 5)
    a, b = np.ones(200), np.zeros(200)
    gain, (low, high) = comparisons.paired_bootstrap(a, b, songs, rng, n=200)
    assert gain == 1.0 and low == high == 1.0
    a = rng.random(200) < 0.6
    gain, (low, high) = comparisons.paired_bootstrap(a.astype(float), a.astype(float), songs, rng, n=200)
    assert gain == 0.0 and low == high == 0.0
