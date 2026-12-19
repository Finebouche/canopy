"""
Quick tests of the information heard at the prediction points of the next phrase (no audio, no reservoir: a few seconds).
The input of a point must not hold any sound of the next phrase, and, for the reservoirs on the current phrase alone,
the first frame of a phrase must not hold any sound of the previous one.
Usage: python -m pytest tests/
"""
import numpy as np
import pytest

from canopy.preprocessing.preprocessing import SONGS_SAMPLING_RATE, canary_mfcc_config, frame_before, frame_from, prediction_times
from canopy.studies.next_phrase.analysis.annotations import CANARIES, songs as table_songs
from canopy.studies.next_phrase.audio.task import DELAY, point_frames

CONFIG = canary_mfcc_config(SONGS_SAMPLING_RATE)
FRAME = CONFIG["hop_length"] / SONGS_SAMPLING_RATE
OVERLAPPING = [(0.0, 1.0, "N"), (0.98, 2.0, "S"), (2.0, 2.5, "A"), (2.6, 3.0, "B")]  # (N overlaps S by 20 ms; A touches S)


def window(frame_index):
    """(start, end) in s of the window of a centred MFCC frame."""
    return frame_index * FRAME - DELAY, frame_index * FRAME + DELAY


def test_delay_is_half_a_window():
    assert DELAY == pytest.approx(CONFIG["win_length"] / 2 / SONGS_SAMPLING_RATE)


def test_clean_points_end_before_the_next_phrase():
    points, starts = point_frames(OVERLAPPING, FRAME, 10_000, clean=True)
    for k in range(1, len(OVERLAPPING)):
        assert window(points[k])[1] <= OVERLAPPING[k][0] + 1e-9  # (the window ends before the next phrase starts)
        assert window(points[k])[1] <= OVERLAPPING[k - 1][1] + 1e-9  # (and before the end of the phrase)


def test_annotated_points_reach_into_an_overlapping_phrase():
    """The protocol before 2026-12-19: the point of N, which overlaps S, hears the start of S."""
    points, _ = point_frames(OVERLAPPING, FRAME, 10_000, clean=False)
    assert window(points[1])[1] > OVERLAPPING[1][0]


def test_clean_starts_follow_the_previous_phrase():
    _, starts = point_frames(OVERLAPPING, FRAME, 10_000, clean=True)
    for k in range(2, len(OVERLAPPING) + 1):
        assert window(starts[k])[0] >= OVERLAPPING[k - 2][1] - 1e-9  # (the first window starts after the previous phrase)
        assert window(starts[k])[0] >= OVERLAPPING[k - 1][0] - 1e-9  # (and after the start of the phrase)


def test_horizon_moves_the_points_earlier():
    for horizon in (0.025, 0.1, 0.5):
        times, _ = prediction_times(OVERLAPPING, clean=True, horizon=horizon)
        reference, _ = prediction_times(OVERLAPPING, clean=True)
        assert times[0] == reference[0]  # (the point before the first phrase is not moved)
        assert np.allclose(times[1:], reference[1:] - horizon)


def test_frame_helpers_are_consistent():
    for t in np.linspace(0.05, 3, 97):
        assert window(frame_before(t, DELAY, FRAME))[1] <= t + 1e-9 < window(frame_before(t, DELAY, FRAME) + 1)[1]
        assert window(frame_from(t, DELAY, FRAME))[0] >= t - 1e-9 > window(frame_from(t, DELAY, FRAME) - 1)[0]


@pytest.mark.parametrize("canary", CANARIES)
def test_no_point_of_a_canary_hears_its_next_phrase(canary):
    """On every song of the ten canaries (their phrase tables), with their MFCC settings."""
    from canopy.datasets.load import DATASETS
    mfcc = DATASETS[canary].mfcc
    delay, frame = mfcc["win_length"] / 2 / mfcc["sr"], mfcc["hop_length"] / mfcc["sr"]
    songs, *_ = table_songs(canary)
    for song in songs.values():
        phrases = song["next_phrases"]
        times, starts = prediction_times(phrases, clean=True)
        ends = frame_before(times, delay, frame) * frame + delay
        firsts = frame_from(starts[1:], delay, frame) * frame - delay
        for k in range(len(phrases) - 1):
            assert ends[k + 1] <= phrases[k + 1][0] + 1e-9
            assert firsts[k + 1] >= phrases[k][1] - 1e-9
