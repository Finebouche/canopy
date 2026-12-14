"""
Phrase boundaries of the canary songs: the target of each song (a Gaussian bump of BUMP_STD at each boundary), the
peaks of the output of the readout above a threshold, their scores (a predicted boundary within TOLERANCE of a true
one) and the evaluation of the readout on the test songs.

Readout: ridge regression of the target on the states of the reservoirs at every frame (centered statistics,
canopy.models.reservoirs.normal_equations), its coefficient and the peak threshold chosen by the cross-validation of
the studies (canopy.studies.phrase_boundaries.study.cross_validate).
"""
import numpy as np
from scipy.signal import find_peaks

from canopy.common import pretrain_phrases
from canopy.datasets.load import load_dataset
from canopy.models.reservoirs import build, normal_equations, readout_outputs, ridge_readout

BUMP_STD = 0.025  # s
TOLERANCE = 0.05  # s
MIN_PEAK_DISTANCE = 0.1  # s
THRESHOLDS = np.linspace(0.05, 0.95, 19)


def scores(outputs, songs, waves, threshold, frame):
    """
    Scores of the boundaries detected (peaks of the outputs above threshold) in the songs. Predicted and true times are
    matched one to one within TOLERANCE, closest pairs first: when the nearest predictions of the true times within
    TOLERANCE are all different, each of them gets its nearest prediction (computed with searchsorted); otherwise the
    pairs are sorted by distance (slower).
    """
    nb_predicted, matched, silence = 0, [], []
    for output, wave in zip(outputs, waves):
        peaks, _ = find_peaks(output, height=threshold, distance=max(1, round(MIN_PEAK_DISTANCE / frame)))
        predicted = np.sort(peaks * frame)
        true = np.array([t for t, _ in songs[wave]["boundaries"]], dtype=float)
        nb_predicted += len(predicted)
        song_matched = np.zeros(len(true), dtype=bool)
        if len(predicted) and len(true):
            index = np.searchsorted(predicted, true)
            left, right = np.clip(index - 1, 0, len(predicted) - 1), np.clip(index, 0, len(predicted) - 1)
            left_distance, right_distance = np.abs(true - predicted[left]), np.abs(true - predicted[right])
            nearest = np.where(left_distance <= right_distance, left, right)
            song_matched = np.minimum(left_distance, right_distance) <= TOLERANCE
            if len(np.unique(nearest[song_matched])) < song_matched.sum():
                pairs = sorted((abs(p - t), i, j) for i, p in enumerate(predicted) for j, t in enumerate(true)
                               if abs(p - t) <= TOLERANCE)
                used_predicted, song_matched = set(), np.zeros(len(true), dtype=bool)
                for _, i, j in pairs:
                    if i not in used_predicted and not song_matched[j]:
                        used_predicted.add(i)
                        song_matched[j] = True
        matched.append(song_matched)
        silence.append(np.array([s for _, s in songs[wave]["boundaries"]], dtype=bool))
    matched, silence = np.concatenate(matched), np.concatenate(silence)
    precision = matched.sum() / max(nb_predicted, 1)
    recall = matched.mean() if len(matched) else 0.0
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return dict(f1=f1, precision=precision, recall=recall,
                recall_silence=matched[silence].mean() if silence.any() else np.nan,
                recall_no_silence=matched[~silence].mean() if (~silence).any() else np.nan)


def load_task_dataset():
    """canopy.datasets.load.load_dataset, and the boundary target of each song: songs[wave]["target"]."""
    songs, train_songs, test_songs, frame = load_dataset()
    for song in songs.values():
        times = np.arange(len(song["mfcc"])) * frame  # librosa frames are centered
        song["target"] = np.zeros(len(times))
        for time, _ in song["boundaries"]:
            song["target"] = np.maximum(song["target"], np.exp(-0.5 * ((times - time) / BUMP_STD) ** 2))
    return songs, train_songs, test_songs, frame


def evaluate(model, params, size, ridge, threshold, songs, train_songs, test_songs, frame, seed):
    """Scores of the boundaries of the test songs: the reservoirs drawn with np.random.seed(seed), HAG learning on
    phrases of the train songs, the readout trained on all the train songs."""
    np.random.seed(seed)
    reservoirs = build(model, params, size, pretrain_phrases(songs, train_songs, frame))
    Wout = ridge_readout(normal_equations(reservoirs, songs, train_songs), ridge)
    test_outputs = readout_outputs(reservoirs, songs, test_songs, [Wout])
    return scores([test_outputs[w][:, 0] for w in test_songs], songs, test_songs, threshold, frame)
