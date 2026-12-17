"""
Prediction of the next phrase of canary songs from their audio (canopy.studies.next_phrase.audio.task: the same songs,
inputs, prediction points and metrics), with another target of the readout: instead of the one-hot next label at the
prediction points only, a target at every frame of the song, a ramp towards each prediction.

Target of a song, (frames, classes), songs[w]["ramp"]:
  - for each prediction point whose next label is a phrase: the output of this phrase rises linearly along the phrase
    being sung, from 1 / n at its first frame to 1 at the frame of the prediction point (n frames), and is 0 after it,
    until the next phrase starts; before the first phrase, the ramp of the first phrase runs from the first frame of the
    song to its prediction point;
  - for END: one ramp along the whole song, from its first frame to the last prediction point (1 there), 0 after it;
  - every other output is 0.
The readout then learns, at every frame, how close the next prediction is and which phrase it will be.

Readout: ridge regression of this target on the states of the reservoirs at every frame of the train songs (centered
statistics, canopy.models.reservoirs.normal_equations), its coefficient chosen by the cross-validation of the studies
(canopy.studies.next_phrase.ramp.study.choose_ridge). It is scored as in the audio task, at the prediction points only,
with the same metrics (canopy.studies.next_phrase.audio.task.metrics). The score to read is "accuracy_no_end", the
accuracy of the phrase with the largest output at the points followed by a phrase: it compares with the same column of
the one-hot readout. The other columns take the largest output over all the classes, END included, and the ramp of END
is not built for that: it rises with the time since the start of the song, whose length the readout cannot know, so its
output at the last point of a song is the same as at the other points (medians 0.65 and 0.65 on marron1 with the
reservoir of the audio study), above the outputs of the phrases (median 0.35), and no threshold tells the end apart.
Not with CANOPY_RESET_EACH_PHRASE=1 (the reservoirs must run over the whole song), nor with the deltas of the MFCC
(CANOPY_DELTAS_ONLY, CANOPY_MFCC_AND_DELTAS): the input is the 13 MFCC.

With CANOPY_RAMP_END_ONLY=1 (canopy.settings.RAMP_END_ONLY), END alone has its ramp. The outputs of the phrases are those
of the audio task: a ridge regression of the one-hot next label on the states at the prediction points
(canopy.studies.next_phrase.audio.task.fit_readout, its own ridge coefficient "ridge"); the output of END is the ridge
regression of its ramp on the states at every frame (coefficient "ridge_end"). At a prediction point, the class
predicted is that of the largest of these outputs, and the score to read is then "accuracy", over all the points.

With CANOPY_RAMP_END_LAST_PHRASE=1 (canopy.settings.RAMP_END_LAST_PHRASE), the ramp of END rises along the last phrase of
the song only, from its first frame to the last prediction point, as the ramps of the phrases, and is 0 before. Its
output then compares with those of the phrases, and the score to read is "accuracy" for both readouts.
"""
import numpy as np

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, normal_equations, ridge_readout
from canopy.settings import DELTAS_ONLY, MFCC_AND_DELTAS, RAMP_END_LAST_PHRASE, RAMP_END_ONLY, RESET
from canopy.studies.next_phrase.audio.task import END, fit_readout, load_task_dataset as load_next_phrase, metrics, point_states


def load_task_dataset(end_last_phrase=RAMP_END_LAST_PHRASE):
    """(songs, train songs, test songs, frame, classes) of the audio task, with the ramp target of each song,
    songs[w]["ramp"] (frames, classes), see the docstring of the module, and its column of END alone,
    songs[w]["ramp_end"] (frames,). end_last_phrase: the ramp of END along the last phrase only (default: RAMP_END_LAST_PHRASE)."""
    if RESET:
        raise ValueError("The ramp targets need reservoirs that run over the whole song: not with CANOPY_RESET_EACH_PHRASE=1")
    if DELTAS_ONLY or MFCC_AND_DELTAS:
        raise ValueError("The study with ramp targets runs on the 13 MFCC: not with CANOPY_DELTAS_ONLY=1 nor CANOPY_MFCC_AND_DELTAS=1")
    songs, train_songs, test_songs, frame, classes = load_next_phrase()
    column = {label: c for c, label in enumerate(classes)}
    for song in songs.values():
        target = np.zeros((len(song["mfcc"]), len(classes)), dtype=np.float32)
        for k, (point, label) in enumerate(zip(song["points"], song["next"])):
            first = 0 if k == 0 else int(song["starts"][k])  # (the phrase that ends at the point; the start of the song before the first one)
            if (label != END or end_last_phrase) and 0 <= first <= point:
                target[first:point + 1, column[label]] = np.arange(1, point - first + 2) / (point - first + 1)
        last = int(song["points"][-1])
        if not end_last_phrase and last >= 0:
            target[:last + 1, column[END]] = np.arange(1, last + 2) / (last + 1)
        song["ramp"] = target
        song["ramp_end"] = np.ascontiguousarray(target[:, column[END]])
    return songs, train_songs, test_songs, frame, classes


def evaluate(model, params, size, ridges, songs, train_songs, test_songs, frame, classes, seed):
    """Metrics on the test songs: the reservoirs drawn with np.random.seed(seed), HAG learning on phrases of the train
    songs, the readout trained on the train songs and read at the prediction points of the test songs. ridges: the
    coefficients chosen by canopy.studies.next_phrase.ramp.study.choose_ridge, {"ridge": ...} for the ramps of all the
    classes, and with RAMP_END_ONLY {"ridge": ..., "ridge_end": ...} (the phrases at the points, the ramp of END)."""
    np.random.seed(seed)
    reservoirs = build(model, params, size, pretrain_phrases(songs, train_songs, frame))
    true = np.concatenate([songs[w]["next"] for w in test_songs])
    if RAMP_END_ONLY:
        states_of = point_states(reservoirs, songs, train_songs + test_songs)
        X = np.vstack([states_of[w] for w in test_songs])
        phrases = fit_readout(states_of, songs, train_songs, classes, ridges["ridge"]).run(X)[:, :-1]  # (END is the last class)
        Wend = ridge_readout(normal_equations(reservoirs, songs, train_songs, "ramp_end"), ridges["ridge_end"])
        return metrics(np.column_stack([phrases, X @ Wend[:-1] + Wend[-1]]), true, classes)
    Wout = ridge_readout(normal_equations(reservoirs, songs, train_songs, "ramp"), ridges["ridge"])
    states_of = point_states(reservoirs, songs, test_songs)
    return metrics(np.vstack([states_of[w] for w in test_songs]) @ Wout[:-1] + Wout[-1], true, classes)
