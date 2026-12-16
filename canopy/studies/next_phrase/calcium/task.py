"""
The next phrase from the calcium signals of the HVC neurons of Cohen et al. 2020: the data and the readout shared by the
models of this study, for one of the three imaged canaries (CANOPY_DATASET=cohen2020_1, 2 or 3;
canopy.datasets.convert_cohen2020: the df/f of each ROI and the annotations, no audio).

The ROIs are annotated day by day (a ROI of one day is not followed on the next one), so there is one model per day,
on the days with MIN_ROIS ROIs and MIN_POINTS prediction points at least (modelled_days). A prediction point is the end
of a phrase that the video covers; its target is the label of the next phrase, or END after the last phrase of the
recording. The phrases are those of the studies of the labels (canopy.datasets.load: the ignored labels removed, the
repeated labels merged). The models are evaluated by a cross-validation by recording in each day; those with
hyperparameters (the reservoirs of study.py) are optimized on one modelled day in two, the first, the third...
(TUNING), and evaluated on the others.

A reservoir reads the df/f of the ROIs of a day frame by frame, at 30 frames per second, standardized by ROI over the
frames of the day, each recording from a zero state; its state on the last frame of a phrase goes to the readout
(reservoir_predictions). The ROIs change every day, so the input matrix is drawn again for each day, with the same
hyperparameters.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from canopy.datasets.load import DATASETS, DATASETS_DIR, annotations_of
from canopy.models.reservoirs import build, states
from canopy.preprocessing.preprocessing import song_phrases
from canopy.settings import DATASET_NAME

MIN_ROIS, MIN_POINTS = 5, 200  # (ROIs and prediction points of a day for it to be modelled)
LAST = 0.3  # (seconds at the end of the phrase: the late mean of each ROI)
FOLDS, INNER_FOLDS = 5, 3  # (cross-validation by recording of a day; of its train recordings, for the ridge)
RIDGES = 10.0 ** np.arange(-3, 5)
START, END = "START", "END"
TUNING, EVALUATION = slice(0, None, 2), slice(1, None, 2)  # (of the modelled days: those of the studies, and of their evaluation)


def load_task_dataset():
    """(points, traces, every) of the canary CANOPY_DATASET. points: one row per prediction point of the imaged
    recordings, "day", "recording", "before" (the phrase before the one that ends, START for the first), "label" (the
    phrase that ends), "next" (the target), "pair" (before and label), and the frames of the phrase in the video:
    "first", "late" (LAST seconds before its end) and "stop" (its end, excluded). traces: {recording: df/f (frames,
    ROIs)}. every: the same labels for all the annotated recordings, imaged or not ("recording", "before", "label",
    "next", "pair")."""
    if DATASETS[DATASET_NAME].mfcc is not None or not DATASET_NAME.startswith("cohen2020"):
        raise ValueError(f"CANOPY_DATASET={DATASET_NAME}: one of the imaged canaries, cohen2020_1 to 3")
    settings, folder = DATASETS[DATASET_NAME], DATASETS_DIR / DATASET_NAME
    recordings = pd.read_csv(folder / "dff" / "_recordings.csv")
    by_song = dict(tuple(annotations_of(DATASET_NAME).groupby("wave")))
    points, traces = [], {}
    for row in recordings[recordings.imaged & recordings.annotated & (recordings.phrases > 0)].itertuples():
        phrases = song_phrases(by_song[f"{row.recording}.wav"], f"{row.recording}.wav", settings.ignored_labels, settings.merge_repeats)
        dff = pd.read_csv(folder / "dff" / f"{row.recording}.csv")
        times, traces[row.recording] = dff.time.to_numpy(), dff.drop(columns="time").to_numpy()
        labels = [label for _, _, label in phrases]
        for k, (start, end, label) in enumerate(phrases):
            first, late, stop = np.searchsorted(times, [start, max(end - LAST, start), end])
            if end <= times[-1] and stop > first and stop > late:
                points.append(dict(day=row.day, recording=row.recording, before=labels[k - 1] if k else START, label=label,
                                   next=labels[k + 1] if k + 1 < len(labels) else END, first=first, late=late, stop=stop))
    points = pd.DataFrame(points)
    points["pair"] = points.before + " " + points.label
    every = pd.DataFrame([dict(recording=wave.removesuffix(".wav"), before=before, label=label, next=following)
                          for wave, rows in by_song.items()
                          for labels in [[label for _, _, label in song_phrases(rows, wave, settings.ignored_labels, settings.merge_repeats)]]
                          for before, label, following in zip([START] + labels[:-1], labels, labels[1:] + [END])])
    every["pair"] = every.before + " " + every.label
    return points, traces, every


def modelled_days(points, traces):
    """The days modelled, in order: MIN_ROIS ROIs, MIN_POINTS prediction points and FOLDS recordings at least."""
    return [day for day, of_day in points.groupby("day")
            if traces[of_day.recording.iloc[0]].shape[1] >= MIN_ROIS and len(of_day) >= MIN_POINTS and of_day.recording.nunique() >= FOLDS]


def one_hot(values, classes):
    """(values, classes) indicator matrix of the values among the classes (a row of zeros for a value not among them)."""
    return (np.asarray(values)[:, None] == np.asarray(classes)[None, :]).astype(float)


def readout(train, targets, test, groups):
    """Scores (test points, classes) of a ridge regression of the one-hot targets on the inputs train (points, inputs),
    with an intercept; the ridge is the one of RIDGES with the best accuracy in a cross-validation by group (the
    recording of each train point). Solved through the eigendecomposition of the Gram matrix of the centred train
    inputs, once for all the ridges: the weights are a' V (L + ridge)^-1 V' y."""
    def fit(a, y):
        mean, offset = a.mean(axis=0), y.mean(axis=0)
        values, vectors = np.linalg.eigh((a - mean) @ (a - mean).T)
        return mean, offset, np.maximum(values, 0), vectors, vectors.T @ (y - offset), a - mean

    def scores(model, b, ridge):
        mean, offset, values, vectors, projected, centred = model
        return (b - mean) @ centred.T @ (vectors @ (projected / (values[:, None] + ridge))) + offset
    correct = np.zeros(len(RIDGES))
    for inner_train, inner_test in GroupKFold(INNER_FOLDS).split(train, groups=groups):
        model = fit(train[inner_train], targets[inner_train])
        for k, ridge in enumerate(RIDGES):
            correct[k] += (scores(model, train[inner_test], ridge).argmax(axis=1) == targets[inner_test].argmax(axis=1)).sum()
    return scores(fit(train, targets), test, RIDGES[correct.argmax()])


def cross_validated(of_day, x, with_labels):
    """Next phrase predicted at each point of a day (its rows of points, of_day), each one predicted once in a
    cross-validation by recording (FOLDS folds): the readout on the inputs x (points, inputs; no column: the labels
    alone), followed with_labels by the one-hot label of the phrase that ends and of the pair it forms with the phrase
    before, as seen in the train recordings (the "labels 2" of prediction.py)."""
    groups, classes = of_day.recording.to_numpy(), sorted(of_day.next.unique())
    y, predicted = one_hot(of_day.next, classes), np.empty(len(of_day), dtype=object)
    for train, test in GroupKFold(FOLDS).split(x, groups=groups):
        a = x
        if with_labels:
            a = np.hstack([x, one_hot(of_day.label, sorted(of_day.label.iloc[train].unique())), one_hot(of_day.pair, sorted(of_day.pair.iloc[train].unique()))])
        predicted[test] = np.asarray(classes)[readout(a[train], y[train], a[test], groups[train]).argmax(axis=1)]
    return predicted


def reservoir_predictions(model, params, size, points, traces, days, seed, with_labels):
    """{day: next phrase predicted at each of its points} by the reservoirs of the model, params and size, in the
    cross-validation of cross_validated; the matrices of the k-th day are drawn with np.random.seed(seed + k)."""
    predictions = {}
    for k, day in enumerate(days):
        np.random.seed(seed + k)
        of_day = points[points.day == day]
        waves = list(of_day.recording.unique())
        frames = np.vstack([traces[w] for w in waves])
        mean, std = frames.mean(axis=0), frames.std(axis=0) + 1e-12
        inputs = [(traces[w] - mean) / std for w in waves]
        reservoirs = build(model, params, size, inputs)
        runs = dict(zip(waves, states(reservoirs, inputs)))
        x = np.array([runs[row.recording][row.stop - 1] for row in of_day.itertuples()], dtype=np.float64)
        predictions[day] = cross_validated(of_day, x, with_labels)
    return predictions
