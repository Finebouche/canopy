"""
What does the sound of a phrase add to its annotation, where the canary chooses between several continuations? For each
branch point of a canary (CANOPY_DATASET: a phrase type followed by at least two phrase types, each MIN_TRAIN times in the
train songs and MIN_TEST times in the test songs, the other continuations left out), a logistic regression with balanced
classes (its C chosen by a 3-fold cross-validation by song on the train songs, the folds of the studies) predicts the
next phrase from the information available CUT s before the corrected end of the phrase
(canopy.preprocessing.preprocessing.prediction_times, no input of the next phrase), and is scored on the test songs with
the balanced accuracy (the mean recall of the continuations). The phrases shorter than CUT + MIN_HEARD s are left out.

Feature sets ("features"):
  - "annotations": the previous phrase (one-hot), the time since the start of the phrase at the cut, the silence before
    it and the index of the phrase in the song: what the annotation tells at the cut;
  - "annotations, whole phrase": the same with the duration of the whole phrase and its number of syllables instead of
    the time at the cut (known only at its end: a retrospective control, as in the exploratory test of the review);
  - acoustic families, each alone and added to "annotations": "last frames" (the LAST_FRAMES MFCC frames before the cut,
    the test of the review), "first frames" (the first LAST_FRAMES frames of the phrase), "mean spectrum" (mean MFCC of
    the phrase up to the cut), "intensity" (mean, slope and spread of the first MFCC, the level, along the phrase),
    "spectral change" (mean MFCC of the last third minus the first third of the phrase heard), "rhythm" (the number of
    syllables per second, the mean and spread of the intervals between syllable onsets and of the syllable durations, up
    to the cut: the annotated syllables of llb3, llb11 and llb16, those found in the audio for the other canaries, as
    canopy.studies.next_phrase.syllable_labels.segmentation, the threshold from the phrase up to the cut only);
  - "all acoustics": every acoustic family, and "annotations + all acoustics".
Gain: balanced accuracy of "annotations + <family>" minus "annotations", with its 95 % interval from BOOTSTRAPS paired
resamplings of the test songs (the occurrences of a song together). The same with the day of recording added to the
annotations ("annotations + day", one-hot): the transitions of every canary change from day to day, and so does the
sound of its recordings (the drift of the recordings, canopy.studies.next_phrase.analysis.recording_days), so that a
sound that only tells the day would predict the next phrase through the syntax of that day.

Acoustic subtypes: for each branch phrase type, a Gaussian mixture of 1 to MAX_SUBTYPES components (full covariance,
chosen by the BIC) on the first PCA_COMPONENTS principal components of the mean MFCC and log duration of its occurrences
in the train songs; the subtype of each test occurrence is the most likely component. With 2 subtypes or more, the
association of the subtype with the next phrase (Cramér's V on the test occurrences, its P value against PERMUTATIONS
permutations of the subtypes between the test songs, and between the test songs of the same day only), and with the
day of recording (Cramér's V, the same).

Results in outputs/next_phrase/audio/analysis/<prefix>branch_points.csv (one row per branch point and feature set:
canary, phrase, continuations, train and test occurrences, balanced accuracy, chance, C), ..._gains.csv (one row per
branch point and acoustic family: gain and its interval), ..._pooled.csv (the gains averaged over the branch points of
the canary, weighted by their test occurrences, with the interval of the paired bootstrap of the songs) and
..._subtypes.csv.
Usage: CANOPY_DATASET=llb3 python -m canopy.studies.next_phrase.analysis.branch_points  (CANOPY_WITH_CALLS=1 for marron1;
       with CANOPY_FLOOR_BAND_GAIN=1, marron1 on the MFCC corrected for the drift of its recordings: floor_gain_branch_points...)
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from canopy.datasets.load import annotations_of
from canopy.preprocessing.preprocessing import cv_folds, prediction_times, recording_day
from canopy.settings import DATASET_NAME, DATASET_PREFIX, FLOOR_BAND_GAIN, FOLD_SEED, N_FOLDS, outputs_dir
from canopy.studies.next_phrase.audio.task import DELAY, START, load_task_dataset
from canopy.studies.next_phrase.syllable_labels.task import COUNTS

CUT = 0.1  # (s before the corrected end of the phrase)
MIN_HEARD = 0.1  # (s of the phrase at least before the cut)
LAST_FRAMES = 8
MIN_TRAIN, MIN_TEST = 20, 5
CS = 10.0 ** np.arange(-3, 3)
BOOTSTRAPS = 2000
MAX_SUBTYPES, PCA_COMPONENTS, PERMUTATIONS = 4, 5, 999
FAMILIES = ("last frames", "first frames", "mean spectrum", "intensity", "spectral change", "rhythm")
SYLLABLE_ANNOTATIONS = ("llb3", "llb11", "llb16")  # (the canaries annotated syllable by syllable: their syllable times)
FOLDER = outputs_dir("next_phrase", "analysis")


def occurrences(songs, waves, frame, syllable_times):
    """One row per phrase of the songs waves that has a next phrase and CUT + MIN_HEARD s of corrected duration: its
    features (dict of arrays, see the docstring of the module) and its annotations."""
    rows = []
    for w in waves:
        phrases = songs[w]["next_phrases"]
        times, starts = prediction_times(phrases, clean=True)
        mfcc = songs[w]["mfcc"]
        for k in range(len(phrases) - 1):
            start, end = starts[k + 1], times[k + 1]
            cut = end - CUT
            if cut - start < MIN_HEARD:
                continue
            first = int(np.ceil((start + DELAY) / frame))
            last = int(np.floor((cut - DELAY) / frame))  # (the last frame whose window ends before the cut)
            if last - first + 1 < 2:
                continue
            heard = mfcc[first:last + 1]
            n = len(heard)
            level = heard[:, 0]
            onsets = [t for t in syllable_times.get((w, k), ()) if t[0] < cut]
            intervals = np.diff([a for a, _ in onsets]) if len(onsets) > 1 else np.array([np.nan])
            lengths = np.array([min(b, cut) - a for a, b in onsets]) if onsets else np.array([np.nan])
            rows.append(dict(
                wave=w, index=k, label=phrases[k][2], next=phrases[k + 1][2], previous=phrases[k - 1][2] if k else START,
                elapsed=cut - start, duration=end - start, silence=max(start - phrases[k - 1][1], 0) if k else np.nan, position=k,
                day=recording_day(w),
                last_frames=mfcc[max(last - LAST_FRAMES + 1, 0):last + 1].ravel() if last + 1 >= LAST_FRAMES else None,
                first_frames=heard[:LAST_FRAMES].ravel() if n >= LAST_FRAMES else None,
                mean_spectrum=heard.mean(axis=0),
                intensity=np.array([level.mean(), np.polyfit(np.arange(n), level, 1)[0], level.std()]),
                spectral_change=heard[-max(n // 3, 1):].mean(axis=0) - heard[:max(n // 3, 1)].mean(axis=0),
                rhythm_values=np.array([len(onsets) / (cut - start) if onsets else np.nan, np.nanmean(intervals), np.nanstd(intervals),
                                        np.nanmean(lengths), np.nanstd(lengths)]),
                syllables_total=np.nan))
    return pd.DataFrame(rows)


def annotation_block(table, labels, whole_phrase):
    """(occurrences, features) of the annotations of the occurrences (the previous phrase one-hot over labels)."""
    previous = (table.previous.to_numpy(dtype=object)[:, None] == np.asarray(labels, dtype=object)[None, :]).astype(float)
    timing = np.log(table.duration.to_numpy() if whole_phrase else table.elapsed.to_numpy())[:, None]
    columns = [previous, timing, np.log(table.silence.fillna(0).to_numpy() + 0.01)[:, None], np.log1p(table.position.to_numpy())[:, None]]
    if whole_phrase:
        columns.append(np.log1p(table.syllables_total.fillna(1).to_numpy())[:, None])
    return np.hstack(columns)


def family_block(table, family):
    """(occurrences, features) of an acoustic family, NaN rows where it is not defined."""
    column = {"last frames": "last_frames", "first frames": "first_frames", "mean spectrum": "mean_spectrum", "intensity": "intensity",
              "spectral change": "spectral_change", "rhythm": "rhythm_values"}[family]
    values = table[column].tolist()
    width = max(len(v) for v in values if v is not None)
    block = np.array([v if v is not None else np.full(width, np.nan) for v in values], dtype=float)
    keep = ~np.all(np.isnan(block), axis=0)  # (the rhythm of the canaries annotated by phrase: the rate only)
    return block[:, keep]


def fit_score(X_train, y_train, groups, train_songs, X_test, y_test):
    """(balanced accuracy on the test occurrences, predictions, C) of a balanced logistic regression, C chosen by the
    cross-validation by song on the train songs."""
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    folds = cv_folds(sorted(set(groups)), N_FOLDS, FOLD_SEED)
    songs = np.array(sorted(set(groups)))
    scores = []
    for C in CS:
        predicted = np.empty(len(y_train), dtype=object)
        for fit_index, val_index in folds:
            fit, val = np.isin(groups, songs[fit_index]), np.isin(groups, songs[val_index])
            if len(set(y_train[fit])) < 2:
                predicted[val] = y_train[fit][0]
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_train[fit], y_train[fit])
            predicted[val] = model.predict(X_train[val])
        scores.append(balanced_accuracy_score(y_train, predicted))
    C = float(CS[int(np.argmax(scores))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_train, y_train)
    predicted = model.predict(X_test)
    return balanced_accuracy_score(y_test, predicted), predicted, C


def bootstrap_gain(y, a, b, songs, rng, n=BOOTSTRAPS):
    """95 % interval of the balanced accuracy of the predictions a minus that of b, resampling the songs."""
    names = np.unique(songs)
    rows_of = [np.flatnonzero(songs == s) for s in names]
    gains = []
    for _ in range(n):
        rows = np.concatenate([rows_of[i] for i in rng.integers(len(names), size=len(names))])
        if len(set(y[rows])) < 2:
            continue
        gains.append(balanced_accuracy_score(y[rows], a[rows]) - balanced_accuracy_score(y[rows], b[rows]))
    return np.percentile(gains, [2.5, 97.5])


def cramer(x, y):
    """Cramér's V between two categorical arrays."""
    table = pd.crosstab(x, y).to_numpy().astype(float)
    if min(table.shape) < 2:
        return 0.0
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    chi2 = ((table - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / table.sum() / (min(table.shape) - 1)))


def permutation_p(x, y, songs, rng, n=PERMUTATIONS, strata=None):
    """P value of Cramér's V of x and y against permutations of x between the songs (blocks of equal size; with strata,
    the day of each occurrence: between the songs of the same day only)."""
    from canopy.studies.next_phrase.analysis.context_tests import permuted_codes
    codes = np.unique(x, return_inverse=True)[1]
    observed = cramer(codes, y)
    permuted = permuted_codes(codes, songs, rng, n, strata=strata)
    return (1 + sum(cramer(p, y) >= observed for p in permuted)) / (n + 1)


if __name__ == "__main__":
    songs, train_songs, test_songs, frame, _ = load_task_dataset()
    counts = pd.read_csv(COUNTS, dtype={"label": str})
    n_syllables = {(w, k): n for w, k, n in zip(counts.wave, counts.phrase, counts.n_syllables)}
    # (the onsets and offsets of the syllables of each phrase, for the canaries annotated syllable by syllable)
    syllable_times = {}
    if DATASET_NAME in SYLLABLE_ANNOTATIONS:
        annotations = annotations_of(DATASET_NAME)
        for w, rows in annotations.groupby("wave"):
            if w not in songs:
                continue
            rows = rows.sort_values("start")
            for k, (start, end, _) in enumerate(songs[w]["next_phrases"]):
                inside = rows[(rows.start >= start - 1e-6) & (rows.end <= end + 1e-6)]
                syllable_times[(w, k)] = list(zip(inside.start, inside.end))
    else:  # (the canaries annotated by phrase: the syllables found in the audio up to the cut, as their counts)
        import soundfile as sf
        from scipy.signal import resample_poly

        from canopy.datasets.load import recordings_of
        from canopy.studies.syllable_generation.syllables import SAMPLING_RATE, smoothed_power, syllable_bounds
        paths = recordings_of(DATASET_NAME)
        if not paths:  # (a checkout with the cache of the MFCC only, PlaFRIM: no rhythm for the canaries annotated by phrase)
            print(f"{DATASET_NAME}: no recording, the rhythm of the syllables left out", flush=True)
        for w in (train_songs + test_songs) if paths else []:
            audio, rate = sf.read(paths[w], dtype="float64", always_2d=True)
            power = smoothed_power(resample_poly(audio.mean(axis=1), SAMPLING_RATE // 100, rate // 100))
            times, starts = prediction_times(songs[w]["next_phrases"], clean=True)
            for k in range(len(songs[w]["next_phrases"]) - 1):
                first, last = max(int(starts[k + 1] * SAMPLING_RATE), 0), int((times[k + 1] - CUT) * SAMPLING_RATE)
                if last - first > 1:
                    onsets, offsets = syllable_bounds(power[first:last])
                    syllable_times[(w, k)] = [((first + a) / SAMPLING_RATE, (first + b) / SAMPLING_RATE) for a, b in zip(onsets, offsets)]
    tables = {name: occurrences(songs, waves, frame, syllable_times) for name, waves in (("train", train_songs), ("test", test_songs))}
    for table in tables.values():
        table["syllables_total"] = [n_syllables.get((w, k), np.nan) for w, k in zip(table.wave, table["index"])]
    labels = sorted(set(tables["train"].previous) | set(tables["test"].previous), key=str)
    rng = np.random.default_rng(0)
    results, gains, subtypes, pooled_parts = [], [], [], []
    for phrase, train in tables["train"].groupby("label"):
        test = tables["test"][tables["test"].label == phrase]
        frequent = [c for c, n in train.next.value_counts().items() if n >= MIN_TRAIN and (test.next == c).sum() >= MIN_TEST]
        if len(frequent) < 2:
            continue
        train, test = train[train.next.isin(frequent)], test[test.next.isin(frequent)]
        y_train, y_test = train.next.to_numpy(dtype=object), test.next.to_numpy(dtype=object)
        blocks = {}
        for whole in (False, True):
            blocks["annotations" + ", whole phrase" * whole] = (annotation_block(train, labels, whole), annotation_block(test, labels, whole))
        for family in FAMILIES:
            blocks[family] = (family_block(train, family), family_block(test, family))
        blocks["all acoustics"] = tuple(np.hstack([blocks[f][i] for f in FAMILIES]) for i in (0, 1))
        days = sorted(set(tables["train"].day))
        blocks["day"] = tuple((t.day.to_numpy(dtype=object)[:, None] == np.asarray(days, dtype=object)[None, :]).astype(float) for t in (train, test))
        sets = {name: [name] for name in blocks if name != "day"}
        sets.update({f"annotations + {family}": ["annotations", family] for family in (*FAMILIES, "all acoustics")})
        sets["annotations + day"] = ["annotations", "day"]
        sets.update({f"annotations + day + {family}": ["annotations", "day", family] for family in (*FAMILIES, "all acoustics")})
        predictions = {}
        for name, parts in sets.items():
            X_train, X_test = (np.hstack([blocks[p][i] for p in parts]) for i in (0, 1))
            if any(blocks[p][0].shape[1] == 0 for p in parts):  # (a family without any feature: the rhythm without syllables)
                continue
            usable_train, usable_test = ~np.isnan(X_train).any(axis=1), ~np.isnan(X_test).any(axis=1)
            if usable_train.sum() < MIN_TRAIN * 2 or len(set(y_train[usable_train])) < 2 or not usable_test.all():
                continue  # (a family missing on test occurrences: the occurrences would differ between the sets)
            score, predicted, C = fit_score(X_train[usable_train], y_train[usable_train], train.wave.to_numpy()[usable_train], train_songs,
                                            X_test, y_test)
            predictions[name] = predicted
            results.append(dict(canary=DATASET_NAME, phrase=phrase, continuations=" ".join(map(str, frequent)), features=name,
                                train=int(usable_train.sum()), test=len(y_test), balanced_accuracy=score, chance=1 / len(frequent), C=C))
        test_songs_of = test.wave.to_numpy()
        for reference in ("annotations", "annotations + day"):
            for family in (*FAMILIES, "all acoustics"):
                with_family = f"{reference} + {family}"
                if with_family not in predictions or reference not in predictions:
                    continue
                gain = balanced_accuracy_score(y_test, predictions[with_family]) - balanced_accuracy_score(y_test, predictions[reference])
                low, high = bootstrap_gain(y_test, predictions[with_family], predictions[reference], test_songs_of, rng)
                gains.append(dict(canary=DATASET_NAME, phrase=phrase, continuations=" ".join(map(str, frequent)), reference=reference,
                                  family=family, test=len(y_test), gain=gain, low=low, high=high))
                pooled_parts.append((reference, family, phrase, y_test, predictions[with_family], predictions[reference], test_songs_of))
        # acoustic subtypes of the phrase type
        features = np.column_stack([np.vstack(train.mean_spectrum), np.log(train.duration)])
        scaler = StandardScaler().fit(features)
        pca = PCA(min(PCA_COMPONENTS, features.shape[1])).fit(scaler.transform(features))
        reduced = pca.transform(scaler.transform(features))
        mixtures = [GaussianMixture(k, covariance_type="full", random_state=0, n_init=3).fit(reduced) for k in range(1, MAX_SUBTYPES + 1)]
        best = int(np.argmin([m.bic(reduced) for m in mixtures]))
        row = dict(canary=DATASET_NAME, phrase=phrase, continuations=" ".join(map(str, frequent)), subtypes=best + 1, train=len(train), test=len(test))
        if best > 0:
            test_features = np.column_stack([np.vstack(test.mean_spectrum), np.log(test.duration)])
            assigned = mixtures[best].predict(pca.transform(scaler.transform(test_features)))
            row.update(cramer_next=cramer(assigned, y_test), p_next=permutation_p(assigned, y_test, test_songs_of, rng),
                       p_next_within_day=permutation_p(assigned, y_test, test_songs_of, rng, strata=test.day.to_numpy()),
                       cramer_day=cramer(assigned, test.day.to_numpy()), p_day=permutation_p(assigned, test.day.to_numpy(), test_songs_of, rng),
                       subtype_sizes=" ".join(map(str, np.bincount(assigned, minlength=best + 1))))
        subtypes.append(row)
        print(phrase, frequent, {r["features"]: round(r["balanced_accuracy"], 3) for r in results if r["phrase"] == phrase}, flush=True)
    # the gains averaged over the branch points, weighted by their test occurrences, with the paired bootstrap of the songs
    pooled = []
    for reference, family in ((r, f) for r in ("annotations", "annotations + day") for f in (*FAMILIES, "all acoustics")):
        parts = [p[1:] for p in pooled_parts if p[0] == reference and p[1] == family]
        if not parts:
            continue
        weights = np.array([len(p[2]) for p in parts], dtype=float)
        observed = np.average([balanced_accuracy_score(p[2], p[3]) - balanced_accuracy_score(p[2], p[4]) for p in parts], weights=weights)
        all_songs = np.unique(np.concatenate([p[5] for p in parts]))
        draws = []
        for _ in range(BOOTSTRAPS // 4):
            chosen = rng.choice(all_songs, size=len(all_songs))
            multiplicity = pd.Series(chosen).value_counts()
            values, w = [], []
            for _, _, y, a, b, s in parts:
                rows = np.concatenate([np.repeat(np.flatnonzero(s == name), multiplicity.get(name, 0)) for name in np.unique(s)])
                if len(rows) and len(set(y[rows])) > 1:
                    values.append(balanced_accuracy_score(y[rows], a[rows]) - balanced_accuracy_score(y[rows], b[rows]))
                    w.append(len(rows))
            draws.append(np.average(values, weights=w))
        pooled.append(dict(canary=DATASET_NAME, reference=reference, family=family, branch_points=len(parts), test=int(weights.sum()), gain=observed,
                           low=np.percentile(draws, 2.5), high=np.percentile(draws, 97.5)))
    FOLDER.mkdir(parents=True, exist_ok=True)
    name = f"{DATASET_PREFIX}{'floor_gain_' * FLOOR_BAND_GAIN}branch_points"
    pd.set_option("display.width", 220)
    for table, suffix in ((pd.DataFrame(results), ""), (pd.DataFrame(gains), "_gains"), (pd.DataFrame(pooled), "_pooled"), (pd.DataFrame(subtypes), "_subtypes")):
        table.to_csv(FOLDER / f"{name}{suffix}.csv", index=False)
        print(table.round(3).to_string(index=False))
    print("Saved to", FOLDER / f"{name}.csv")
