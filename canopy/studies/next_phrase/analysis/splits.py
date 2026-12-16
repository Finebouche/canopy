"""
How much does the train/test split change the prediction of the next phrase of marron1? The recordings drift from day
to day (sound and syntax, canopy.studies.next_phrase.analysis.recording_days): with the songs drawn at random, each
test day is also in training; with whole days drawn at random, its neighboring days are, and the drift between them
can be interpolated; with the last days in test, only extrapolated. Three splits, about TEST_SPLIT of the songs in
test each:
  - "songs at random": the songs drawn at random (sklearn's GroupShuffleSplit by song, the former split of canopy);
  - "days at random": whole days drawn at random (canopy.preprocessing.preprocessing.split_canary_songs with by_day);
  - "last days": the latest days, as long as each one brings the test set closer to TEST_SPLIT of the songs;
the first two with the seeds SEEDS (the last one has a single draw). For each split, the reservoir MODEL of each size
of SIZES (the hyperparameters of the best trial of its study, optimized with the former split: the same for every
split) with its readout trained on the train songs (the ridge of its final evaluation), and the most frequent next
phrase after the last phrase heard (order 1) and the last two (order 2, order 1 when this pair was never heard) in the
train songs: the accuracy on all the prediction points of the test songs.

Results: outputs/next_phrase/audio/analysis/<prefix of the study>splits.csv (split, seed, test songs and days, predictor,
accuracy).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.splits
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from canopy.common import pretrain_phrases
from canopy.preprocessing.preprocessing import recording_day, split_canary_songs
from canopy.models.reservoirs import build
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

MODEL, SIZES, SEED = "random_ei", (500, 1000), 0
SEEDS = range(5)
TEST_SPLIT = 0.2

if __name__ == "__main__":
    songs, _, _, frame, classes = load_task_dataset()
    prefix = PREFIXES["next_phrase"]
    waves = sorted(songs)
    days = pd.Series({w: recording_day(w) for w in waves})
    counts = days.value_counts().sort_index()
    # the splits: [(split, seed, train songs, test songs)]
    splits = []
    for seed in SEEDS:
        train_index, test_index = next(GroupShuffleSplit(n_splits=1, test_size=TEST_SPLIT, random_state=seed).split(waves, groups=waves))
        splits.append(("songs at random", seed, [waves[i] for i in train_index], [waves[i] for i in test_index]))
        splits.append(("days at random", seed, *split_canary_songs(waves, TEST_SPLIT, seed, by_day=True)))
    test_days, n = [], 0
    for day in counts.index[::-1]:
        if n >= TEST_SPLIT * len(waves) or (test_days and abs(n + counts[day] - TEST_SPLIT * len(waves)) >= abs(n - TEST_SPLIT * len(waves))):
            break
        test_days.append(day)
        n += counts[day]
    splits.append(("last days", 0, sorted(days[~days.isin(test_days)].index), sorted(days[days.isin(test_days)].index)))

    # the phrases heard before each point (the last one, and the last two) and the next one, by song
    heard = {w: np.array(["START", *map(str, songs[w]["next"][:-1])], dtype=object) for w in waves}
    before = {w: np.array(["START", "START", *map(str, songs[w]["next"][:-2])], dtype=object) for w in waves}
    true = {w: np.array([str(label) for label in songs[w]["next"]], dtype=object) for w in waves}
    rows = []
    for name, seed, train, test in splits:
        order1, order2 = {}, {}
        for w in train:
            for a, b, c in zip(before[w], heard[w], true[w]):
                order1.setdefault(b, Counter())[c] += 1
                order2.setdefault((a, b), Counter())[c] += 1
        overall = Counter(c for w in train for c in true[w]).most_common(1)[0][0]
        guess1 = lambda b: order1[b].most_common(1)[0][0] if b in order1 else overall
        labels = np.concatenate([true[w] for w in test])
        common = dict(split=name, seed=seed, test_songs=len(test), test_days=len(set(days[test])), test_points=len(labels))
        rows.append(dict(common, predictor="order 1", accuracy=float(np.mean(np.concatenate([[guess1(b) for b in heard[w]] for w in test]) == labels))))
        rows.append(dict(common, predictor="order 2", accuracy=float(np.mean(np.concatenate(
            [[order2[(a, b)].most_common(1)[0][0] if (a, b) in order2 else guess1(b) for a, b in zip(before[w], heard[w])] for w in test]) == labels))))
    for size in SIZES:
        # (the reservoir and its states at the points of all the songs, once; the readout trained for each split)
        trial = best_trial("next_phrase", study_name("next_phrase", MODEL, size))
        evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query("condition == @MODEL and network_size == @size")
        np.random.seed(SEED)
        reservoirs = build(MODEL, trial.params, size, pretrain_phrases(songs, sorted(songs), frame))
        at_points = point_states(reservoirs, songs, waves)
        for name, seed, train, test in splits:
            readout = fit_readout(at_points, songs, train, classes, float(evaluated.ridge.iloc[0]))
            X = np.vstack([at_points[w] for w in test])
            guess = classes[(X @ np.asarray(readout.Wout) + np.ravel(np.asarray(readout.bias))).argmax(axis=1)]
            labels = np.concatenate([true[w] for w in test])
            rows.append(dict(split=name, seed=seed, test_songs=len(test), test_days=len(set(days[test])), test_points=len(labels),
                             predictor=f"{MODEL} {size}", accuracy=float(np.mean(guess.astype(str) == labels))))
            print(rows[-1], flush=True)
    results = pd.DataFrame(rows)
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    results.to_csv(folder / f"{prefix}splits.csv", index=False)
    print(results.groupby(["split", "predictor"]).accuracy.agg(["mean", "std", "count"]).mul([100, 100, 1]).round(2).to_string())
