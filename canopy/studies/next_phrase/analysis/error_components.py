"""
Is one of the principal components of the states of the reservoir of the next phrase correlated with the errors of the
readout? The trajectory of each component along the test songs is compared with an error vector.

The error vector e, one value per frame of each test song: 1 from the frame of a wrong prediction (the end of a phrase,
where the readout, trained on the train songs with the ridge of the final evaluation, predicts the next phrase) to the
frame before the start of the next phrase (one frame at least; the frame of the prediction alone after the last phrase
of the song, where END is expected), and 0 everywhere else: when the prediction is right and when there is none.
The signals compared with it: the trajectories of the test songs on the first COMPONENTS principal components of all
the states of all the songs (the space "all" of canopy.studies.next_phrase.analysis.phrase_states, the frames of the
first WARM_UP s of each song left out, of the components and of the correlations) and, as a reference, the margin of
the readout at each frame (its highest score minus the second one).

For each signal:
  - correlation: the Pearson correlation with e over all the frames of the test songs;
  - expected and p: the same correlation with the errors permuted between the predictions (PERMUTATIONS times, the
    intervals of the predictions kept): its mean, and the share of the permutations as far from this mean as the
    correlation observed. e is null outside the ends of the phrases, where the states differ from those of the middle
    of a phrase: a signal is then correlated with any vector placed there (expected); the permutation keeps this and
    tests the difference between the wrong and the right predictions;
  - p_within_phrase: the errors permuted between the predictions that end the same phrase type only. A component that
    tells which phrase was sung is correlated with e as soon as some phrases are predicted worse than the others; this
    permutation removes it. significant: p_within_phrase after Benjamini-Hochberg (FDR ALPHA) over the components;
  - d and auc: the signal averaged over the interval of each prediction, wrong against right: the difference of the
    means in pooled standard deviations, and the area under the ROC curve (0.5: no difference).
By phrase type ending at the prediction (MIN_EVENTS wrong and MIN_EVENTS right predictions at least): the auc of each
signal and the P value of the test of Mann-Whitney, corrected by Benjamini-Hochberg over the whole table.
And the errors decoded from several signals at once (logistic regression, GroupKFold by song, auc of the held-out
predictions): the margin alone, the COMPONENTS components, and the whole state at the frame of the prediction.

The reservoir is that of the best trial of the study of MODEL and SIZE, drawn with SEED, as phrase_states.

Results, in outputs/next_phrase/audio/analysis/, <prefix of the study><model>_<size>[_day_gain][_band_floor]_:
error_components.csv (one row per signal: signal, explained (share of the variance of all the states), correlation,
expected, p, p_within_phrase, significant, d, auc, and frames, the frames of the test songs of the correlations, the
same for every signal), error_components_by_phrase.csv (phrase, predictions, errors, signal, auc, p,
significant), error_decoding.csv (features, auc), error_events.csv (one row per prediction of the test songs: wave,
phrase that ends, next phrase, phrase predicted, length of its interval in frames, wrong) and error_example.csv (the
test song with the most wrong predictions, one row per frame: wave, time (s), error (the error vector), prediction (0:
none at this frame, 1: a right one, 2: a wrong one) and the signals all1 to all<COMPONENTS> and margin).
With --band-floor and --day-gain: the MFCC corrected as in phrase_states (the same reservoir, its readout trained on
these MFCC).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.error_components [model] [size] [--band-floor] [--day-gain]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

MODEL, SIZE = "random_ei", 500
SEED = 0
WARM_UP = 1.0  # (s, the start of each song left out of the principal components and of the correlations)
COMPONENTS = 20  # (principal components of all the states compared with the errors)
PERMUTATIONS = 2000
ALPHA = 0.05
MIN_EVENTS = 10  # (wrong and right predictions of a phrase type, at least, for its own comparison)
FOLDS = 5

if __name__ == "__main__":
    band_floor, day_gain = "--band-floor" in sys.argv, "--day-gain" in sys.argv
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = arguments[0] if len(arguments) > 0 else MODEL
    size = int(arguments[1]) if len(arguments) > 1 else SIZE
    songs, train_songs, test_songs, frame, classes = load_task_dataset(band_floor=band_floor, day_gain=day_gain)
    prefix = PREFIXES["next_phrase"]
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query(
        "condition == @model and network_size == @size")
    readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes,
                          float(evaluated.ridge.iloc[0]))
    Wout, bout = np.asarray(readout.Wout, dtype=np.float64), np.ravel(np.asarray(readout.bias)).astype(np.float64)

    # one run of the reservoir on all the songs: the principal components of all their states (number, sum and Gram
    # matrix of every frame after the first WARM_UP s), and the states of the test songs
    warm = int(round(WARM_UP / frame))
    count, total, gram, states_of = 0, 0.0, 0.0, {}
    for part, part_states in state_chunks(reservoirs, songs, train_songs + test_songs):
        for x, w in zip(part_states, part):
            x64 = np.asarray(x[warm:], dtype=np.float64)
            count, total, gram = count + len(x64), total + x64.sum(axis=0), gram + x64.T @ x64
            if w in test_songs:
                states_of[w] = np.asarray(x, dtype=np.float32)
    center = total / count
    values, vectors = np.linalg.eigh(gram / count - np.outer(center, center))
    V, explained = vectors[:, ::-1].T[:COMPONENTS], (np.maximum(values[::-1], 0) / np.maximum(values, 0).sum())[:COMPONENTS]
    names = [f"all{j + 1}" for j in range(COMPONENTS)] + ["margin"]

    # the signals of each test song (frames, COMPONENTS + 1) and its predictions (point k: the phrase k - 1 ends at the
    # frame points[k], the next one starts at starts[k + 1]): the interval of each one, whether it is wrong, the sum of
    # each signal over the interval and the state at the prediction; and the moments of the signals over all the frames
    frames, sums, squares, events, sums_of, states_at, example = 0, 0.0, 0.0, [], [], [], None
    for w in test_songs:
        s, x = songs[w], states_of[w].astype(np.float64)
        scores = x @ Wout + bout
        ordered = np.sort(scores, axis=1)
        signals = np.column_stack([(x - center) @ V.T, ordered[:, -1] - ordered[:, -2]])
        frames, sums, squares = frames + len(signals[warm:]), sums + signals[warm:].sum(axis=0), squares + (signals[warm:] ** 2).sum(axis=0)
        error, prediction = np.zeros(len(x), dtype=int), np.zeros(len(x), dtype=int)  # (the error vector of the song, and its predictions)
        for k in range(1, len(s["points"])):
            point = int(s["points"][k])
            if point < warm:
                continue
            stop = min(len(x), max(point + 1, int(s["starts"][k + 1]) if k + 1 < len(s["points"]) else point + 1))
            events.append(dict(wave=w, phrase=str(s["next"][k - 1]), next=str(s["next"][k]), predicted=str(classes[scores[point].argmax()]), length=stop - point))
            sums_of.append(signals[point:stop].sum(axis=0))
            states_at.append(x[point])
            error[point:stop] = events[-1]["predicted"] != events[-1]["next"]
            prediction[point] = 1 + (events[-1]["predicted"] != events[-1]["next"])
        if example is None or (prediction == 2).sum() > (example[3] == 2).sum():  # (the song with the most wrong predictions)
            example = (w, signals, error, prediction)
    events = pd.DataFrame(events)
    sums_of, states_at = np.array(sums_of), np.array(states_at)
    wrong, lengths = (events.predicted != events.next).to_numpy(), events.length.to_numpy()
    mean, deviation = sums / frames, np.sqrt(squares / frames - (sums / frames) ** 2)
    print(f"{len(test_songs)} test songs, {frames} frames, {len(events)} predictions, {wrong.sum()} wrong ({100 * wrong.mean():.1f} %), "
          f"{int(lengths[wrong].sum())} frames of error (median interval {np.median(lengths):.0f} frames)")

    # (the correlation of each signal with the error vector of the wrong predictions flagged in the rows of flags
    # (permutations, predictions): with n the frames of error and S the sum of the signal over them,
    # r = (S - n mean) / (frames deviation sqrt(n / frames (1 - n / frames))))
    def correlations(flags):
        n = (flags @ lengths)[:, None]
        return (flags @ sums_of - n * mean) / (frames * deviation * np.sqrt(n / frames * (1 - n / frames)))
    observed = correlations(wrong[None, :].astype(float))[0]
    generator = np.random.default_rng(SEED)
    everywhere = np.array([generator.permutation(wrong) for _ in range(PERMUTATIONS)], dtype=float)
    within = np.tile(wrong, (PERMUTATIONS, 1))
    for phrase in events.phrase.unique():  # (the errors permuted between the predictions that end the same phrase type)
        of_phrase = np.flatnonzero((events.phrase == phrase).to_numpy())
        for row in within:
            row[of_phrase] = generator.permutation(row[of_phrase])
    p_value = lambda null: (1 + (np.abs(null - null.mean(axis=0)) >= np.abs(observed - null.mean(axis=0))).sum(axis=0)) / (1 + PERMUTATIONS)
    null_everywhere = correlations(everywhere)
    p, p_within = p_value(null_everywhere), p_value(correlations(within.astype(float)))

    # (Benjamini-Hochberg: the largest k with p_(k) <= ALPHA k / m, and every P value up to p_(k))
    def discoveries(p_values):
        ranked = np.sort(p_values)
        passed = np.flatnonzero(ranked <= ALPHA * np.arange(1, len(ranked) + 1) / len(ranked))
        return p_values <= (ranked[passed[-1]] if len(passed) else -1)
    averages = sums_of / lengths[:, None]  # (each signal averaged over the interval of each prediction)
    pooled = np.sqrt(((wrong.sum() - 1) * averages[wrong].var(axis=0, ddof=1) + ((~wrong).sum() - 1) * averages[~wrong].var(axis=0, ddof=1)) / (len(wrong) - 2))
    components = pd.DataFrame(dict(signal=names, explained=list(explained) + [np.nan], correlation=observed, expected=null_everywhere.mean(axis=0), p=p, p_within_phrase=p_within,
                                   significant=list(discoveries(p_within[:COMPONENTS])) + [p_within[-1] <= ALPHA],
                                   d=(averages[wrong].mean(axis=0) - averages[~wrong].mean(axis=0)) / pooled,
                                   auc=[roc_auc_score(wrong, averages[:, j]) for j in range(len(names))], frames=frames))

    # by phrase type ending at the prediction
    rows = []
    for phrase, group in events.groupby("phrase"):
        index, flags = group.index.to_numpy(), wrong[group.index.to_numpy()]
        if min(flags.sum(), (~flags).sum()) < MIN_EVENTS:
            continue
        rows += [dict(phrase=phrase, predictions=len(index), errors=int(flags.sum()), signal=name, auc=roc_auc_score(flags, averages[index, j]),
                      p=mannwhitneyu(averages[index, j][flags], averages[index, j][~flags]).pvalue) for j, name in enumerate(names)]
    by_phrase = pd.DataFrame(rows)
    by_phrase["significant"] = discoveries(by_phrase.p.to_numpy())

    # the errors decoded from several signals at once, the folds made of whole songs
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for features, X in [("margin", averages[:, [-1]]), (f"{COMPONENTS} components", averages[:, :COMPONENTS]),
                            (f"{COMPONENTS} components + margin", averages), ("whole state at the prediction", states_at)]:
            decision = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced")), X, wrong,
                                         groups=events.wave.to_numpy(), cv=GroupKFold(FOLDS), method="decision_function")
            rows.append(dict(features=features, auc=roc_auc_score(wrong, decision)))
    decoding = pd.DataFrame(rows)

    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}{model}_{size}{'_day_gain' if day_gain else ''}{'_band_floor' if band_floor else ''}_"
    example = pd.DataFrame(dict(wave=example[0], time=np.arange(len(example[2])) * frame, error=example[2], prediction=example[3],
                                **{signal: example[1][:, j] for j, signal in enumerate(names)})).round(4)
    for table, suffix in [(components, "error_components"), (by_phrase, "error_components_by_phrase"), (decoding, "error_decoding"), (events.assign(wrong=wrong), "error_events"), (example, "error_example")]:
        table.to_csv(folder / f"{name}{suffix}.csv", index=False)
    print(components.round(4).to_string(index=False))
    print(decoding.round(3).to_string(index=False))
    print(by_phrase[by_phrase.significant].round(4).to_string(index=False))
