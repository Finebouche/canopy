"""
The states of a reservoir of the next phrase during a phrase type (by default N), compared between its two most
frequent next phrases (for N: A and S): from when on, and in which units, do the states differ according to the phrase
that follows?

All the occurrences of the phrase in all the songs, train and test (the classifiers below are cross-validated by song).
Two alignments: on the end of the phrase (the prediction point, from WINDOW_BEFORE_END s before it: the frames before
the phrase are those of the phrases before it), and on its start (from BEFORE_START s before it to AFTER_START s after,
the frames after the end of the phrase left out: they hear the next phrase). At every STEP frames:
  - separability: the balanced accuracy of a logistic regression of the next phrase (the two most frequent) on the
    state of the reservoir, against the same on the MFCC averaged over the last MFCC_FRAMES frames (what the sound
    gives at that moment), and, aligned on the start, on the MFCC averaged since the start of the phrase (what the
    whole phrase heard so far gives), GroupKFold by song;
  - trajectories (aligned on the end): the outputs of the readout (trained on the train songs, ridge of the final
    evaluation) for the two next phrases, and the projection of the state on the axis of a logistic regression of the
    next phrase on the states at the end of the phrase, mean and standard deviation by next phrase;
  - units (aligned on the end, by bins of BIN frames): the state of each unit standardized over all the frames of the
    windows, mean by next phrase.
And the balanced accuracy of scalar descriptions of the occurrence: its duration (log), its number of syllables, the
phrase before it, and the three together.

The reservoir is that of the best trial of the study of MODEL and SIZE (CANOPY_WITH_CALLS and CANOPY_LEAKY_RESERVOIRS as
for the studies), drawn with SEED.

Results, in outputs/next_phrase/audio/analysis/, <prefix of the study><model>_<size>_phrase_<phrase>_: occurrences.csv (one row
per occurrence: song, split, phrase before, next phrase, duration, syllables, silence before the next phrase,
prediction of the readout, projection at the end), separability.csv (alignment, time, features, balanced accuracy, occurrences), baselines.csv,
trajectories.csv (time, next phrase, readout outputs, projection), units.csv (unit, time, next phrase, mean), pca.csv
(the share of variance of the first ten principal components of the states during the phrase, and the balanced
accuracy of the next phrase on each one at the end), pca_paths.csv (each occurrence on the first PATH_COMPONENTS, from
BEFORE_START s before its start to its end, one frame in STEP counted from its last frame, which is always written) and readout_map.csv (the readout on the space of the first three components,
the others at their mean at the end of the phrase, where the readout predicts: for each class, the score
offset + pc1 * pc1_coefficient + ..., columns label, offset, pc1, pc2, pc3). The same on the principal components of all the states of all the songs (every frame, train and
test): the columns all1, all2, all3 of pca_paths.csv, explained_all of pca.csv, and offset_all, all1, all2, all3 of
readout_map.csv. The same on the principal components of the states at the end of the phrase (one per occurrence, where
the readout predicts): the columns end1, end2, end3 of pca_paths.csv, explained_end of pca.csv, and offset_end, end1,
end2, end3 of readout_map.csv. The same in the subspace of the readout: the principal components of the scores of the
readout on the states at the end of the phrase, brought back to the space of the states by their patterns (Haufe et
al. 2014), the columns wout1, wout2, wout3, explained_wout (share of the variance of the scores) and offset_wout. And the
demixed principal components (dPCA, Kobak et al. 2016) of the mean states of the next phrases over the last frames of
the phrase: dpca1 the first component of the time, dpca2 and dpca3 the first two of the next phrase (the columns
dpca1 to dpca3, explained_dpca, offset_dpca; absent with fewer than two next phrases heard DPCA_MIN times at least).
The frames of the first WARM_UP s of each song are left out of the three principal component analyses (the reservoir starts
from a null state and reaches its usual states after about 1 s: in llb16, whose songs start without calls, they took
one of the first three components of most phrases); they are projected all the same, and the column warm_up of
pca_paths.csv marks them.
With --denoised: the songs denoised (canopy.datasets.load.load_dataset with denoise=True), the same reservoir (optimized on
the songs as recorded) and its readout trained on the denoised train songs; the files end in _denoised_<name>.csv.
With --background-mean: the MFCC of each song minus the mean of its background (load_task_dataset with
background_mean=True: a gain and a fixed response of the microphone and the room removed), the same reservoir and its
readout trained on these MFCC; the files end in _background_mean_<name>.csv. With --band-floor: the MFCC with a fixed
floor of the dB of each mel band (canopy.datasets.load.load_dataset with band_floor=True), in the same way (_band_floor_).
With --day-gain, with --band-floor only: after the floor, the gain of the day of recording in each mel band taken from
the song (load_dataset with day_gain=True), in the same way (_day_gain_band_floor_).
phrase: one phrase type, several separated by commas, or "all" (those whose two most frequent next phrases follow them
MIN_NEXT times at least; several minutes per phrase).
With --pca-only: only the occurrences and the principal components (occurrences.csv, pca.csv, pca_paths.csv,
readout_map.csv), a few
seconds per phrase instead of minutes, for every phrase heard MIN_NEXT times at least and with all its next phrases
(not only the two most frequent ones).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.phrase_states [phrase] [model] [size] [--denoised] [--background-mean] [--day-gain] [--band-floor] [--pca-only]
"""
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.syllable_labels.task import COUNTS
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

PHRASE, MODEL, SIZE = "N", "random_ei", 500
SEED = 0
WINDOW_BEFORE_END, BEFORE_START, AFTER_START = 2.0, 0.5, 1.5  # (s)
STEP, BIN, MFCC_FRAMES = 2, 4, 8  # (frames)
WARM_UP = 1.0  # (s, the start of each song left out of the principal component analyses)
PATH_COMPONENTS = 6  # (the principal components of each occurrence in pca_paths.csv)
FOLDS = 5
MIN_NEXT = 20  # (occurrences of each of the two next phrases compared, at least, for a phrase to be studied)
DPCA_DIMENSIONS = 50  # (principal components of the states during the phrase in which the demixed components are searched)
DPCA_MIN = 10  # (occurrences of a next phrase, at least, for its mean to enter the demixed principal components)
DPCA_RIDGE = 1.0  # (ridge of the regressions of the demixed principal components, times the mean variance: on N, with the
# songs split in two halves, the share of the variance of the held-out states at the end that the next phrase explains on
# dpca2 and dpca3 is 0.30 with 1.0 against 0.02 with 1e-3, which fits the noise of the means)
BATCH_OCCURRENCES = 3000  # (occurrences compared whose windows are kept in memory together: the phrases run by batches)

if __name__ == "__main__":
    denoise, pca_only, background_mean = "--denoised" in sys.argv, "--pca-only" in sys.argv, "--background-mean" in sys.argv
    band_floor, day_gain = "--band-floor" in sys.argv, "--day-gain" in sys.argv
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    requested = arguments[0] if len(arguments) > 0 else PHRASE
    model = arguments[1] if len(arguments) > 1 else MODEL
    size = int(arguments[2]) if len(arguments) > 2 else SIZE
    songs, train_songs, test_songs, frame, classes = load_task_dataset(denoise=denoise, background_mean=background_mean, band_floor=band_floor, day_gain=day_gain)
    prefix = PREFIXES["next_phrase"]
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query(
        "condition == @model and network_size == @size")
    readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes,
                          float(evaluated.ridge.iloc[0]))
    Wout, bout = np.asarray(readout.Wout), np.ravel(np.asarray(readout.bias))
    counts = pd.read_csv(COUNTS).set_index(["wave", "phrase"])["n_syllables"]

    # the phrases studied: those whose two most frequent next phrases follow them MIN_NEXT times at least in all the
    # songs (point k: the phrase k - 1 ends there, starts[k] its first frame)
    waves = train_songs + test_songs
    successors = {}
    for w in waves:
        for k in range(1, len(songs[w]["points"])):
            if 0 <= songs[w]["starts"][k] <= songs[w]["points"][k]:
                successors.setdefault(str(songs[w]["next"][k - 1]), Counter())[str(songs[w]["next"][k])] += 1
    compared_of = {phrase: [g for g, _ in counter.most_common(2)] for phrase, counter in successors.items()
                   if len(counter) > 1 and counter.most_common(2)[1][1] >= MIN_NEXT}
    if pca_only:  # (all the phrases heard MIN_NEXT times at least, with all their next phrases, the most frequent first)
        compared_of = {phrase: [g for g, _ in counter.most_common()] for phrase, counter in successors.items()
                       if sum(counter.values()) >= MIN_NEXT}
    phrases = sorted(compared_of) if requested == "all" else requested.split(",")
    print(f"{len(phrases)} phrases: " + ", ".join(f"{p} ({', '.join(compared_of[p])})" for p in phrases), flush=True)
    # (batches of phrases with BATCH_OCCURRENCES occurrences compared at most: the reservoir runs again for each batch)
    batches = [[]]
    for phrase in phrases:
        if batches[-1] and sum(successors[p][g] for p in batches[-1] + [phrase] for g in compared_of[p]) > BATCH_OCCURRENCES:
            batches.append([])
        batches[-1].append(phrase)

    window, before, after, warm = (int(round(s / frame)) for s in (WINDOW_BEFORE_END, BEFORE_START, AFTER_START, WARM_UP))
    # (the principal components of all the states of all the songs: number, sum and Gram matrix of every frame, gathered
    # while the reservoir runs for the first batch)
    count_all, sum_all, gram_all = 0, 0.0, 0.0
    for b, batch in enumerate(batches):
        # the occurrences of the phrases of the batch and the states of the windows of those followed by one of the two
        # next phrases compared, from the first frame needed by the two alignments to the end of the phrase
        rows_of, windows_of = {phrase: [] for phrase in batch}, {phrase: [] for phrase in batch}
        for part, part_states in state_chunks(reservoirs, songs, waves):
            for x, w in zip(part_states, part):
                if b == 0:
                    x64 = np.asarray(x[warm:], dtype=np.float64)
                    count_all, sum_all, gram_all = count_all + len(x64), sum_all + x64.sum(axis=0), gram_all + x64.T @ x64
                s = songs[w]
                for k in range(1, len(s["points"])):
                    phrase, start, end = str(s["next"][k - 1]), int(s["starts"][k]), int(s["points"][k])
                    if phrase not in rows_of or not 0 <= start <= end:
                        continue
                    first = max(0, min(start - before, end - window + 1))
                    followed = str(s["next"][k]) in compared_of[phrase]
                    windows_of[phrase].append((np.asarray(x[first:end + 1], dtype=np.float32), w, first, start, end) if followed else None)
                    rows_of[phrase].append(dict(wave=w, k=k, test=w in test_songs, before=(["START", *map(str, s["next"])])[k - 1],
                                                next=str(s["next"][k]), duration=(end - start + 1) * frame, syllables=counts.get((w, k - 1), np.nan),
                                                # (s, from the end of the phrase to the start of the next one in the annotations)
                                                gap=s["next_phrases"][k][0] - s["next_phrases"][k - 1][1] if k < len(s["next_phrases"]) else np.nan,
                                                predicted=str(classes[(x[end] @ Wout + bout).argmax()])))
        if b == 0:
            center_all = sum_all / count_all
            values_all, vectors_all = np.linalg.eigh(gram_all / count_all - np.outer(center_all, center_all))
            V_all, explained_all = vectors_all[:, ::-1].T, np.maximum(values_all[::-1], 0) / np.maximum(values_all, 0).sum()
        for phrase in batch:
            rows, windows = rows_of[phrase], windows_of[phrase]
            occurrences = pd.DataFrame(rows)
            groups = compared_of[phrase]
            print(f"{phrase}: {len(occurrences)} occurrences, next phrases {occurrences.next.value_counts().to_dict()}; compared: {groups}")
            kept = occurrences.next.isin(groups).to_numpy()
            labels, songs_of = occurrences.next.to_numpy()[kept], occurrences.wave.to_numpy()[kept]
            chosen = [windows[i] for i in np.nonzero(kept)[0]]
            classifier = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
            balanced = lambda truth, guess: float(np.mean([np.mean(guess[truth == g] == g) for g in groups if (truth == g).any()]))

            # (at frame offset j of each window, aligned on the end (j <= 0) or on the start: the state, the MFCC averaged over
            # the last MFCC_FRAMES frames, or the MFCC averaged since the start of the phrase; None outside the window)
            def aligned(j, on_end, features="state"):
                result = []
                for x, w, first, start, end in chosen:
                    f = end + j if on_end else start + j
                    if f < first or f > end or (features == "MFCC since start" and f < start):
                        result.append(None)
                    elif features == "state":
                        result.append(x[f - first])
                    else:
                        mfcc = songs[w]["mfcc"]
                        result.append(mfcc[start if features == "MFCC since start" else max(0, f - MFCC_FRAMES + 1):f + 1].mean(axis=0))
                return result

            # (the axis of the two next phrases at the end of the phrase: a logistic regression on the states there; not
            # with more than two next phrases, --pca-only)
            ends = np.vstack(aligned(0, True))
            if len(groups) == 2:
                axis_model = classifier().fit(ends, labels)
                scaler, logistic = axis_model.named_steps["standardscaler"], axis_model.named_steps["logisticregression"]
                project = lambda X: (scaler.transform(X) @ logistic.coef_[0] + logistic.intercept_[0])  # (positive: groups sorted, the second)
                occurrences.loc[kept, "projection_end"] = project(ends)

            if not pca_only:
                # ---- separability against time
                rows = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for alignment, offsets in [("end", range(-window + 1, 1, STEP)), ("start", range(-before, after + 1, STEP))]:
                        for j in offsets:
                            for features in ["state", "MFCC"] + (["MFCC since start"] if alignment == "start" and j >= 0 else []):
                                values = aligned(j, alignment == "end", features)
                                valid = np.array([v is not None for v in values])
                                if valid.sum() < 20 or len(set(labels[valid])) < 2 or min((labels[valid] == g).sum() for g in groups) < FOLDS:
                                    continue
                                X = np.vstack([v for v in values if v is not None])
                                guess = cross_val_predict(classifier(), X, labels[valid], groups=songs_of[valid], cv=GroupKFold(FOLDS))
                                rows.append(dict(alignment=alignment, time=j * frame, features=features, accuracy=balanced(labels[valid], guess),
                                                 occurrences=int(valid.sum())))
                separability = pd.DataFrame(rows)

                # ---- scalar descriptions of the occurrence
                described = occurrences[kept].reset_index(drop=True)
                rows = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for name, columns in [("duration", ["duration"]), ("syllables", ["syllables"]), ("phrase before", ["before"]),
                                          ("the three", ["duration", "syllables", "before"])]:
                        numeric = [c for c in columns if c != "before"]
                        X = np.hstack([np.log(described[numeric].fillna(described[numeric].median()).to_numpy())] +
                                      ([OneHotEncoder(handle_unknown="ignore").fit_transform(described[["before"]]).toarray()] if "before" in columns else []))
                        guess = cross_val_predict(classifier(), X, labels, groups=songs_of, cv=GroupKFold(FOLDS))
                        rows.append(dict(features=name, accuracy=balanced(labels, guess)))
                baselines = pd.DataFrame(rows)

                # ---- trajectories aligned on the end: readout outputs and projection on the axis of the next phrase
                rows = []
                for j in range(-window + 1, 1, STEP):
                    values = aligned(j, True)
                    for g in groups:
                        X = np.vstack([v for v, label in zip(values, labels) if v is not None and label == g] or [np.full(ends.shape[1], np.nan)])
                        outputs = X @ Wout + bout
                        p = project(X) if np.isfinite(X).all() else np.full(len(X), np.nan)
                        rows.append(dict(time=j * frame, next=g, n=len(X), **{f"readout_{c}": float(outputs[:, list(classes).index(c)].mean()) for c in groups},
                                         projection=float(np.mean(p)), projection_sd=float(np.std(p))))
                trajectories = pd.DataFrame(rows)

                # ---- the units aligned on the end, standardized over all the frames of the windows, by bins of BIN frames
                every = np.vstack([x for x, *_ in chosen])
                mean, deviation = every.mean(axis=0), every.std(axis=0) + 1e-12
                rows = []
                for j in range(-window + 1, 1, BIN):
                    values = [aligned(i, True) for i in range(j, min(j + BIN, 1))]
                    for g in groups:
                        X = [v for frame_values in values for v, label in zip(frame_values, labels) if v is not None and label == g]
                        if X:
                            z = (np.mean(X, axis=0) - mean) / deviation
                            rows += [dict(unit=u, time=(j + (min(j + BIN, 1) - j - 1) / 2) * frame, next=g, mean=round(float(v), 4)) for u, v in enumerate(z)]
                units = pd.DataFrame(rows)

            # ---- the principal components of the states during the phrase (all the frames from its start to its end, the two
            # next phrases compared, after the first WARM_UP s of the song), and each occurrence from BEFORE_START s before its start to its end on the first PATH_COMPONENTS
            during = np.vstack([x[max(start, warm) - first:] for x, w, first, start, end in chosen]).astype(np.float64)
            center = during.mean(axis=0)
            _, singular, V = np.linalg.svd(during - center, full_matrices=False)
            explained = singular ** 2 / (singular ** 2).sum()
            # (the same on the states at the end of the phrase, one per occurrence)
            settled_ends = ends[[end >= warm for x, w, first, start, end in chosen]].astype(np.float64)
            center_end = settled_ends.mean(axis=0)
            _, singular_end, V_end = np.linalg.svd(settled_ends - center_end, full_matrices=False)
            explained_end = singular_end ** 2 / (singular_end ** 2).sum()
            # (the subspace of the readout: the principal components of the scores (x - centre) @ Wout of the states at the end
            # of the phrase, u_k with variance l_k; the coordinate of a state on component k, z_k = (x - centre) @ Wout u_k,
            # and its direction in the space of the states, the pattern a_k = C Wout u_k / l_k (Haufe et al. 2014, C the
            # covariance of these states), so that the scores of centre + sum z_k a_k are those of the components,
            # a_k @ Wout = u_k; their share of the variance of the scores. Not the principal components of the states in
            # the span of the columns of Wout: the ridge puts the weights on the directions of small variance, and this
            # span holds 0.1 % of the variance of the states at the end of N)
            scores_end = (settled_ends - center_end) @ Wout
            _, singular_wout, U_wout = np.linalg.svd(scores_end, full_matrices=False)
            decoder_wout = (Wout @ U_wout[:3].T).T
            pattern_wout = ((settled_ends - center_end).T @ (scores_end @ U_wout[:3].T) / (singular_wout[:3] ** 2)).T
            explained_wout = singular_wout ** 2 / (singular_wout ** 2).sum()
            # (the demixed principal components, Kobak et al. 2016, aligned on the end: the mean state of each next phrase
            # with DPCA_MIN occurrences at least over the last frames of the phrase (its median duration, WINDOW_BEFORE_END
            # s at most, the occurrences reaching the first WARM_UP s of the song left out), in the space of the first
            # DPCA_DIMENSIONS principal components of the states during the phrase; two marginalizations, the time (the
            # mean over the next phrases, minus the grand mean) and the next phrase (the rest, its interaction with the
            # time included); for each one, a reduced-rank ridge regression of the marginalization on the means gives a
            # decoder (the components of a state) and an encoder (the state of given components); dpca1 is the first
            # component of the time, dpca2 and dpca3 the first two of the next phrase; their share of the variance of the
            # means: 1 - |X - f d X|^2 / |X|^2; none with fewer than two such next phrases)
            length = int(min(window, np.median([end - start + 1 for x, w, first, start, end in chosen])))
            settled = np.array([end - length + 1 >= warm for x, w, first, start, end in chosen])
            demixed = [g for g in groups if (settled & (labels == g)).sum() >= DPCA_MIN]
            if len(demixed) >= 2:
                Vk = V[:DPCA_DIMENSIONS]
                means = np.stack([np.mean([(x[end - length + 1 - first:end + 1 - first] - center) @ Vk.T
                                           for (x, w, first, start, end), ok, label in zip(chosen, settled, labels) if ok and label == g], axis=0)
                                  for g in demixed])  # (next phrase, time, component)
                grand = means.mean(axis=(0, 1))
                X = (means - grand).reshape(-1, len(Vk)).T
                X_time = np.broadcast_to(means.mean(axis=0, keepdims=True) - grand, means.shape).reshape(-1, len(Vk)).T
                inverse = np.linalg.inv(X @ X.T + DPCA_RIDGE * np.trace(X @ X.T) / len(Vk) * np.eye(len(Vk)))
                encoders, decoders = [], []
                for X_part, q in [(X_time, 1), (X - X_time, 2)]:
                    B = X_part @ X.T @ inverse
                    U = np.linalg.svd(B @ X, full_matrices=False)[0][:, :q]
                    encoders.append(U)
                    decoders.append(U.T @ B)
                encoder, decoder = np.hstack(encoders), np.vstack(decoders)
                explained_dpca = np.array([1 - ((X - encoder[:, [k]] @ decoder[[k]] @ X) ** 2).sum() / (X ** 2).sum() for k in range(3)])
                encoder_dpca, decoder_dpca, center_dpca = Vk.T @ encoder, decoder @ Vk, center + grand @ Vk
            rows = []
            for i, (x, w, first, start, end) in enumerate(chosen):
                # (one frame in STEP, counted from the end of the phrase: its last frame, where the readout predicts, is always written)
                for f in reversed(range(end, max(first, start - before) - 1, -STEP)):
                    pc, pc_all, pc_end = ((x[f - first] - center) @ V[:PATH_COMPONENTS].T, (x[f - first] - center_all) @ V_all[:3].T,
                                          (x[f - first] - center_end) @ V_end[:3].T)
                    pc_wout = decoder_wout @ (x[f - first] - center_end)
                    pc_dpca = decoder_dpca @ (x[f - first] - center_dpca) if len(demixed) >= 2 else None
                    rows.append(dict(occurrence=i, wave=w, next=labels[i], time=(f - start) * frame, to_end=(f - end) * frame,
                                     relative=(f - start) / max(end - start, 1), warm_up=f < warm, **{f"pc{k + 1}": pc[k] for k in range(PATH_COMPONENTS)},
                                     **{f"all{k + 1}": pc_all[k] for k in range(3)}, **{f"end{k + 1}": pc_end[k] for k in range(3)},
                                     **{f"wout{k + 1}": pc_wout[k] for k in range(3)}, **({f"dpca{k + 1}": pc_dpca[k] for k in range(3)} if pc_dpca is not None else {})))
            pca_paths = pd.DataFrame(rows).round(4)
            # (the readout on the first three components of each space, in the plane through the mean state at the end of the
            # phrase: with m the components of center_end, the state center_end + (z1 - m1) V1 + (z2 - m2) V2 + (z3 - m3) V3
            # gives to each class the score offset + z1 a1 + z2 a2 + z3 a3, where a_k = V_k Wout and
            # offset = center_end Wout + bout - m a. The other components keep their mean at the end of the phrase, where the
            # readout predicts; with the centre of the space instead, the plane of the states of all the songs lies far
            # from the states of the phrase, and agrees with the prediction of 22 % of the ends only)
            planes = [("pc", V[:3], (center_end - center) @ V[:3].T), ("all", V_all[:3], (center_end - center_all) @ V_all[:3].T),
                      ("end", V_end[:3], np.zeros(3)), ("wout", pattern_wout[:3], np.zeros(3))]
            if len(demixed) >= 2:
                planes.append(("dpca", encoder_dpca.T[:3], decoder_dpca @ (center_end - center_dpca)))
            readout_map = pd.DataFrame(dict(label=[str(c) for c in classes], **{column: value for space, directions, at_end in planes for column, value in
                                            [("offset" if space == "pc" else f"offset_{space}", center_end @ Wout + bout - at_end @ (directions @ Wout))]
                                            + [(f"{space}{k + 1}", directions[k] @ Wout) for k in range(3)]}))
            pca_explained = pd.DataFrame(dict(component=np.arange(1, 11), explained=explained[:10], explained_all=explained_all[:10],
                                               explained_end=explained_end[:10], explained_wout=np.pad(explained_wout[:10], (0, max(0, 10 - len(explained_wout))), constant_values=np.nan),
                                               **(dict(explained_dpca=np.pad(explained_dpca, (0, 7), constant_values=np.nan)) if len(demixed) >= 2 else {})))
            # (the next phrase on each of the first ten components at the end of the phrase: balanced accuracy, cross-validated,
            # over the next phrases with FOLDS occurrences at least; none with fewer than two such next phrases)
            ends_pc = (ends - center) @ V[:10].T
            frequent = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy() >= FOLDS
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pca_explained["accuracy_at_end"] = [balanced(labels[frequent], cross_val_predict(
                    classifier(), ends_pc[frequent][:, [c]], labels[frequent], groups=songs_of[frequent], cv=GroupKFold(FOLDS)))
                    if len(set(labels[frequent])) > 1 else np.nan for c in range(10)]
            print(pca_explained.round(3).to_string(index=False))

            folder = outputs_dir("next_phrase", "analysis")
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{prefix}{model}_{size}_phrase_{phrase}{'_denoised' if denoise else ''}{'_background_mean' if background_mean else ''}{'_day_gain' if day_gain else ''}{'_band_floor' if band_floor else ''}_"
            tables = [(occurrences, "occurrences"), (pca_paths, "pca_paths"), (pca_explained, "pca"), (readout_map, "readout_map")]
            if not pca_only:
                tables += [(separability, "separability"), (baselines, "baselines"), (trajectories, "trajectories"), (units, "units")]
            for table, suffix in tables:
                table.to_csv(folder / f"{name}{suffix}.csv", index=False)
            if not pca_only:
                print(occurrences[kept].groupby("next")[["duration", "syllables"]].describe().round(3).T.to_string())
                print(baselines.round(3).to_string(index=False))
                print(separability.pivot_table(index="time", columns=["alignment", "features"], values="accuracy").iloc[::5].round(3).to_string())
