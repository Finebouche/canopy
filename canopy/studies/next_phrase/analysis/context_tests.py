"""
Does a signal measured during a phrase depend on the phrases sung before or after it? The one-way ANOVA of Cohen et al.
2020 ("Hidden neural states underlie canary song syntax", Nature 582: 539-544) and the tests that replace it
(visualisations/cours/anova_et_alternatives.html), on two kinds of signals:
  - "neurons": the HVC neurons of Cohen et al. 2020 themselves (canopy.datasets.download_cohen2020: the df/f of the ROIs
    annotated each day in three canaries, and the syllables of their songs);
  - "sound": the mean MFCC of the phrases of all the songs of CANOPY_DATASET, train and test (sound_signals);
  - "reservoir": the units of the reservoir of the next phrase of the canary CANOPY_DATASET (the best trial of MODEL and
    SIZE, as canopy.studies.next_phrase.analysis.hidden_states), run on the whole test songs ("whole song") or on the
    target phrase alone from a zero state ("current phrase only"), and the mean MFCC of the target phrase ("mfcc").

The tests (sequence_tests), as in the Methods of the article ("Seeking ROIs with sequence correlations", step 2): the
signal of a unit during a phrase (the target) is compared between its occurrences that differ by the k-th phrase before
it (past, k from 1 to 10) or after it (future, k from 1 to 5). For k >= 2, the phrases in between are either fixed, as in
the article ("fixed": one test per sequence of intermediate phrases found in at least 10 % of the occurrences; beyond 7
to 9 phrases, no sequence is frequent enough), or left free ("free": one test per target, the marginal dependence on the
k-th phrase, which may come from the phrases in between). "future given past" also fixes the phrase just before
the target (the next phrase depends on the previous one). A test needs 10 occurrences and 2 contexts, each context in 2
songs at least (the article discards a relation whose context comes from a single song). The start and the end of the
song count as contexts.

Each (unit, test) pair is tested in several ways (battery):
  - "anova": the one-way ANOVA of the article; "controlled": the same on the residuals of a linear regression of the
    signal on the duration of the target, its time in the song and the durations of the intermediate phrases (their
    control of the durations);
  - "welch": the ANOVA of Welch (unequal variances); "kruskal": the test of Kruskal-Wallis (ranks);
  - "permutation": the F of the ANOVA against PERMUTATIONS permutations of the contexts between the songs (the songs
    with the same number of occurrences exchange their contexts as blocks: the occurrences of a song stay together);
  - "permutation_day" (reservoir only): the same with the contexts permuted between the songs of the same day of
    recording only (canopy.preprocessing.preprocessing.recording_day): the drift of the recordings from day to day controlled;
  - "mixed" (neurons only): a mixed model, the song as a random effect and the controls as covariates, the contexts
    tested by a likelihood ratio. This P value is not calibrated with about 20 occurrences per test: with the contexts
    permuted between the songs, it is under 0.05 in about a third of the pairs, against 5 to 8 % for the ANOVA (the
    source "calibration" below);
  - omega2, the share of the variance explained by the context, corrected for its bias (neurons: with the 95 % interval
    of BOOTSTRAPS resamplings of the songs).
Each family of P values is also corrected by the procedure of Benjamini-Hochberg (FDR ALPHA) over all the pairs of a
signal. Last, the context is decoded from the whole population at once (decoding: a ridge classifier on the signals of
all the units, the folds made of whole songs), its balanced accuracy compared with the same permutations.

Neurons, step 1 of the article (the ROIs tested for a phrase type): the df/f of an ROI (the article tests a denoised
df/f, not in the record) is fitted on each day by a two-state hidden Markov model with Gaussian emissions (noise and
activity); the ROI is tested for a phrase type if the 0.9 quantile of its df/f during this type exceeds 0.1 and if the
active state occurs in more than 10 % of its occurrences. The signal tested is the sum of the df/f over the frames of
the phrase. The labels -1 and 100 to 103 (noises) and those with fewer than MIN_PHRASES phrases are left out of the
sequences (the article removes rare syllables, with lists that are not published). The signals of each day are cached in
canopy/datasets/data/cohen2020/phrase_signals.pkl.

Results, in outputs/next_phrase/audio/analysis/, <name> being cohen2020_hvc (neurons) or <prefix of the study><model>_
<size> (reservoir):
  - <name>_context_tests.csv: one row per test and signal (direction, order, target, intermediate phrases, occurrences,
    contexts, songs, units tested, share of the units with P < ALPHA for each test, raw and after Benjamini-Hochberg,
    median omega2, decoding accuracy, its chance level and its P value);
  - <name>_context_summary.csv: the same by signal, direction, intermediate phrases (fixed or free) and order;
  - cohen2020_hvc_context_pairs.csv (neurons): one row per ROI and test, with every P value and omega2;
  - cohen2020_hvc_context_calibration.csv (source "calibration"): the false positives of each test on the neurons, the
    share of the pairs with P < ALPHA once the contexts are permuted between the songs (no effect left), on
    CALIBRATION_TESTS tests of order 1 drawn among those where a song has several occurrences of the target.
Usage: python -m canopy.studies.next_phrase.analysis.context_tests neurons
       python -m canopy.studies.next_phrase.analysis.context_tests calibration
       CANOPY_DATASET=llb16 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.context_tests reservoir
       CANOPY_DATASET=llb16 python -m canopy.studies.next_phrase.analysis.context_tests sound   (the mean MFCC of all the songs)
       (with CANOPY_CLEAN_BOUNDARIES=1: the frames of each phrase without any of the previous or the next phrase,
       canopy.preprocessing.preprocessing.prediction_times; the results of 2026-12-19 on)
"""
import pickle
import re
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2, f as f_distribution, rankdata

from canopy.preprocessing.preprocessing import recording_day
from canopy.settings import outputs_dir

MODEL, SIZE, SEED = "random_ei", 1000, 0
PAST_ORDERS, FUTURE_ORDERS = range(1, 11), range(1, 6)  # (the distances tested, in phrases before and after the target)
INTERMEDIATE_PHRASES = ("fixed", "free")  # (the phrases between the context and the target: fixed as in the article, or free)
ALPHA = 0.05
MIN_OCCURRENCES = 10  # (of the target, in a test)
MIN_SONGS = 2  # (songs of a context, the other contexts left out)
MIN_INTERMEDIATE = 0.1  # (share of the occurrences of the target with a sequence of intermediate phrases, to test it)
PERMUTATIONS = {"neurons": 999, "reservoir": 199, "sound": 499}
BOOTSTRAPS = 200  # (resamplings of the songs for the interval of omega2, neurons)
CALIBRATION_TESTS = 250  # (tests of the neurons run with permuted contexts, for the false positives of each test)
FOLDS, RIDGE = 5, 1.0  # (decoding: folds of whole songs, ridge as a share of the mean diagonal of the kernel)
PHRASES_PER_RUN = 256  # (phrases of similar lengths run together, for the reservoir on the current phrase only)
START, END = "START", "END"
# neurons: thresholds of the article on the 0.9 quantile of the df/f and on the share of occurrences with activity,
# labels left out, iterations and floor of the standard deviations of the hidden Markov model, ROIs fitted together
MIN_PEAK, MIN_ACTIVE, NOISE_LABELS, MIN_PHRASES, HMM_ITERATIONS, HMM_MIN_STD, HMM_ROIS = 0.1, 0.1, (-1, 100, 101, 102, 103), 20, 10, 1e-3, 32


def sequence_tests(phrases):
    """The tests of the phrases (DataFrame "song", "index", "label", "start", "end", the phrases of a song on consecutive
    rows in their order, rows numbered from 0): dicts direction, order, intermediate_phrases
    ("fixed" or "free", only "fixed" at order 1, where there is none), target, intermediate, rows (of the occurrences),
    contexts (their k-th phrase before or after), songs, confounds (constant, duration of the target, its time in the
    song, durations of the intermediate phrases)."""
    labels_of = {song: [START] + group.label.tolist() + [END] for song, group in phrases.groupby("song", sort=False)}
    duration = (phrases.end - phrases.start).to_numpy()
    for direction, step, past_fixed, orders in (("past", -1, False, PAST_ORDERS), ("future", 1, False, FUTURE_ORDERS), ("future given past", 1, True, FUTURE_ORDERS)):
        for order, intermediate_phrases in ((order, mode) for order in orders for mode in INTERMEDIATE_PHRASES[:1 + (order > 1)]):
            for target, occurrences in phrases.groupby("label"):
                found = []  # ((row, intermediate phrases, context))
                for row, song, k in zip(occurrences.index, occurrences["song"], occurrences["index"]):
                    position = k + 1 + step * order  # (in labels_of: the phrase k is at k + 1)
                    if 0 <= position < len(labels_of[song]):
                        # (the intermediate phrases if they are fixed, then the previous phrase if it is fixed too)
                        between = tuple(labels_of[song][k + 1 + step * j] for j in range(1, order) if intermediate_phrases == "fixed") + (labels_of[song][k],) * past_fixed
                        found.append((row, between, labels_of[song][position]))
                for between, share in Counter(b for _, b, _ in found).items():
                    if share < MIN_INTERMEDIATE * len(occurrences):
                        continue
                    rows = np.array([row for row, b, _ in found if b == between])
                    contexts = np.array([context for _, b, context in found if b == between], dtype=object)
                    confounds = np.column_stack([np.ones(len(rows)), duration[rows], phrases.start.to_numpy()[rows]] + [duration[rows + step * j] for j in range(1, order)])
                    yield dict(direction=direction, order=order, intermediate_phrases=intermediate_phrases, target=target, intermediate=" ".join(map(str, between)), rows=rows,
                               contexts=contexts, songs=phrases.song.to_numpy()[rows], confounds=confounds)


def kept_occurrences(contexts, songs, valid):
    """Occurrences kept in a test (boolean): the valid ones whose context is found in MIN_SONGS songs at least; None
    with fewer than MIN_OCCURRENCES of them or fewer than 2 contexts."""
    songs_of = {}
    for context, song in zip(contexts[valid], songs[valid]):
        songs_of.setdefault(context, set()).add(song)
    kept = valid & np.array([len(songs_of.get(context, ())) >= MIN_SONGS for context in contexts])
    return kept if kept.sum() >= MIN_OCCURRENCES and len(set(contexts[kept])) >= 2 else None


def anova(values, codes):
    """One-way ANOVA of each column of values (occurrences, units) between the contexts codes (occurrences, integers from
    0): (F, P value, omega2: share of the variance between the contexts corrected for its bias), NaN for a constant column."""
    groups = np.eye(codes.max() + 1)[codes]
    n, k = groups.shape
    grand = values.mean(axis=0)
    total = ((values - grand) ** 2).sum(axis=0)
    between = (groups.sum(axis=0)[:, None] * ((groups.T @ values) / groups.sum(axis=0)[:, None] - grand) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        within = (total - between) / (n - k)
        statistic = (between / (k - 1)) / within
        return statistic, f_distribution.sf(statistic, k - 1, n - k), (between - (k - 1) * within) / (total + within)


def permuted_codes(codes, songs, rng, permutations, strata=None):
    """(permutations, occurrences) contexts permuted between the songs: the songs with the same number of occurrences
    exchange their contexts as blocks, so that the occurrences of a song stay together; with strata (one value per
    occurrence, the same for the occurrences of a song: the day of recording), only between the songs of a stratum."""
    rows_of = {}
    for row, song in enumerate(songs):
        rows_of.setdefault(song, []).append(row)
    blocks_of = {}
    for rows in rows_of.values():
        blocks_of.setdefault((len(rows), None if strata is None else strata[rows[0]]), []).append(rows)
    permuted = np.tile(codes, (permutations, 1))
    for blocks in map(np.array, blocks_of.values()):
        if len(blocks) > 1:
            for p in range(permutations):
                permuted[p, blocks.ravel()] = codes[blocks[rng.permutation(len(blocks))].ravel()]
    return permuted


def battery(values, contexts, songs, confounds, rng, permutations, mixed=False, bootstraps=0, days=None):
    """The tests of the columns of values (occurrences, units) between the contexts: dict of (units,) arrays, the P values
    "anova", "controlled", "welch", "kruskal", "permutation" (and "mixed", and with days "permutation_day": the contexts
    permuted between the songs of the same day only, so that a signal that only follows the day of recording, with
    contexts of unequal frequencies from day to day, is not significant), "omega2" (and "omega2_low", "omega2_high")."""
    labels, codes = np.unique(contexts.astype(str), return_inverse=True)
    n, k = len(codes), len(labels)
    statistic, p_anova, omega2 = anova(values, codes)
    residuals = values - confounds @ np.linalg.lstsq(confounds, values, rcond=None)[0]
    result = dict(anova=p_anova, controlled=anova(residuals, codes)[1], omega2=omega2)
    # Welch: each context weighted by the inverse of the variance of its mean
    groups = np.eye(k)[codes]
    sizes = groups.sum(axis=0)[:, None]
    means = (groups.T @ values) / sizes
    with np.errstate(divide="ignore", invalid="ignore"):
        variances = (groups.T @ values ** 2 - sizes * means ** 2) / (sizes - 1)
        weights = sizes / variances
        spread = ((1 - weights / weights.sum(axis=0)) ** 2 / (sizes - 1)).sum(axis=0)
        welch = ((weights * (means - (weights * means).sum(axis=0) / weights.sum(axis=0)) ** 2).sum(axis=0) / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * spread)
        result["welch"] = f_distribution.sf(welch, k - 1, (k ** 2 - 1) / (3 * spread))
    # Kruskal-Wallis: the ANOVA of the ranks, corrected for the ties
    ranks = rankdata(values, axis=0)
    ties = np.array([(counts ** 3 - counts).sum() for counts in (np.unique(column, return_counts=True)[1] for column in values.T)])
    with np.errstate(divide="ignore", invalid="ignore"):
        kruskal = (12 / (n * (n + 1)) * ((groups.T @ ranks) ** 2 / sizes).sum(axis=0) - 3 * (n + 1)) / (1 - ties / (n ** 3 - n))
    result["kruskal"] = chi2.sf(kruskal, k - 1)
    # permutation of the contexts between the songs: the share of the permutations with an F at least as large
    above = np.ones(values.shape[1])
    for permuted in permuted_codes(codes, songs, rng, permutations):
        above += anova(values, permuted)[0] >= statistic
    result["permutation"] = np.where(np.isfinite(statistic), above / (permutations + 1), np.nan)
    if days is not None:
        above = np.ones(values.shape[1])
        for permuted in permuted_codes(codes, songs, rng, permutations, strata=days):
            above += anova(values, permuted)[0] >= statistic
        result["permutation_day"] = np.where(np.isfinite(statistic), above / (permutations + 1), np.nan)
    if mixed:
        # mixed model of each unit: the song as a random effect, the confounds as covariates, with and without the contexts
        import statsmodels.api as sm
        covariates = np.column_stack([confounds[:, :1]] + [(c - c.mean()) / c.std() for c in confounds[:, 1:].T if c.std() > 0])
        result["mixed"] = np.full(values.shape[1], np.nan)
        for unit, signal in enumerate(values.T):
            if signal.std() > 0 and len(set(songs)) < n:  # (a song effect needs a song with several occurrences)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        fits = [sm.MixedLM((signal - signal.mean()) / signal.std(), exog, groups=songs).fit(reml=False, method="lbfgs", disp=False)
                                for exog in (np.column_stack([covariates, groups[:, 1:]]), covariates)]
                        result["mixed"][unit] = chi2.sf(max(2 * (fits[0].llf - fits[1].llf), 0), k - 1)
                    except Exception:  # (a fit that fails: no P value)
                        pass
    if bootstraps:
        # omega2 of resamplings of the songs (their occurrences together): its 95 % interval
        rows_of = {}
        for row, song in enumerate(songs):
            rows_of.setdefault(song, []).append(row)
        blocks, drawn = list(rows_of.values()), []
        for _ in range(bootstraps):
            rows = np.concatenate([blocks[b] for b in rng.integers(len(blocks), size=len(blocks))])
            present, resampled = np.unique(codes[rows], return_inverse=True)
            drawn.append(anova(values[rows], resampled)[2] if len(present) > 1 and len(rows) > len(present) else np.full(values.shape[1], np.nan))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (a unit without any valid resampling)
            result["omega2_low"], result["omega2_high"] = np.nanpercentile(np.array(drawn), [2.5, 97.5], axis=0)
    return result


def decoding(values, contexts, songs, rng, permutations):
    """(balanced accuracy, its mean over the permutations: the chance level, P value) of the context decoded from the
    population values (occurrences, units): least squares on the one-hot contexts with a ridge (kernel form), the folds
    made of whole songs; the same folds for the contexts permuted between the songs. NaN with fewer songs than FOLDS."""
    names = sorted(set(songs))
    if len(names) < FOLDS:
        return np.nan, np.nan, np.nan
    fold_of_song = dict(zip(names, rng.permutation(len(names)) % FOLDS))
    folds = np.array([fold_of_song[song] for song in songs])
    codes = np.unique(contexts.astype(str), return_inverse=True)[1]
    targets = np.eye(codes.max() + 1)[np.vstack([codes, permuted_codes(codes, songs, rng, permutations)])]  # (1 + permutations, occurrences, contexts)
    scale = values.std(axis=0)
    scaled = (values - values.mean(axis=0)) / np.where(scale > 0, scale, 1)
    scores = np.zeros_like(targets)
    for fold in range(FOLDS):
        train, test = folds != fold, folds == fold
        centre = scaled[train].mean(axis=0)
        kernel = (scaled[train] - centre) @ (scaled[train] - centre).T
        mean = targets[:, train].mean(axis=1, keepdims=True)
        weights = np.linalg.solve(kernel + RIDGE * max(np.trace(kernel) / train.sum(), 1e-12) * np.eye(train.sum()), (targets[:, train] - mean).transpose(1, 0, 2).reshape(train.sum(), -1))
        scores[:, test] = ((scaled[test] - centre) @ (scaled[train] - centre).T @ weights).reshape(test.sum(), len(targets), -1).transpose(1, 0, 2) + mean
    correct = (scores.argmax(axis=2) == targets.argmax(axis=2))[:, :, None] * targets
    accuracy = (correct.sum(axis=1) / targets.sum(axis=1)).mean(axis=1)  # (mean recall of the contexts: balanced accuracy)
    return accuracy[0], accuracy[1:].mean(), (1 + (accuracy[1:] >= accuracy[0]).sum()) / (permutations + 1)


def active_frames(signals):
    """Frames of activity of each ROI (ROIs, recordings, frames; boolean) from signals of the same shape (NaN after the end
    of a recording): a two-state hidden Markov model with Gaussian emissions fitted on each ROI (Baum-Welch, the
    recordings as independent sequences), the active state being the one of larger mean, where its posterior probability
    exceeds one half."""
    valid = np.isfinite(signals)
    x = np.where(valid, signals, 0.0)
    flat = [row[mask] for row, mask in zip(signals.reshape(len(signals), -1), valid.reshape(len(signals), -1))]
    means = np.array([np.quantile(v, [0.5, 0.98]) for v in flat])
    stds = np.repeat(np.array([max(v.std(), HMM_MIN_STD) for v in flat])[:, None], 2, axis=1)
    transition = np.tile(np.array([[0.95, 0.05], [0.10, 0.90]]), (len(signals), 1, 1))
    start = np.tile(np.array([0.9, 0.1]), (len(signals), 1))
    frames = signals.shape[2]
    for _ in range(HMM_ITERATIONS):
        emission = np.exp(-0.5 * ((x[..., None] - means[:, None, None, :]) / stds[:, None, None, :]) ** 2) / stds[:, None, None, :]
        emission = np.where(valid[..., None], np.maximum(emission, 1e-300), 1.0)
        # forward and backward passes, scaled at each frame; a frame after the end of a recording changes nothing
        forward, scales = np.zeros_like(emission), np.ones(valid.shape)
        forward[:, :, 0] = start[:, None, :] * emission[:, :, 0]
        scales[:, :, 0] = forward[:, :, 0].sum(axis=2)
        forward[:, :, 0] /= scales[:, :, 0, None]
        for t in range(1, frames):
            step = np.where(valid[:, :, t, None], np.einsum("rni,rij->rnj", forward[:, :, t - 1], transition) * emission[:, :, t], forward[:, :, t - 1])
            scales[:, :, t] = step.sum(axis=2)
            forward[:, :, t] = step / scales[:, :, t, None]
        backward = np.ones_like(emission)
        for t in range(frames - 2, -1, -1):
            step = np.einsum("rij,rnj->rni", transition, emission[:, :, t + 1] * backward[:, :, t + 1]) / scales[:, :, t + 1, None]
            backward[:, :, t] = np.where(valid[:, :, t + 1, None], step, backward[:, :, t + 1])
        posterior = forward * backward
        posterior = np.where(valid[..., None], posterior / posterior.sum(axis=3, keepdims=True), 0.0)
        pairs = (forward[:, :, :-1, :, None] * transition[:, None, None] * (emission[:, :, 1:] * backward[:, :, 1:])[:, :, :, None, :]
                 / scales[:, :, 1:, None, None] * valid[:, :, 1:, None, None]).sum(axis=(1, 2))
        weight = posterior.sum(axis=(1, 2))
        means = (posterior * x[..., None]).sum(axis=(1, 2)) / np.maximum(weight, 1e-12)
        stds = np.maximum(np.sqrt((posterior * (x[..., None] - means[:, None, None, :]) ** 2).sum(axis=(1, 2)) / np.maximum(weight, 1e-12)), HMM_MIN_STD)
        transition = pairs / np.maximum(pairs.sum(axis=2, keepdims=True), 1e-12)
        start = posterior[:, :, 0].mean(axis=1)
    active = means.argmax(axis=1)
    return np.take_along_axis(posterior, active[:, None, None, None], axis=3)[..., 0] > 0.5


def neuron_days():
    """The signals of the ROIs of Cohen et al. 2020, day by day: list of dict(bird, day, phrases (DataFrame "song", "index",
    "label", "start", "end"), signals (phrases, ROIs: the sum of the df/f over the frames of the phrase, NaN for a phrase
    that the video does not cover), tested (ROIs, labels: whether the ROI is tested for the phrase type), labels), from
    the cache of the dataset or computed."""
    from scipy.io import loadmat

    from canopy.datasets.download_cohen2020 import COHEN2020_DIR
    cache = COHEN2020_DIR / "phrase_signals.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    days = []
    for folder in sorted(COHEN2020_DIR.glob("*/canary*")):
        annotation = loadmat(folder / f"{folder.name}_annotation.mat")
        stamp = lambda name: re.search(r"_(\d+)_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})", name).groups()
        # the syllables of each annotated recording, by its number, date and time; the labels left out of the sequences
        syllables = {(int(number), time): (e["segType"][0, 0].ravel().astype(int), e["segFileStartTimes"][0, 0].ravel(), e["segFileEndTimes"][0, 0].ravel())
                     for (number, time), e in ((stamp(str(key[0])), e) for key, e in zip(annotation["keys"][0], annotation["elements"][0]))}
        runs = Counter(label for labels, _, _ in syllables.values() if len(labels) for label in labels[np.r_[True, np.diff(labels) != 0]])
        ignored = set(NOISE_LABELS) | {label for label, count in runs.items() if count < MIN_PHRASES}
        for day in sorted(path for path in folder.iterdir() if path.is_dir()):
            phrases, traces, slices = [], [], []
            for path in sorted(day.glob("*.mat")):
                number, time = stamp(path.name)
                if (int(number), time) not in syllables:
                    continue
                recording = loadmat(path)
                labels, starts, ends = (v[~np.isin(syllables[(int(number), time)][0], list(ignored))] for v in syllables[(int(number), time)])
                if not len(labels):
                    continue
                times, first = recording["vidTimes"].ravel(), np.flatnonzero(np.r_[True, np.diff(labels) != 0])
                last = np.r_[first[1:] - 1, len(labels) - 1]
                for index, (a, b) in enumerate(zip(first, last)):
                    phrases.append(dict(song=path.stem, index=index, label=str(labels[a]), start=starts[a], end=ends[b]))
                    covered = ends[b] <= times[-1]
                    slices.append((len(traces), *np.searchsorted(times, [starts[a], ends[b]]), covered))
                traces.append(recording["dff"])
            if not traces:
                continue
            phrases = pd.DataFrame(phrases)
            padded = np.full((len(traces[0]), len(traces), max(t.shape[1] for t in traces)), np.nan)
            for k, trace in enumerate(traces):
                padded[:, k, :trace.shape[1]] = trace
            active = np.concatenate([active_frames(padded[r:r + HMM_ROIS]) for r in range(0, len(padded), HMM_ROIS)])
            signals = np.array([padded[:, k, a:b].sum(axis=1) if covered and b > a else np.full(len(padded), np.nan) for k, a, b, covered in slices])
            with_activity = np.array([active[:, k, a:b].any(axis=1) for k, a, b, _ in slices])
            labels = sorted(phrases.label.unique())
            # step 1 of the article: the 0.9 quantile of the df/f during the phrase type, and the share of its occurrences with activity
            peak = np.array([np.quantile(np.concatenate([padded[:, k, a:b] for (k, a, b, _), label in zip(slices, phrases.label) if label == target and b > a] or [np.zeros((len(padded), 1))], axis=1), 0.9, axis=1)
                             for target in labels]).T
            occupancy = np.array([with_activity[(phrases.label == target).to_numpy()].mean(axis=0) for target in labels]).T
            days.append(dict(bird=folder.name, day=day.name, phrases=phrases, signals=signals, tested=(peak > MIN_PEAK) & (occupancy > MIN_ACTIVE), labels=labels))
            print(f"{folder.name} {day.name}: {len(traces)} recordings, {len(phrases)} phrases, {len(padded)} ROIs, {int(days[-1]['tested'].any(axis=1).sum())} tested", flush=True)
    cache.write_bytes(pickle.dumps(days))
    return days


def reservoir_signals(model, size):
    """(phrases of the test songs (DataFrame "song", "index", "label", "start", "end"), signals {"whole song", "current
    phrase only", "mfcc"}: (phrases, units), the mean over the frames of the phrase) of the reservoir of the best trial of
    the study of model and size on the canary of the settings, as canopy.studies.next_phrase.analysis.hidden_states."""
    from canopy.common import pretrain_phrases
    from canopy.models.reservoirs import build, state_chunks, states
    from canopy.settings import study_name
    from canopy.studies.common import best_trial
    from canopy.studies.next_phrase.audio.task import load_task_dataset
    songs, train_songs, test_songs, frame, _ = load_task_dataset()
    np.random.seed(SEED)
    reservoirs = build(model, best_trial("next_phrase", study_name("next_phrase", model, size)).params, size, pretrain_phrases(songs, train_songs, frame))
    # the phrases of the test songs, with their frames: from the first frame of the phrase to its prediction point
    phrases = pd.DataFrame([dict(song=w, index=k, label=str(label), start=start, end=end, first=songs[w]["starts"][k + 1],
                                 last=max(songs[w]["points"][k + 1], songs[w]["starts"][k + 1]))
                            for w in test_songs for k, (start, end, label) in enumerate(songs[w]["next_phrases"])])
    units = states(reservoirs, [songs[test_songs[0]]["mfcc"][:1]])[0].shape[1]
    signals = {name: np.zeros((len(phrases), width)) for name, width in [("whole song", units), ("current phrase only", units), ("mfcc", songs[test_songs[0]]["mfcc"].shape[1])]}
    rows_of = phrases.groupby("song").indices
    for part, part_states in state_chunks(reservoirs, songs, test_songs):
        for w, x in zip(part, part_states):
            for row in rows_of[w]:
                first, last = phrases.at[row, "first"], phrases.at[row, "last"]
                signals["whole song"][row] = np.asarray(x[first:last + 1], dtype=np.float64).mean(axis=0)
                signals["mfcc"][row] = songs[w]["mfcc"][first:last + 1].mean(axis=0)
    by_length = np.argsort((phrases["last"] - phrases["first"]).to_numpy(), kind="stable")
    for i in range(0, len(by_length), PHRASES_PER_RUN):
        rows = by_length[i:i + PHRASES_PER_RUN]
        runs = states(reservoirs, [songs[phrases.at[r, "song"]]["mfcc"][phrases.at[r, "first"]:phrases.at[r, "last"] + 1] for r in rows])
        for r, x in zip(rows, runs):
            signals["current phrase only"][r] = np.asarray(x, dtype=np.float64).mean(axis=0)
    return phrases, signals


def sound_signals():
    """(phrases of all the songs, {"mfcc": (phrases, 13) mean MFCC over the frames of each phrase}) of the canary of the
    settings: the same signal as the "mfcc" of reservoir_signals, on the train and test songs (four to five times more
    occurrences: no reservoir is trained, so that no song needs to be held out)."""
    from canopy.studies.next_phrase.audio.task import load_task_dataset
    songs, train_songs, test_songs, _, _ = load_task_dataset()
    phrases = pd.DataFrame([dict(song=w, index=k, label=str(label), start=start, end=end, first=songs[w]["starts"][k + 1],
                                 last=max(songs[w]["points"][k + 1], songs[w]["starts"][k + 1]))
                            for w in train_songs + test_songs for k, (start, end, label) in enumerate(songs[w]["next_phrases"])])
    mfcc = np.array([songs[w]["mfcc"][first:last + 1].mean(axis=0) for w, first, last in zip(phrases.song, phrases["first"], phrases["last"])])
    return phrases, {"mfcc": mfcc}


if __name__ == "__main__":
    source = sys.argv[1]
    rng = np.random.default_rng(SEED)
    families = ("anova", "controlled", "welch", "kruskal", "permutation") + (("permutation_day",) if source in ("reservoir", "sound") else ("mixed",))
    tests, pairs = [], []  # (one row per test and signal; one row per unit and test, with its P values)
    if source == "calibration":
        # the tests of order 1 of the neurons where a song has several occurrences (those the mixed model is fitted on),
        # CALIBRATION_TESTS of them run once with their contexts permuted between the songs
        cases = []
        for day in neuron_days():
            for test in sequence_tests(day["phrases"]):
                kept = kept_occurrences(test["contexts"], test["songs"], np.isfinite(day["signals"][test["rows"]]).all(axis=1)) if test["order"] == 1 and test["direction"] != "future given past" else None
                rois = np.flatnonzero(day["tested"][:, day["labels"].index(test["target"])])
                if kept is not None and len(rois) and len(set(test["songs"][kept])) < kept.sum():
                    cases.append((day["signals"][test["rows"][kept]][:, rois], test["contexts"][kept], test["songs"][kept], test["confounds"][kept]))
        values = {family: [] for family in families}
        for case in rng.choice(len(cases), min(CALIBRATION_TESTS, len(cases)), replace=False):
            signals, contexts, songs, confounds = cases[case]
            permuted = permuted_codes(np.unique(contexts.astype(str), return_inverse=True)[1], songs, rng, 1)[0].astype(str).astype(object)
            results = battery(signals, permuted, songs, confounds, rng, PERMUTATIONS["neurons"], mixed=True)
            for family in families:
                values[family].extend(results[family])
        calibration = pd.DataFrame([dict(test=family, pairs=int(np.isfinite(v).sum()), false_positives=np.nanmean(np.where(np.isfinite(v), np.array(v) < ALPHA, np.nan))) for family, v in values.items()])
        print(calibration.round(3).to_string(index=False))
        calibration.to_csv(outputs_dir("next_phrase", "analysis") / "cohen2020_hvc_context_calibration.csv", index=False)
        raise SystemExit
    if source == "neurons":
        name = "cohen2020_hvc"
        for day in neuron_days():
            for test in sequence_tests(day["phrases"]):
                kept = kept_occurrences(test["contexts"], test["songs"], np.isfinite(day["signals"][test["rows"]]).all(axis=1))
                if kept is None:
                    continue
                rows, contexts, songs, confounds = test["rows"][kept], test["contexts"][kept], test["songs"][kept], test["confounds"][kept]
                rois = np.flatnonzero(day["tested"][:, day["labels"].index(test["target"])])
                row = dict(signal="neurons", bird=day["bird"], day=day["day"], **{key: test[key] for key in ("direction", "order", "intermediate_phrases", "target", "intermediate")},
                           occurrences=len(rows), contexts=len(set(contexts)), songs=len(set(songs)), units=len(rois), test=len(tests))
                row["decoding"], row["decoding_chance"], row["decoding_p"] = decoding(day["signals"][rows], contexts, songs, rng, PERMUTATIONS[source])
                tests.append(row)
                if len(rois):
                    results = battery(day["signals"][rows][:, rois], contexts, songs, confounds, rng, PERMUTATIONS[source], mixed=True, bootstraps=BOOTSTRAPS)
                    pairs.append(pd.DataFrame(dict(test=row["test"], signal="neurons", roi=[f"{day['bird']} {day['day']} {r}" for r in rois], **results)))
    else:
        from canopy.settings import PREFIXES
        model, size = (sys.argv[2], int(sys.argv[3])) if len(sys.argv) > 3 else (MODEL, SIZE)
        if source == "sound":  # (the mean MFCC of the phrases of all the songs, train and test: no model to train)
            name = f"{PREFIXES['next_phrase']}sound"
            phrases, signals = sound_signals()
        else:
            name = f"{PREFIXES['next_phrase']}{model}_{size}"
            phrases, signals = reservoir_signals(model, size)
        print(f"{phrases.song.nunique()} test songs, {len(phrases)} phrases, {phrases.label.nunique()} phrase types", flush=True)
        for test in sequence_tests(phrases):
            kept = kept_occurrences(test["contexts"], test["songs"], np.ones(len(test["rows"]), bool))
            if kept is None:
                continue
            rows, contexts, songs, confounds = test["rows"][kept], test["contexts"][kept], test["songs"][kept], test["confounds"][kept]
            for signal, values in signals.items():
                row = dict(signal=signal, **{key: test[key] for key in ("direction", "order", "intermediate_phrases", "target", "intermediate")},
                           occurrences=len(rows), contexts=len(set(contexts)), songs=len(set(songs)), units=values.shape[1], test=len(tests))
                row["decoding"], row["decoding_chance"], row["decoding_p"] = decoding(values[rows], contexts, songs, rng, PERMUTATIONS[source])
                tests.append(row)
                days = np.array([recording_day(song) for song in songs])
                pairs.append(pd.DataFrame(dict(test=row["test"], signal=signal, roi=np.arange(values.shape[1]),
                                               **battery(values[rows], contexts, songs, confounds, rng, PERMUTATIONS[source], days=days))))
    tests, pairs = pd.DataFrame(tests), pd.concat(pairs, ignore_index=True)

    # each family of P values corrected over all the pairs of a signal (Benjamini-Hochberg: the largest rank whose P value
    # is under ALPHA rank / number of tests, and all the smaller P values)
    for family in families:
        pairs[family + "_fdr"] = False
        for signal, group in pairs[pairs[family].notna()].groupby("signal"):
            ranked = group[family].sort_values()
            passing = np.flatnonzero(ranked.to_numpy() <= ALPHA * np.arange(1, len(ranked) + 1) / len(ranked))
            if len(passing):
                pairs.loc[ranked.index[:passing[-1] + 1], family + "_fdr"] = True
    shares = pairs.groupby("test").apply(lambda g: pd.Series({**{family: np.nanmean(np.where(g[family].notna(), g[family] < ALPHA, np.nan)) if g[family].notna().any() else np.nan for family in families},
                                                               **{family + "_fdr": g.loc[g[family].notna(), family + "_fdr"].mean() for family in families},
                                                               "omega2": g.omega2.median()}))
    tests = tests.join(shares, on="test")
    summary = tests.groupby(["signal", "direction", "intermediate_phrases", "order"], sort=False).apply(lambda g: pd.Series({
        "tests": len(g), "pairs": g.units.sum(), "occurrences": g.occurrences.median(),
        **{column: np.average(g.loc[g[column].notna(), column], weights=g.loc[g[column].notna(), "units"]) if (g[column].notna() & (g.units > 0)).any() else np.nan
           for family in families for column in (family, family + "_fdr")},
        "omega2": g.omega2.median(), "decoded": g.decoding.notna().sum(), "decoding": (g.decoding - g.decoding_chance).mean(),
        "decoding_significant": (g.decoding_p[g.decoding.notna()] < ALPHA).mean()})).reset_index()
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    tests.drop(columns="test").to_csv(folder / f"{name}_context_tests.csv", index=False)
    summary.to_csv(folder / f"{name}_context_summary.csv", index=False)
    if source == "neurons":
        pairs.merge(tests[["test", "bird", "day", "direction", "order", "intermediate_phrases", "target", "intermediate", "occurrences", "contexts", "songs"]], on="test").drop(columns="test").to_csv(folder / f"{name}_context_pairs.csv", index=False)
    print("Saved to", folder / f"{name}_context_tests.csv")
