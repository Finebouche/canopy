"""
Writes visualisations/résultats/readout_le_long_du_chant.html: the output neurons of the readout of the next phrase
(canopy.studies.next_phrase.audio.task) along test songs of marron1, above their spectrogram and their annotated phrases, as
the cell "Activations du readout le long d'un chant" of the notebook "notebooks/1. Exploration.ipynb".

The model: MODEL with SIZE neurons, studies VARIANT (by default random_ei at 500 neurons with leak: a pure reservoir, one dynamics, optimized as
it is; the best ones at 1000 neurons are within one standard deviation of each other; on the MFCC with the fixed floor
of each mel band and the gain of the day by band on the song, the drift between the days of recording removed), its reservoir built with the
parameters of its studies (canopy.studies.common.conditions) and the seed SEED, its readout trained on the train songs
with the ridge of its final evaluation (outputs/next_phrase/audio/performances/<VARIANT>_hpo.csv). The songs shown: NB_SONGS
test songs spread from the lowest to the highest accuracy at their prediction points (the ends of their phrases). For
each one, the output of each class at every frame of the song (the reservoir run on the whole song), the phrase
predicted at each prediction point (the highest output) against the true next phrase, and the annotated phrases.

Below the songs, the errors of the model at the prediction points of all the test songs: for each class of next
phrase, the share found (recall), the share of right predictions among its predictions (precision), the class
predicted most often in its place, and the share of its occurrences where it is the most frequent successor of the
phrase heard last in the train songs (what the phrase heard last gives alone, START before the first phrase); the wrong
isolated predictions (a right prediction before and after them) that are this most frequent successor, another successor
seen in the train songs, or a successor never seen; the isolated errors after each phrase heard last, by true and
predicted next phrase; the lengths of the runs of errors in a row in a song; and the runs of two errors or more: their
errors by kind (as the isolated ones), their sequences (the phrase heard before the run, the phrases sung and predicted,
with the share of each phrase sung after the one before it in the train songs), and, for each error after another one,
whether it predicts a successor (seen in the train songs) of the phrase predicted wrongly before, of the phrase really
heard, of both or of neither, with the pairs of errors where it follows the phrase predicted wrongly (the propagated
errors); the errors that predict again the phrase predicted wrongly just before (the repeated errors) are counted apart,
with the share of this phrase after the last two phrases heard in the train songs (order 2). Last, two tests of the
hypothesis that after an error the reservoir stays in a state that imposes its readout, at each prediction point after
the first one, on the frames of the phrase heard (from its first frame to the point): the share of the phrase after which
the highest output is the final prediction until the point (decided early: an imposed choice), and the distance between
the states at the first and the last frame of the phrase, divided by its median for the same phrase heard (a frozen
state: below 1); by group of points (the previous and the current prediction right or wrong, an error after an error
repeated, propagated or other), with Mann-Whitney tests between the errors after an error and those after a right
prediction, and a Wilcoxon test of the repeated errors against 1. A third test replaces the history of the song: the
reservoir runs on a train song up to the start of an occurrence of the same phrase, then on the test song from this phrase
to the point, keeping the last phrase heard (transplant 1) or the last two (transplant 2), with DONORS train songs drawn
at random per point; by group, the share of the errors that it corrects and of the right predictions that it breaks (a
reset to a zero state instead, whose accuracy is given, leaves the readout states it has never seen). A fourth test: after
an error, the duration of the phrase really heard against the usual duration of the phrase predicted wrongly before, which
the reservoir expected (a phrase too short to leave the expected state), for the right predictions after an error and for
the errors repeated, propagated or other, and the rank of each error among the right predictions after an error with the
same two phrases. The transplants
run the reservoir again on whole songs, several minutes. And, for each phrase heard, the duration of this phrase before
the errors, divided by its median for the same phrase, against before the right predictions (Mann-Whitney tests,
adjusted over the phrases by Benjamini-Hochberg). And the principal components of the reservoir states at the
prediction points of the test songs, against the position of the point in the song (or the time since the start of the
song) and the phrase heard last or next.

Written in visualisations/résultats/readout_le_long_du_chant/: <k>.js (the outputs of the song k, read by the page
with a script tag: the page works opened as a file), with its spectrogram (0 to MAX_HZ Hz, dB relative to its maximum,
DB_RANGE dB shown, a WebP image as a data URI: some browsers do not load the images of a page opened as a file), and
<k>.ogg (its audio, RATE Hz). The studies (outputs/next_phrase/audio/hpo/marron1_db.sqlite3,
not tracked) and the recordings of marron1 must be on this machine.

Run from the root of canopy (about a minute, the reservoir and the readout are trained):
    PYTHONPATH=$PWD python visualisations/outils/make_readout_chant.py
"""
import base64
import contextlib
import io
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

VARIANT = "next_phrase_calls_floor_gain_leak"  # (the 13 MFCC with floor and gain of the day by band, the calls are phrases too, leak rate of each reservoir in the search)
# options of the variant, read by canopy.settings when it is imported: set before the imports of canopy
os.environ.update(CANOPY_LEAKY_RESERVOIRS="1" if VARIANT.endswith("_leak") else "0",
                  CANOPY_WITH_CALLS="1" if "_calls" in VARIANT else "0", CANOPY_FLOOR_BAND_GAIN="1" if "_floor_gain" in VARIANT else "0",
                  CANOPY_DELTAS_ONLY="1" if "_deltas" in VARIANT else "0", CANOPY_RESET_EACH_PHRASE="0")

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from scipy.stats import gaussian_kde, mannwhitneyu, wilcoxon

from canopy.common import phrase_colors, pretrain_phrases
from canopy.datasets.load import download_canary_if_needed
from canopy.models.reservoirs import build, state_chunks, states
from canopy.settings import PREFIXES, outputs_dir
from canopy.studies.common import conditions
from canopy.studies.next_phrase.audio.study import choose_ridge
from canopy.studies.next_phrase.audio.task import END, fit_readout, load_task_dataset, point_states

DONORS = 3  # (train songs whose history replaces that of the test song, per prediction point: test 3)
MIN_SAME = 3  # (right predictions after an error with the same phrases heard and expected, to rank an error among them: test 4)
DENSITY_RANGE, DENSITY_POINTS = (0.04, 8.0), 120  # (durations (s) where the distribution of each class is drawn)
PCA_COMPONENTS = 10  # (principal components of the states whose variance is explained by the position and the phrases)
MODEL, SIZE, SEED, NB_SONGS = "random_ei", 500, 0, 12
N_FFT, HOP, MAX_HZ, DB_RANGE, RATE = 1024, 256, 10000, 80, 22050
ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "readout_le_long_du_chant.html"
ASSETS = PAGE.with_suffix("")

prefix = PREFIXES["next_phrase"]
if prefix != f"{VARIANT}_":
    raise ValueError(f"Variant {VARIANT}: the options give the studies {prefix}*")
# parameters of the model (a hybrid: those of its parts optimized alone with SIZE / 2 neurons), and the ridge and the
# accuracy over the seeds of its final evaluation
with contextlib.redirect_stdout(io.StringIO()):  # (the conditions without study)
    available = {condition[0]: condition for condition in conditions(SIZE, "next_phrase")}
if MODEL not in available:
    raise FileNotFoundError(f"No study for {MODEL} ({SIZE} neurons, {VARIANT}) in outputs/next_phrase/audio/hpo/")
_, _, params, ridge, _ = available[MODEL]
evaluated = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix}hpo.csv").query("condition == @MODEL and network_size == @SIZE")
songs, train_songs, test_songs, frame, classes = load_task_dataset()
if ridge is None:
    ridge = float(evaluated.ridge.iloc[0]) if len(evaluated) else choose_ridge(MODEL, params, SIZE, songs, train_songs, frame, classes)[0]

# the reservoir and the readout trained on the train songs, and the accuracy of each test song at its prediction points
np.random.seed(SEED)
reservoirs = build(MODEL, params, SIZE, pretrain_phrases(songs, train_songs, frame))
readout = fit_readout(point_states(reservoirs, songs, train_songs), songs, train_songs, classes, ridge)
Wout = np.vstack([readout.Wout, readout.bias[None]])
test_states = point_states(reservoirs, songs, test_songs)
accuracy, rows = {}, []
for wave in test_songs:
    predicted, kept = classes[(test_states[wave] @ Wout[:-1] + Wout[-1]).argmax(axis=1)], songs[wave]["points"] >= 0
    accuracy[wave] = float(np.mean(predicted[kept] == songs[wave]["next"][kept]))
    # (the phrase heard last at a point: the true next phrase of the point before, START at the first point)
    rows += [dict(song=wave, current=str(current), true=str(true), predicted=str(guess))
             for current, true, guess, keep in zip(["START", *songs[wave]["next"]], songs[wave]["next"], predicted, kept) if keep]
ranked = sorted(accuracy, key=accuracy.get)
shown = [ranked[i] for i in np.linspace(0, len(ranked) - 1, NB_SONGS).round().astype(int)]

# ---- the errors at the prediction points of all the test songs
successors = {}  # {phrase heard last: Counter of the next phrases} in the train songs
for wave in train_songs:
    labels = ["START", *map(str, songs[wave]["next"])]
    for current, following in zip(labels[:-1], labels[1:]):
        successors.setdefault(current, Counter())[following] += 1
usual = {current: counts.most_common(1)[0][0] for current, counts in successors.items()}  # (the most frequent successor)
successors2 = {}  # {last two phrases heard: Counter of the next phrases} in the train songs (order 2)
for wave in train_songs:
    labels = ["START", "START", *map(str, songs[wave]["next"])]
    for first, second, following in zip(labels[:-2], labels[1:-1], labels[2:]):
        successors2.setdefault((first, second), Counter())[following] += 1
points = pd.DataFrame(rows)
points["correct"] = points.predicted == points.true
points["usual"] = points.current.map(usual)
errors = points[~points.correct]
per_class = []
for label in map(str, classes):
    truly, guessed = points[points.true == label], points[points.predicted == label]
    if len(truly):
        missed = truly[~truly.correct].predicted.value_counts()
        per_class.append(dict(label=label, n=len(truly), recall=round(100 * truly.correct.mean(), 1), predicted=len(guessed),
                              precision=round(100 * guessed.correct.mean(), 1) if len(guessed) else None,
                              expected=round(100 * (truly.usual == label).mean(), 1),
                              confusion=[missed.index[0], int(missed.iloc[0])] if len(missed) else None,
                              misses=[[guess, int(count)] for guess, count in missed.items()]))  # (the phrases predicted in its place)
# the isolated errors (a right prediction or the edge of the song before and after them): the errors analysed by kind and
# by phrase heard last
before, after = (points.groupby("song").correct.shift(shift) != False for shift in (1, -1))
isolated = errors[(before & after)[~points.correct]]
seen = np.array([guess in successors.get(current, ()) for current, guess in zip(isolated.current, isolated.predicted)])
runs = Counter()  # (lengths of the runs of errors in a song)
for _, correct in points.groupby("song").correct:
    runs.update(len(run) for run in "".join(" x"[not c] for c in correct).split())
# the runs of two errors or more: their errors, their sequences, and the error after each error
chained = errors[~(before & after)[~points.correct]]
chained_seen = np.array([guess in successors.get(current, ()) for current, guess in zip(chained.current, chained.predicted)])
sequences, followed, after_wrong, repeated = Counter(), Counter(), Counter(), Counter()
for _, song in points.groupby("song"):
    for start, end in ((m.start(), m.end()) for m in re.finditer("x{2,}", "".join(" x"[not c] for c in song.correct))):
        run = song.iloc[start:end]
        sequences[(run.current.iloc[0], tuple(run.true), tuple(run.predicted))] += 1
        # each error after an error: does it predict again the phrase predicted wrongly just before (repeated), or a successor of
        # this phrase (propagated), of the phrase really heard (the true phrase of the error before), of both, of neither
        for k in range(1, len(run)):
            heard, wrong, guess = run.true.iloc[k - 1], run.predicted.iloc[k - 1], run.predicted.iloc[k]
            follows_wrong, follows_heard = guess in successors.get(wrong, ()), guess in successors.get(heard, ())
            if guess == wrong:  # ([phrase heard before, the true and predicted phrases of the two errors, share of the repeated phrase after
                # the last two phrases heard in the train songs (%), and whether it is their most frequent successor])
                after_two = successors2.get((run.current.iloc[k - 1], heard), Counter())
                repeated[(run.current.iloc[k - 1], heard, wrong, run.true.iloc[k], guess, round(100 * after_two[guess] / max(sum(after_two.values()), 1)),
                          bool(after_two) and after_two.most_common(1)[0][0] == guess)] += 1
                followed["repeated"] += 1
                continue
            followed[("both" if follows_heard else "wrong") if follows_wrong else ("heard" if follows_heard else "neither")] += 1
            if follows_wrong:  # ([phrase heard before the first error, its true and predicted phrases, the same for the second, follows the heard phrase too])
                after_wrong[(run.current.iloc[k - 1], heard, wrong, run.true.iloc[k], guess, follows_heard)] += 1
statistics = dict(
    points=len(points), errors=len(errors), classes=sorted(per_class, key=lambda row: (row["recall"], -row["n"])),
    isolated=len(isolated),
    usual=int((isolated.predicted == isolated.usual).sum()), seen=int((seen & (isolated.predicted != isolated.usual)).sum()), unseen=int((~seen).sum()),
    found_by_usual=round(100 * float((points.true == points.usual).mean()), 1),
    # (the isolated errors after each phrase heard last, the most frequent first: its points, its isolated errors, and these errors by true and
    # predicted next phrase)
    contexts=[dict(current=current, n=int((points.current == current).sum()), errors=len(after),
                   pairs=[[*key, int(count)] for key, count in after.groupby(["true", "predicted"]).size().sort_values(ascending=False).items()])
              for current, after in sorted(isolated.groupby("current"), key=lambda group: -len(group[1]))],
    runs=dict(sorted(runs.items())),
    chained=dict(errors=len(chained), usual=int((chained.predicted == chained.usual).sum()),
                 seen=int((chained_seen & (chained.predicted != chained.usual)).sum()), unseen=int((~chained_seen).sum()),
                 # ([phrase heard before, phrases sung, phrases predicted, share of each phrase sung after the one before it (%), runs])
                 sequences=[[first, list(sung), list(guessed), [round(100 * successors.get(a, Counter())[b] / max(sum(successors.get(a, Counter()).values()), 1))
                                                                   for a, b in zip((first, *sung[:-1]), sung)], count]
                            for (first, sung, guessed), count in sequences.most_common()],
                 followed=dict(followed), after_wrong=[[*case, count] for case, count in after_wrong.most_common()],
                 repeated=[[*case, count] for case, count in repeated.most_common()]))

# ---- after an error, does the reservoir stay in a state that imposes its readout? On the frames of the phrase heard before
# each prediction point (song by song: the states of all the frames of all the songs do not fit in memory together)
frozen, kinds = [], {}
for part, part_states in state_chunks(reservoirs, songs, test_songs):
    for x, wave in zip(part_states, part):
        x = np.asarray(x, dtype=np.float64)
        frame_outputs, s = x @ Wout[:-1] + Wout[-1], songs[wave]
        guessed = classes[frame_outputs[s["points"].clip(0)].argmax(axis=1)]
        for k in range(1, len(s["points"])):
            start, point = s["starts"][k], s["points"][k]
            if start < 0 or point <= start:
                continue
            winners = classes[frame_outputs[start:point + 1].argmax(axis=1)]
            changes = np.nonzero(winners != winners[-1])[0]  # (the frames where the highest output is not the final prediction)
            right, before_right = guessed[k] == s["next"][k], guessed[k - 1] == s["next"][k - 1]
            kind = ("juste" if right else "erreur") + " après " + ("juste" if before_right else "erreur")
            if not right and not before_right:
                kind = "erreur répétée" if guessed[k] == guessed[k - 1] else (
                    "erreur propagée" if str(guessed[k]) in successors.get(str(guessed[k - 1]), ()) else "autre erreur après erreur")
            kinds[(wave, k)] = kind
            frozen.append(dict(kind=kind, heard=str(s["next"][k - 1]), first_is_final=bool(winners[0] == winners[-1]),
                               decided=(changes[-1] + 1) / len(winners) if len(changes) else 0.0, displacement=float(np.linalg.norm(x[point] - x[start])),
                               duration=(point - start + 1) * frame,  # (s, the duration of the phrase heard)
                               expected=str(guessed[k - 1])))  # (the phrase predicted at the point before: the one the reservoir expected)
frozen = pd.DataFrame(frozen)
frozen["displacement"] /= frozen.groupby("heard").displacement.transform("median")
after_error = frozen[frozen.kind.isin(["erreur répétée", "erreur propagée", "autre erreur après erreur"])]
after_right = frozen[frozen.kind == "erreur après juste"]
statistics["frozen"] = dict(
    groups=[dict(kind=kind, n=int((frozen.kind == kind).sum()), decided=round(100 * float(frozen[frozen.kind == kind].decided.median()), 1),
                 displacement=round(float(frozen[frozen.kind == kind].displacement.median()), 2),
                 first_is_final=round(100 * float(frozen[frozen.kind == kind].first_is_final.mean())))
            for kind in ["juste après juste", "erreur après juste", "juste après erreur", "erreur répétée", "erreur propagée", "autre erreur après erreur"]],
    after_error=dict(n=len(after_error), decided=round(100 * float(after_error.decided.median()), 1), displacement=round(float(after_error.displacement.median()), 2)),
    decided_p=float(mannwhitneyu(after_error.decided, after_right.decided).pvalue),
    displacement_p=float(mannwhitneyu(after_error.displacement, after_right.displacement).pvalue),
    repeated_p=float(wilcoxon(frozen[frozen.kind == "erreur répétée"].displacement - 1).pvalue))
# after an error, the phrase really heard short against the phrase predicted wrongly, and so expected? For each point after
# an error, the duration of the phrase heard divided by the median duration of the expected phrase (as a phrase heard over
# the test points), by group (right again, or an error repeated, propagated or other), with Mann-Whitney tests of each group
# of errors against the right predictions after an error; and, for each error, the rank of its duration among those of
# the right predictions after an error with the same phrase heard and the same phrase expected (MIN_SAME of them at least:
# 0 shorter than all, 1 longer than all), with Wilcoxon tests of these ranks against 0.5
usual_duration = frozen.groupby("heard").duration.median()
recovered = frozen[frozen.kind == "juste après erreur"]
ranks = {}
for row in frozen[frozen.kind.isin(["erreur répétée", "erreur propagée", "autre erreur après erreur"])].itertuples():
    same = recovered[(recovered.heard == row.heard) & (recovered.expected == row.expected)].duration
    if len(same) >= MIN_SAME:
        ranks[row.Index] = float(((same < row.duration).sum() + 0.5 * (same == row.duration).sum()) / len(same))
frozen["to_expected"] = frozen.duration / frozen.expected.map(usual_duration)
groups = []
for kind in ["juste après erreur", "erreur répétée", "erreur propagée", "autre erreur après erreur"]:
    group = frozen[(frozen.kind == kind) & frozen.to_expected.notna()]
    ranked = np.array([ranks[i] for i in group.index if i in ranks])
    groups.append(dict(kind=kind, n=len(group), values=[round(float(v), 3) for v in sorted(group.to_expected)], median=round(float(group.to_expected.median()), 2),
                       shorter=int((group.to_expected < 1).sum()),
                       p=float(mannwhitneyu(group.to_expected, frozen[(frozen.kind == "juste après erreur") & frozen.to_expected.notna()].to_expected).pvalue) if kind != "juste après erreur" else None,
                       ranked=len(ranked), rank=round(float(np.median(ranked)), 2) if len(ranked) else None, below=int((ranked < 0.5).sum()),
                       rank_p=float(wilcoxon(ranked - 0.5).pvalue) if len(ranked) >= 5 else None))
pairs = frozen[frozen.kind == "erreur répétée"].groupby(["heard", "expected"]).size().sort_values(ascending=False)
top_heard, top_expected = pairs.index[0]
statistics["expected"] = dict(groups=groups, pair=dict(heard=top_heard, expected=top_expected, repeated=int(pairs.iloc[0]),
                                                      recovered=int(((recovered.heard == top_heard) & (recovered.expected == top_expected)).sum()),
                                                      heard_seconds=round(float(usual_duration[top_heard]), 2), expected_seconds=round(float(usual_duration[top_expected]), 2)))
# the duration of the phrase heard before each point, divided by its median for the same phrase heard over the test
# points (1: the usual duration of this phrase): for each phrase heard, the durations before the errors (s), the
# distribution of the durations of all its points (s), the number of errors after a phrase shorter than its median, and a
# Mann-Whitney test of the relative durations against those before the right predictions (p adjusted over the phrases
# tested by Benjamini-Hochberg: q); and over all the phrases
frozen["relative_duration"] = frozen.duration / frozen.groupby("heard").duration.transform("median")
wrong, right = frozen[frozen.kind.str.startswith("erreur")], frozen[frozen.kind.str.startswith("juste")]
# (the distribution of durations: a Gaussian kernel density on their log, at DENSITY_POINTS durations from
# DENSITY_RANGE[0] to DENSITY_RANGE[1] s, its maximum 1)
density = lambda durations: [round(float(v), 3) for v in (lambda d: d / d.max())(gaussian_kde(np.log(durations))(np.linspace(*np.log(DENSITY_RANGE), DENSITY_POINTS)))]
by_class = []
for heard, before_errors in wrong.groupby("heard"):
    before_right = right[right.heard == heard].relative_duration
    testable = len(before_errors) >= 3 and len(before_right) >= 3
    by_class.append(dict(heard=heard, n=len(before_errors), n_right=len(before_right), seconds=round(float(frozen[frozen.heard == heard].duration.median()), 2),
                         # (each error: the duration of the phrase heard (s) and its kind, r repeated, p propagated, o other)
                         durations=[[round(float(v), 3), {"erreur répétée": "r", "erreur propagée": "p"}.get(kind, "o")]
                                    for v, kind in sorted(zip(before_errors.duration, before_errors.kind))],
                         median=round(float(before_errors.duration.median()), 3), shorter=int((before_errors.relative_duration < 1).sum()),
                         # (the distribution of the durations of the class over all its points)
                         density=density(frozen[frozen.heard == heard].duration),
                         p=float(mannwhitneyu(before_errors.relative_duration, before_right).pvalue) if testable else None))
tested = [c for c in by_class if c["p"] is not None]
p_values = np.array([c["p"] for c in tested])
by_p = p_values.argsort()
q_values = np.empty_like(p_values)  # (Benjamini-Hochberg: p * m / rank, made monotone from the largest p down)
q_values[by_p] = np.minimum.accumulate((p_values[by_p] * len(p_values) / np.arange(1, len(p_values) + 1))[::-1])[::-1].clip(max=1)
for c, q in zip(tested, q_values):
    c["q"] = float(q)
statistics["durations"] = dict(
    by_class=sorted(by_class, key=lambda c: -c["n"]),
    errors=dict(n=len(wrong), median=round(float(wrong.duration.median()), 3), shorter=int((wrong.relative_duration < 1).sum()), density=density(wrong.duration)),
    right=dict(n=len(right), median=round(float(right.duration.median()), 3), shorter=int((right.relative_duration < 1).sum())),
    all=dict(n=len(frozen), median=round(float(frozen.duration.median()), 3), density=density(frozen.duration)),
    p=float(mannwhitneyu(wrong.relative_duration, right.relative_duration).pvalue))

# ---- the principal components of the reservoir states at the prediction points of the test songs (the same rows as
# points), the states centred, or centred and scaled to unit variance: their coordinates on the first three, their
# position in the song (0 at the first point, 1 at the last), and, for each of the first PCA_COMPONENTS components, the
# share of its variance explained by the position (squared correlation) and by the phrase heard last or the next phrase
# (between-class variance over total variance, eta squared)
kept_states = [test_states[wave][songs[wave]["points"] >= 0] for wave in test_songs]
X = np.vstack(kept_states)
position = np.concatenate([np.linspace(0, 1, len(x)) if len(x) > 1 else np.zeros(len(x)) for x in kept_states])
# (s, the time since the start of the first phrase of the song)
elapsed = np.concatenate([(songs[wave]["points"][songs[wave]["points"] >= 0] - songs[wave]["starts"][1]) * frame for wave in test_songs])
eta2 = lambda values, labels: float(pd.Series(values).groupby(np.asarray(labels)).transform("mean").var() / np.var(values, ddof=1))
statistics["pca"] = dict(position=[round(float(v), 3) for v in position], elapsed=[round(float(v), 2) for v in elapsed],
                         current=points.current.tolist(), true=points.true.tolist(), correct=points.correct.tolist())
# (the states centred, or centred and divided by the standard deviation of each unit over the points, a unit that never
# varies left as it is)
centred, deviation = X - X.mean(axis=0), X.std(axis=0)
for scaling, Z in [("centred", centred), ("standardised", centred / np.where(deviation > 0, deviation, 1))]:
    U, singular, _ = np.linalg.svd(Z, full_matrices=False)
    components = U[:, :PCA_COMPONENTS] * singular[:PCA_COMPONENTS]
    statistics["pca"][scaling] = dict(
        explained=[round(float(v), 4) for v in (singular ** 2 / (singular ** 2).sum())[:PCA_COMPONENTS]],
        coordinates=[[round(float(v), 4) for v in row] for row in components[:, :3]],  # (4 decimals: the states are small)
        explained_by=[dict(position=round(float(np.corrcoef(c, position)[0, 1] ** 2), 3), current=round(eta2(c, points.current), 3),
                           true=round(eta2(c, points.true), 3)) for c in components.T])

# test 3: the history of the song replaced by that of a train song (transplant 1: the last phrase heard kept, 2: the last
# two), or by a zero state (the same phrases heard from a zero state)
donors = {}  # {label: [(train song, first frame of an occurrence of the phrase)]}
for wave in train_songs:
    for j in range(1, len(songs[wave]["points"])):
        if songs[wave]["starts"][j] > 0:
            donors.setdefault(str(songs[wave]["next"][j - 1]), []).append((wave, int(songs[wave]["starts"][j])))
rng = np.random.default_rng(SEED)
transplants, inputs = [], {key: [] for key in ("transplant1", "transplant2", "zero1", "zero2")}
for wave in test_songs:
    s, guessed = songs[wave], classes[(test_states[wave] @ Wout[:-1] + Wout[-1]).argmax(axis=1)]
    for k in range(2, len(s["points"])):
        start, previous_start, point = s["starts"][k], s["starts"][k - 1], s["points"][k]
        last, before_last = str(s["next"][k - 1]), str(s["next"][k - 2])  # (the labels of the phrases k and k - 1)
        if (wave, k) not in kinds or previous_start < 0 or last not in donors or before_last not in donors:
            continue
        inputs["zero1"].append(s["mfcc"][start:point + 1])
        inputs["zero2"].append(s["mfcc"][previous_start:point + 1])
        for d in range(DONORS):
            transplants.append(dict(kind=kinds[(wave, k)], true=str(s["next"][k]), predicted=str(guessed[k]), donor=d))
            for key, label, keep_from in (("transplant1", last, start), ("transplant2", before_last, previous_start)):
                donor, donor_start = donors[label][rng.integers(len(donors[label]))]
                inputs[key].append(np.vstack([songs[donor]["mfcc"][:donor_start], s["mfcc"][keep_from:point + 1]]))
predicted_by = {}
for key, series in inputs.items():  # (the prediction from the last state of each run, the runs of similar lengths together)
    order, last_states = np.argsort([len(x) for x in series]), np.zeros((len(series), Wout.shape[0] - 1))
    for i in range(0, len(order), 64):
        for j, run in zip(order[i:i + 64], states(reservoirs, [series[j] for j in order[i:i + 64]])):
            last_states[j] = np.asarray(run[-1], dtype=np.float64)
    predicted_by[key] = classes[(last_states @ Wout[:-1] + Wout[-1]).argmax(axis=1)].astype(str)
transplants = pd.DataFrame(transplants).assign(transplant1=predicted_by["transplant1"], transplant2=predicted_by["transplant2"])
transplants["right"] = transplants.true == transplants.predicted
kept = transplants[transplants.donor == 0]  # (one row per point: the zero states do not depend on the donor)
statistics["transplant"] = dict(
    donors=DONORS, accuracy=round(100 * float(transplants.right.mean()), 1),
    accuracies={key: round(100 * float((transplants[key] == transplants.true).mean()), 1) for key in ("transplant1", "transplant2")} |
               {key: round(100 * float((predicted_by[key] == kept.true.to_numpy()).mean()), 1) for key in ("zero1", "zero2")},
    groups=[dict(kind=kind, n=int((kept.kind == kind).sum()),
                 **{f"{key}_{name}": round(100 * float(value), 1)
                    for key in ("transplant1", "transplant2")
                    for name, value in (("corrected", (group[key] == group.true)[~group.right].mean() if (~group.right).any() else np.nan),
                                        ("broken", (group[key] != group.true)[group.right].mean() if group.right.any() else np.nan),
                                        ("unchanged", (group[key] == group.predicted).mean()))
                    if not np.isnan(value)})
            for kind, group in transplants.groupby("kind")])

# each song shown: its outputs at every frame, its prediction points, its phrases, its spectrogram and its audio
colors = phrase_colors()
_, audio_dir = download_canary_if_needed()
paths = {p.name: p for p in audio_dir.rglob("*.wav")}
ASSETS.mkdir(parents=True, exist_ok=True)
index = []
for k, wave in enumerate(shown):
    (_, (states,)), = state_chunks(reservoirs, songs, [wave])
    outputs = np.asarray(states, dtype=np.float64) @ Wout[:-1] + Wout[-1]
    points = [dict(t=round(float(point * frame), 3), predicted=str(classes[outputs[point].argmax()]), true=str(true))
              for point, true in zip(songs[wave]["points"], songs[wave]["next"]) if point >= 0]
    # vertical range from the first phrase on: before it, the readout extrapolates far on the states of the start
    low, high = np.percentile(outputs[int(songs[wave]["next_phrases"][0][0] / frame):], [0.5, 99.5])
    audio, rate = sf.read(paths[wave], dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    power = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP)) ** 2
    bins = int(MAX_HZ / (rate / N_FFT)) + 1
    image = io.BytesIO()
    plt.imsave(image, np.flipud(10 * np.log10(power[:bins] / power[:bins].max() + 1e-12)), cmap="magma",
               vmin=-DB_RANGE, vmax=0, format="webp", pil_kwargs={"quality": 80})
    clip = resample_poly(audio, RATE, rate).astype(np.float32)
    sf.write(ASSETS / f"{k}.ogg", 0.9 * clip / max(np.abs(clip).max(), 1e-9), RATE, format="OGG", subtype="VORBIS")
    data = dict(frame=frame, duration=round(len(audio) / rate, 3), image_hz=round(bins * rate / N_FFT, 1),
                spectrogram="data:image/webp;base64," + base64.b64encode(image.getvalue()).decode(),
                range=[round(float(low), 3), round(float(high), 3)], points=points,
                phrases=[[round(float(s), 3), round(float(e), 3), str(label)] for s, e, label in songs[wave]["next_phrases"]],
                outputs={str(label): np.round(outputs[:, c], 2).tolist() for c, label in enumerate(classes)})
    (ASSETS / f"{k}.js").write_text(f"window.SONG_DATA[{k}] = {json.dumps(data, separators=(',', ':'))};\n")
    index.append(dict(wave=wave, accuracy=round(100 * accuracy[wave], 1), phrases=len(songs[wave]["next_phrases"]),
                      correct=sum(p["predicted"] == p["true"] for p in points), predicted=len(points)))
    print(f"{k}: {wave}, {accuracy[wave]:.0%} of {len(points)} next phrases", flush=True)

model = dict(name=MODEL, size=SIZE, variant=VARIANT, seed=SEED, test_songs=len(test_songs),
             mean=round(100 * float(np.mean(list(accuracy.values()))), 1),
             seeds=[round(100 * float(evaluated.accuracy.mean()), 1), int(evaluated.seed.nunique())] if len(evaluated) else None)
page = (Path(__file__).with_name("readout_chant_template.html").read_text()
        .replace("/*SONGS*/", json.dumps(index, ensure_ascii=False)).replace("/*MODEL*/", json.dumps(model)).replace("/*STATISTICS*/", json.dumps(statistics, ensure_ascii=False))
        .replace("/*CLASSES*/", json.dumps([str(c) for c in classes])).replace("/*COLORS*/", json.dumps({str(c): colors.get(str(c), "#888888") for c in classes}))
        .replace("/*VERSION*/", str(int(time.time()))))  # (in the addresses of the files: read again after each run)
PAGE.write_text(page)
print(f"{PAGE}: {len(index)} songs")
