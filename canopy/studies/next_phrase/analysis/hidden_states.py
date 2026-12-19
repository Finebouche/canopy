"""
Hidden states of the reservoirs of the next phrase, tested as the HVC neurons of Cohen et al. 2020 ("Hidden neural
states underlie canary song syntax", Nature 582: 539-544): does the activity of a unit during a phrase depend on the
phrases sung before it (or after it), up to four phrases away?

As in their Methods ("Seeking ROIs with sequence correlations", step 2): the signal of a unit during a phrase, here its
mean state over the frames of the phrase (they sum the fluorescence of a neuron over the phrase), is compared between
the occurrences of a phrase type (the target) that differ by the identity of the k-th phrase before it (past) or after
it (future), with a one-way ANOVA. For k >= 2, the phrases in between are fixed: one test per sequence of intermediate
phrases found in at least 10 % of the occurrences of the target. A third direction, "future given past", tests the
future with the phrase sung just before the target fixed as well: the next phrase depends on the previous one (the
syntax), so a signal that differs with the next phrase could otherwise reflect the previous phrase only. A test needs
10 occurrences, in contexts of 2
occurrences at least (theirs: 10 repeats, no context of a single song). START and END count as contexts. Their control
of the durations is repeated ("controlled": the ANOVA on the residuals of a linear regression of the signal on the
duration of the target, its time in the song and the durations of the intermediate phrases).

A unit of a reservoir is not a sparse HVC neuron: each one is tested in every phrase type, so the fraction of the units
with one significant test at least says nothing (5 % of the tests are significant by chance). The result is the
fraction of the (unit, test) pairs with P < ALPHA, for each order and direction, against three references:
  - "shuffled <signal>": for each signal, the same tests with the contexts permuted between the songs (the songs with
    the same number of occurrences exchange their contexts, canopy.studies.next_phrase.analysis.context_tests.permuted_codes:
    the chance level of this signal, ALPHA if its occurrences were independent). Until 2026-12-19 a single "shuffled"
    control, the states of the reservoir on the whole song with the contexts permuted between the occurrences, was
    the reference of every signal, the mean MFCC included;
  - "current phrase only": the same reservoir run on the frames of the target phrase alone, from a zero state. What
    remains there comes from the sound of the phrase itself (the canary sings it differently after different phrases),
    not from a memory of the reservoir;
  - "mfcc": the mean MFCC of the target phrase (the 13 inputs, no reservoir).
The reservoir is that of the best trial of the study of MODEL and SIZE (CANOPY_WITH_CALLS and CANOPY_LEAKY_RESERVOIRS as
for the studies), drawn with SEED, run on the test songs only.

Results, in outputs/next_phrase/audio/analysis/: <prefix of the study><model>_<size>_hidden_states_tests.csv (one row per test
and signal: direction, order, target, intermediate phrases, occurrences, contexts, median time and syllables between the
context phrase and the target, fraction of the units with P < ALPHA raw and controlled, their mean eta2) and
..._hidden_states_summary.csv (the same by signal, direction and order, weighted by the units tested).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.hidden_states [model] [size]
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, state_chunks, states
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.syllable_labels.task import COUNTS
from canopy.studies.next_phrase.analysis.context_tests import permuted_codes
from canopy.studies.next_phrase.audio.task import END, START, load_task_dataset

MODEL, SIZE = "random_ei", 1000
SEED = 0
ORDERS = (1, 2, 3, 4)
ALPHA = 0.05
MIN_OCCURRENCES = 10  # (of the target, in a test)
MIN_CONTEXT = 2  # (occurrences of a context, the others left out)
MIN_INTERMEDIATE = 0.1  # (share of the occurrences of the target with a sequence of intermediate phrases, to test it)
PHRASES_PER_RUN = 256  # (phrases of similar lengths run together, for the reservoir on the current phrase only)


def anova(signals, contexts):
    """One-way ANOVA of each column of signals (occurrences, units) between the contexts (occurrences,): (P values,
    eta2: share of the variance between the contexts), NaN for a constant column."""
    labels, codes = np.unique(contexts, return_inverse=True)
    grand = signals.mean(axis=0)
    total = ((signals - grand) ** 2).sum(axis=0)
    between = sum((codes == g).sum() * (signals[codes == g].mean(axis=0) - grand) ** 2 for g in range(len(labels)))
    within = total - between
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (between / (len(labels) - 1)) / (within / (len(signals) - len(labels)))
        return f_distribution.sf(statistic, len(labels) - 1, len(signals) - len(labels)), between / total


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    size = int(sys.argv[2]) if len(sys.argv) > 2 else SIZE
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))

    # the phrases of the test songs: label, times, frames (from the first frame of the phrase to its prediction point,
    # the last frame without audio after the phrase) and number of syllables
    counts = pd.read_csv(COUNTS).set_index(["wave", "phrase"])["n_syllables"]
    phrases = pd.DataFrame([dict(wave=w, index=k, label=label, start=start, end=end, first=songs[w]["starts"][k + 1],
                                 last=max(songs[w]["points"][k + 1], songs[w]["starts"][k + 1]), syllables=counts[(w, k)])
                            for w in test_songs for k, (start, end, label) in enumerate(songs[w]["next_phrases"])])
    print(f"{len(test_songs)} test songs, {len(phrases)} phrases, {phrases.label.nunique()} phrase types", flush=True)

    # signals of each phrase (phrases, units): the mean state of the reservoir run on the whole song, of the reservoir
    # run on the phrase alone from a zero state, and the mean MFCC
    units = states(reservoirs, [songs[test_songs[0]]["mfcc"][:1]])[0].shape[1]  # (the size rounded up to a multiple of the 13 MFCC)
    signals = {name: np.zeros((len(phrases), width)) for name, width in
               [("whole song", units), ("current phrase only", units), ("mfcc", songs[test_songs[0]]["mfcc"].shape[1])]}
    rows_of = phrases.groupby("wave").indices
    for part, part_states in state_chunks(reservoirs, songs, test_songs):
        for w, x in zip(part, part_states):
            for row in rows_of[w]:
                first, last = phrases.at[row, "first"], phrases.at[row, "last"]
                signals["whole song"][row] = np.asarray(x[first:last + 1], dtype=np.float64).mean(axis=0)
                signals["mfcc"][row] = songs[w]["mfcc"][first:last + 1].mean(axis=0)
    by_length = np.argsort((phrases["last"] - phrases["first"]).to_numpy(), kind="stable")
    for i in range(0, len(by_length), PHRASES_PER_RUN):
        rows = by_length[i:i + PHRASES_PER_RUN]
        runs = states(reservoirs, [songs[phrases.at[r, "wave"]]["mfcc"][phrases.at[r, "first"]:phrases.at[r, "last"] + 1] for r in rows])
        for r, x in zip(rows, runs):
            signals["current phrase only"][r] = np.asarray(x, dtype=np.float64).mean(axis=0)
    # (each signal has its own control, "shuffled <signal>": the same values, the contexts permuted between the songs in
    # each test, canopy.studies.next_phrase.analysis.context_tests.permuted_codes; before 2026-12-19, a single "shuffled"
    # control, the whole-song states with the contexts permuted between the occurrences, was compared to every signal)
    for name in list(signals):
        signals[f"shuffled {name}"] = signals[name]

    # the tests: for each direction, order and target phrase type, the occurrences of the target grouped by their
    # intermediate phrases, and the context of each occurrence (the k-th phrase before or after it)
    labels_of = {w: [START] + [label for _, _, label in songs[w]["next_phrases"]] + [END] for w in test_songs}
    rng = np.random.default_rng(SEED)
    tests = []
    for direction, step, past_fixed in (("past", -1, False), ("future", 1, False), ("future given past", 1, True)):
        for order in ORDERS:
            for target, occurrences in phrases.groupby("label"):
                found = []  # ((row, intermediate phrases, context, row of the context phrase or None for START and END))
                for row, w, k in zip(occurrences.index, occurrences["wave"], occurrences["index"]):
                    position = k + 1 + step * order  # (in labels_of: the phrase k is at k + 1)
                    if 0 <= position < len(labels_of[w]):
                        # (the intermediate phrases, then the previous phrase if it is fixed too)
                        between = tuple(labels_of[w][k + 1 + step * j] for j in range(1, order)) + (labels_of[w][k],) * past_fixed
                        found.append((row, between, labels_of[w][position], row + step * order if 0 < position < len(labels_of[w]) - 1 else None))
                for between, share in Counter(b for _, b, _, _ in found).items():
                    kept = [(row, context, other) for row, b, context, other in found if b == between]
                    if share < MIN_INTERMEDIATE * len(occurrences):
                        continue
                    sizes = Counter(context for _, context, _ in kept)
                    kept = [(row, context, other) for row, context, other in kept if sizes[context] >= MIN_CONTEXT]
                    if len(kept) < MIN_OCCURRENCES or len({context for _, context, _ in kept}) < 2:
                        continue
                    rows = np.array([row for row, _, _ in kept])
                    contexts = np.array([context for _, context, _ in kept])
                    # time and syllables from the context phrase to the target (past: end of the context to end of the
                    # target; future: start of the target to start of the context), START and END left out
                    spans = [(phrases.at[row, "end"] - phrases.at[other, "end"], phrases.loc[other + 1:row, "syllables"].sum()) if step < 0
                             else (phrases.at[other, "start"] - phrases.at[row, "start"], phrases.loc[row:other - 1, "syllables"].sum())
                             for row, _, other in kept if other is not None]
                    # confounds of Cohen et al.: duration of the target, its time in the song, durations of the
                    # intermediate phrases; the ANOVA "controlled" is that of the residuals of their linear regression
                    confounds = [np.ones(len(rows)), (phrases.loc[rows, "end"] - phrases.loc[rows, "start"]).to_numpy(), phrases.loc[rows, "start"].to_numpy()]
                    confounds += [(phrases.loc[rows + step * j, "end"].to_numpy() - phrases.loc[rows + step * j, "start"].to_numpy()) for j in range(1, order)]
                    confounds = np.column_stack(confounds)
                    songs_of_rows = phrases.loc[rows, "wave"].to_numpy()
                    for name, values in signals.items():
                        if name.startswith("shuffled"):
                            codes = np.unique(contexts, return_inverse=True)[1]
                            tested = permuted_codes(codes, songs_of_rows, rng, 1)[0]
                        else:
                            tested = contexts
                        p_raw, eta_raw = anova(values[rows], tested)
                        residuals = values[rows] - confounds @ np.linalg.lstsq(confounds, values[rows], rcond=None)[0]
                        p_controlled, eta_controlled = anova(residuals, tested)
                        tests.append(dict(signal=name, direction=direction, order=order, target=target, intermediate=" ".join(between),
                                          occurrences=len(rows), contexts=len(set(contexts)), units=int(np.isfinite(p_raw).sum()),
                                          seconds=np.median([s for s, _ in spans]) if spans else np.nan,
                                          syllables=np.median([n for _, n in spans]) if spans else np.nan,
                                          significant=np.nanmean(p_raw < ALPHA), eta2=np.nanmean(eta_raw),
                                          significant_controlled=np.nanmean(p_controlled < ALPHA), eta2_controlled=np.nanmean(eta_controlled)))
    tests = pd.DataFrame(tests)

    summary = tests.groupby(["signal", "direction", "order"], sort=False).apply(lambda g: pd.Series(dict(
        tests=len(g), occurrences=g.occurrences.median(), seconds=g.seconds.median(), syllables=g.syllables.median(),
        significant=np.average(g.significant, weights=g.units), significant_controlled=np.average(g.significant_controlled, weights=g.units),
        eta2=np.average(g.eta2, weights=g.units), eta2_controlled=np.average(g.eta2_controlled, weights=g.units)))).reset_index()
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string(index=False))
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{PREFIXES['next_phrase']}{model}_{size}_hidden_states"
    tests.to_csv(folder / f"{name}_tests.csv", index=False)
    summary.to_csv(folder / f"{name}_summary.csv", index=False)
    print("Saved to", folder / f"{name}_tests.csv", "and", folder / f"{name}_summary.csv")
