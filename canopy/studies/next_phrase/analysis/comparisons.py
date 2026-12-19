"""
The main comparison of the article, the network on the audio against the models of the annotations, on the ten
canaries, with its uncertainties kept apart:
  - between seeds: the standard deviation of the accuracy over the seeds of a network (from the CSV of the evaluations,
    10 seeds);
  - between test songs: the 95 % interval of a paired bootstrap of the test songs (BOOTSTRAPS resamplings, the points of
    a song together, the same songs for both models), on the accuracy averaged over the seeds of each model, from the
    predictions point by point (canopy.studies.next_phrase.analysis.label_predictions for the annotations,
    canopy.studies.next_phrase.analysis.anticipation for the audio, at the annotated ends and at the corrected ones);
  - between canaries: the spread of the gains over the ten canaries.

For each canary and each model of the annotations ("labels", "labels and durations", "syllables", "n-gram", "pst"), and
for the best of them on the test songs (a choice favourable to the annotations), the gain of the audio in points, on
all the points ("all"), on the transitions between two phrases only ("internal": neither the prediction of the first
phrase nor the end of the song), without the ends of the songs ("without ends"), and the gain in macro-F1 over the
classes. The audio is that of the evaluations (CSV, 10 seeds) and, where its predictions are available, the network of
the corrected protocol ("corrected end": no input of the next phrase, canopy.preprocessing.preprocessing.prediction_times) and
of the annotated one ("annotated end"), 5 seeds, from canopy.studies.next_phrase.analysis.anticipation.

Results: outputs/next_phrase/audio/analysis/comparisons.csv (one row per canary, model of the annotations, audio and
subset of points: accuracies, gain, its interval, the seeds) and comparisons_summary.csv (by model of the annotations,
audio and subset: median, minimum and maximum of the gains over the canaries, the canaries with a positive gain, those
whose interval excludes zero).
Usage: python -m canopy.studies.next_phrase.analysis.comparisons
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from canopy.settings import outputs_dir
from canopy.studies.next_phrase.analysis.annotations import CANARIES, prefix

BOOTSTRAPS = 2000
MODELS = ("labels", "labels and durations", "syllables", "n-gram", "pst")
SUBSETS = {"all": lambda p: np.ones(len(p), bool), "internal": lambda p: (p.kind == "internal").to_numpy(),
           "without ends": lambda p: (p.kind != "end").to_numpy()}
ANALYSIS = outputs_dir("next_phrase", "analysis")


def audio_csv(canary):
    """Accuracy, its standard deviation over the seeds, and the seeds of the network on the audio of the evaluation
    (random_ei, 1000 units, leak, raw MFCC: the CSV of canopy.studies.next_phrase.audio.evaluation)."""
    calls = "calls_" if canary == "marron1" else ""
    table = pd.read_csv(outputs_dir("next_phrase", "performances") / f"{prefix(canary)}next_phrase_{calls}leak_hpo.csv")
    table = table[(table.condition == "random_ei") & (table.network_size == 1000)]
    return {metric: (100 * table[metric].mean(), 100 * table[metric].std(), len(table))
            for metric in ("accuracy", "accuracy_skip_last", "f1_macro")}


def labels_csv(canary, model):
    """The same for a model of the annotations (seed standard deviation 0 for the n-gram and the PST)."""
    calls = "calls_" if canary == "marron1" else ""
    folder = outputs_dir("next_phrase_labels", "performances")
    if model == "n-gram":
        table = pd.read_csv(outputs_dir("next_syllable", "performances") / f"{prefix(canary)}next_syllable_{calls}ngrams.csv")
        table = table[table.input == "phrases"]
        return {"accuracy": (100 * table.loc[table.cv_accuracy.idxmax(), "test_accuracy"], 0.0, 1)}
    if model == "pst":
        row = pd.read_csv(folder / f"{prefix(canary)}next_phrase_{calls}pst.csv").iloc[0]
        return {metric: (100 * row[metric], 0.0, 1) for metric in ("accuracy", "accuracy_skip_last", "f1_macro")}
    path = {"labels": folder / f"{prefix(canary)}next_phrase_labels_{calls}leak_hpo.csv",
            "labels and durations": folder / f"{prefix(canary)}next_phrase_labels_{calls}durations_leak_hpo.csv",
            "syllables": outputs_dir("next_syllable", "performances") / f"{prefix(canary)}next_syllable_{calls}phrases_leak_hpo.csv"}[model]
    table = pd.read_csv(path)
    table = table[(table.condition == "random_ei") & (table.network_size == 1000)]
    return {metric: (100 * table[metric].mean(), 100 * table[metric].std(), len(table))
            for metric in ("accuracy", "accuracy_skip_last", "f1_macro")}


def correctness(points, model_column="model"):
    """{model: (points,) share of the seeds whose prediction is right at each test point}, the points in the order of
    (wave, index)."""
    points = points.assign(right=(points.predicted.astype(str) == points.next.astype(str)).astype(float))
    return {model: group.groupby(["wave", "index"]).right.mean() for model, group in points.groupby(model_column)}


def macro_f1(points):
    """{model: macro-F1 averaged over the seeds}."""
    return {model: np.mean([f1_score(g.next.astype(str), g.predicted.astype(str), average="macro", zero_division=0)
                            for _, g in group.groupby("seed")]) for model, group in points.groupby("model")}


def paired_bootstrap(a, b, songs, rng, n=BOOTSTRAPS):
    """(difference of the means of a and b, 95 % interval) resampling the songs (the points of a song together)."""
    names, codes = np.unique(songs, return_inverse=True)
    sums_a, sums_b, sizes = (np.bincount(codes, weights=x, minlength=len(names)) for x in (a, b, np.ones(len(a))))
    draws = rng.integers(len(names), size=(n, len(names)))
    differences = (sums_a[draws].sum(axis=1) - sums_b[draws].sum(axis=1)) / sizes[draws].sum(axis=1)
    return (a.mean() - b.mean()), np.percentile(differences, [2.5, 97.5])


def compare_canary(canary, rng):
    """Rows of comparisons.csv for a canary."""
    rows = []
    labels_path = outputs_dir("next_phrase_labels", "performances") / f"{prefix(canary)}next_phrase_label_models_points.csv.gz"
    calls = "calls_" if canary == "marron1" else ""
    audio_path = ANALYSIS / f"{prefix(canary)}next_phrase_{calls}leak_random_ei_1000_anticipation_points.csv.gz"
    audio = {"evaluation": audio_csv(canary)}
    label_points = pd.read_csv(labels_path, dtype={"current": str, "next": str, "predicted": str}) if labels_path.exists() else None
    audio_points = None
    if audio_path.exists():
        audio_points = pd.read_csv(audio_path, dtype={"current": str, "next": str, "predicted": str})
        audio_points = audio_points[audio_points.condition.isin(["annotated end", "corrected end"])].rename(columns={"phrase_index": "index"})
        audio_points["model"] = audio_points.condition
    csv = {model: labels_csv(canary, model) for model in MODELS}
    best_model = max(MODELS, key=lambda model: csv[model]["accuracy"][0])
    for model in (*MODELS, "best"):
        name = best_model if model == "best" else model
        for audio_name in ("evaluation", "annotated end", "corrected end"):
            for subset, select in SUBSETS.items():
                row = dict(canary=canary, model=model, chosen=name, audio=audio_name, subset=subset)
                if audio_name == "evaluation":
                    metric = {"all": "accuracy", "without ends": "accuracy_skip_last"}.get(subset)
                    if metric is None or metric not in csv[name]:
                        continue
                    a, b = audio["evaluation"][metric], csv[name][metric]
                    row.update(audio_accuracy=a[0], audio_sd_seeds=a[1], audio_seeds=a[2], model_accuracy=b[0], model_sd_seeds=b[1],
                               model_seeds=b[2], gain=a[0] - b[0])
                    if subset == "all" and "f1_macro" in csv[name]:
                        row["gain_f1_macro"] = 100 * (audio["evaluation"]["f1_macro"][0] - csv[name]["f1_macro"][0]) / 100
                    rows.append(row)
                    continue
                if audio_points is None or label_points is None:
                    continue
                pa = audio_points[audio_points.model == audio_name]
                pb = label_points[label_points.model == name]
                ca, cb = correctness(pa)[audio_name], correctness(pb)[name]
                joined = pd.concat([ca.rename("a"), cb.rename("b")], axis=1, join="inner")
                kinds = pb.drop_duplicates(["wave", "index"]).set_index(["wave", "index"]).kind.reindex(joined.index)
                mask = select(pd.DataFrame(dict(kind=kinds.to_numpy())))
                joined = joined[mask]
                gain, (low, high) = paired_bootstrap(joined.a.to_numpy(), joined.b.to_numpy(), joined.index.get_level_values(0).to_numpy(), rng)
                row.update(audio_accuracy=100 * joined.a.mean(), audio_seeds=pa.seed.nunique(), model_accuracy=100 * joined.b.mean(),
                           model_seeds=pb.seed.nunique(), points=len(joined), songs=joined.index.get_level_values(0).nunique(),
                           gain=100 * gain, low=100 * low, high=100 * high)
                if subset == "all":
                    row["gain_f1_macro"] = 100 * (macro_f1(pa)[audio_name] - macro_f1(pb)[name])
                rows.append(row)
    return rows


def summary_of(table):
    """By model of the annotations, audio and subset: the gains over the canaries."""
    return table.groupby(["model", "audio", "subset"], sort=False).apply(lambda g: pd.Series(dict(
        canaries=len(g), median_gain=g.gain.median(), min_gain=g.gain.min(), max_gain=g.gain.max(),
        positive=int((g.gain > 0).sum()), interval_above_zero=int((g.low > 0).sum()) if "low" in g and g.low.notna().any() else np.nan,
        median_gain_f1_macro=g.gain_f1_macro.median() if "gain_f1_macro" in g else np.nan))).reset_index()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    table = pd.DataFrame([row for canary in CANARIES for row in compare_canary(canary, rng)])
    summary = summary_of(table)
    pd.set_option("display.width", 250)
    print(table[(table.model == "best")].round(2).to_string(index=False))
    print(summary.round(2).to_string(index=False))
    table.to_csv(ANALYSIS / "comparisons.csv", index=False)
    summary.to_csv(ANALYSIS / "comparisons_summary.csv", index=False)
    print("Saved to", ANALYSIS / "comparisons.csv")
