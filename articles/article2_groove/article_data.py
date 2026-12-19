"""
Data of the figures and of the numbers of the article (article.tex and article_fr.tex), read from the results of the
studies in outputs/ (no page of visualisations/ is read), written in data/:
  - canaries.csv: for each of the ten canaries, the test accuracy of the network on the audio (random_ei, 1000 units with
    leak, mean and standard deviation over its 10 seeds), of the four models of the annotations (the same network on
    the labels, on the labels and durations, on the syllables, 10 seeds each, and the n-gram chosen by the
    cross-validation) and of the probabilistic suffix tree (PST), the best of them on the test songs and the gain of the
    audio; and, where the predictions point by point are available
    (canopy.studies.next_phrase.analysis.comparisons), the gain with the corrected boundaries and its 95 % interval from the
    paired bootstrap of the test songs, on all the points and on the transitions between two phrases only;
  - splits.csv: the gain of the network on the audio over the most frequent continuation of the last two labels, with
    the test songs drawn at random, whole test days drawn at random, and the last days in test
    (canopy.studies.next_phrase.analysis.splits);
  - context.csv: the tests of the dependence of the sound of a phrase on its context
    (canopy.studies.next_phrase.analysis.context_tests, source "sound", corrected boundaries): by canary, direction and order,
    the share of the (MFCC, test) pairs with P < 0.05 by the permutation of the contexts between the songs, between the
    songs of the same day, and after the correction of Benjamini-Hochberg, the median omega2, and the decoding of the
    context from the 13 mean MFCC (balanced accuracy above chance, share of the tests where it is significant);
  - anticipation.csv: the accuracy of each input at each horizon before the end of the phrase, on the common points
    (canopy.studies.next_phrase.analysis.anticipation);
  - branch_points.csv: the gains of each acoustic family over the annotations at the branch points, pooled by canary,
    with and without the day of recording in the annotations (canopy.studies.next_phrase.analysis.branch_points);
  - rank.csv: the error of the audio network and of the n-gram by rank of the target phrase in the song;
  - numbers_en.tex and numbers_fr.tex: the numbers quoted in the text, as macros (\\Name), formatted for each language.
Usage (from the root of the repository): python articles/article2_groove/article_data.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent / "data"
OUTPUTS = ROOT / "outputs" / "next_phrase"
ANALYSIS = OUTPUTS / "audio" / "analysis"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
WITH_AUDIO = ["marron1", "llb3", "llb11", "llb16"]  # (the canaries whose audio is public: the analyses that need it)


def prefix(canary):
    return "" if canary == "marron1" else f"{canary}_"


def study(canary):
    """Prefix of the studies of the next phrase from the audio of a canary (with the calls for marron1)."""
    return prefix(canary) + "next_phrase_" + ("calls_" if canary == "marron1" else "")


FOLDER.mkdir(exist_ok=True)
numbers = {}  # (name: value, or (value, decimals))


def number(name, value, decimals=1):
    numbers[name] = (value, decimals)


# ---- canaries.csv
comparisons = pd.read_csv(ANALYSIS / "comparisons.csv")
rows = []
for x, canary in enumerate(CANARIES):
    table = comparisons[comparisons.canary == canary]
    row = dict(x=x, canary=canary)
    evaluation = table[(table.audio == "evaluation") & (table.subset == "all")].set_index("model")
    row["audio"], row["audio_sd"] = evaluation.loc["labels", "audio_accuracy"], evaluation.loc["labels", "audio_sd_seeds"]
    for model, key in (("labels", "labels"), ("labels and durations", "durations"), ("syllables", "syllables"), ("n-gram", "ngram"), ("pst", "pst")):
        row[key], row[key + "_sd"] = evaluation.loc[model, "model_accuracy"], evaluation.loc[model, "model_sd_seeds"]
    row["best_other"] = max(row[k] for k in ("labels", "durations", "syllables", "ngram", "pst"))
    row["best_model"] = evaluation.loc["best", "chosen"]
    row["gain"] = row["audio"] - row["best_other"]
    row["gain_pst"] = row["audio"] - row["pst"]
    row["gain_f1_macro"] = evaluation.loc["best", "gain_f1_macro"]
    for subset, key in (("all", ""), ("internal", "_internal")):
        corrected = table[(table.audio == "corrected end") & (table.subset == subset) & (table.model == "best")]
        annotated = table[(table.audio == "annotated end") & (table.subset == subset) & (table.model == "best")]
        if len(corrected):
            row["corrected" + key], row["corrected_gain" + key] = corrected.audio_accuracy.iloc[0], corrected.gain.iloc[0]
            row["corrected_low" + key], row["corrected_high" + key] = corrected.low.iloc[0], corrected.high.iloc[0]
        if len(annotated):
            row["annotated" + key], row["annotated_gain" + key] = annotated.audio_accuracy.iloc[0], annotated.gain.iloc[0]
    rows.append(row)
canaries = pd.DataFrame(rows)
canaries.to_csv(FOLDER / "canaries.csv", index=False)
print(canaries.round(2).to_string(index=False))
number("GainMedian", canaries.gain.median())
number("GainMin", canaries.gain.min())
number("GainMax", canaries.gain.max())
number("GainPstMedian", canaries.gain_pst.median())
number("GainPstMin", canaries.gain_pst.min())
number("GainPstMax", canaries.gain_pst.max())
number("GainFOneMedian", canaries.gain_f1_macro.median())
number("AudioMin", canaries.audio.min())
number("AudioMax", canaries.audio.max())
number("AudioSdMax", canaries.audio_sd.max())
number("GainNgramMin", (canaries.audio - canaries.ngram).min())
number("GainNgramMax", (canaries.audio - canaries.ngram).max())
number("GainDurationsMin", (canaries.audio - canaries.durations).min())
number("GainDurationsMax", (canaries.audio - canaries.durations).max())
number("DurationsOverLabelsMin", (canaries.durations - canaries.labels).min())
number("DurationsOverLabelsMax", (canaries.durations - canaries.labels).max())
summary = pd.read_csv(ANALYSIS / "comparisons_summary.csv")
skip = summary[(summary.model == "best") & (summary.audio == "evaluation") & (summary.subset == "without ends")]
number("GainWithoutEndsMedian", skip.median_gain.iloc[0])
with_ci = canaries.dropna(subset=["corrected_gain"])
number("CiCanaries", len(with_ci), 0)
number("CorrectedGainMin", with_ci.corrected_gain.min())
number("CorrectedGainMax", with_ci.corrected_gain.max())
number("CorrectedLowMin", with_ci.corrected_low.min())
if "corrected_gain_internal" in with_ci:
    number("InternalGainMin", with_ci.corrected_gain_internal.min())
    number("InternalGainMax", with_ci.corrected_gain_internal.max())
    number("InternalLowMin", with_ci.corrected_low_internal.min())
marron1 = canaries.set_index("canary").loc["marron1"]
number("MarronAnnotated", marron1.annotated)
number("MarronCorrected", marron1.corrected)

# ---- splits.csv
rows = []
for canary in WITH_AUDIO:
    path = ANALYSIS / f"{study(canary)}leak_splits.csv"
    if not path.exists():
        continue
    table = pd.read_csv(path)
    accuracy = table.pivot_table(index=["split", "seed"], columns="predictor", values="accuracy") * 100
    for (split, seed), values in accuracy.iterrows():
        rows.append(dict(canary=canary, split=split, seed=seed, gain=values["random_ei 1000"] - values["order 2"],
                         audio=values["random_ei 1000"], order2=values["order 2"]))
splits = pd.DataFrame(rows)
splits.to_csv(FOLDER / "splits.csv", index=False)
if len(splits):
    means = splits.groupby(["canary", "split"]).gain.mean().unstack()
    print(means.round(2))
    number("SplitCanaries", len(means), 0)
    number("SplitSongsMin", means["songs at random"].min())
    number("SplitSongsMax", means["songs at random"].max())
    number("SplitDaysMin", means["days at random"].min())
    number("SplitDaysMax", means["days at random"].max())
    number("SplitLastMin", means["last days"].min())
    number("SplitLastMax", means["last days"].max())

# ---- context.csv
rows = []
for canary in CANARIES:
    for source, signal_name in (("sound", "mfcc"), ("random_ei_1000", None)):
        path = ANALYSIS / f"{study(canary)}clean_{'leak_' * (source != 'sound')}{source}_context_summary.csv"
        if not path.exists():
            continue
        table = pd.read_csv(path)
        for _, r in table.iterrows():
            rows.append(dict(canary=canary, source=source, signal=r.signal, direction=r.direction, intermediate=r.intermediate_phrases,
                             order=r.order, tests=r.tests, pairs=r.pairs, anova=100 * r.anova, controlled=100 * r.controlled,
                             permutation=100 * r.permutation, permutation_day=100 * r.permutation_day,
                             permutation_fdr=100 * r.permutation_fdr, permutation_day_fdr=100 * r.permutation_day_fdr,
                             omega2=r.omega2, decoding=100 * r.decoding, decoding_significant=100 * r.decoding_significant))
context = pd.DataFrame(rows)
context.to_csv(FOLDER / "context.csv", index=False)
if len(context):
    first = context[(context.source == "sound") & (context.order == 1)]
    future = first[first.direction == "future given past"]
    past = first[first.direction == "past"]
    number("ContextCanaries", future.canary.nunique(), 0)
    for name, table in (("Future", future), ("Past", past)):
        number(f"Context{name}PermMin", table.permutation.min(), 0)
        number(f"Context{name}PermMax", table.permutation.max(), 0)
        number(f"Context{name}DayMin", table.permutation_day.min(), 0)
        number(f"Context{name}DayMax", table.permutation_day.max(), 0)
        number(f"Context{name}OmegaMax", table.omega2.max(), 3)
        number(f"Context{name}FdrMin", table.permutation_fdr.min(), 0)
        number(f"Context{name}FdrMax", table.permutation_fdr.max(), 0)
        number(f"Context{name}DayFdrMin", table.permutation_day_fdr.min(), 0)
        number(f"Context{name}DayFdrMax", table.permutation_day_fdr.max(), 0)
        number(f"Context{name}DecodingMin", table.decoding.min())
        number(f"Context{name}DecodingMax", table.decoding.max())
        number(f"Context{name}DecodedMin", table.decoding_significant.min(), 0)
        number(f"Context{name}DecodedMax", table.decoding_significant.max(), 0)
    m = future.set_index("canary").loc["marron1"]
    number("ContextMarronFuturePerm", m.permutation, 0)
    number("ContextMarronFutureDay", m.permutation_day, 0)

# ---- anticipation.csv
rows = []
for canary in CANARIES:
    path = ANALYSIS / f"{study(canary)}leak_random_ei_1000_anticipation_summary.csv"
    if not path.exists():
        continue
    table = pd.read_csv(path)
    for _, r in table.iterrows():
        rows.append(dict(canary=canary, condition=r.condition, decoder=r.decoder, horizon=r.horizon, seeds=r.seeds,
                         points=r.points, common_points=r.common_points, accuracy=100 * r.accuracy, accuracy_common=100 * r.accuracy_common,
                         accuracy_common_sd=100 * r.accuracy_common_sd if pd.notna(r.accuracy_common_sd) else np.nan))
anticipation = pd.DataFrame(rows)
anticipation.to_csv(FOLDER / "anticipation.csv", index=False)
if len(anticipation):
    per = anticipation[anticipation.decoder == "per horizon"].pivot_table(index=["canary", "horizon"], columns="condition", values="accuracy_common")
    per["gain"] = per["whole song"] - per["annotations"]
    per["gain_combined"] = per["annotations + whole song"] - per["annotations"]
    gains = per.gain.unstack()
    print(per.round(1))
    number("AnticipationCanaries", gains.shape[0], 0)
    number("GainEndMin", gains[0.0].min())
    number("GainEndMax", gains[0.0].max())
    number("GainHundredMin", gains[0.1].min())
    number("GainHundredMax", gains[0.1].max())
    number("GainFiveHundredMin", gains[0.5].min())
    number("GainFiveHundredMax", gains[0.5].max())
    share = gains[0.5] / gains[0.0]
    number("ShareFiveHundredMin", 100 * share.min(), 0)
    number("ShareFiveHundredMax", 100 * share.max(), 0)
    share = gains[0.1] / gains[0.0]
    number("ShareHundredMin", 100 * share.min(), 0)
    number("ShareHundredMax", 100 * share.max(), 0)
    number("LastHundredShareMin", 100 * (1 - share.max()), 0)  # (the share of the gain that arrives in the last 100 ms)
    number("LastHundredShareMax", 100 * (1 - share.min()), 0)
    combined = per.gain_combined.unstack()
    number("CombinedFiveHundredMin", combined[0.5].min())
    number("CombinedFiveHundredMax", combined[0.5].max())
    end = per.xs(0.0, level="horizon")
    if "phrase only" in end:
        number("PhraseOnlyLossMin", (end["whole song"] - end["phrase only"]).min())
        number("PhraseOnlyLossMax", (end["whole song"] - end["phrase only"]).max())
    for condition, key in (("last 0.15 s", "Last"), ("first 0.15 s", "First"), ("mean mfcc", "MeanMfcc"), ("annotations + mean mfcc", "AnnotationsMeanMfcc")):
        if condition in end:
            number(f"{key}OverAnnotationsMin", (end[condition] - end["annotations"]).min())
            number(f"{key}OverAnnotationsMax", (end[condition] - end["annotations"]).max())
    # (the same gains on every point eligible at each horizon, the phrases longer than the horizon: the selection of the
    # long phrases does not make the curves)
    eligible = anticipation[anticipation.decoder == "per horizon"].pivot_table(index=["canary", "horizon"], columns="condition", values="accuracy")
    eligible_gain = (eligible["whole song"] - eligible["annotations"]).unstack()
    number("EligibleFiveHundredMin", eligible_gain[0.5].min())
    number("EligibleFiveHundredMax", eligible_gain[0.5].max())
    number("EligibleHundredMin", eligible_gain[0.1].min())
    number("EligibleHundredMax", eligible_gain[0.1].max())
    if "annotations, whole phrase" in end:
        number("WholePhraseOverAnnotationsMin", (end["annotations, whole phrase"] - end["annotations"]).min())
        number("WholePhraseOverAnnotationsMax", (end["annotations, whole phrase"] - end["annotations"]).max())
    long_share = anticipation[(anticipation.condition == "whole song") & (anticipation.decoder == "per horizon") & (anticipation.horizon == 0)]
    number("LongShareMin", 100 * (long_share.common_points / long_share.points).min(), 0)
    number("LongShareMax", 100 * (long_share.common_points / long_share.points).max(), 0)
    final = anticipation[(anticipation.decoder == "final") & (anticipation.condition == "whole song")].pivot_table(index="canary", columns="horizon", values="accuracy_common")
    number("FinalFiveHundredMin", final[0.5].min())
    number("FinalFiveHundredMax", final[0.5].max())
    number("FinalHundredMin", final[0.1].min())
    number("FinalHundredMax", final[0.1].max())

# ---- branch_points.csv
tables = [pd.read_csv(path).assign(features="corrected MFCC" if "floor_gain" in path.name else "raw MFCC")
          for path in sorted(ANALYSIS.glob("*branch_points_pooled.csv"))]
if tables:
    pooled = pd.concat([t if "reference" in t else t.assign(reference="annotations") for t in tables], ignore_index=True)
    raw = pooled[pooled.features == "raw MFCC"]
    for reference, key in (("annotations", ""), ("annotations + day", "Day")):
        rows_ = raw[(raw.reference == reference) & (raw.family == "all acoustics")]
        number(f"BranchAll{key}Min", 100 * rows_.gain.min())
        number(f"BranchAll{key}Max", 100 * rows_.gain.max())
        number(f"BranchAll{key}Significant", int((rows_.low > 0).sum()), 0)
        for family, name in (("last frames", "Last"), ("mean spectrum", "Spectrum"), ("rhythm", "Rhythm"), ("first frames", "First"),
                             ("intensity", "Intensity"), ("spectral change", "Change")):
            rows_ = raw[(raw.reference == reference) & (raw.family == family)]
            number(f"Branch{name}{key}Significant", int((rows_.low > 0).sum()), 0)
    number("BranchCanaries", raw.canary.nunique(), 0)
    corrected = pooled[(pooled.features == "corrected MFCC") & (pooled.reference == "annotations + day") & (pooled.family == "all acoustics")]
    if len(corrected):
        number("BranchMarronCorrectedDay", 100 * corrected.gain.iloc[0])
        number("BranchMarronCorrectedDayLow", 100 * corrected.low.iloc[0])
        number("BranchMarronCorrectedDayHigh", 100 * corrected.high.iloc[0])
    pooled.to_csv(FOLDER / "branch_points.csv", index=False)
    print(pooled.round(3).to_string(index=False))

# ---- rank.csv: the error by rank of the target phrase (corrected audio network, n-gram), marron1 and the other canaries
rows = []
for canary in WITH_AUDIO:
    audio = ANALYSIS / f"{study(canary)}leak_random_ei_1000_anticipation_points.csv.gz"
    labels = OUTPUTS / "phrase_labels" / "performances" / f"{prefix(canary)}next_phrase_label_models_points.csv.gz"
    if not (audio.exists() and labels.exists()):
        continue
    a = pd.read_csv(audio, dtype={"next": str, "predicted": str})
    a = a[a.condition == "corrected end"].rename(columns={"phrase_index": "index"})
    b = pd.read_csv(labels, dtype={"next": str, "predicted": str})
    b = b[b.model == "n-gram"]
    for name, table in (("audio", a), ("n-gram", b)):
        table = table.assign(error=(table.predicted != table.next).astype(float))
        for rank, group in table.groupby("index"):
            rows.append(dict(canary=canary, model=name, rank=rank, error=100 * group.error.mean(), points=len(group)))
pd.DataFrame(rows).to_csv(FOLDER / "rank.csv", index=False)


# ---- the rows of the supplementary tables, written for each language by write_tables below
table_rows = {}
path = ANALYSIS / "syntax_days_summary.csv"
if path.exists():
    days = pd.read_csv(path).set_index("canary").reindex(CANARIES).dropna(how="all")
    table_rows["days"] = [(canary, [(int(r.days), 0), (int(r.branch_types), 0), (int(r.significant), 0), (r.median_cramer, 2)]) for canary, r in days.iterrows()]
    number("DaysSignificantShare", 100 * days.significant.sum() / days.branch_types.sum(), 0)
rows = []
for canary, variant in [(c, "") for c in WITH_AUDIO] + [("marron1", "floor_gain_")]:
    path = ANALYSIS / f"{prefix(canary)}{variant}branch_points_subtypes.csv"
    if not path.exists():
        continue
    sub = pd.read_csv(path)
    several = sub[sub.subtypes > 1]
    rows.append((canary + (" (corrected MFCC)" if variant else ""), [(len(sub), 0), (len(several), 0),
                          (int((several.p_next < 0.05).sum()) if "p_next" in several else 0, 0),
                          (int((several.p_next_within_day < 0.05).sum()) if "p_next_within_day" in several else np.nan, 0),
                          (several.cramer_next.median() if len(several) else np.nan, 2),
                          (several.cramer_day.median() if len(several) else np.nan, 2)]))
table_rows["subtypes"] = rows
rows = []
for canary in WITH_AUDIO:
    path = ANALYSIS / f"{study(canary)}clean_leak_random_ei_1000_context_summary.csv"
    if not path.exists():
        continue
    summary = pd.read_csv(path)
    summary = summary[summary.order == 1].set_index(["signal", "direction"])
    for signal in ("whole song", "current phrase only", "mfcc"):
        values = []
        for direction in ("past", "future given past"):
            r = summary.loc[(signal, direction)]
            values += [(100 * r.permutation, 0), (100 * r.permutation_day, 0), (r.omega2, 3)]
        rows.append((f"{canary}, {signal}", values))
table_rows["reservoir"] = rows


def write_tables():
    """data/table_<name>_<language>.tex: the rows of each supplementary table (the header is in the article)."""
    names = {"whole song": ("network, whole song", "réseau, chant entier"), "current phrase only": ("network, phrase alone", "réseau, phrase seule"),
             "mfcc": ("mean MFCC", "MFCC moyens"), "corrected MFCC": ("corrected MFCC", "MFCC corrigés")}
    for name, rows in table_rows.items():
        for k, language in enumerate(("en", "fr")):
            lines = []
            for label, values in rows:
                for key, (english, french) in names.items():
                    label = label.replace(key, english if language == "en" else french)
                cells = ["--" if pd.isna(v) else formatted(v, d, language) for v, d in values]
                lines.append(" & ".join([label] + cells) + " \\\\")
            # (the bottom rule in the file: an \\input inside a tabular cannot be followed by \\bottomrule)
            lines = lines or ["(not computed) \\\\"]  # (a table without rows: one row, the rules need one)
            (FOLDER / f"table_{name}_{language}.tex").write_text("\n".join(lines + ["\\bottomrule"]) + "\n")


# ---- numbers
def formatted(value, decimals, language):
    text = f"{value:.{decimals}f}"
    if language == "fr":
        text = text.replace(".", "{,}")
        text = text.replace("-", "$-$") if text.startswith("-") else text
    elif text.startswith("-"):
        text = "$-$" + text[1:]
    return text


for language in ("en", "fr"):
    lines = [f"% Numbers of the article, written by article_data.py from outputs/ ({language})"]
    for name, (value, decimals) in numbers.items():
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{formatted(value, decimals, language)}}}")
    (FOLDER / f"numbers_{language}.tex").write_text("\n".join(lines) + "\n")
write_tables()
print(len(numbers), "numbers written in", FOLDER / "numbers_en.tex")
