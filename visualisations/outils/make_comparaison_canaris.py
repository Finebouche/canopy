"""
Writes visualisations/résultats/comparaison_canaris.html: the prediction of the next phrase on thirteen canaries (marron1
with its calls, llb3, llb11 and llb16, markowitz1 to 6, and cohen2020_1 to 3, the imaged canaries of Cohen et al. 2020,
whose audio is not published: no audio series for them), by the reservoirs random_ei of 500 and 1000 neurons, with and
without leak, on each input (audio, labels of the phrases with and without their durations, labels of the syllables in
three variants; on marron1 with leak only, the deltas and delta-deltas of the MFCC without the MFCC, CANOPY_DELTAS_ONLY, the
MFCC with a fixed floor per band and the gain of the day per band on the song, CANOPY_FLOOR_BAND_GAIN, and on these
corrected MFCC their deltas alone or the MFCC with their deltas, CANOPY_MFCC_AND_DELTAS),
and by the n-grams of the same labels (the configuration chosen by the cross-validation of
canopy.studies.next_phrase.syllable_labels.ngrams) and the probabilistic suffix tree of the labels of the phrases (p_min and r
chosen by the same cross-validation, canopy.studies.next_phrase.phrase_labels.pst). The results missing (campaign slurm/submit_canaries.sh not finished) are
printed; rerun this script once they are in outputs/.

Read: outputs/next_phrase/audio/performances/<prefix>next_phrase_[calls_][deltas_|mfcc_deltas_][floor_gain_][leak_]hpo.csv (audio and its variants),
outputs/next_phrase/phrase_labels/performances/<prefix>next_phrase_labels_[calls_][durations_][leak_]hpo.csv (labels),
outputs/next_phrase/syllable_labels/performances/<prefix>next_syllable_[calls_][phrases_][change_][leak_]hpo.csv (syllables) and
<prefix>next_syllable_[calls_]ngrams.csv (n-grams), outputs/next_phrase/phrase_labels/performances/<prefix>next_phrase_[calls_]pst.csv
(PST), outputs/next_phrase/syllable_labels/analysis/<prefix>syllable_counts.csv
(songs, phrases, syllables and classes of each canary); <prefix>: "" for marron1, "<canary>_" for the others.
Usage: python visualisations/outils/make_comparaison_canaris.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "visualisations" / "résultats" / "comparaison_canaris.html"
PERFORMANCES = ROOT / "outputs" / "next_phrase"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7)), *(f"cohen2020_{bird}" for bird in range(1, 4))]
WITHOUT_AUDIO = {f"cohen2020_{bird}" for bird in range(1, 4)}  # (annotations only: no reservoir on the audio)
MODEL, SIZES = "random_ei", (500, 1000)
# (input key, label, folder, name of the results: <prefix><study>[calls_]<variant>[leak_]hpo.csv, column of the accuracy)
RESERVOIRS = [("audio", "audio, MFCC bruts", "audio/performances", "next_phrase_", "", "accuracy"),
              ("floor_gain", "audio, MFCC corrigés", "audio/performances", "next_phrase_", "floor_gain_", "accuracy"),
              ("mfcc_deltas_floor_gain", "audio, MFCC corrigés + deltas", "audio/performances", "next_phrase_", "mfcc_deltas_floor_gain_", "accuracy"),
              ("deltas_floor_gain", "audio, deltas seuls des MFCC corrigés", "audio/performances", "next_phrase_", "deltas_floor_gain_", "accuracy"),
              ("deltas", "audio, deltas seuls des MFCC bruts", "audio/performances", "next_phrase_", "deltas_", "accuracy"),
              ("syllables_phrases", "syllabes, readout des phrases", "syllable_labels/performances", "next_syllable_", "phrases_", "accuracy"),
              ("syllables_change", "syllabes, changement connu", "syllable_labels/performances", "next_syllable_", "change_", "accuracy_change_known"),
              ("syllables", "syllabes, tel quel", "syllable_labels/performances", "next_syllable_", "", "accuracy"),
              ("durations", "étiquettes et durées", "phrase_labels/performances", "next_phrase_labels_", "durations_", "accuracy"),
              ("labels", "étiquettes", "phrase_labels/performances", "next_phrase_labels_", "", "accuracy")]
# (input of canopy.studies.next_phrase.syllable_labels.ngrams, label)
NGRAMS = [("phrases", "n-gramme des étiquettes"), ("syllables_phrases", "n-gramme des syllabes, fins de phrase"),
          ("syllables_change", "n-gramme des syllabes, changement connu"), ("syllables", "n-gramme des syllabes, tel quel")]

data, missing = {}, []
for canary in CANARIES:
    prefix, calls = ("", "calls_") if canary == "marron1" else (f"{canary}_", "")
    counts = PERFORMANCES / "syllable_labels" / "analysis" / f"{prefix}syllable_counts.csv"
    counts = pd.read_csv(counts, dtype={"label": str}) if counts.exists() else None
    entry = dict(info=None if counts is None else dict(songs=int(counts.wave.nunique()), phrases=len(counts),
                                                       syllables=int(counts.n_syllables.sum()), classes=int(counts.label.nunique()) + 1),
                 reservoirs={}, ngrams={})
    for key, _, folder, study, variant, column in RESERVOIRS:
        for leak in (False, True):
            path = PERFORMANCES / folder / f"{prefix}{study}{calls}{variant}{'leak_' * leak}hpo.csv"
            results = pd.read_csv(path) if path.exists() else None
            for size in SIZES:
                rows = None if results is None else results[(results.condition == MODEL) & (results.network_size == size)]
                if rows is None or rows.empty:
                    if key in ("floor_gain", "mfcc_deltas_floor_gain", "deltas_floor_gain", "deltas"):  # (studied on marron1 with leak only)
                        continue
                    if key == "audio" and canary in WITHOUT_AUDIO:
                        continue
                    missing.append(f"{canary} : {dict((k, l) for k, l, *_ in RESERVOIRS)[key]}, {size} neurones, {'avec' if leak else 'sans'} fuite")
                    continue
                entry["reservoirs"].setdefault(key, {})[f"{size}_{int(leak)}"] = [round(100 * rows[column].mean(), 2),
                                                                                   round(100 * rows[column].std(), 2), len(rows)]
    path = PERFORMANCES / "syllable_labels" / "performances" / f"{prefix}next_syllable_{calls}ngrams.csv"
    ngrams = pd.read_csv(path) if path.exists() else None
    for key, label in NGRAMS:
        rows = None if ngrams is None else ngrams[ngrams.input == key]
        if rows is None or rows.empty:
            missing.append(f"{canary} : {label}")
            continue
        best = rows.loc[rows.cv_accuracy.idxmax()]  # (the configuration chosen by the cross-validation on the train songs)
        chosen = f"adaptatif ≤ {int(best.max_order)}" if best.order == "adaptive" else f"ordre {best.order}"
        entry["ngrams"][key] = [round(100 * best.test_accuracy, 2), round(100 * best.cv_accuracy, 2), chosen]
    path = PERFORMANCES / "phrase_labels" / "performances" / f"{prefix}next_phrase_{calls}pst.csv"
    if path.exists():
        pst = pd.read_csv(path).iloc[0]
        entry["ngrams"]["pst"] = [round(100 * pst.accuracy, 2), round(100 * pst.validation_accuracy, 2),
                                  f"p_min {pst.p_min:g} ; r {pst.r:g} ; {int(pst.contexts):,} contextes".replace(",", "\u202f").replace(".", ",")]
    else:
        missing.append(f"{canary} : PST des étiquettes")
    data[canary] = entry

series = [dict(key=key, label=label, kind="reservoir") for key, label, *_ in RESERVOIRS] + \
         [dict(key=key, label=label, kind="ngram") for key, label in NGRAMS] + \
         [dict(key="pst", label="arbre de suffixes (PST) des étiquettes", short="étiquettes, PST", kind="ngram")]
page = (Path(__file__).with_name("comparaison_canaris_template.html").read_text()
        .replace("/*DATA*/", json.dumps(data, ensure_ascii=False)).replace("/*SERIES*/", json.dumps(series, ensure_ascii=False)))
OUT.write_text(page)
print(f"{OUT}: {len(missing)} results missing", *missing, sep="\n  ")
