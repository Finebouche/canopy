"""
Data of the figures of the article (article.tex) that come from the results of the studies, written as small tables
read by pgfplots:
  - data/canaries.dat: test accuracy of the next phrase on each of the ten canaries (random_ei, 1000 neurons, with leak,
    mean and standard deviation over 10 seeds; n-grams: the configuration chosen by the cross-validation), for the
    reservoir on the audio, on the syllables (readout of the phrases), on the labels with and without the durations, and
    the n-gram of the labels; read from the DATA of visualisations/résultats/comparaison_canaris.html, written by
    visualisations/outils/make_comparaison_canaris.py from the CSV of outputs/next_phrase/;
  - data/hidden_states_<direction>.dat: share of the tests with P < 0.05 (controlled for the duration of the phrase,
    its time in the song and the durations of the intermediate phrases) at order 1 to 4, for each signal (reservoir
    on the whole song, reservoir on the current phrase only, mean MFCC, shuffled contexts), on marron1;
  - data/hidden_states_canaries.dat: the same at order 1 on each canary, for the past and for the future with the
    previous phrase fixed; read from outputs/next_phrase/audio/analysis/<prefix>random_ei_1000_hidden_states_summary.csv
    (canopy.studies.next_phrase.analysis.hidden_states, run for each canary).
Usage (from the root of the repository): python articles/article2_groove/article_data.py
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent / "data"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
PREFIXES = {canary: ("" if canary == "marron1" else f"{canary}_") + "next_phrase_" + ("calls_" if canary == "marron1" else "") + "leak_"
            for canary in CANARIES}
SIGNALS = {"whole song": "whole", "current phrase only": "current", "mfcc": "mfcc", "shuffled": "shuffled"}

FOLDER.mkdir(exist_ok=True)
page = (ROOT / "visualisations" / "résultats" / "comparaison_canaris.html").read_text()
data = json.loads(re.search(r"const DATA = (.*?);\n", page).group(1))
rows = []
for index, canary in enumerate(CANARIES):
    reservoirs, ngrams = data[canary]["reservoirs"], data[canary]["ngrams"]
    row = dict(x=index, canary=canary, songs=data[canary]["info"]["songs"], classes=data[canary]["info"]["classes"])
    for key, name in [("audio", "audio"), ("syllables_phrases", "syllables"), ("durations", "durations"), ("labels", "labels")]:
        row[name], row[name + "_sd"] = reservoirs[key]["1000_1"][:2]
    row["ngram"] = ngrams["phrases"][0]
    row["best_other"] = max(row[name] for name in ("syllables", "durations", "labels", "ngram"))
    row["gain"] = row["audio"] - row["best_other"]
    rows.append(row)
canaries = pd.DataFrame(rows)
canaries.to_csv(FOLDER / "canaries.dat", sep=" ", index=False, float_format="%.2f")
print(canaries.round(2).to_string(index=False))

summaries = {canary: pd.read_csv(ROOT / "outputs" / "next_phrase" / "audio" / "analysis" / f"{PREFIXES[canary]}random_ei_1000_hidden_states_summary.csv")
             for canary in CANARIES}
marron1 = summaries["marron1"]
for direction in ("past", "future", "future given past"):
    table = marron1[marron1.direction == direction].pivot(index="order", columns="signal", values="significant_controlled")
    table = (100 * table[list(SIGNALS)]).rename(columns=SIGNALS).reset_index()
    table.to_csv(FOLDER / f"hidden_states_{direction.replace(' ', '_')}.dat", sep=" ", index=False, float_format="%.1f")
rows = []
for index, (canary, summary) in enumerate(summaries.items()):
    first = summary[summary.order == 1].set_index(["direction", "signal"])["significant_controlled"]
    rows.append(dict(x=index, canary=canary, **{f"{direction.split()[0]}_{short}": 100 * first[(direction, signal)]
                                                 for direction in ("past", "future given past") for signal, short in SIGNALS.items()}))
hidden = pd.DataFrame(rows)
hidden.to_csv(FOLDER / "hidden_states_canaries.dat", sep=" ", index=False, float_format="%.1f")
print(hidden.round(1).to_string(index=False))
