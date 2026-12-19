"""
Writes visualisations/résultats/apparition_de_l_information.html: when, within a phrase, the sound starts to tell the
next phrase, what it adds to the annotations available at the same moment, and which acoustic features carry it, for
the canaries whose audio was analysed (the figures 3 to 5 of the article 2). Read: the tables of the article,
articles/article2_groove/data/anticipation.csv, branch_points.csv and context.csv (written by article_data.py from the
results of canopy.studies.next_phrase.analysis.anticipation, branch_points and context_tests).
Usage: python visualisations/outils/make_apparition.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "articles" / "article2_groove" / "data"
OUT = ROOT / "visualisations" / "résultats" / "apparition_de_l_information.html"


def clean(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 4)


anticipation = pd.read_csv(DATA / "anticipation.csv")
data = {"anticipation": {}, "branch": {}, "context": {}}
for canary, group in anticipation.groupby("canary", sort=False):
    per = group[group.decoder == "per horizon"]
    entry = {"per": {c: {f"{h:g}": clean(v) for h, v in zip(g.horizon, g.accuracy_common)} for c, g in per.groupby("condition")}}
    final = group[(group.decoder == "final") & (group.condition == "whole song")]
    if len(final):
        entry["final"] = {"0": entry["per"]["whole song"]["0"], **{f"{h:g}": clean(v) for h, v in zip(final.horizon, final.accuracy_common)}}
    data["anticipation"][canary] = entry
if (DATA / "branch_points.csv").exists():
    branch = pd.read_csv(DATA / "branch_points.csv")
    for (canary, features), group in branch.groupby(["canary", "features"], sort=False):
        plain, day = group[group.reference == "annotations"].set_index("family"), group[group.reference == "annotations + day"].set_index("family")
        for family, r in plain.iterrows():
            d = day.loc[family] if family in day.index else None
            data["branch"].setdefault(canary, []).append(dict(family=family, features=features, branch_points=int(r.branch_points),
                                                              gain=100 * r.gain, low=100 * r.low, high=100 * r.high,
                                                              gain_day=None if d is None else 100 * d.gain, low_day=None if d is None else 100 * d.low,
                                                              high_day=None if d is None else 100 * d.high))
if (DATA / "context.csv").exists():
    context = pd.read_csv(DATA / "context.csv")
    context = context[(context.source == "sound") & (context.order == 1)]
    for canary, group in context.groupby("canary", sort=False):
        data["context"][canary] = [{k: clean(v) if isinstance(v, float) else v for k, v in r.items()}
                                   for r in group[["direction", "tests", "permutation", "permutation_day", "omega2", "decoding"]].to_dict("records")]
# (the keys of the horizons as numbers in the page: "0.5" -> 0.5)
text = json.dumps(data, ensure_ascii=False)
page = (Path(__file__).with_name("apparition_template.html").read_text().replace("/*DATA*/", text))
OUT.write_text(page)
print(f"{OUT}: {len(data['anticipation'])} canaries")
