"""
Writes visualisations/résultats/durees_et_transitions.html: does the length of a phrase tell which phrase follows it?
For each canary of CANARIES whose phrases are counted, and each phrase type followed by two next phrases MIN_NEXT times
at least each, the distribution of its length by next phrase (a histogram per transition), for two lengths chosen in
the page: its duration (s) and its number of syllables.

For each phrase type and each length, over its next phrases heard MIN_NEXT times at least (END, the end of the song,
is a next phrase):
  - the test of Kruskal-Wallis of the length between the next phrases (H, P value), corrected by the procedure of
    Benjamini-Hochberg (FDR ALPHA) over the phrase types of the canary;
  - epsilon2 = (H - k + 1) / (n - k), the share of the variance of the ranks of the length explained by the next
    phrase (k next phrases, n occurrences; 0 when negative);
  - auc: for the two most frequent next phrases, the probability that an occurrence followed by the first one is
    longer than one followed by the second one (0.5: the same lengths).

Read: outputs/next_phrase/syllable_labels/analysis/<prefix>syllable_counts.csv (the phrases of every song of each canary:
wave, phrase, label, start, end, n_syllables; canopy.studies.next_phrase.syllable_labels.segmentation); <prefix>: "" for
marron1 (with its calls), "<canary>_" for the others.
Usage: PYTHONPATH=$PWD python visualisations/outils/make_durees_et_transitions.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu

from canopy.common import label_colors, phrase_colors

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "visualisations" / "résultats" / "durees_et_transitions.html"
COUNTS = ROOT / "outputs" / "next_phrase" / "syllable_labels" / "analysis"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7)), *(f"cohen2020_{bird}" for bird in range(1, 4))]
END = "END"
MIN_NEXT = 20  # (occurrences of a next phrase, at least, for its distribution)
ALPHA = 0.05
LENGTHS = {"duration": "duration", "syllables": "n_syllables"}  # (name in the page: column)

data = []
for canary in CANARIES:
    path = COUNTS / f"{'' if canary == 'marron1' else canary + '_'}syllable_counts.csv"
    if not path.exists():
        continue
    phrases = pd.read_csv(path, dtype={"label": str}).sort_values(["wave", "phrase"])
    phrases["duration"] = phrases.end - phrases.start
    phrases["next"] = phrases.groupby("wave").label.shift(-1).fillna(END)
    rows = []
    for label, group in phrases.groupby("label"):
        counts = group.next.value_counts()
        following = counts[counts >= MIN_NEXT].index.tolist()  # (the most frequent first)
        if len(following) < 2:
            continue
        kept = group[group.next.isin(following)]
        statistics = {}
        for name, column in LENGTHS.items():
            samples = [kept[column][kept.next == g].to_numpy() for g in following]
            if len(np.unique(np.concatenate(samples))) < 2:  # (the same length everywhere: no test)
                statistics[name] = dict(h=0.0, p=1.0, epsilon2=0.0, auc=0.5)
                continue
            h, p = kruskal(*samples)
            statistics[name] = dict(h=round(float(h), 3), p=float(p), epsilon2=round(max(0.0, (h - len(samples) + 1) / (len(kept) - len(samples))), 4),
                                    auc=round(float(mannwhitneyu(samples[0], samples[1]).statistic / (len(samples[0]) * len(samples[1]))), 4))
        rows.append(dict(phrase=label, occurrences=len(kept), statistics=statistics,
                         following=[dict(next=g, duration=kept.duration[kept.next == g].round(3).tolist(), syllables=kept.n_syllables[kept.next == g].astype(int).tolist())
                                    for g in following]))
    # (Benjamini-Hochberg over the phrase types of the canary, for each length: the largest k with p_(k) <= ALPHA k / m)
    for name in LENGTHS:
        p_values = np.array([row["statistics"][name]["p"] for row in rows])
        ranked = np.sort(p_values)
        passed = np.flatnonzero(ranked <= ALPHA * np.arange(1, len(ranked) + 1) / max(len(ranked), 1))
        threshold = ranked[passed[-1]] if len(passed) else -1.0
        for row in rows:
            row["statistics"][name]["significant"] = bool(row["statistics"][name]["p"] <= threshold)
    labels = sorted(set(phrases.label) | {END}, key=lambda label: (len(label), label))
    data.append(dict(canary=canary, songs=int(phrases.wave.nunique()), phrases=len(phrases), types=int(phrases.label.nunique()), rows=rows,
                     # (the colors of the phrases: those of the figures of marron1; for another canary, one per label)
                     colors={str(k): v for k, v in phrase_colors().items()} if canary == "marron1" else {**label_colors([label for label in labels if label != END]), END: "#000000"}))
    print(f"{canary}: {len(rows)} phrase types with two next phrases, " + ", ".join(f"{sum(row['statistics'][name]['significant'] for row in rows)} significant for {name}" for name in LENGTHS))

OUT.write_text(Path(__file__).with_name("durees_et_transitions_template.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
print(OUT)
