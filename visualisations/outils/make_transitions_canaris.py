"""
Writes visualisations/résultats/transitions_des_canaris.html: for each of the ten canaries (marron1 with its calls,
llb3, llb11, llb16, markowitz1 to 6), the two figures of the phrase syntax of Cohen et al. 2020 (Nature 582: 539-544):
  - the graphs of its complex transitions (their Extended Data Fig. 1i): for each phrase type whose next phrase depends
    on the phrases before it, a tree of pie charts of the next phrase, one pie per context kept (the phrase alone, then
    the phrase after one, two... given phrases), ringed by the colors of the phrases of its context;
  - the stacked songs around a transition (their Fig. 1b): every occurrence of two given consecutive phrases, drawn as
    the lines of the phrase before them, of the two phrases and of the phrase after them (identity and duration), sorted
    by the first phrase, by the last one, then by the duration of the two phrases; and, in the same menu, all the songs
    of the canary, whole, one line per song from its first phrase, sorted by their sequence of phrases.

The contexts are those of the prediction suffix tree of Markowitz et al. 2013 (PLoS Comput. Biol. 9(5): e1003052; the
algorithm LEARN-PSA of Ron, Singer & Tishby 1996, as in https://github.com/jmarkow/pst, pst_learn.m), with the
parameters of that paper ("default per PLoS Comp Bio paper" in pst_learn.m): a context s (a sequence of phrases) seen
with a probability of P_MIN at least is kept when, for one next phrase at least, P(next | s) >= (1 + ALPHA) * G_MIN and
P(next | s) is R times more or R times less than P(next | s without its oldest phrase); the contexts between a kept
context and its phrase are added ("internal", drawn pale). Contexts of MAX_ORDER phrases at most (the paper: 7). START
and END (the start and the end of the song) are symbols: START can open a context, END is a next phrase. A phrase type
has a complex transition when a context of two phrases or more is kept for it.

Each canary also has its transition matrix, P(next phrase | current phrase), the phrase types in the order of the families.

Colors: one hue per family of the page "Classes de phrases des canaris" (classes_des_canaris/groupes.json: the classes
that sound alike from one canary to another), a shade per class of a canary in the family; END grey, START dark.

Read: outputs/next_phrase/syllable_labels/analysis/<prefix>syllable_counts.csv (the phrases of every song of each canary:
wave, phrase, label, start, end; canopy.studies.next_phrase.syllable_labels.segmentation).
Usage: python visualisations/outils/make_transitions_canaris.py
"""
import colorsys
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "visualisations" / "résultats" / "transitions_des_canaris.html"
GROUPS = ROOT / "visualisations" / "résultats" / "classes_des_canaris" / "groupes.json"
COUNTS = ROOT / "outputs" / "next_phrase" / "syllable_labels" / "analysis"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
START, END = "START", "END"
MAX_ORDER, P_MIN, G_MIN, R, ALPHA = 5, 0.0073, 0.01, 1.6, 17.5  # (pst_learn.m: L = 7 in the paper)
MAX_CHILDREN = 6  # (contexts drawn under a node, the most frequent)
MAX_STACKS, MAX_ROWS = 8, 500  # (transitions with stacked songs for a canary, occurrences drawn for one, drawn at random)
SEED = 0
# hue of each family, in the order of groupes.json: neighboring hues for the families of the same kind (blue: flat
# notes, 1 to 3; green: rising, 4 to 7; red to orange: falling and fast trills, 8 to 11; violet: modulated trills, 12
# and 13; pink: trills with harmonics, 14 and 15), a hue apart for the last one
HUES = [195, 212, 230, 88, 108, 128, 150, 352, 6, 20, 34, 258, 275, 305, 325, 55]

families = json.loads(GROUPS.read_text())
assert len(families) <= len(HUES), "a hue is missing in HUES for the last families of groupes.json"
for number, family in enumerate(families, start=1):  # (a family without name, or with the name of an earlier one: its number in the page of the classes)
    family["name"] = family["name"] or f"famille {number}"
    if family["name"] in [other["name"] for other in families[:number - 1]]:
        family["name"] += f" (famille {number})"
data = {}
for canary in CANARIES:
    phrases = pd.read_csv(COUNTS / f"{'' if canary == 'marron1' else canary + '_'}syllable_counts.csv", dtype={"label": str})
    phrases = phrases.sort_values(["wave", "phrase"])
    # labels of the canary in the order of the families, each with its color: the hue of its family, a shade per class
    labels = []
    for hue, family in zip(HUES, families):
        classes = [c for c in family["classes"].get(canary, []) if c in set(phrases.label)]
        for k, name in enumerate(classes):
            lightness = 0.52 if len(classes) == 1 else 0.36 + 0.36 * k / (len(classes) - 1)
            r, g, b = colorsys.hls_to_rgb(hue / 360, lightness, 0.72)
            labels.append(dict(name=name, color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}", family=family["name"]))
    labels += [dict(name="fin du chant", color="#b4b2a9", family=""), dict(name="début du chant", color="#3a3a38", family="")]
    index = {label["name"]: i for i, label in enumerate(labels)} | {END: len(labels) - 2, START: len(labels) - 1}
    songs = [(group.label.tolist(), group.start.to_numpy(), group.end.to_numpy()) for _, group in phrases.groupby("wave", sort=False)]
    sequences = [[START] + names + [END] for names, _, _ in songs]

    # counts of the n-grams (occurrences of a context) and of the phrases that follow each context
    occurrences, follow = Counter(), {}
    for sequence in sequences:
        for i in range(len(sequence)):
            for n in range(1, MAX_ORDER + 1):
                if i + n <= len(sequence):
                    occurrences[tuple(sequence[i:i + n])] += 1
            for n in range(0, MAX_ORDER + 1):
                if i - n >= 0:
                    follow.setdefault(tuple(sequence[i - n:i]), Counter())[sequence[i]] += 1
    totals = Counter()
    for context, count in occurrences.items():
        totals[len(context)] += count

    # the prediction suffix tree (LEARN-PSA): the contexts kept, then the contexts between them and their phrase
    kept = set()
    queue = [(name,) for name in sorted(set(phrases.label)) if occurrences[(name,)] / totals[1] >= P_MIN]
    while queue:
        context = queue.pop(0)
        after, shorter = follow.get(context, Counter()), follow.get(context[1:], Counter())
        for name, count in after.items():
            p, parent = count / sum(after.values()), shorter[name] / sum(shorter.values())
            if p >= (1 + ALPHA) * G_MIN and (parent == 0 or p / parent >= R or p / parent <= 1 / R):
                kept.add(context)
                break
        if len(context) < MAX_ORDER:
            queue += [(name,) + context for name in [START, *sorted(set(phrases.label))]
                      if occurrences[(name,) + context] / totals[len(context) + 1] >= P_MIN]
    internal = {context[k:] for context in kept for k in range(1, len(context))} - kept

    # one tree per phrase type with a complex transition: its contexts, the most frequent first
    trees = []
    for name in sorted(set(phrases.label), key=lambda label: -occurrences[(label,)]):
        nodes = sorted((c for c in kept | internal | {(name,)} if c[-1] == name), key=lambda c: (len(c), -occurrences[c]))
        if not any(len(c) >= 2 and c in kept for c in nodes):
            continue
        drawn, hidden = [], 0
        for context in nodes:
            siblings = [c for c in nodes if len(c) == len(context) and c[1:] == context[1:]]
            if len(context) > 1 and (context[1:] not in [d for d, _ in drawn] or siblings.index(context) >= MAX_CHILDREN):
                hidden += 1
                continue
            drawn.append((context, context in internal))
        trees.append(dict(hidden=hidden, nodes=[dict(
            context=[index[c] for c in context], n=occurrences[context], internal=is_internal,
            next=[[index[label], round(count / sum(follow[context].values()), 4)]
                  for label, count in sorted(follow[context].items(), key=lambda item: index[item[0]])])
            for context, is_internal in drawn]))

    # the stacked songs: the most frequent contexts of two phrases kept for the phrase types with a complex transition
    rng = np.random.default_rng(SEED)
    pairs = sorted((c for c in kept if len(c) == 2 and c[0] != START and any(t["nodes"][0]["context"] == [index[c[1]]] for t in trees)),
                   key=lambda c: -occurrences[c])[:MAX_STACKS]
    stacks = []
    for first, second in pairs:
        rows = []  # (before, its start and end, start and end of the first phrase, end of the second, after, its start and end)
        for names, starts, ends in songs:
            for i in range(len(names) - 1):
                if names[i] == first and names[i + 1] == second:
                    origin = starts[i + 1]  # (times in hundredths of a second from the start of the second phrase)
                    time = lambda t: int(round(100 * (t - origin)))
                    before = [index[names[i - 1]], time(starts[i - 1]), time(ends[i - 1])] if i > 0 else [index[START], 0, 0]
                    after = [index[names[i + 2]], time(starts[i + 2]), time(ends[i + 2])] if i + 2 < len(names) else [index[END], 0, 0]
                    rows.append(before + [time(starts[i]), time(ends[i]), time(ends[i + 1])] + after)
        total = len(rows)
        if total > MAX_ROWS:
            rows = [rows[k] for k in sorted(rng.choice(total, MAX_ROWS, replace=False))]
        rows.sort(key=lambda row: (row[0], row[6], row[5] - row[3]))  # (first phrase, last phrase, duration of the two)
        stacks.append(dict(context=[index[first], index[second]], total=total, rows=rows))

    # every song, whole: its phrases as (label, start, end), in hundredths of a second from the start of its first
    # phrase; the songs sorted by their sequence of phrases (the songs that start alike together)
    whole = sorted(([value for name, start, end in zip(names, starts, ends)
                     for value in (index[name], int(round(100 * (start - starts[0]))), int(round(100 * (end - starts[0]))))]
                    for names, starts, ends in songs), key=lambda row: row[0::3])

    # the transition matrix, P(next | current): rows START then the phrase types, columns the phrase types then END, in
    # the order of the families; with the number of occurrences of each row
    names = [label["name"] for label in labels[:-2]]
    matrix = [dict(n=sum(follow[(current,)].values()), p=[round(follow[(current,)][following] / sum(follow[(current,)].values()), 3)
                                                          for following in names + [END]]) for current in [START] + names]

    data[canary] = dict(labels=labels, songs=len(songs), phrases=len(phrases), types=int(phrases.label.nunique()),
                        contexts=len(kept), order=max(len(c) for c in kept), trees=trees, stacks=stacks, whole=whole, matrix=matrix)
    print(f"{canary}: {len(trees)} phrase types with a complex transition of {phrases.label.nunique()}, "
          f"contexts up to {max(len(c) for c in kept)} phrases, {len(stacks)} stacks")

# the legend of the families: the hue of each one, at a middle lightness
legend = []
for hue, family in zip(HUES, families):
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.52, 0.72)
    legend.append(dict(name=family["name"], color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}"))
page = (Path(__file__).with_name("transitions_canaris_template.html").read_text()
        .replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        .replace("/*FAMILIES*/", json.dumps(legend, ensure_ascii=False)))
OUT.write_text(page)
print(f"{OUT}: {OUT.stat().st_size / 1e6:.1f} MB")
