"""
Writes visualisations/résultats/tests_statistiques.html: the statistical tests of the dependence of a signal on the
phrases sung before or after it. One table gives the verdict on each test (what it compares, the flaw it corrects, what
it lacks here, its measured false positives); then their results, by correction and by distance to the target phrase, on the HVC neurons of Cohen et al. 2020 and on the reservoirs of
the next phrase of llb3, llb11 and llb16. The derivations of the tests are in visualisations/cours/anova_et_alternatives.html.

Read, in outputs/next_phrase/audio/analysis/ (canopy.studies.next_phrase.analysis.context_tests, sources "neurons",
"calibration" and "reservoir"): cohen2020_hvc_context_pairs.csv (one row per ROI and test), cohen2020_hvc_context_summary.csv,
cohen2020_hvc_context_calibration.csv, cohen2020_hvc_context_tests.csv and, for the three canaries,
<canary>_next_phrase_leak_random_ei_1000_context_summary.csv and ..._context_tests.csv (one row per test and signal); and the cache of the signals of the neurons (canopy/datasets/data/cohen2020/phrase_signals.pkl, computed if
missing: about five minutes) for the numbers of ROIs; and next_phrase_calls_leak_random_ei_1000_hidden_states_summary.csv
(the older test on the reservoir of marron1). The details of each result are folded under its section. The values reported by the article are those of its text and Methods.
Usage: python visualisations/outils/make_tests_statistiques.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from canopy.studies.next_phrase.analysis.context_tests import neuron_days

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "outputs" / "next_phrase" / "audio" / "analysis"
OUT = ROOT / "visualisations" / "résultats" / "tests_statistiques.html"
CANARIES = ["llb3", "llb11", "llb16"]
ALPHA = 0.05
SIGNALS = [("neurons", "Neurones de HVC"), ("whole song", "Réservoir, chant entier"), ("current phrase only", "Réservoir, phrase cible seule"), ("mfcc", "MFCC de la phrase cible")]
COLOUR = {"neurons": "var(--series-2)", "whole song": "var(--series-1)", "current phrase only": "var(--series-3)", "mfcc": "var(--series-4)"}  # (the same in every figure and table)
dot = lambda signal: f'<span class="dot" style="background:{COLOUR[signal]}"></span>'

fr = lambda value, digits=1: f"{value:,.{digits}f}".replace(",", " ").replace(".", ",").replace("-", "−")
pct = lambda value, digits=1: fr(100 * value, digits) + " %"
count = lambda value: f"{int(value):,}".replace(",", " ")
table = lambda head, rows, numeric=(): "<table>\n<tr>" + "".join(f"<th{' class=n' * (k in numeric)}>{cell}</th>" for k, cell in enumerate(head)) + "</tr>\n" + \
    "\n".join("<tr>" + "".join(f"<td{' class=n' * (k in numeric)}>{cell}</td>" for k, cell in enumerate(row)) + "</tr>" for row in rows) + "\n</table>"

# ---- the neurons: the relations of the article (past and future, P < ALPHA, no correction), then each other test
pairs = pd.read_csv(ANALYSIS / "cohen2020_hvc_context_pairs.csv")
days = neuron_days()
rois, selected = sum(len(day["tested"]) for day in days), sum(int(day["tested"].any(axis=1).sum()) for day in days)
article = pairs[pairs.direction.isin(["past", "future"])]
significant = article[article.anova < ALPHA]
first, higher = significant[significant.order == 1], significant[significant.order > 1]
kruskal = article[article.kruskal < ALPHA]
replication = [
    ("ROI qui montrent une corrélation de séquence", "21,2 %", pct(significant.roi.nunique() / rois)),
    ("dont ordre 1", "18,1 %", pct(first.roi.nunique() / rois)),
    ("dont ordre 2 ou plus", "5,6 %", pct(higher.roi.nunique() / rois)),
    ("ROI significatives parmi les ROI retenues par l'étape 1", "environ 30 %", pct(significant.roi.nunique() / selected)),
    ("Relations significatives, tous ordres", "398", count(len(significant))),
    ("Relations d'ordre 1 encore significatives après le contrôle des durées", "52,7 %", pct((first.controlled < ALPHA).mean())),
    ("Relations d'ordre 2 ou plus encore significatives après ce contrôle", "32,8 %", pct((higher.controlled < ALPHA).mean())),
    ("Relations en moins avec Kruskal-Wallis", "environ 15 %", pct(1 - len(kruskal) / len(significant))),
]
kept = {name: article[mask] for name, mask in [
    ("ANOVA à un facteur", article.anova < ALPHA), ("ANOVA de Welch", article.welch < ALPHA), ("Kruskal-Wallis", article.kruskal < ALPHA),
    ("Permutation par chant", article.permutation < ALPHA), ("ANOVA contrôlée pour les durées", article.controlled < ALPHA),
    ("ANOVA, puis Benjamini-Hochberg", article.anova_fdr), ("Permutation par chant, puis Benjamini-Hochberg", article.permutation_fdr),
    ("Kruskal-Wallis, puis Benjamini-Hochberg", article.kruskal_fdr), ("ANOVA contrôlée, puis Benjamini-Hochberg", article.controlled_fdr),
    ("Intervalle à 95 % de ω² au-dessus de 0", article.omega2_low > 0)]}
tests = [(name, count(len(rows)), count(rows.roi.nunique()), pct(rows.roi.nunique() / rois)) for name, rows in kept.items()]
calibration = pd.read_csv(ANALYSIS / "cohen2020_hvc_context_calibration.csv").set_index("test")
false_positives = lambda test: pct(calibration.false_positives[test], 0)

# ---- the relations by distance to the target phrase: how far in the past or the future the dependence reaches
distance = lambda direction, order: f"{order} phrase{'s' * (order > 1)} {'avant' if direction == 'past' else 'après'}"
at = {(direction, order): article[(article.direction == direction) & (article.order == order)] for direction in ("past", "future") for order in (1, 2, 3, 4)}
orders = [(("Passé, " if direction == "past" else "Futur, ") + distance(direction, order), count(len(rows)), pct((rows.anova < ALPHA).mean()), pct((rows.controlled < ALPHA).mean()),
           count(rows.anova_fdr.sum()), count(rows.controlled_fdr.sum())) for (direction, order), rows in at.items()]
past_corrected = [int(at["past", order].controlled_fdr.sum()) for order in (1, 2, 3, 4)]
order_bars = "\n".join(f'<div class="bar"><span class="name">{distance("past", order)}</span><span class="track"><span class="fill" style="width:{100 * (at["past", order].anova < ALPHA).mean() / 0.4:.1f}%;background:{COLOUR["neurons"]}"></span>'
                       f'<span class="mark" style="left:{100 * calibration.false_positives["anova"] / 0.4:.1f}%"></span></span><span class="value">{pct((at["past", order].anova < ALPHA).mean())}</span></div>' for order in (1, 2, 3, 4))

# ---- neurons and reservoirs (the mean of the three canaries), by signal, direction and order
summaries = pd.concat([pd.read_csv(ANALYSIS / "cohen2020_hvc_context_summary.csv")] + [pd.read_csv(ANALYSIS / f"{canary}_next_phrase_leak_random_ei_1000_context_summary.csv") for canary in CANARIES])
summary = summaries.groupby(["signal", "direction", "orders"]).mean(numeric_only=True)
questions = [(("past", "1"), "Phrase précédente"), (("future given past", "1"), "Phrase suivante, la précédente fixée")]
comparison = [[dot(signal) + name] + [cell for question, _ in questions for cell in (pct(summary.loc[(signal, *question), "anova"]), pct(summary.loc[(signal, *question), "controlled"]),
                                                                    pct(summary.loc[(signal, *question), "controlled_fdr"]), fr(summary.loc[(signal, *question), "omega2"], 3))]
              for signal, name in SIGNALS]
occurrences = {signal: summary.loc[(signal, "past", "1"), "occurrences"] for signal in ("neurons", "whole song")}
scale = 100 * max(summary.loc[(signal, *question), "decoding"] for signal, _ in SIGNALS for question, _ in questions) * 1.15
neuron = lambda question, column: summary.loc[("neurons", *question), column]

# ---- neurons and reservoirs by distance to the target phrase, from the rows by test: the shares of the (unit, test)
# pairs (each test weighted by its units), the median omega2 of the tests, the decoding over the tests decoded
by_distance = []
for source, name in [("neurons", "cohen2020_hvc")] + [(canary, f"{canary}_next_phrase_leak_random_ei_1000") for canary in CANARIES]:
    for (signal, direction, order), group in pd.read_csv(ANALYSIS / f"{name}_context_tests.csv").groupby(["signal", "direction", "order"]):
        tested, decoded = group[group.anova.notna() & (group.units > 0)], group[group.decoding.notna()]
        by_distance.append(dict(source=source, signal=signal, direction=direction, order=order, occurrences=tested.occurrences.median(), omega2=tested.omega2.median(),
                                **{column: np.average(tested[column], weights=tested.units) for column in ("anova", "controlled", "controlled_fdr")},
                                decoding=(decoded.decoding - decoded.decoding_chance).mean(), decoding_significant=(decoded.decoding_p < ALPHA).mean()))
by_distance = pd.DataFrame(by_distance).groupby(["signal", "direction", "order"]).mean(numeric_only=True)  # (the mean of the three canaries for the reservoirs)
signed = lambda value: f"{value:+.1f}".replace(".", ",").replace("-", "−")
side_by_side = "\n".join("<tr><td>" + ("Passé, " if direction == "past" else "Futur, ") + distance(direction, order) + "</td>" + "".join(
    f'<td class="n">{fr(by_distance.loc[(signal, direction, order), "occurrences"], 0)}</td>' + "".join(f'<td class="n">{pct(by_distance.loc[(signal, direction, order), column])}</td>' for column in ("anova", "controlled", "controlled_fdr"))
    for signal in ("neurons", "whole song")) + "</tr>" for direction in ("past", "future") for order in (1, 2, 3, 4))
effects = {direction: "\n".join(f"<tr><td>{dot(signal)}{name}</td>" + "".join(f'<td class="n">{fr(by_distance.loc[(signal, direction, order), "omega2"], 3)}</td>' for order in (1, 2, 3, 4))
                                + "".join(f'<td class="n">{signed(100 * by_distance.loc[(signal, direction, order), "decoding"])}</td>' for order in (1, 2, 3, 4)) + "</tr>" for signal, name in SIGNALS)
           for direction in ("past", "future")}
distance_scale = 100 * by_distance.decoding.max() * 1.15
SHOWN = [("past", 1), ("past", 2), ("past", 3), ("past", 4), ("future", 1), ("future", 2)]  # (the distances of the figure of the decoding)
distance_bars = "\n".join(f'<p class="note" style="margin:{0 if k == 0 else 12}px 0 4px"><b>{dot(signal)}{name}</b></p>\n<div class="bars">\n' + "\n".join(
    f'<div class="bar"><span class="name">{("Passé, " if direction == "past" else "Futur, ") + distance(direction, order)}</span><span class="track"><span class="fill" style="width:{max(0, 100 * 100 * by_distance.loc[(signal, direction, order), "decoding"] / distance_scale):.1f}%;background:{COLOUR[signal]}"></span></span>'
    f'<span class="value">{signed(100 * by_distance.loc[(signal, direction, order), "decoding"])} <small>{pct(by_distance.loc[(signal, direction, order), "decoding_significant"], 0)}</small></span></div>'
    for direction, order in SHOWN) + "\n</div>" for k, (signal, name) in enumerate(SIGNALS))
past = lambda signal, order, column: by_distance.loc[(signal, "past", order), column]

# ---- the two comparative tables: one criterion per row, one test per column
single = table(["Critère", "ANOVA à un facteur", "ANOVA de Welch", "Kruskal-Wallis", "Permutation par chant", "Modèle mixte"], [
    ["Ce qui est comparé", "Les moyennes du signal entre les contextes.", "Les mêmes moyennes, chacune pondérée par sa propre variance.", "Les rangs moyens du signal entre les contextes.",
     "Le <i>F</i> de l'ANOVA, face à ses valeurs quand les contextes sont échangés entre les chants.", "Les moyennes entre les contextes, une fois retirés le décalage de chaque chant et les covariables."],
    ["Hypothèse testée", "Tous les contextes ont la même moyenne.", "Tous les contextes ont la même moyenne.", "Tous les contextes ont la même loi.",
     "Le signal ne dépend pas du contexte.", "Tous les contextes ont la même moyenne, à chant et covariables égaux."],
    ["Loi de référence", "<i>F</i>(<i>k</i> − 1, <i>N</i> − <i>k</i>), exacte sous ses hypothèses.", "<i>F</i> approchée, aux degrés de liberté corrigés.", "χ² à <i>k</i> − 1 degrés de liberté, approchée.",
     "Les <i>B</i> permutations elles-mêmes.", "χ² à <i>k</i> − 1 degrés de liberté pour le rapport de vraisemblance, approchée."],
    ["Hypothèses clés", "Occurrences indépendantes, bruit normal, variances égales.", "Occurrences indépendantes, bruit normal.", "Occurrences indépendantes, même forme de loi dans chaque contexte.",
     "Chants échangeables entre eux.", "Bruit normal de même variance, et beaucoup d'occurrences par paramètre."],
    ["Atout principal", "Simple, rapide, et se lit directement.", "Tolère des variances et des effectifs inégaux.", "Insensible à l'asymétrie et aux valeurs extrêmes.",
     "Garde ensemble les occurrences d'un chant, sans supposer de loi.", "Ajuste les durées et la position en même temps que le contexte."],
    ["Limite principale", "Rejette trop quand des occurrences d'un même chant partagent un contexte.", "Ne traite pas la dépendance dans un chant.", "Teste les rangs, pas les moyennes, et perd un peu de puissance.",
     "Sa plus petite valeur <i>p</i> vaut 1 / (<i>B</i> + 1), et il coûte <i>B</i> calculs.", "Sa loi de référence ne tient pas avec une vingtaine d'occurrences."],
    ["Faux positifs mesurés ici, pour 5 % attendus"] + [f"<b>{false_positives(test)}</b>" for test in ("anova", "welch", "kruskal", "permutation", "mixed")],
    ["Corrige les tests multiples", "Non", "Non", "Non", "Non", "Non"],
])
population = table(["Critère", "Benjamini-Hochberg", "ω² avec son intervalle", "Décodage par la population"], [
    ["Ce qu'il donne", "Une liste de relations dont 5 % au plus sont fausses en moyenne.", "La part de la variance du signal que le contexte explique, avec un intervalle à 95 %.",
     "L'exactitude avec laquelle le contexte se prédit à partir de toutes les unités."],
    ["Question traitée", "Combien de relations sont réelles parmi toutes celles testées ?", "Quelle est la force de l'effet ?", "La population porte-t-elle l'information ?"],
    ["Hypothèses clés", "Tests indépendants, ou corrélés positivement.", "Chants tirés indépendamment les uns des autres.", "Plis faits de chants entiers, et hasard mesuré par permutation."],
    ["Atout principal", "Corrige les tests multiples en gardant de la puissance.", "Ne dépend pas du nombre d'occurrences, donc se compare entre signaux.", "Un test par phrase cible au lieu d'un par unité, corrélations entre unités comprises."],
    ["Limite principale", "Garde les défauts du test qu'il corrige.", "Ne retire pas les facteurs confondus, comme la durée.", "Ne dit pas quelles unités portent l'information."],
])

# ---- the synthetic table of the tests: one test per row, with its measured false positives and its verdict on these data
tag = lambda kind, word: f'<span class="tag {kind}">{word}</span>'
verdicts = "\n".join(f'<tr><td><b>{name}</b></td><td>{compares}</td><td>{corrects}</td><td>{limit}</td><td class="n">{false_positives(test) if test else "—"}</td><td>{verdict}</td></tr>' for name, compares, corrects, limit, test, verdict in [
    ("ANOVA à un facteur", "Les moyennes du signal entre les contextes.", "Aucun : c'est le test de l'article.", "Les durées confondues, les tests multiples et la dépendance dans un chant.", "anova", tag("no", "Jamais seule") + "Elle sert de point de départ."),
    ("ANOVA de Welch", "Les mêmes moyennes, pondérées par la variance de chaque contexte.", "Les variances inégales.", "Les mêmes que l'ANOVA.", "welch", tag("mid", "Inutile ici") + "Elle ne change pas le résultat."),
    ("Kruskal-Wallis", "Les rangs moyens du signal entre les contextes.", "L'asymétrie et les valeurs extrêmes.", "Les mêmes que l'ANOVA.", "kruskal", tag("mid", "Contrôle") + "Il confirme que l'asymétrie ne joue pas."),
    ("Permutation par chant", "Le <i>F</i> de l'ANOVA, face à ses valeurs quand les contextes sont échangés entre les chants.", "La dépendance dans un chant, sans supposer de loi.", "Sa plus petite valeur <i>p</i> vaut 1 / (<i>B</i> + 1), et les durées restent confondues.", "permutation", tag("mid", "Contrôle") + "Elle sert à mesurer les faux positifs des autres."),
    ("ANOVA contrôlée pour les durées", "Les moyennes entre les contextes, après une régression sur la durée et la position de la phrase.", "Les facteurs confondus liés au temps.", "Les tests multiples.", "controlled", tag("ok", "Retenue") + "Avec Benjamini-Hochberg, pour compter des neurones."),
    ("Modèle mixte", "Les moyennes entre les contextes, à chant et covariables égaux.", "La dépendance dans un chant et les covariables, en un seul modèle.", "Sa loi de référence demande bien plus d'une vingtaine d'occurrences.", "mixed", tag("no", "Écarté") + "Il rejette un tiers des tests sans effet."),
    ("Benjamini-Hochberg", "Les valeurs <i>p</i> de tous les tests, triées.", "Les tests multiples : 5 % au plus de fausses découvertes.", "Elle garde les défauts du test qu'elle corrige.", None, tag("ok", "Toujours") + "Après chaque test par unité."),
    ("ω² avec son intervalle", "La part de la variance du signal que le contexte explique.", "La dépendance au nombre d'occurrences.", "Il ne retire pas les facteurs confondus.", None, tag("ok", "Retenu") + "Pour comparer deux signaux."),
    ("Décodage par la population", "Le contexte prédit à partir de toutes les unités, sur des chants de test.", "Les tests multiples et les corrélations entre unités.", "Il ne désigne pas les unités qui portent l'information.", None, tag("ok", "Retenu") + "Pour dire si la population porte l'information."),
    ("MANOVA", "Les vecteurs des moyennes de toutes les unités, entre les contextes.", "Les corrélations entre unités.", "Elle demande plus d'occurrences que d'unités : une vingtaine pour 2 à 22 ROI par jour, une centaine pour 1 000 unités.", None, tag("no", "Inapplicable") + "Le décodage en est la version régularisée."),
])

# ---- the ROIs with a significant relation after each correction (the mark: the share reported by the article)
ARTICLE_SHARE = 0.212
funnel = "\n".join(f'<div class="bar"><span class="name">{name}</span><span class="track"><span class="fill" style="width:{100 * kept[key].roi.nunique() / rois / 0.3:.1f}%;background:{COLOUR["neurons"]}"></span>'
                   f'<span class="mark" style="left:{100 * ARTICLE_SHARE / 0.3:.1f}%"></span></span><span class="value">{pct(kept[key].roi.nunique() / rois)} <small>{count(kept[key].roi.nunique())} ROI</small></span></div>'
                   for name, key in [("ANOVA de l'article, sans correction", "ANOVA à un facteur"), ("avec le contrôle des durées", "ANOVA contrôlée pour les durées"),
                                     ("avec Benjamini-Hochberg", "ANOVA, puis Benjamini-Hochberg"), ("avec les deux corrections", "ANOVA contrôlée, puis Benjamini-Hochberg")])

# ---- the figure of the decoding by distance: one group of bars per distance, one bar per signal
CHART = [(signal, name, COLOUR[signal]) for signal, name in SIGNALS if signal != "current phrase only"]
ceiling = 5 * np.ceil(100 * by_distance.decoding.max() / 5)
chart = [f'<line class="grid" x1="44" x2="752" y1="{220 - 190 * level / ceiling:.1f}" y2="{220 - 190 * level / ceiling:.1f}"/><text class="tick" x="38" y="{224 - 190 * level / ceiling:.1f}" text-anchor="end">{level:.0f}</text>'
         for level in np.arange(0, ceiling + 1, 10)] + ['<line class="grid" x1="522" x2="522" y1="16" y2="262"/><text class="tick" x="284" y="260" text-anchor="middle">Phrases du passé</text><text class="tick" x="640" y="260" text-anchor="middle">Phrases du futur</text>']
for g, (direction, order) in enumerate(SHOWN):
    left = 60 + 112 * g + 28 * (direction == "future")
    for b, (signal, _, colour) in enumerate(CHART):
        value = 100 * by_distance.loc[(signal, direction, order), "decoding"]
        chart.append(f'<rect x="{left + 31 * b}" y="{220 - 190 * max(value, 0) / ceiling:.1f}" width="28" height="{190 * max(value, 0) / ceiling:.1f}" rx="2" fill="{colour}"/>'
                     f'<text x="{left + 31 * b + 14}" y="{215 - 190 * max(value, 0) / ceiling:.1f}" text-anchor="middle">{fr(value)}</text>')
    chart.append(f'<text class="group" x="{left + 45}" y="238" text-anchor="middle">{distance(direction, order)}</text>')
chart = '<svg class="chart" viewBox="0 0 760 266" role="img" aria-label="Décodage du contexte au-dessus du hasard, selon la distance à la phrase cible">' + "".join(chart) + "</svg>"
legend = "".join(f"<span>{dot(signal)}{name}</span>" for signal, name, _ in CHART)
memory = "\n".join("<tr><td>" + ("Passé, " if direction == "past" else "Futur, ") + distance(direction, order) + f'</td><td class="n">{count(at[direction, order].controlled_fdr.sum())}</td>'
                   + "".join(f'<td class="n">{fr(by_distance.loc[(signal, direction, order), "omega2"], 3)}</td>' for signal in ("neurons", "whole song"))
                   + "".join(f'<td class="n">{signed(100 * by_distance.loc[(signal, direction, order), "decoding"])}</td>' for signal, _, _ in CHART) + "</tr>" for direction, order in SHOWN)

# ---- the next phrase, the previous one fixed: the decoding of each signal
next_question = ("future given past", "1")
next_bars = "\n".join(f'<div class="bar"><span class="name">{name}</span><span class="track"><span class="fill" style="width:{100 * 100 * summary.loc[(signal, *next_question), "decoding"] / scale:.1f}%;background:{COLOUR[signal]}"></span></span>'
                      f'<span class="value">{signed(100 * summary.loc[(signal, *next_question), "decoding"])} <small>{pct(summary.loc[(signal, *next_question), "decoding_significant"], 0)}</small></span></div>' for signal, name in SIGNALS)

# ---- the older test on the reservoir of marron1 (hidden_states.py): the share of the pairs with P < ALPHA at the controlled ANOVA
marron1 = pd.read_csv(ANALYSIS / "next_phrase_calls_leak_random_ei_1000_hidden_states_summary.csv").set_index(["signal", "direction", "order"]).significant_controlled
marron1 = [(("Passé, " if direction == "past" else "Futur, ") + distance(direction, order), *(pct(marron1[signal, direction, order]) for signal in ("whole song", "current phrase only", "mfcc", "shuffled")))
           for direction in ("past", "future") for order in (1, 2, 3, 4)]

page = f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Les tests du contexte, comparés</title>
<style>
:root{{--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#898781;--bg:#fcfcfb;--bg-neutral:#eceae3;--border:#e1e0d9;--border-strong:#c3c2b7;--font-mono:ui-monospace,Menlo,Consolas,monospace;--series-1:#257de0;--series-2:#d2552a;--series-3:#8dbcf2;--series-4:#b9b8ad}}
@media (prefers-color-scheme: dark){{:root{{--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#898781;--bg:#151515;--bg-neutral:#232321;--border:#2c2c2a;--border-strong:#5a5a55;--series-1:#338ced;--series-2:#e8734a;--series-3:#1f5a9e;--series-4:#6f6e68}}}}
:root{{color-scheme:light dark}}
*{{box-sizing:border-box}}
body{{background:var(--bg);color:var(--text-primary);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0;padding:24px 16px 56px}}
main{{max-width:min(1180px,86%);margin:0 auto}}
h1{{font-size:22px;font-weight:600;margin:0 0 6px}}
h2{{font-size:17px;font-weight:600;margin:38px 0 6px}}
p{{margin:0 0 10px;max-width:860px}}
p.note{{font-size:13px;color:var(--text-secondary);line-height:1.5}}
ul{{margin:0 0 10px;padding-left:20px;max-width:860px}}
li{{margin-bottom:4px}}
code{{font-family:var(--font-mono);font-size:.92em}}
a{{color:inherit}}
.key{{background:var(--bg-neutral);border-radius:10px;padding:12px 16px;margin:10px 0;max-width:960px}}
.key ul{{margin:0;max-width:none}}
table{{border-collapse:collapse;font-size:14px;margin:8px 0 10px;max-width:100%}}
th,td{{text-align:left;vertical-align:top;padding:6px 14px 6px 0;border-bottom:1px solid var(--border)}}
th{{font-weight:600;font-size:13px;color:var(--text-secondary);border-bottom:1px solid var(--border-strong)}}
td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
table.compare td:first-child{{font-weight:600;font-size:13px;color:var(--text-secondary);white-space:nowrap}}
table.compare td{{min-width:150px}}
table.verdicts td{{font-size:13.5px}}
table.verdicts td:first-child{{white-space:nowrap}}
table.verdicts td:last-child{{min-width:230px}}
.tag{{display:inline-block;font-size:12px;font-weight:600;padding:0 8px;border-radius:9px;margin-right:6px;white-space:nowrap}}
.tag.ok{{background:#d7efdf;color:#14603a}}.tag.no{{background:#f6dbd4;color:#8a2c17}}.tag.mid{{background:var(--bg-neutral);color:var(--text-secondary)}}
details{{margin:6px 0;max-width:1180px}}
summary{{cursor:pointer;font-size:14px;font-weight:600;color:var(--text-secondary);padding:3px 0}}
details[open]{{margin-bottom:18px}}details[open] summary{{margin-bottom:6px}}
.sim{{background:var(--bg-neutral);border-radius:10px;padding:14px 16px;margin:10px 0;max-width:960px}}
.bars{{margin-top:6px;max-width:820px}}
.bar{{display:grid;grid-template-columns:250px minmax(0,1fr) 124px;gap:2px 12px;align-items:center;font-size:13px;margin-bottom:8px}}
.bar .track{{position:relative;height:16px;border-radius:4px;background:var(--bg)}}
.bar .fill{{display:block;height:100%;min-width:2px;border-radius:0 4px 4px 0;background:var(--series-1)}}
.bar .value{{font-variant-numeric:tabular-nums;text-align:right}}
.bar .value small{{color:var(--text-muted)}}
.bar .mark{{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text-primary)}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}}
svg.chart{{display:block;width:100%;max-width:820px;height:auto}}
svg.chart text{{font-size:11px;fill:var(--text-primary);font-variant-numeric:tabular-nums}}
svg.chart .tick{{fill:var(--text-muted)}}svg.chart .group{{font-weight:600}}svg.chart .grid{{stroke:var(--border-strong);stroke-width:.6}}
.legend{{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;color:var(--text-secondary);margin:6px 0 0}}
.legend span{{display:inline-flex;align-items:center}}
.home-link{{display:inline-flex;vertical-align:-0.08em;margin-right:.4em;color:inherit;text-decoration:none}}
@media (max-width:820px){{main{{max-width:none}}.bar{{grid-template-columns:150px minmax(0,1fr) 110px}}}}
@media print{{.home-link{{display:none}}details>*{{display:block}}}}
</style>
</head>
<body>
<main>
<h1><a class="home-link" href="../index.html" title="Index des visualisations" aria-label="Index des visualisations"><svg viewBox="0 0 24 24" width="0.92em" height="0.92em" aria-hidden="true"><path d="M12 2.8 2 11.4h2.8V21h5.4v-6.2h3.6V21h5.4v-9.6H22z" fill="currentColor"/></svg></a>Les tests du contexte : lequel retenir, et ce qu'ils disent des neurones de Cohen et al. et de nos réservoirs</h1>
<p>Cohen et al. (2020) testent par une ANOVA si l'activité d'un neurone de HVC pendant une phrase dépend de son <i>contexte</i>, c'est-à-dire des phrases chantées avant ou après. Leurs neurones sont des <i>ROI</i>, des régions d'intérêt dessinées chaque jour autour d'un corps cellulaire sur l'image du microscope. Cette page refait leur test sur leurs données, le compare à ceux qui peuvent le remplacer, puis applique les mêmes tests à nos réservoirs. Le <a href="../cours/anova_et_alternatives.html">cours sur l'ANOVA</a> dérive chaque test.</p>
<div class="key"><ul>
<li><b>Le bon test dépend de la question.</b> Pour compter des neurones, c'est l'ANOVA contrôlée pour les durées, suivie de Benjamini-Hochberg. Pour comparer deux signaux, ce sont ω² et le décodage par la population.</li>
<li><b>Les proportions de l'article se reproduisent, mais elles tiennent au seuil non corrigé.</b> {pct(significant.roi.nunique() / rois, 0)} des ROI ont une relation significative sans correction, contre 21,2 % dans l'article, et {pct(kept["ANOVA contrôlée, puis Benjamini-Hochberg"].roi.nunique() / rois, 0)} avec les deux corrections.</li>
<li><b>Les neurones gardent la trace d'une phrase du passé, nos réservoirs de deux.</b> À deux phrases de distance, le décodage vaut {signed(100 * past("neurons", 2, "decoding"))} points pour les neurones et {signed(100 * past("whole song", 2, "decoding"))} points pour le réservoir.</li>
<li><b>Pour la phrase suivante, les neurones ne font pas mieux que le son de la phrase.</b> Leur décodage vaut {signed(100 * neuron(next_question, "decoding"))} points, comme celui des MFCC.</li>
</ul></div>
<div class="legend">{"".join(f"<span>{dot(signal)}{name}</span>" for signal, name in SIGNALS)}<span>Chaque signal garde sa couleur dans toute la page.</span></div>

<h2>1. Pour compter des neurones, l'ANOVA contrôlée puis Benjamini-Hochberg ; pour comparer des signaux, ω² et le décodage</h2>
<p>Chaque test compare le signal d'une unité entre les occurrences d'une phrase cible qui diffèrent par leur contexte. Le tableau donne, pour chacun, le défaut de l'ANOVA qu'il corrige, ce qui lui manque sur ces données, et la conclusion à en tirer.</p>
<table class="verdicts">
<tr><th>Test</th><th>Ce qu'il compare</th><th>Défaut qu'il corrige</th><th>Ce qui lui manque ici</th><th class="n">Faux positifs</th><th>Verdict</th></tr>
{verdicts}
</table>
<p class="note">Les faux positifs sont mesurés sur les neurones : {count(calibration.pairs.max())} couples d'ordre 1, avec les contextes permutés entre les chants, où aucun effet ne reste. Un test bien réglé en rejette 5 %. <i>B</i> est le nombre de permutations.</p>
<details><summary>Le comparatif détaillé, critère par critère</summary>
<p class="note"><i>k</i> est le nombre de contextes et <i>N</i> le nombre d'occurrences.</p>
{single.replace("<table>", '<table class="compare">')}
{population.replace("<table>", '<table class="compare">')}
</details>

<h2>2. Les proportions de l'article se reproduisent, puis tombent de {pct(significant.roi.nunique() / rois, 0)} à {pct(kept["ANOVA contrôlée, puis Benjamini-Hochberg"].roi.nunique() / rois, 0)} des ROI avec les deux corrections</h2>
<p>Le dépôt Figshare de l'article donne le Δ<i>f</i>/<i>f</i> de {count(rois)} ROI et les syllabes de chaque chant, pour trois canaris. L'étape 1 des Méthodes en garde {count(selected)}, actives pendant au moins un type de phrase. L'étape 2 donne {count(len(article))} couples d'une ROI et d'un test, avec {fr(article.occurrences.median(), 0)} occurrences par couple en médiane.</p>
<div class="sim">
<p class="note" style="margin:0 0 8px">Part des {count(rois)} ROI avec au moins une relation significative. Le trait vertical marque la part donnée par l'article, 21,2 %.</p>
<div class="bars">
{funnel}
</div>
</div>
<p>Les deux défauts qui comptent sont ceux que le décompte de l'article ne corrige pas : les tests multiples et les durées. Welch, Kruskal-Wallis et la permutation par chant donnent entre {pct(kept["Permutation par chant"].roi.nunique() / rois)} et {pct(kept["ANOVA de Welch"].roi.nunique() / rois)} des ROI, comme l'ANOVA. Des neurones sensibles au contexte existent donc, mais ils sont environ {round(significant.roi.nunique() / kept["ANOVA contrôlée, puis Benjamini-Hochberg"].roi.nunique())} fois moins nombreux que dans le décompte sans correction.</p>
<details><summary>La réplication ligne à ligne, et ses écarts avec l'article</summary>
{table(["Résultat, avec la règle de l'article : <i>p</i> &lt; 0,05, sans correction", "Article", "Refait"], replication, numeric=(1, 2))}
<p class="note">Les proportions de ROI se retrouvent à quelques points près, sauf à l'ordre 2 et plus. Les décomptes de relations sont presque trois fois plus élevés. Quatre écarts de méthode peuvent l'expliquer, sans que les données permettent de les départager. Les ordres 3 et 4 sont testés ici. Le début et la fin du chant comptent comme des contextes. Le signal est le Δ<i>f</i>/<i>f</i>, et non le signal débruité de l'article. Les listes d'étiquettes que les auteurs ignorent ou fusionnent ne sont pas publiées. Le dépôt compte aussi {count(rois)} ROI, contre 2 010 dans l'article.</p>
</details>
<details><summary>Le décompte pour chaque test</summary>
{table([f"Test, sur les {count(len(article))} couples", "Relations avec <i>p</i> &lt; 0,05", "ROI concernées", f"Part des {count(rois)} ROI"], tests, numeric=(1, 2, 3))}
<p class="note">La procédure de Benjamini-Hochberg vise 5 % de fausses découvertes sur tous les couples testés. La permutation échange les contextes entre les chants qui ont le même nombre d'occurrences, avec <i>B</i> = 999. Le modèle mixte n'entre pas dans ce tableau : avec les contextes permutés, il rejette {false_positives("mixed")} des couples.</p>
</details>

<h2>3. Les neurones gardent la trace d'une phrase du passé, le réservoir de deux</h2>
<p>Le contexte peut être la phrase située une à quatre positions avant ou après la phrase cible. Les mêmes tests tournent sur les réservoirs de llb3, llb11 et llb16, trois autres canaris du même laboratoire. Le réservoir « chant entier » a entendu tout le chant jusqu'à la phrase cible, comme HVC. Les MFCC de la phrase cible donnent ce que le son de la phrase explique seul.</p>
<div class="sim">
<p class="note" style="margin:0 0 6px">Exactitude équilibrée du décodage du contexte au-dessus du hasard, en points, selon la distance à la phrase cible.</p>
{chart}
<div class="legend">{legend}</div>
</div>
<table>
<tr><th rowspan="2">Distance à la phrase cible</th><th class="n" rowspan="2">Relations des neurones<br>après les deux corrections</th><th colspan="2">ω² médian</th><th colspan="3">Décodage au-dessus du hasard, en points</th></tr>
<tr>{"".join(f'<th class="n">{dot(signal)}{name}</th>' for signal, name in [("neurons", "Neurones"), ("whole song", "Réservoir")] * 2 + [("mfcc", "MFCC")])}</tr>
{memory}
</table>
<p class="note">Les réservoirs sont des <code>random_ei</code> de 1 000 neurones, chacun avec sa propre recherche d'hyperparamètres, en moyenne sur les trois canaris. Les parts de tests significatifs ne se comparent pas entre neurones et réservoirs : un test a {fr(occurrences["neurons"], 0)} occurrences en médiane pour les neurones, contre {fr(occurrences["whole song"], 0)} pour un réservoir. Le ω² et le décodage ne dépendent pas de ce nombre.</p>
<ul>
<li><b>Le réservoir garde la phrase située deux phrases avant.</b> Son décodage y atteint {signed(100 * past("whole song", 2, "decoding"))} points, contre {signed(100 * past("mfcc", 2, "decoding"))} points pour les MFCC. À trois phrases, il retombe à {signed(100 * past("whole song", 3, "decoding"))} points, près du niveau des MFCC.</li>
<li><b>Les neurones sont au niveau du son de la phrase dès deux phrases de distance</b>, avec {signed(100 * past("neurons", 2, "decoding"))} points. Après les deux corrections, il leur reste {past_corrected[0]} relations à une phrase, puis {past_corrected[1]}, {past_corrected[2]} et {past_corrected[3]}.</li>
<li><b>Pour le futur, les neurones et le réservoir sont au même niveau</b> : {signed(100 * by_distance.loc[("neurons", "future", 1), "decoding"])} et {signed(100 * by_distance.loc[("whole song", "future", 1), "decoding"])} points à une phrase de distance.</li>
</ul>
<p>L'effet d'ordre 1 des neurones, {signed(100 * past("neurons", 1, "decoding"))} points, se voit avec une vingtaine d'occurrences par test. Il a la taille de l'effet d'ordre 2 du réservoir : un effet d'ordre 2 de cette taille chez les neurones se verrait donc aussi.</p>
<details><summary>D'où vient « quatre phrases » dans l'article, et le décompte des neurones par distance</summary>
<p>Le résumé de l'article annonce des neurones qui codent le passé « sur quatre phrases ». Cette portée vient d'un exemple, sa figure 4a-b. Une suite fixe de quatre phrases y est précédée de l'une ou l'autre de deux phrases, et quelques ROI gardent l'identité de cette phrase d'amont pendant les quatre phrases suivantes. La significativité est donnée par une ANOVA à un facteur. Le décompte de population réunit les ordres 2 et plus, avec 119 relations sur 398, sans chiffre pour l'ordre 3 ou 4 seul.</p>
{table(["Distance à la phrase cible", "Couples testés", "ANOVA, <i>p</i> &lt; 0,05", "Contrôlée, <i>p</i> &lt; 0,05", "Relations, ANOVA + BH", "Relations, contrôlée + BH"], orders, numeric=(1, 2, 3, 4, 5))}
<div class="sim">
<p class="note" style="margin:0 0 8px">Phrase du passé : part des couples avec <i>p</i> &lt; 0,05 à l'ANOVA de l'article. Le trait vertical marque les faux positifs mesurés de ce test, {false_positives("anova")}.</p>
<div class="bars">
{order_bars}
</div>
</div>
<p class="note">À 3 et 4 phrases de distance, l'ANOVA de l'article trouve {pct((at["past", 3].anova < ALPHA).mean())} et {pct((at["past", 4].anova < ALPHA).mean())} de couples significatifs, soit à peu près son taux de faux positifs. Ce décompte ne contredit pas l'exemple de la figure 4 : des ROI de ce type peuvent exister, mais elles sont trop rares pour se distinguer du hasard dans un test par neurone.</p>
</details>
<details><summary>Les parts de tests significatifs, neurones et réservoir côte à côte</summary>
<table>
<tr><th rowspan="2">Distance à la phrase cible</th><th colspan="4">{dot("neurons")}Neurones de HVC</th><th colspan="4">{dot("whole song")}Réservoir, chant entier</th></tr>
<tr>{"".join('<th class="n">Occurrences par test</th><th class="n">ANOVA</th><th class="n">Contrôlée</th><th class="n">Contrôlée + BH</th>' for _ in range(2))}</tr>
{side_by_side}
</table>
<p class="note">Part des couples d'une unité et d'un test avec <i>p</i> &lt; 0,05, et nombre médian d'occurrences par test. « BH » désigne Benjamini-Hochberg.</p>
</details>
<details><summary>Les quatre signaux : ω², décodage et part des tests décodés</summary>
<p class="note">Les colonnes 1 à 4 donnent la distance à la phrase cible, en phrases. Le réservoir « phrase cible seule » est relancé depuis un état nul au début de la phrase cible.</p>
<p class="note" style="margin-bottom:0"><b>Phrases du passé</b></p>
<table>
<tr><th rowspan="2">Signal</th><th colspan="4">ω² médian, selon la distance</th><th colspan="4">Décodage au-dessus du hasard, en points</th></tr>
<tr>{"".join(f'<th class="n">{order}</th>' for _ in range(2) for order in (1, 2, 3, 4))}</tr>
{effects["past"]}
</table>
<p class="note" style="margin-bottom:0"><b>Phrases du futur</b></p>
<table>
<tr><th rowspan="2">Signal</th><th colspan="4">ω² médian, selon la distance</th><th colspan="4">Décodage au-dessus du hasard, en points</th></tr>
<tr>{"".join(f'<th class="n">{order}</th>' for _ in range(2) for order in (1, 2, 3, 4))}</tr>
{effects["future"]}
</table>
<div class="sim">
<p class="note" style="margin:0 0 8px">Décodage au-dessus du hasard, en points, puis part des tests décodés avec <i>p</i> &lt; 0,05.</p>
{distance_bars}
</div>
</details>
<details><summary>L'ancien test sur le réservoir de marron1</summary>
<p class="note">Part des couples d'une unité et d'un test avec <i>p</i> &lt; 0,05 à l'ANOVA contrôlée, calculée par <code>hidden_states.py</code> sur le réservoir <code>random_ei</code> de 1 000 neurones de marron1 et ses 92 chants de test. La colonne « contextes permutés » vient d'un seul tirage.</p>
{table(["Distance à la phrase cible", dot("whole song") + "Chant entier", dot("current phrase only") + "Phrase cible seule", dot("mfcc") + "MFCC", "Contextes permutés"], marron1, numeric=(1, 2, 3, 4))}
</details>

<h2>4. À phrase précédente fixée, les neurones prédisent la phrase suivante comme les MFCC</h2>
<p>Ce test demande si le signal annonce la phrase suivante une fois la phrase précédente connue. C'est la question du readout de la tâche de prédiction : le signal porte-t-il un choix qui n'est pas déjà écrit dans le passé immédiat ?</p>
<div class="sim">
<p class="note" style="margin:0 0 8px">Décodage de la phrase suivante, la précédente fixée : exactitude équilibrée au-dessus du hasard, en points, puis part des tests décodés avec <i>p</i> &lt; 0,05.</p>
<div class="bars">
{next_bars}
</div>
</div>
<p>La population de neurones du jour décode la phrase suivante {fr(100 * neuron(next_question, "decoding"))} points au-dessus du hasard, comme les MFCC de la phrase. Le réservoir relancé sur la phrase cible seule fait un peu mieux que celui qui a entendu tout le chant : ici, le son de la phrase compte plus que la mémoire.</p>
<details><summary>Les tests par unité à une phrase de distance, pour les quatre signaux</summary>
<table>
<tr><th rowspan="2">Signal</th><th colspan="4">Phrase précédente</th><th colspan="4">Phrase suivante, la précédente fixée</th></tr>
<tr>{"".join('<th class="n">ANOVA</th><th class="n">contrôlée</th><th class="n">contrôlée + BH</th><th class="n">ω² médian</th>' for _ in questions)}</tr>
{chr(10).join("<tr><td>" + row[0] + "</td>" + "".join(f'<td class="n">{cell}</td>' for cell in row[1:]) + "</tr>" for row in comparison)}
</table>
<p class="note">Part des couples d'une unité et d'un test avec <i>p</i> &lt; 0,05, et ω² médian.</p>
</details>

<h2>5. Quatre réserves limitent ces conclusions</h2>
<ul>
<li><b>Les oiseaux ne sont pas les mêmes</b> : les trois canaris de l'imagerie d'un côté, llb3, llb11 et llb16 de l'autre. Le dépôt des neurones ne contient pas l'audio.</li>
<li><b>Les neurones d'un jour sont un petit échantillon de HVC</b>, de 2 à 22 ROI en médiane selon le canari, déjà triées par l'étape 1. Toutes les unités d'un réservoir sont lues.</li>
<li><b>Le signal est le Δ<i>f</i>/<i>f</i></b>, et non le signal débruité de l'article, ce qui peut coûter de la puissance aux ordres élevés.</li>
<li><b>Un test sur les neurones a cinq fois moins d'occurrences</b> qu'un test sur un réservoir. Le décodage des neurones est donc moins précis, et un effet faible peut lui échapper.</li>
</ul>

<h2>Sources et fichiers</h2>
<ul class="note">
<li>Cohen, Shen, Semu, Leman, Liberti, Perkins, Liberti, Kotton, Gardner (2020). Hidden neural states underlie canary song syntax. <i>Nature</i> 582, 539-544. La colonne « Article » reprend son texte et ses Méthodes.</li>
<li>Cohen (2020). Nature2020_Hidden_neural_states_underlie_canary_song_syntax.zip. Figshare, <a href="https://doi.org/10.6084/m9.figshare.12006657">doi:10.6084/m9.figshare.12006657</a>, téléchargé par <code>canopy/datasets/download_cohen2020.py</code>.</li>
<li>Les tests sont calculés par <code>canopy/studies/next_phrase/analysis/context_tests.py</code>, et cette page par <code>visualisations/outils/make_tests_statistiques.py</code> à partir de ses fichiers <code>*_context_*.csv</code>.</li>
</ul>
</main>
</body>
</html>
"""
OUT.write_text(page)
print(f"{OUT}: {len(article)} pairs, {rois} ROIs, {selected} selected")
