"""
Writes visualisations/résultats/tests_statistiques.html: the statistical tests of the dependence of a signal on the
phrases sung before or after it. One table gives the verdict on each test (what it compares, the flaw it corrects, what
it lacks here, its measured false positives); then their results, by correction and by distance to the target phrase, on the HVC neurons of Cohen et al. 2020 and on the reservoirs of
the next phrase of llb3, llb11 and llb16; then every test up to ten phrases before and five after, the intermediate
phrases fixed as in the article or free (a figure per test, a line per signal). The derivations of the tests are in visualisations/cours/anova_et_alternatives.html.

Read, in outputs/next_phrase/audio/analysis/ (canopy.studies.next_phrase.analysis.context_tests, sources "neurons",
"calibration" and "reservoir"): cohen2020_hvc_context_pairs.csv (one row per ROI and test), cohen2020_hvc_context_summary.csv,
cohen2020_hvc_context_calibration.csv, cohen2020_hvc_context_tests.csv and, for the three canaries,
<canary>_next_phrase_leak_random_ei_1000_context_summary.csv and ..._context_tests.csv (one row per test and signal); and the cache of the signals of the neurons (canopy/datasets/data/cohen2020/phrase_signals.pkl, computed if
missing: about five minutes) for the numbers of ROIs; and next_phrase_calls_leak_random_ei_1000_hidden_states_summary.csv
(the older test on the reservoir of marron1); and, in outputs/next_phrase/calcium/performances/
(canopy.studies.next_phrase.calcium), <canary>_next_phrase_calcium_[labels_][leak_]hpo.csv (the reservoirs driven by the
calcium signals, one row per condition, size, seed and day), <canary>_calcium_prediction.csv and ..._days.csv (the readouts
without reservoir on every modelled day), for the section on the prediction of the next phrase from the ROIs. The details of each result are folded under its section. The values reported by the article are those of its text and Methods.
With the section of the tests with the corrected boundaries (tests_statistiques_frontieres.py), before the reservations.
Usage: python visualisations/outils/make_tests_statistiques.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from canopy.studies.next_phrase.analysis.context_tests import neuron_days
from tests_statistiques_frontieres import section as boundaries_section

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
article = pairs[pairs.direction.isin(["past", "future"]) & (pairs.intermediate_phrases == "fixed") & (pairs.order <= 4)]  # (the tests of the article)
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
summary = summaries[summaries.intermediate_phrases == "fixed"].groupby(["signal", "direction", "order"]).mean(numeric_only=True)
questions = [(("past", 1), "Phrase précédente"), (("future given past", 1), "Phrase suivante, la précédente fixée")]
comparison = [[dot(signal) + name] + [cell for question, _ in questions for cell in (pct(summary.loc[(signal, *question), "anova"]), pct(summary.loc[(signal, *question), "controlled"]),
                                                                    pct(summary.loc[(signal, *question), "controlled_fdr"]), fr(summary.loc[(signal, *question), "omega2"], 3))]
              for signal, name in SIGNALS]
occurrences = {signal: summary.loc[(signal, "past", 1), "occurrences"] for signal in ("neurons", "whole song")}
scale = 100 * max(summary.loc[(signal, *question), "decoding"] for signal, _ in SIGNALS for question, _ in questions) * 1.15
neuron = lambda question, column: summary.loc[("neurons", *question), column]

# ---- neurons and reservoirs by distance to the target phrase, from the rows by test: the shares of the (unit, test)
# pairs (each test weighted by its units), the median omega2 of the tests, the decoding over the tests decoded
by_distance = []
for source, name in [("neurons", "cohen2020_hvc")] + [(canary, f"{canary}_next_phrase_leak_random_ei_1000") for canary in CANARIES]:
    rows = pd.read_csv(ANALYSIS / f"{name}_context_tests.csv")
    for (signal, direction, order), group in rows[(rows.intermediate_phrases == "fixed") & (rows.order <= 4)].groupby(["signal", "direction", "order"]):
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
next_question = ("future given past", 1)
next_bars = "\n".join(f'<div class="bar"><span class="name">{name}</span><span class="track"><span class="fill" style="width:{100 * 100 * summary.loc[(signal, *next_question), "decoding"] / scale:.1f}%;background:{COLOUR[signal]}"></span></span>'
                      f'<span class="value">{signed(100 * summary.loc[(signal, *next_question), "decoding"])} <small>{pct(summary.loc[(signal, *next_question), "decoding_significant"], 0)}</small></span></div>' for signal, name in SIGNALS)


# ---- up to ten phrases before and five after, test by test: the share of the (unit, test) pairs with P < ALPHA (each
# test weighted by its units) and the share of the tests decoded with P < ALPHA, with the intermediate phrases fixed (as
# in the article) or free (the marginal dependence on the k-th phrase); the reservoirs averaged over the three canaries
FAMILIES = [("anova", "ANOVA de l'article"), ("controlled", "ANOVA contrôlée pour les durées"), ("welch", "ANOVA de Welch"), ("kruskal", "Kruskal-Wallis"),
            ("permutation", "Permutation par chant"), ("mixed", "Modèle mixte (neurones)"), ("controlled_fdr", "ANOVA contrôlée, puis Benjamini-Hochberg"), ("decoding_significant", "Décodage par la population")]
PAST_RANGE, FUTURE_RANGE = range(1, 11), range(1, 6)
reach = []
for source, name in [("neurons", "cohen2020_hvc")] + [(canary, f"{canary}_next_phrase_leak_random_ei_1000") for canary in CANARIES]:
    rows = pd.read_csv(ANALYSIS / f"{name}_context_tests.csv")
    rows = pd.concat([rows, rows[rows.order == 1].assign(intermediate_phrases="free")])  # (at one phrase, nothing lies in between: the same tests)
    for (signal, direction, mode, order), group in rows.groupby(["signal", "direction", "intermediate_phrases", "order"]):
        tested, decoded = group[group.anova.notna() & (group.units > 0)], group[group.decoding.notna()]
        reach.append(dict(source=source, signal=signal, direction=direction, mode=mode, order=order, tests=len(group), pairs=tested.units.sum(), occurrences=tested.occurrences.median(),
                          **{family: np.average(tested.loc[tested[family].notna(), family], weights=tested.loc[tested[family].notna(), "units"]) if (tested[family].notna() & (tested.units > 0)).any() else np.nan
                             for family, _ in FAMILIES[:-1] if family in tested},
                          decoding_significant=(decoded.decoding_p < ALPHA).mean() if len(decoded) else np.nan))
reach = pd.DataFrame(reach)
reach_tests = reach.groupby(["signal", "direction", "mode", "order"]).tests.agg(["sum", "count"])  # (tests over the canaries, canaries with tests)
reach = reach.groupby(["signal", "direction", "mode", "order"]).mean(numeric_only=True)
value_at = lambda signal, direction, mode, order, family: reach[family].get((signal, direction, mode, order), np.nan) if family in reach else np.nan
slots = [("past", order) for order in reversed(PAST_RANGE)] + [(None, None)] + [("future", order) for order in FUTURE_RANGE]  # (x positions: past, gap, future)
slot_label = lambda direction, order: f"−{order}" if direction == "past" else f"+{order}"
panels = []
for family, title in FAMILIES:
    top = max(0.1, np.nanmax([value_at(signal, direction, mode, order, family) for signal, _ in SIGNALS for direction in ("past", "future", "future given past")
                              for mode in ("fixed", "free") for order in PAST_RANGE]))
    top = np.ceil(top * 10) / 10
    x = lambda slot: 34 + 16.5 * slot
    y = lambda value: 150 - 130 * value / top
    svg = [f'<text class="group" x="34" y="11">{title}</text>']
    for level in np.arange(0, top + 1e-9, 0.1 if top <= 0.5 else 0.2):
        svg.append(f'<line class="grid" x1="34" x2="298" y1="{y(level):.1f}" y2="{y(level):.1f}"/><text class="tick" x="30" y="{y(level) + 3.5:.1f}" text-anchor="end">{100 * level:.0f}</text>')
    svg.append(f'<line x1="34" x2="298" y1="{y(ALPHA):.1f}" y2="{y(ALPHA):.1f}" stroke="var(--text-muted)" stroke-dasharray="2 3"/>')
    for slot, (direction, order) in enumerate(slots):
        if direction and (direction == "future" or order % 2 == 0 or order == 1):  # (past: every other distance, and the previous phrase)
            svg.append(f'<text class="tick" x="{x(slot):.1f}" y="164" text-anchor="middle">{slot_label(direction, order)}</text>')
    for future in ("future", "future given past"):
        group = []
        for signal, signal_name in SIGNALS:
            for mode, dash in (("fixed", ""), ("free", ' stroke-dasharray="4 3"')):
                points = [(slot, value_at(signal, future if direction == "future" else direction, mode, order, family)) for slot, (direction, order) in enumerate(slots) if direction]
                points = [(slot, value) for slot, value in points if np.isfinite(value)]
                for segment in np.split(np.array(points), np.flatnonzero(np.diff([slot for slot, _ in points]) > 1) + 1) if points else []:  # (no line across a missing distance, nor from the past to the future)
                    if len(segment) > 1:
                        group.append(f'<polyline fill="none" stroke="{COLOUR[signal]}" stroke-width="1.6"{dash} points="' + " ".join(f"{x(slot):.1f},{y(value):.1f}" for slot, value in segment) + '"/>')
                for slot, value in points:
                    direction, order = slots[int(slot)]
                    key = (signal, future if direction == "future" else direction, mode, order)
                    tests_here = int(reach_tests["sum"].get(key, 0))
                    group.append(f'<circle cx="{x(slot):.1f}" cy="{y(value):.1f}" r="{2.4 if mode == "fixed" else 1.8}" fill="{COLOUR[signal] if mode == "fixed" else "var(--bg)"}" stroke="{COLOUR[signal]}">'
                                 f'<title>{signal_name}, {distance("past" if direction == "past" else "future", order)}, intermédiaires {"fixées" if mode == "fixed" else "libres"} : {pct(value)} ({count(tests_here)} tests)</title></circle>')
        svg.append(f'<g class="{"plain" if future == "future" else "given"}">' + "".join(group) + "</g>")
    panels.append('<svg class="panel" viewBox="0 0 306 172" role="img" aria-label="' + title + ' selon la distance">' + "".join(svg) + "</svg>")
reach_panels = "\n".join(panels)
reach_legend = "".join(f"<span>{dot(signal)}{name}</span>" for signal, name in SIGNALS) + '<span><svg width="26" height="8"><line x1="0" x2="26" y1="4" y2="4" stroke="var(--text-secondary)" stroke-width="1.6"/></svg>&nbsp;intermédiaires fixées</span><span><svg width="26" height="8"><line x1="0" x2="26" y1="4" y2="4" stroke="var(--text-secondary)" stroke-width="1.6" stroke-dasharray="4 3"/></svg>&nbsp;intermédiaires libres</span>'
# the number of tests at each distance, neurons and reservoirs (summed over the three canaries)
count_rows = []
for direction, order in [slot for slot in slots if slot[0]]:
    cells = []
    for signal in ("neurons", "whole song"):
        for mode in ("fixed", "free"):
            cells.append(count(reach_tests["sum"].get((signal, direction, mode, order), 0)))
    count_rows.append([("Passé, " if direction == "past" else "Futur, ") + distance(direction, order)] + cells)
reach_counts = table(["Distance à la phrase cible", "Neurones, fixées", "Neurones, libres", "Réservoirs, fixées", "Réservoirs, libres"], count_rows, numeric=(1, 2, 3, 4))
# the shares of each signal, test by test, in tables (fixed / free)
reach_tables = "\n".join(f'<p class="note" style="margin:12px 0 0"><b>{dot(signal)}{signal_name}</b></p>' + table(["Distance"] + [title for family, title in FAMILIES if signal == "neurons" or family != "mixed"], [
    [slot_label(direction, order)] + [" / ".join("—" if not np.isfinite(value_at(signal, direction, mode, order, family)) else pct(value_at(signal, direction, mode, order, family), 0) for mode in ("fixed", "free"))
                                     for family, _ in FAMILIES if signal == "neurons" or family != "mixed"] for direction, order in [slot for slot in slots if slot[0]]], numeric=tuple(range(1, 9)))
    for signal, signal_name in SIGNALS)


far = lambda signal, mode, direction="past", family="controlled_fdr", orders=None: np.nanmax([value_at(signal, direction, mode, order, family) for order in (orders or (PAST_RANGE if direction == "past" else FUTURE_RANGE)) if order > 1])
at_reach = lambda signal, mode, order, direction="past", family="controlled_fdr": value_at(signal, direction, mode, order, family)
free_anova = [value_at("neurons", "past", "free", order, "anova") for order in PAST_RANGE if order > 1]
reach_conclusions = f"""<ul>
<li><b>À phrases intermédiaires fixées, la trace du passé s'arrête à une phrase pour les neurones et à deux pour le réservoir.</b> Après le contrôle des durées et Benjamini-Hochberg, {pct(at_reach("neurons", "fixed", 1))} des couples des neurones restent significatifs pour la phrase précédente, et au plus {pct(far("neurons", "fixed"))} au-delà. Le réservoir « chant entier » passe de {pct(at_reach("whole song", "fixed", 1))} à une phrase à {pct(at_reach("whole song", "fixed", 2))} à deux, puis {pct(at_reach("whole song", "fixed", 3))} à trois.</li>
<li><b>À phrases intermédiaires libres, la dépendance décroît lentement, même pour le son de la phrase cible.</b> Pour le réservoir, {pct(at_reach("whole song", "free", 4))} des couples restent significatifs à quatre phrases et {pct(at_reach("whole song", "free", 6))} à six. Pour les MFCC de la phrase cible, ces parts valent {pct(at_reach("mfcc", "free", 4))} et {pct(at_reach("mfcc", "free", 6))}. Les MFCC n'ont aucune mémoire : cette portée vient de l'enchaînement des phrases, où la phrase lointaine annonce les phrases intermédiaires, qui façonnent la cible.</li>
<li><b>Les neurones restent au niveau du hasard à toutes les distances libres</b>, avec au plus {pct(far("neurons", "free"))} des couples après les deux corrections. Sans aucune correction, l'ANOVA de l'article dépasse pourtant son taux de faux positifs, {false_positives("anova")}, à {sum(value > calibration.false_positives["anova"] for value in free_anova)} des {len(free_anova)} distances de 2 à 10 phrases, avec jusqu'à {pct(max(free_anova))}. Le test marginal sans correction suffirait donc à « montrer » une mémoire de plusieurs phrases.</li>
<li><b>Après la phrase cible, le profil est le même.</b> À phrases intermédiaires fixées, le réservoir passe de {pct(at_reach("whole song", "fixed", 1, "future"))} à une phrase à {pct(at_reach("whole song", "fixed", 2, "future"))} à deux. Les neurones ne dépassent pas {pct(max(at_reach("neurons", "fixed", 1, "future"), far("neurons", "fixed", "future")))}, même à une phrase.</li>
</ul>"""

long_range = f"""<h2>4. Jusqu'à dix phrases avant et cinq après, test par test</h2>
<p>Les mêmes tests sont prolongés jusqu'à la dixième phrase avant la phrase cible et la cinquième après. Au-delà d'une phrase, les phrases situées entre le contexte et la cible sont soit <i>fixées</i>, comme dans l'article, soit <i>libres</i>. Fixées, elles isolent l'effet de la phrase lointaine, mais les suites identiques deviennent rares : il ne reste plus aucun test au-delà de {max(order for (signal, direction, mode, order) in reach_tests.index if signal == "neurons" and direction == "past" and mode == "fixed")} phrases pour les neurones. Libres, elles gardent un test par phrase cible à toutes les distances, mais l'effet d'une phrase lointaine peut alors venir des phrases plus proches, qui en dépendent.</p>
<div class="sim">
<p class="note" style="margin:0 0 6px">Part des couples d'une unité et d'un test avec <i>p</i> &lt; 0,05 pour chaque test, en %, et part des tests où le décodage par la population a <i>p</i> &lt; 0,05. Le pointillé gris marque 5 %. L'axe donne la distance à la phrase cible : −3 pour trois phrases avant, +2 pour deux phrases après. Le survol d'un point donne sa valeur et son nombre de tests.</p>
<p class="note" style="margin:0 0 8px">Phrases après la cible : <label><input type="radio" name="future" value="plain" checked> sans condition</label> <label><input type="radio" name="future" value="given"> la phrase précédente fixée</label></p>
<div class="panels" data-future="plain">
{reach_panels}
</div>
<div class="legend">{reach_legend}</div>
</div>
{reach_conclusions}
<details><summary>Le nombre de tests à chaque distance</summary>
{reach_counts}
<p class="note">Pour les réservoirs, la somme sur llb3, llb11 et llb16. Un test est une phrase cible avec une suite de phrases intermédiaires (fixées) ou toutes ses occurrences (libres), dont au moins 10 occurrences et 2 contextes, chacun dans 2 chants au moins.</p>
</details>
<details><summary>Les parts pour chaque signal, test par test (intermédiaires fixées / libres)</summary>
{reach_tables}
<p class="note">Phrases après la cible sans condition. « — » : aucun test à cette distance.</p>
</details>"""

# ---- the prediction of the next phrase from the calcium signals (canopy.studies.next_phrase.calcium): on the days kept
# out of the studies, the readouts without reservoir and the reservoirs of each input of the readout, leak and size
CALCIUM = ROOT / "outputs" / "next_phrase" / "calcium" / "performances"
IMAGED = ["cohen2020_1", "cohen2020_2", "cohen2020_3"]
SIZE = 1000  # (the size of the figure; the other one in the folded table)
pooled = lambda rows: (rows.accuracy * rows.points).sum() / rows.points.sum()  # (the accuracy over the points of all the days)
calcium = {}
for canary in IMAGED:
    rois_of_day = pd.read_csv(CALCIUM / f"{canary}_calcium_prediction_days.csv").drop_duplicates("day").set_index("day").rois
    for with_labels in (False, True):
        for leak in (True, False):
            results = pd.read_csv(CALCIUM / f"{canary}_next_phrase_calcium_{'labels_' * with_labels}{'leak_' * leak}hpo.csv")
            reference = results[results.condition == ("labels 2" if with_labels else "rois")].set_index("day")
            for condition in ("labels 2", "rois", "rois + labels 2"):
                calcium[canary, condition] = pooled(results[results.condition == condition])
            calcium[canary, "days"], calcium[canary, "points"], calcium[canary, "rois per day"] = len(reference), int(reference.points.sum()), rois_of_day[reference.index].median()
            for size in (500, 1000):
                rows = results[(results.condition == ("reservoir + labels 2" if with_labels else "reservoir")) & (results.network_size == size)]
                seeds = rows.groupby("seed").apply(pooled, include_groups=False)
                gain = 100 * (rows.groupby("day").accuracy.mean() - reference.accuracy)  # (per day: the mean over the seeds minus the readout without reservoir)
                calcium[canary, with_labels, leak, size] = dict(accuracy=seeds.mean(), std=seeds.std(), gain=gain.mean(), positive=int((gain > 0).sum()),
                                                               p=wilcoxon(gain).pvalue if len(gain) > 5 else None)  # (signed-rank test over the days)
shown = lambda canary, with_labels: calcium[canary, with_labels, True, SIZE]
ROI_COLOUR, LABELS_COLOUR = COLOUR["neurons"], "var(--labels)"
INPUTS = [("ROI, readout direct", f"color-mix(in srgb, {ROI_COLOUR} 45%, transparent)"), ("ROI dans un réservoir", ROI_COLOUR), ("Étiquettes des deux dernières phrases", LABELS_COLOUR),
          ("Réservoir sur les ROI + étiquettes", f"repeating-linear-gradient(135deg, {LABELS_COLOUR} 0 7px, {ROI_COLOUR} 7px 14px)")]
calcium_bars = "\n".join(
    f'<p class="note" style="margin:{0 if k == 0 else 12}px 0 4px"><b>{canary}</b> : {calcium[canary, "days"]} jour{"s" * (calcium[canary, "days"] > 1)}, {count(calcium[canary, "points"])} phrases, {fr(calcium[canary, "rois per day"], 0)} ROI par jour en médiane</p>\n<div class="bars">\n'
    + "\n".join(f'<div class="bar"><span class="name">{name}</span><span class="track"><span class="fill" style="width:{100 * value:.1f}%;background:{colour}"></span>'
                + (f'<span class="mark" style="left:{100 * mark:.1f}%"></span>' if mark else "") + f'</span><span class="value">{pct(value)}' + (f" <small>± {fr(100 * std)}</small>" if std else "") + "</span></div>"
                for (name, colour), (value, mark, std) in zip(INPUTS, [(calcium[canary, "rois"], None, None), (shown(canary, False)["accuracy"], calcium[canary, "rois"], shown(canary, False)["std"]),
                                                                        (calcium[canary, "labels 2"], None, None), (shown(canary, True)["accuracy"], calcium[canary, "labels 2"], shown(canary, True)["std"])]))
    + "\n</div>" for k, canary in enumerate(IMAGED))
calcium_legend = "".join(f'<span><span class="dot" style="background:{colour}"></span>{name}</span>' for name, colour in INPUTS)
p_value = lambda p: "un seul jour" if p is None else "<i>p</i> &lt; 0,001" if p < 0.001 else f"<i>p</i> = {fr(p, 3 if p < 0.01 else 2)}"
gain_cell = lambda canary, result: f'{signed(result["gain"])}<br><small>' + ("un seul jour" if result["p"] is None else f'{result["positive"]} jours sur {calcium[canary, "days"]}<br>{p_value(result["p"])}') + "</small>"
calcium_table = ('<table>\n<tr><th rowspan="2">Canari</th><th rowspan="2" class="n">Jours</th><th colspan="3">Sans les étiquettes</th><th colspan="4">Avec les étiquettes des deux dernières phrases</th></tr>\n'
                 '<tr><th class="n">ROI, direct</th><th class="n">Réservoir</th><th class="n">Gain par jour</th><th class="n">Étiquettes seules</th><th class="n">+ ROI, direct</th><th class="n">+ réservoir</th><th class="n">Gain par jour</th></tr>\n'
                 + "\n".join("<tr><td>" + canary + "</td>" + "".join(f'<td class="n">{cell}</td>' for cell in (
                     calcium[canary, "days"], pct(calcium[canary, "rois"]), pct(shown(canary, False)["accuracy"]), gain_cell(canary, shown(canary, False)),
                     pct(calcium[canary, "labels 2"]), pct(calcium[canary, "rois + labels 2"]), pct(shown(canary, True)["accuracy"]), gain_cell(canary, shown(canary, True)))) + "</tr>" for canary in IMAGED)
                 + "\n</table>")
calcium_variants = table(["Entrée du readout", "Fuite", "Neurones"] + IMAGED,
                         [("Réservoir sur les ROI + étiquettes" if with_labels else "Réservoir sur les ROI", "avec" if leak else "sans", count(size),
                           *(f'{pct(calcium[canary, with_labels, leak, size]["accuracy"])} <small>± {fr(100 * calcium[canary, with_labels, leak, size]["std"])}</small>' for canary in IMAGED))
                          for with_labels in (False, True) for leak in (True, False) for size in (500, 1000)], numeric=range(2, 6))
direct = {canary: pd.read_csv(CALCIUM / f"{canary}_calcium_prediction.csv").set_index("model") for canary in IMAGED}  # (the readouts without reservoir on every modelled day)
calcium_direct = table(["Entrée du readout, sans réservoir"] + [f'{canary} <small>{direct[canary].days.iloc[0]} jours</small>' for canary in IMAGED],
                       [(name, *(pct(direct[canary].loc[model, column]) for canary in IMAGED)) for name, model, column in
                        [("ROI", "rois", "accuracy"), ("Étiquette de la dernière phrase", "labels 1", "accuracy"), ("Étiquettes des deux dernières phrases", "labels 2", "accuracy"),
                         ("ROI + étiquette de la dernière phrase", "rois + labels 1", "accuracy"), ("ROI + étiquettes des deux dernières phrases", "rois + labels 2", "accuracy"),
                         ("ROI permutées + étiquettes des deux dernières phrases", "rois + labels 2", "shuffled_accuracy")]]
                       + [("Valeur <i>p</i> de la permutation", *(fr(direct[canary].loc["rois + labels 2", "p"], 2) for canary in IMAGED))], numeric=range(1, 4))
best, second = shown(IMAGED[0], True), shown(IMAGED[1], True)
reservoir_gains = sorted(100 * (shown(canary, False)["accuracy"] - calcium[canary, "rois"]) for canary in IMAGED)
without_leak = sorted(100 * calcium[canary, False, False, SIZE]["accuracy"] for canary in IMAGED)
calcium_section = f"""<h2>6. Lus par un réservoir, les neurones prédisent mieux la phrase suivante, et ajoutent environ un point aux étiquettes</h2>
<p>Les sections précédentes testent une dépendance. Celle-ci mesure une prédiction : à la fin de chaque phrase, un modèle qui reçoit le Δ<i>f</i>/<i>f</i> des ROI donne la phrase suivante. Un modèle est ajusté par jour, puisque les ROI changent chaque jour, sur les jours qui ont au moins 5 ROI et 200 phrases. Son exactitude vient d'une validation croisée entre les enregistrements du jour.</p>
<p>Quatre entrées du readout sont comparées.</p>
<ul>
<li><b>Les ROI en readout direct</b> sont résumées par deux moyennes par ROI : le Δ<i>f</i>/<i>f</i> sur la phrase, et sur ses 0,3 dernières secondes.</li>
<li><b>Les ROI dans un réservoir</b> passent par un réservoir de {count(SIZE)} neurones avec fuite, qui reçoit leurs traces à 30 images par seconde. Le readout reçoit l'état du réservoir à la fin de la phrase.</li>
<li><b>Les étiquettes</b> des deux dernières phrases servent de référence sans neurone.</li>
<li><b>Le réservoir et les étiquettes</b> sont donnés ensemble au readout.</li>
</ul>
<p>Chaque réservoir a sa propre recherche de 400 essais, faite sur un jour sur deux. Les chiffres portent sur les autres jours, avec 10 graines.</p>
<div class="sim">
<p class="note" style="margin:0 0 8px">Exactitude de la prédiction de la phrase suivante, sur les jours tenus hors de la recherche. Le trait noir marque la même entrée sans réservoir ; ± : écart-type entre les 10 graines.</p>
{calcium_bars}
<div class="legend">{calcium_legend}</div>
</div>
<ul>
<li><b>Le réservoir tire des ROI {fr(reservoir_gains[0], 0)} à {fr(reservoir_gains[-1], 0)} points de plus que le readout direct.</b> La trace complète contient donc davantage que deux moyennes par phrase. Le gain est positif {shown(IMAGED[0], False)["positive"]} jours sur {calcium[IMAGED[0], "days"]} chez {IMAGED[0]}, et {shown(IMAGED[1], False)["positive"]} sur {calcium[IMAGED[1], "days"]} chez {IMAGED[1]}.</li>
<li><b>Ajouté aux étiquettes, le réservoir gagne {fr(best["gain"])} point chez {IMAGED[0]}</b>, le canari qui a le plus de ROI. Le gain est positif {best["positive"]} jours sur {calcium[IMAGED[0], "days"]} (test des rangs signés entre les jours, {p_value(best["p"])}).</li>
<li><b>Chez {IMAGED[1]}, le gain de {fr(second["gain"])} point n'est pas significatif</b> : il est positif {second["positive"]} jours sur {calcium[IMAGED[1], "days"]} ({p_value(second["p"])}). {IMAGED[2]} n'a qu'un jour d'évaluation, donc son gain ne compte pas.</li>
<li><b>Les ROI seules restent loin des étiquettes</b>, {fr(100 * (calcium[IMAGED[0], "labels 2"] - shown(IMAGED[0], False)["accuracy"]), 0)} points en dessous chez {IMAGED[0]}. Quelques dizaines de neurones ne suffisent pas à identifier la phrase en cours.</li>
<li><b>La fuite est indispensable</b> : sans elle, le réservoir sur les ROI tombe entre {fr(without_leak[0], 0)} et {fr(without_leak[-1], 0)} %, sous le readout direct.</li>
</ul>
<p>Ce gain d'environ un point va dans le sens de la section 5 : une fois le passé immédiat connu, la population enregistrée porte une petite information sur la phrase suivante.</p>
{calcium_table}
<p class="note">Gain par jour : écart moyen entre le réservoir et la même entrée sans réservoir, en points, puis nombre de jours où il est positif et test des rangs signés de Wilcoxon entre les jours.</p>
<details><summary>Les réservoirs de 500 et de 1 000 neurones, avec et sans fuite</summary>
{calcium_variants}
<p class="note">Chaque ligne a sa propre recherche d'hyperparamètres. Exactitude sur les jours tenus hors de la recherche, et écart-type entre les 10 graines.</p>
</details>
<details><summary>Les readouts sans réservoir sur tous les jours modélisés, et le contrôle par permutation</summary>
{calcium_direct}
<p class="note">Le contrôle permute 50 fois les ROI entre les phrases qui ont les mêmes deux dernières étiquettes. Il garde ce que les ROI disent des phrases déjà chantées, et retire ce qu'elles disent de la suite. La valeur <i>p</i> de 0,02 est la plus petite possible avec 50 permutations.</p>
</details>
<p class="note">Deux limites encadrent ce résultat. Le contrôle par permutation n'est fait que pour le readout direct, pas pour le réservoir. Ces exactitudes ne se comparent pas à celles de la <a href="comparaison_canaris.html">comparaison des canaris</a> : elles portent sur les jours imagés, avec un modèle par jour.</p>
"""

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
:root{{--text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#898781;--bg:#fcfcfb;--bg-neutral:#eceae3;--border:#e1e0d9;--border-strong:#c3c2b7;--font-mono:ui-monospace,Menlo,Consolas,monospace;--series-1:#257de0;--series-2:#d2552a;--series-3:#8dbcf2;--series-4:#b9b8ad;--labels:#7b61c4}}
@media (prefers-color-scheme: dark){{:root{{--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#898781;--bg:#151515;--bg-neutral:#232321;--border:#2c2c2a;--border-strong:#5a5a55;--series-1:#338ced;--series-2:#e8734a;--series-3:#1f5a9e;--series-4:#6f6e68;--labels:#a08be0}}}}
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
.panels{{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:6px 14px}}
svg.panel{{display:block;width:100%;height:auto}}svg.panel text{{font-size:10px;fill:var(--text-primary);font-variant-numeric:tabular-nums}}svg.panel .tick{{fill:var(--text-muted)}}svg.panel .group{{font-weight:600;font-size:11px}}svg.panel .grid{{stroke:var(--border);stroke-width:.6}}
.panels[data-future=plain] g.given,.panels[data-future=given] g.plain{{display:none}}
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
<li><b>Lus par un réservoir, les neurones ajoutent environ un point aux étiquettes pour prédire la phrase suivante.</b> Chez le canari qui a le plus de ROI, le gain vaut {fr(best["gain"])} point, et il est positif {best["positive"]} jours sur {calcium[IMAGED[0], "days"]}.</li>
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

{long_range}

<h2>5. À phrase précédente fixée, les neurones prédisent la phrase suivante comme les MFCC</h2>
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

{calcium_section}
{boundaries_section()}

<h2>7. Quatre réserves limitent ces conclusions</h2>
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
<li>La prédiction depuis les signaux calciques est dans <code>canopy/studies/next_phrase/calcium/</code> : <code>prediction.py</code> pour les readouts sans réservoir, <code>study.py</code> et <code>evaluation.py</code> pour les réservoirs. Ses fichiers sont dans <code>outputs/next_phrase/calcium/performances/</code>.</li>
</ul>
</main>
<script>document.querySelectorAll('input[name=future]').forEach(input => input.addEventListener('change', () => document.querySelector('.panels').dataset.future = input.value));</script>
</body>
</html>
"""
OUT.write_text(page)
print(f"{OUT}: {len(article)} pairs, {rois} ROIs, {selected} selected")
