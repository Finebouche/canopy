"""
The section of visualisations/résultats/tests_statistiques.html on the tests of the context with the corrected boundaries
(2026-12-19): the mean MFCC of the phrases of all the songs (context_tests "sound") and the reservoirs of the test songs
(context_tests "reservoir"), each signal with its own permutations between songs and between songs of the same day,
for marron1, llb3, llb11 and llb16. Read: outputs/next_phrase/audio/analysis/<prefix>clean_sound_context_summary.csv and
<prefix>clean_leak_random_ei_1000_context_summary.csv (canopy.studies.next_phrase.analysis.context_tests with
CANOPY_CLEAN_BOUNDARIES=1).

section(): the HTML of the section, used by make_tests_statistiques.py. Run alone, it writes the section into the page
as it is (before its section of reservations), without recomputing the rest of the page, whose tests of the neurons need
the signals of Cohen et al. 2020: python visualisations/outils/tests_statistiques_frontieres.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "outputs" / "next_phrase" / "audio" / "analysis"
PAGE = ROOT / "visualisations" / "résultats" / "tests_statistiques.html"
CANARIES = ["marron1", "llb3", "llb11", "llb16"]
START, END = "<!--frontieres-->", "<!--/frontieres-->"


def prefix(canary):
    return "next_phrase_calls_" if canary == "marron1" else f"{canary}_next_phrase_"


def fr(value, digits=1):
    return "–" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def section():
    """The HTML of the section (between the markers START and END)."""
    rows = []
    for canary in CANARIES:
        for source, signals in (("sound", [("mfcc", "MFCC moyens, tous les chants")]),
                                ("leak_random_ei_1000", [("mfcc", "MFCC moyens, chants de test"), ("whole song", "réservoir, chant entier"),
                                                         ("current phrase only", "réservoir, phrase seule")])):
            path = ANALYSIS / f"{prefix(canary)}clean_{source}_context_summary.csv"
            if not path.exists():
                continue
            summary = pd.read_csv(path)
            summary = summary[summary.order == 1].set_index(["signal", "direction"])
            for signal, name in signals:
                cells = [canary, name]
                for direction in ("past", "future given past"):
                    r = summary.loc[(signal, direction)]
                    cells += [fr(100 * r.permutation, 0), fr(100 * r.permutation_day, 0), fr(100 * r.permutation_fdr, 0), fr(r.omega2, 3), fr(100 * r.decoding)]
                rows.append(cells)
    head = ["canari", "signal"] + [f"{h}" for _ in range(2) for h in ("entre chants", "dans le jour", "BH", "ω²", "décodage")]
    table = ("<table>\n<tr><th></th><th></th><th colspan=5>phrase précédente</th><th colspan=5>phrase suivante, la précédente fixée</th></tr>\n<tr>"
             + "".join(f"<th{' class=n' * (k > 1)}>{h}</th>" for k, h in enumerate(head)) + "</tr>\n"
             + "\n".join("<tr>" + "".join(f"<td{' class=n' * (k > 1)}>{c}</td>" for k, c in enumerate(r)) + "</tr>" for r in rows) + "\n</table>")
    return f"""{START}
<h2>Mise à jour : frontières corrigées, un contrôle par signal et des permutations par jour</h2>
<p>Trois défauts des tests précédents sont corrigés ici. D'abord, la première trame d'une phrase contenait la fin de la phrase précédente dans 1 à 42 % des transitions selon le canari, et certaines phrases annotées de marron1 chevauchent la suivante : les trames de chaque phrase sont maintenant prises entre la fin de la précédente et le début de la suivante (<code>CANOPY_CLEAN_BOUNDARIES=1</code>). Ensuite, l'ancien test de <code>hidden_states.py</code> comparait tous les signaux à un seul contrôle, le réservoir sur le chant entier avec les contextes permutés entre occurrences : chaque signal a maintenant ses propres permutations, entre chants. Enfin, la syntaxe et le son des enregistrements changent d'un jour à l'autre : une seconde référence ne permute les contextes qu'entre chants d'un même jour.</p>
<p class="note">Ordre 1. Part des couples (signal, test) avec <i>p</i> &lt; 0,05 contre les permutations entre chants, entre chants d'un même jour, et après Benjamini-Hochberg sur les permutations entre chants (en %), ω² médian, et décodage du contexte par la population sur des chants tenus à l'écart (points au-dessus du hasard). 499 permutations pour les MFCC de tous les chants, 199 pour les chants de test. 5 % de couples significatifs sont attendus par hasard.</p>
{table}
<p class="note">À phrase précédente fixée, le spectre moyen d'une phrase dépend encore de la phrase suivante dans un tiers à la moitié des tests, un peu moins dans le jour, mais avec des effets faibles (ω² d'environ 0,02). Le réservoir lancé sur la phrase seule, qui en lit le déroulement, en dépend davantage. Le tableau « ancien test sur marron1 » plus bas date d'avant ces corrections. Analyses : <code>context_tests.py</code> (sources <code>sound</code> et <code>reservoir</code>) ; article 2, figure 3 et tableau supplémentaire S4.</p>
{END}"""


if __name__ == "__main__":
    page = PAGE.read_text()
    page = re.sub(re.escape(START) + ".*?" + re.escape(END) + "\n?", "", page, flags=re.S)
    anchor = page.index('<h2>', page.index("réserves limitent") - 200) if "réserves limitent" in page else page.index("<h2>Sources et fichiers")
    PAGE.write_text(page[:anchor] + section() + "\n\n" + page[anchor:])
    print(f"{PAGE}: section of the corrected boundaries written")
