"""
Do the transitions between phrases change from one day of recording to the next? On the ten canaries, from their phrase
tables (canopy.studies.next_phrase.analysis.annotations: no audio needed). For each phrase type followed by at least two
phrase types MIN_COUNT times each (the branch points; the rarer continuations left out), the association between the
day of recording (canopy.preprocessing.preprocessing.recording_day) and the next phrase, over all the songs: Cramér's V and its
P value against PERMUTATIONS permutations of the days between the songs (blocks of equal size,
canopy.studies.next_phrase.analysis.context_tests.permuted_codes). If the transitions change with the day and the sound of the
recordings tells the day, a model of the sound could predict the next phrase through the syntax of the day: the reason
of the splits by day (canopy.studies.next_phrase.analysis.splits) and of the permutations within days of the tests of the
sound (context_tests, branch_points).

Results: outputs/next_phrase/audio/analysis/syntax_days.csv (one row per canary and branch phrase type: occurrences,
days, Cramér's V, P value) and syntax_days_summary.csv (by canary: days, branch types, those with P < 0.05, median V).
Usage: python -m canopy.studies.next_phrase.analysis.syntax_days
"""
import numpy as np
import pandas as pd

from canopy.preprocessing.preprocessing import recording_day
from canopy.settings import outputs_dir
from canopy.studies.next_phrase.analysis.annotations import CANARIES, points, songs as table_songs
from canopy.studies.next_phrase.analysis.context_tests import permuted_codes

MIN_COUNT, PERMUTATIONS, ALPHA = 20, 999, 0.05
FOLDER = outputs_dir("next_phrase", "analysis")


def cramer(x, y):
    """Cramér's V between two categorical arrays."""
    table = pd.crosstab(x, y).to_numpy().astype(float)
    if min(table.shape) < 2:
        return 0.0
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    return float(np.sqrt(((table - expected) ** 2 / expected).sum() / table.sum() / (min(table.shape) - 1)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []
    for canary in CANARIES:
        songs, train_songs, test_songs, _ = table_songs(canary)
        table = points(songs, train_songs + test_songs)
        table = table[table.kind == "internal"].assign(day=lambda t: t.wave.map(recording_day))
        for current, group in table.groupby("current"):
            frequent = group.next.value_counts()
            group = group[group.next.isin(frequent[frequent >= MIN_COUNT].index)]
            if group.next.nunique() < 2 or group.day.nunique() < 2:
                continue
            observed = cramer(group.day, group.next)
            codes = np.unique(group.day, return_inverse=True)[1]
            permuted = permuted_codes(codes, group.wave.to_numpy(), rng, PERMUTATIONS)
            p = (1 + sum(cramer(q, group.next.to_numpy()) >= observed for q in permuted)) / (PERMUTATIONS + 1)
            rows.append(dict(canary=canary, phrase=current, occurrences=len(group), continuations=group.next.nunique(),
                             days=group.day.nunique(), cramer=observed, p=p))
    rows = pd.DataFrame(rows)
    summary = rows.groupby("canary", sort=False).agg(days=("days", "max"), branch_types=("p", "size"),
                                                     significant=("p", lambda p: int((p < ALPHA).sum())),
                                                     median_cramer=("cramer", "median")).reset_index()
    print(summary.round(2).to_string(index=False))
    rows.to_csv(FOLDER / "syntax_days.csv", index=False)
    summary.to_csv(FOLDER / "syntax_days_summary.csv", index=False)
    print("Saved to", FOLDER / "syntax_days_summary.csv")
