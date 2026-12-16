"""
Corrections of the annotations of the canaries other than marron1 (markowitz1 to markowitz6, llb3, llb11, llb16), whose
annotation files in canopy/datasets/data/<canary>/ are not tracked and are written again from their source
(canopy.datasets.convert_markowitz2013, the conversion of canopy.datasets.convert_cohen2022): the corrections are kept in tracked
journals, canopy/datasets/data/corrections/<canary>.csv, and written into these files by apply_corrections (the annotations
of marron1, tracked, are corrected in their own files).

A journal has one row per correction of a phrase: "wave" (its recording), "start" and "end" (s, the phrase as merged by
canopy.preprocessing.preprocessing.song_phrases: its consecutive segments of the same label), "label" (its label in the source),
"new_label" (the corrected one) and "note" (why). Every annotated segment of the recording with this label between start
and end (to TOLERANCE s) takes the new label. Applying a journal again changes nothing: the segments already corrected
no longer have the old label.

The page visualisations/résultats/phrases_des_classes.html writes corrections in this format (its "Mode correction",
button "Télécharger les corrections": corrections_<canary>.csv); add_corrections appends those of such a file to the
journal of its canary (the phrases already in the journal: their new correction replaces the old one).

Usage: python -m canopy.datasets.annotation_corrections [canaries]   (all the journals by default)
       python -m canopy.datasets.annotation_corrections --add corrections_<canary>.csv   (added to the journal, then applied)
"""
import sys
from pathlib import Path

import pandas as pd

from canopy.datasets.load import DATASETS_DIR

CORRECTIONS_DIR = DATASETS_DIR / "corrections"
TOLERANCE = 0.01  # s


def apply_corrections(canary):
    """Writes the corrections of the journal of canary into its annotation files. Returns (corrections applied,
    corrections already applied, corrections whose phrase was not found)."""
    journal = CORRECTIONS_DIR / f"{canary}.csv"
    if not journal.exists():
        return 0, 0, []
    corrections = pd.read_csv(journal, dtype={"label": str, "new_label": str})
    applied, already, missing = 0, 0, []
    for wave, rows in corrections.groupby("wave"):
        table = DATASETS_DIR / canary / wave.replace(".wav", ".csv")
        annotations = pd.read_csv(table, dtype=str, keep_default_na=False)  # (as text: the file written back unchanged but for the labels)
        starts, ends = annotations.start.astype(float), annotations.end.astype(float)
        for row in rows.itertuples(index=False):
            inside = (starts >= row.start - TOLERANCE) & (ends <= row.end + TOLERANCE)
            if (inside & (annotations.syll == row.label)).any():
                annotations.loc[inside & (annotations.syll == row.label), "syll"] = row.new_label
                applied += 1
            elif (inside & (annotations.syll == row.new_label)).any():
                already += 1
            else:
                missing.append(f"{wave} {row.start}-{row.end} {row.label}")
        annotations.to_csv(table, index=False)
    return applied, already, missing


def add_corrections(path, canary):
    """Appends the corrections of the file path (a journal, e.g. downloaded from the page) to the journal of canary, a
    phrase already corrected in the journal taking its new correction. Returns the number of corrections added."""
    columns = ["wave", "start", "end", "label", "new_label", "note"]
    new = pd.read_csv(path, dtype={"label": str, "new_label": str, "note": str}, keep_default_na=False)[columns]
    journal = CORRECTIONS_DIR / f"{canary}.csv"
    old = pd.read_csv(journal, dtype={"label": str, "new_label": str, "note": str}, keep_default_na=False) if journal.exists() else pd.DataFrame(columns=columns)
    key = lambda table: table.wave + "|" + table.start.round(3).astype(str) + "|" + table.label
    merged = pd.concat([old[~key(old).isin(set(key(new)))], new], ignore_index=True)
    CORRECTIONS_DIR.mkdir(exist_ok=True)
    merged.to_csv(journal, index=False)
    return len(new)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--add"]:  # (the file of the page: corrections_<canary>.csv)
        path = Path(sys.argv[2])
        canary = path.stem.removeprefix("corrections_")
        print(f"{canary}: {add_corrections(path, canary)} corrections added to {CORRECTIONS_DIR / (canary + '.csv')}")
        sys.argv = sys.argv[:1] + [canary]
    for canary in sys.argv[1:] or sorted(path.stem for path in CORRECTIONS_DIR.glob("*.csv")):
        applied, already, missing = apply_corrections(canary)
        print(f"{canary}: {applied} corrections applied, {already} already applied, {len(missing)} not found"
              + "".join(f"\n  not found: {phrase}" for phrase in missing))
