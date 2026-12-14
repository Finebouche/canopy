"""
Songs of the six Waterslager canaries of Markowitz et al. 2013 ("Long-range order in canary song", PLoS Comput. Biol.
9(5): e1003052), annotated by phrase, shared by Yarden Cohen (Gardner lab) on 2026-11-30, in the format of
canopy.datasets.vocalizations: the datasets markowitz1 to markowitz6.

Source, in canopy/datasets/data/markowitz2013/ (not tracked): bird_<n>/<recording>.wav (48 kHz, mono, 16 bits) and
phrase_level_annotations/phrase_structure_bird_<n>.mat (MATLAB: "keys", the names of the recordings, and
"phrase_structure", for each of them the fields phraseFileStartTimes, phraseFileEndTimes, in seconds from the start of
the recording, and phraseType, an integer from 1, or -1 for an unidentified phrase).

Written in canopy/datasets/data/markowitz<n>/ (not tracked): a link to each recording of bird_<n> (no copy of the audio) and
one CSV of annotations per recording, columns "wave", "start", "end", "syll" (one row per phrase, the type as text,
TRASH for -1, ignored as the noises of marron1). The phrases are kept as annotated, except that:
  - a recording whose annotations go beyond its end by more than MAX_OVERRUN is left out: its annotations are not
    those of this audio (4 recordings of bird 1, up to 10 s beyond, some phrases starting after the end);
  - an end beyond the recording by less is cut at its end (about 1 ms: the last phrase of most recordings);
  - a phrase without duration is removed (2 of bird 2).
The corrections of the journal canopy/datasets/data/corrections/markowitz<n>.csv are then written into these annotations
(canopy.datasets.annotation_corrections).

Usage: python -m canopy.datasets.convert_markowitz2013
"""
import os

import numpy as np
import pandas as pd
import scipy.io
import soundfile as sf

from canopy.datasets.annotation_corrections import apply_corrections
from canopy.datasets.songs import DATASETS_DIR

SOURCE = DATASETS_DIR / "markowitz2013"
BIRDS = range(1, 7)
UNIDENTIFIED = -1  # (phraseType of an unidentified phrase)
MAX_OVERRUN = 0.05  # (s: annotations beyond the end of a recording by more than this, the recording left out)


def dataset_name(bird):
    return f"markowitz{bird}"


def convert(bird):
    """Writes the links and the annotations of bird in canopy/datasets/data/markowitz<bird>/. Returns (number of recordings
    written, the recordings left out, number of phrases written, number of phrases removed)."""
    annotations = scipy.io.loadmat(SOURCE / "phrase_level_annotations" / f"phrase_structure_bird_{bird}.mat",
                                   squeeze_me=True, struct_as_record=False)
    target = DATASETS_DIR / dataset_name(bird)
    target.mkdir(exist_ok=True)
    recordings, left_out, written, removed = 0, [], 0, 0
    for wave, phrases in zip(np.atleast_1d(annotations["keys"]), np.atleast_1d(annotations["phrase_structure"])):
        wave = os.path.basename(str(wave))  # (the name only: nothing written outside the folder of the bird)
        source = SOURCE / f"bird_{bird}" / wave
        duration = sf.info(source).duration
        starts, ends, types = (np.atleast_1d(getattr(phrases, field)).astype(float) for field in
                               ("phraseFileStartTimes", "phraseFileEndTimes", "phraseType"))
        link, table = target / wave, target / wave.replace(".wav", ".csv")
        if ends.max() > duration + MAX_OVERRUN:
            left_out.append(wave)
            link.unlink(missing_ok=True)
            table.unlink(missing_ok=True)
            continue
        ends = np.minimum(ends, duration)
        valid = ends > starts
        removed += int(np.sum(~valid))
        rows = pd.DataFrame(dict(wave=wave, start=starts[valid], end=ends[valid],
                                 syll=["TRASH" if t == UNIDENTIFIED else str(int(t)) for t in types[valid]]))
        rows.sort_values("start").to_csv(table, index=False)
        recordings, written = recordings + 1, written + len(rows)
        if not link.exists():
            link.symlink_to(os.path.relpath(source, target))
    return recordings, left_out, written, removed


if __name__ == "__main__":
    for bird in BIRDS:
        recordings, left_out, written, removed = convert(bird)
        applied, _, missing = apply_corrections(dataset_name(bird))
        print(f"{dataset_name(bird)}: {recordings} recordings ({len(left_out)} left out: {', '.join(left_out) or '-'}), "
              f"{written} phrases ({removed} without duration removed) in {DATASETS_DIR / dataset_name(bird)}, "
              f"{applied} corrections applied" + (f", {len(missing)} not found: {missing}" if missing else ""))
