"""
Conversion of the neural recordings of Cohen et al. 2020 ("Hidden neural states underlie canary song syntax", Nature 582,
539-544; the MATLAB files downloaded by canopy.datasets.download_cohen2020 in canopy/datasets/data/cohen2020/) to CSV
files, readable without MATLAB: one folder per canary, canopy/datasets/data/cohen2020_<1 to 3>/ (not tracked), for the
birds canary1 (lrb85315), canary2 (lbr3022) and canary3 (lbr3009) of the archive. There is no audio.

Written in each folder:
  - <recording>.csv, the annotations of each annotated recording, in the format of canopy.datasets.load: columns "wave"
    (the name of the recording in the annotations, <bird>_<number>_<date>_<time>.wav, although the archive has no audio),
    "start", "end" (seconds from the start of the recording) and "syll" (the label of the syllable as text, TRASH for
    -1, ignored as the noises of marron1), one row per syllable. A phrase is a run of syllables with the same label.
    The labels are those of the archive: the lists of labels that the authors ignore or merge are not published
    (canopy.studies.next_phrase.analysis.context_tests leaves -1 and 100 to 103 out as noises). A recording annotated
    without any syllable has no file;
  - dff/<recording>.csv, the calcium signals of each imaged recording: the column "time" (seconds from the start of the
    recording, 30 frames per second) and one column per ROI, "roi0", "roi1", ... (its df/f, rounded to DECIMALS
    decimals), one row per frame. The ROIs are those of the day: "roi3" is not the same neuron on two days;
  - dff/_recordings.csv, one row per recording: "recording", "day", "annotated", "imaged", "rois", "frames", "duration"
    (of the video, seconds), "syllables" and "phrases".
A recording imaged without annotation is named as the others, <bird>_<number on 4 digits>_<date>_<time>. The other
fields of the annotations (exper, filenum, fs, drugstatus, directstatus, segAbsStartTimes) are not converted.

Usage: python -m canopy.datasets.convert_cohen2020
"""
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat

from canopy.datasets.download_cohen2020 import COHEN2020_DIR
from canopy.datasets.load import DATASETS_DIR

DECIMALS = 5  # (decimals kept for the df/f and the times of the frames)

if __name__ == "__main__":
    # (the number, then the date and time, of a recording or of an annotation, from its name)
    stamp = lambda name: (lambda number, time: (int(number), time))(*re.search(r"_(\d+)_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})", name).groups())
    for folder in sorted(COHEN2020_DIR.glob("*/canary*")):
        target = DATASETS_DIR / f"cohen2020_{folder.name.removeprefix('canary')}"
        (target / "dff").mkdir(parents=True, exist_ok=True)
        annotation = loadmat(folder / f"{folder.name}_annotation.mat")
        recordings, names = {}, {}  # (the row of each recording in _recordings.csv; the name of each annotated recording by its stamp)
        for key, element in zip(annotation["keys"][0], annotation["elements"][0]):
            wave = str(key[0])
            recording = wave.removesuffix(".wav")
            names[stamp(wave)] = recording
            labels, starts, ends = (element[field][0, 0].ravel() for field in ("segType", "segFileStartTimes", "segFileEndTimes"))
            labels = labels.astype(int)
            recordings[recording] = dict(recording=recording, day=stamp(wave)[1][:10], annotated=True, imaged=False, rois=0, frames=0, duration=np.nan,
                                         syllables=len(labels), phrases=int(len(labels) and 1 + np.count_nonzero(np.diff(labels))))
            if len(labels):
                pd.DataFrame(dict(wave=wave, start=starts, end=ends, syll=np.where(labels == -1, "TRASH", labels.astype(str)))).to_csv(target / f"{recording}.csv", index=False)
        bird = wave.split("_")[0]  # (the name of the bird in the annotations: lrb85315, lbr3022 or lbr3009)
        for path in sorted(folder.glob("20*/*.mat")):
            number, time = stamp(path.name)
            recording = names.get((number, time), f"{bird}_{number:04d}_{time}")
            imaging = loadmat(path)
            dff, times = imaging["dff"], imaging["vidTimes"].ravel()
            signals = pd.DataFrame(dff.T, columns=[f"roi{k}" for k in range(len(dff))])
            signals.insert(0, "time", times)
            signals.round(DECIMALS).to_csv(target / "dff" / f"{recording}.csv", index=False)
            row = recordings.setdefault(recording, dict(recording=recording, day=time[:10], annotated=False, syllables=0, phrases=0))
            row.update(imaged=True, rois=len(dff), frames=dff.shape[1], duration=round(float(times[-1] - times[0]), DECIMALS))
        table = pd.DataFrame(recordings.values()).sort_values(["day", "recording"])
        table.to_csv(target / "dff" / "_recordings.csv", index=False)
        print(f"{target.name} ({bird}): {int(table.annotated.sum())} annotated recordings ({int((table.syllables > 0).sum())} with syllables), "
              f"{int(table.imaged.sum())} imaged, {table.day.nunique()} days, in {target}")
