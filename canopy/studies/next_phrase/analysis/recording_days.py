"""
Do the songs of some days of recording differ from the others? In marron1, the states of the reservoir during the
phrase N form two loops, the second one made of the songs recorded from May 23 to 28
(canopy.studies.next_phrase.analysis.phrase_states, visualisations/résultats/attracteurs.html). Whether only N changes
these days, or every phrase (a change of the recording: microphone, distance, room, or of the annotation), is tested
here on the MFCC of the songs (the inputs of the reservoirs), between the songs of the days FIRST_DAY to LAST_DAY and
those of the other days:
  - the sound of each phrase class: the balanced accuracy of a logistic regression of the period (these days or the
    others) on the mean and the standard deviation of the 13 MFCC over the frames of each occurrence (GroupKFold by
    song), for the classes with MIN_OCCURRENCES occurrences at least in each period (50 %: the same sound); and the
    ratio of the median durations of the occurrences in the two periods;
  - the syntax: for the same classes, the total variation distance between the distributions of the next phrase in
    the two periods (0: the same transitions, 1: none in common), and the p value of a chi-squared test of independence
    of the period and the next phrase;
  - the background of each song: the same regression on the mean and the standard deviation of the MFCC of its frames
    outside its annotated segments (calls included as segments; SIL and TRASH are not segments), the songs with
    MIN_BACKGROUND frames at least.
With --denoised: the same on the denoised songs (canopy.datasets.load.load_dataset with denoise=True). With --background-mean:
the MFCC of each song minus the mean of its background (load_task_dataset with background_mean=True), which removes a
gain and a fixed response of the microphone and the room; the files then contain _background_mean. With --days FIRST LAST
(YYYY-MM-DD): other days instead, a control (any block of days may differ from the others).

Results, in outputs/next_phrase/audio/analysis/: <prefix of the study>recording_days[_denoised][_background_mean]_classes.csv (one row per class:
occurrences in each period, balanced accuracy, ratio of the median durations, total variation distance, p value) and
..._background.csv (the balanced accuracy of the period from the background, with the numbers of songs).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.recording_days [--denoised] [--background-mean] [--days FIRST LAST]
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canopy.settings import PREFIXES, outputs_dir
from canopy.studies.next_phrase.audio.task import END, load_task_dataset

FIRST_DAY, LAST_DAY = "2016-05-23", "2016-05-28"
MIN_OCCURRENCES, MIN_BACKGROUND, FOLDS = 20, 50, 5

if __name__ == "__main__":
    denoise, background_mean = "--denoised" in sys.argv, "--background-mean" in sys.argv
    # (--days FIRST LAST: other days compared with the rest, a control; the files then end in _<FIRST>_<LAST>)
    first_day, last_day = sys.argv[sys.argv.index("--days") + 1:sys.argv.index("--days") + 3] if "--days" in sys.argv else (FIRST_DAY, LAST_DAY)
    songs, train_songs, test_songs, frame, classes = load_task_dataset(denoise=denoise, background_mean=background_mean)
    waves = train_songs + test_songs
    parts = pd.Series(waves).str.extract(r"_([A-Z][a-z]+)_(\d+)_(\d{4})_")  # (English month, day, year: not read with the locale)
    dates = pd.to_datetime(dict(year=parts[2].astype(int), day=parts[1].astype(int),
                                month=parts[0].map(dict(May=5, June=6, July=7, April=4))))
    in_days = dict(zip(waves, ((dates >= first_day) & (dates <= last_day)).to_numpy()))
    classifier = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    balanced = lambda truth, guess: float(np.mean([np.mean(guess[truth == g] == g) for g in (False, True)]))

    # the occurrences of the phrases: label, song, period, duration, next phrase, mean and standard deviation of the MFCC
    rows, features = [], []
    for w in waves:
        phrases = songs[w]["next_phrases"]
        for k, (start, end, label) in enumerate(phrases):
            x = songs[w]["mfcc"][int(np.floor(start / frame)):max(int(np.floor(end / frame)), int(np.floor(start / frame)) + 1)]
            rows.append(dict(label=label, wave=w, days=in_days[w], duration=end - start,
                             next=phrases[k + 1][2] if k + 1 < len(phrases) else END))
            features.append(np.concatenate([x.mean(axis=0), x.std(axis=0)]))
    occurrences, features = pd.DataFrame(rows), np.array(features)
    print(f"{len(occurrences)} phrases of {len(waves)} songs, {sum(in_days.values())} songs from {first_day} to {last_day}")

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, group in occurrences.groupby("label"):
            counts = group.days.value_counts()
            if min(counts.get(True, 0), counts.get(False, 0)) < MIN_OCCURRENCES or group[group.days].wave.nunique() < FOLDS:
                continue
            truth = group.days.to_numpy()
            guess = cross_val_predict(classifier(), features[group.index], truth, groups=group.wave.to_numpy(), cv=GroupKFold(FOLDS))
            table = pd.crosstab(group.days, group.next)
            shares = table.div(table.sum(axis=1), axis=0)
            rows.append(dict(label=label, in_days=int(counts[True]), other_days=int(counts[False]), accuracy=balanced(truth, guess),
                             duration_ratio=float(group[group.days].duration.median() / group[~group.days].duration.median()),
                             transition_distance=float(0.5 * (shares.loc[True] - shares.loc[False]).abs().sum()),
                             transition_p=float(chi2_contingency(table.to_numpy())[1]) if table.shape[1] > 1 else np.nan))
    by_class = pd.DataFrame(rows).sort_values("accuracy", ascending=False)

    # the background of each song: its frames outside its annotated segments (all of them, calls included)
    rows, background = [], []
    for w in waves:
        outside = np.ones(len(songs[w]["mfcc"]), bool)
        for start, end, _ in songs[w]["next_phrases"]:
            outside[max(int(np.floor(start / frame)) - 2, 0):int(np.ceil(end / frame)) + 3] = False
        if outside.sum() >= MIN_BACKGROUND:
            x = songs[w]["mfcc"][outside]
            rows.append(dict(wave=w, days=in_days[w]))
            background.append(np.concatenate([x.mean(axis=0), x.std(axis=0)]))
    songs_kept = pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        truth = songs_kept.days.to_numpy()
        guess = cross_val_predict(classifier(), np.array(background), truth, groups=songs_kept.wave.to_numpy(), cv=GroupKFold(FOLDS))
    by_song = pd.DataFrame([dict(in_days=int(truth.sum()), other_days=int((~truth).sum()), accuracy=balanced(truth, guess))])

    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    name = (f"{PREFIXES['next_phrase']}recording_days{'_denoised' if denoise else ''}{'_background_mean' if background_mean else ''}"
            f"{'' if (first_day, last_day) == (FIRST_DAY, LAST_DAY) else f'_{first_day}_{last_day}'}_")
    by_class.to_csv(folder / f"{name}classes.csv", index=False)
    by_song.to_csv(folder / f"{name}background.csv", index=False)
    print(by_class.round(3).to_string(index=False))
    print("background:", by_song.round(3).to_dict("records"))
