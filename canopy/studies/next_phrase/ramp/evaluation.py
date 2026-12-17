"""
Final evaluation of the prediction of the next phrase with ramp targets on the test songs
(canopy.studies.next_phrase.ramp.task), after the studies of canopy.studies.next_phrase.ramp.study (with the same
variables: CANOPY_WITH_CALLS, CANOPY_LEAKY_RESERVOIRS...). Conditions, for each size: those of
canopy.studies.common.conditions (the best trial of each study, the projections and the hybrids of their halves). The
ridge coefficient is that of the best trial of the study, or, for the conditions without a study, chosen by the same
cross-validation (canopy.studies.next_phrase.ramp.study.choose_ridge). For each seed, the reservoirs are drawn with
np.random.seed(seed), the readout is trained on every frame of the train songs and scored at the prediction points of the
test songs (canopy.studies.next_phrase.audio.task.metrics, as the audio task).

Result: outputs/next_phrase/ramp/performances/<prefix of the studies>hpo.csv (e.g. next_phrase_ramp_calls_leak_hpo.csv),
one row per condition, size and seed: condition, network_size, seed, ridge, cv_accuracy (the objective of the study:
the accuracy of the phrases, or of all the points with CANOPY_RAMP_END_ONLY=1), ridge_end with CANOPY_RAMP_END_ONLY=1, and
the metrics, of which "accuracy_no_end" is the one to read ("accuracy" with CANOPY_RAMP_END_ONLY=1 or
CANOPY_RAMP_END_LAST_PHRASE=1; see the task).
Usage: [CANOPY_WITH_CALLS=1] [CANOPY_LEAKY_RESERVOIRS=1] python -m canopy.studies.next_phrase.ramp.evaluation [sizes] [nb_seeds]
  (default 500,1000 and 10 seeds)
"""
import sys

import numpy as np
import pandas as pd

from canopy.settings import PREFIXES, RAMP_END_LAST_PHRASE, RAMP_END_ONLY, outputs_dir, study_name
from canopy.studies.common import best_trial, conditions
from canopy.studies.next_phrase.ramp.study import choose_ridge
from canopy.studies.next_phrase.ramp.task import evaluate, load_task_dataset

SIZES = [500, 1000]

if __name__ == "__main__":
    sizes = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else SIZES
    nb_seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    print(f"{len(train_songs)} train / {len(test_songs)} test songs, {len(classes)} classes, "
          f"{sum(len(songs[w]['next']) for w in test_songs)} test points", flush=True)
    rows = []
    for size in sizes:
        for condition, model, params, ridge, _ in conditions(size, "next_phrase_ramp"):
            cv_accuracy = np.nan  # (that of the study is in its best trial)
            if ridge is None:
                ridges, cv_accuracy = choose_ridge(model, params, size, songs, train_songs, frame, classes)
            else:  # (the coefficients of the best trial of the study of this model)
                ridges = dict(ridge=ridge)
                if RAMP_END_ONLY:
                    ridges["ridge_end"] = best_trial("next_phrase_ramp", study_name("next_phrase_ramp", model, size)).user_attrs["ridge_end"]
            score = "accuracy" if RAMP_END_ONLY or RAMP_END_LAST_PHRASE else "accuracy_no_end"
            accuracies = []
            for seed in range(nb_seeds):
                result = evaluate(model, params, size, ridges, songs, train_songs, test_songs, frame, classes, seed)
                rows.append(dict(condition=condition, network_size=size, seed=seed, **ridges, cv_accuracy=cv_accuracy, **result))
                accuracies.append(result[score])
            print(f"{condition} ({size}): {score} {100 * np.mean(accuracies):.2f} ± {100 * np.std(accuracies):.2f} % ({ridges})", flush=True)
    performances = outputs_dir("next_phrase_ramp", "performances")
    performances.mkdir(parents=True, exist_ok=True)
    path = performances / f"{PREFIXES['next_phrase_ramp']}hpo.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print("Saved to", path)
