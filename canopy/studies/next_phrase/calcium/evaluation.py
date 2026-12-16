"""
Evaluation of the reservoirs driven by the calcium signals of the HVC neurons (canopy.studies.next_phrase.calcium.study)
on the days kept out of their study (task.EVALUATION: one modelled day in two), for the canary CANOPY_DATASET and the
input of the readout of CANOPY_CALCIUM_WITH_LABELS: the best trial of the study of each size, its matrices drawn with
nb_seeds seeds, each day in its cross-validation by recording. With them, on the same days and the same folds, the
readouts without reservoir: "labels 2" (the labels of the last two phrases alone), "rois" (the mean df/f of each ROI
over the phrase and over its last LAST seconds, standardized over the points of the day) and "rois + labels 2".

Result: outputs/next_phrase/calcium/performances/<prefix>hpo.csv (<prefix>: canopy.settings.PREFIXES, e.g.
cohen2020_1_next_phrase_calcium_labels_leak_), one row per condition, size, seed and day: "condition" ("reservoir" or
"reservoir + labels 2", and the readouts without reservoir, size 0 and seed 0), "network_size", "seed", "day", "points",
"accuracy".
Usage: CANOPY_DATASET=cohen2020_1 CANOPY_LEAKY_RESERVOIRS=1 [CANOPY_CALCIUM_WITH_LABELS=1]
       python -m canopy.studies.next_phrase.calcium.evaluation [model] [sizes] [nb_seeds]   (random_ei, 500, 10)
"""
import sys

import numpy as np
import pandas as pd

from canopy.settings import CALCIUM_WITH_LABELS, PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.calcium.task import EVALUATION, cross_validated, load_task_dataset, modelled_days, reservoir_predictions

SEED = 100000  # (the matrices of the k-th day of the seed s are drawn with np.random.seed(SEED * (s + 1) + k))

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "random_ei"
    sizes = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [500]
    nb_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    points, traces, _ = load_task_dataset()
    days = modelled_days(points, traces)[EVALUATION]
    of_days = {day: points[points.day == day] for day in days}
    rows = []
    # the readouts without reservoir, on the same days and folds
    for day, of_day in of_days.items():
        summary = np.array([np.concatenate([traces[row.recording][row.first:row.stop].mean(axis=0), traces[row.recording][row.late:row.stop].mean(axis=0)]) for row in of_day.itertuples()])
        summary = (summary - summary.mean(axis=0)) / (summary.std(axis=0) + 1e-12)
        for condition, x, with_labels in [("labels 2", np.zeros((len(of_day), 0)), True), ("rois", summary, False), ("rois + labels 2", summary, True)]:
            rows.append(dict(condition=condition, network_size=0, seed=0, day=day, points=len(of_day), accuracy=(cross_validated(of_day, x, with_labels) == of_day.next.to_numpy()).mean()))
    condition = "reservoir + labels 2" if CALCIUM_WITH_LABELS else "reservoir"
    for size in sizes:
        trial = best_trial("next_phrase_calcium", study_name("next_phrase_calcium", model, size))
        if trial is None:
            raise ValueError(f"no study {study_name('next_phrase_calcium', model, size)}: run canopy.studies.next_phrase.calcium.study first")
        for seed in range(nb_seeds):
            predictions = reservoir_predictions(model, trial.params, size, points, traces, days, SEED * (seed + 1), CALCIUM_WITH_LABELS)
            rows += [dict(condition=condition, network_size=size, seed=seed, day=day, points=len(of_day), accuracy=(predictions[day] == of_day.next.to_numpy()).mean()) for day, of_day in of_days.items()]
        print(f"{condition} ({size}): tuning accuracy {100 * trial.value:.2f} %, {trial.params}", flush=True)
    results = pd.DataFrame(rows)
    # (the accuracy over all the points of the evaluation days, by condition, size and seed, then its mean and deviation over the seeds)
    pooled = results.assign(correct=results.accuracy * results.points).groupby(["condition", "network_size", "seed"])[["correct", "points"]].sum()
    pooled = (pooled.correct / pooled.points).groupby(["condition", "network_size"]).agg(["mean", "std", "size"])
    print(f"{len(days)} evaluation days, {int(results[results.condition == 'labels 2'].points.sum())} points")
    print((100 * pooled[["mean", "std"]]).round(2).assign(seeds=pooled["size"]).to_string())
    target = outputs_dir("next_phrase_calcium", "performances")
    target.mkdir(parents=True, exist_ok=True)
    results.to_csv(target / f"{PREFIXES['next_phrase_calcium']}hpo.csv", index=False)
    print("Saved to", target / f"{PREFIXES['next_phrase_calcium']}hpo.csv")
