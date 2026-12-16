"""
Study of the reservoirs driven by the calcium signals of the HVC neurons of Cohen et al. 2020, for the prediction of the
next phrase (canopy.studies.next_phrase.calcium.task: one model per day, the state of the reservoir at the end of each
phrase read by a ridge readout). One Optuna study per imaged canary (CANOPY_DATASET=cohen2020_1, 2 or 3), model, size
and input of the readout: the reservoir alone, or with CANOPY_CALCIUM_WITH_LABELS=1 the reservoir and the labels of the
last two phrases (does the reservoir on the neurons add to the labels?).

The hyperparameters are the same for all the days of a canary. The objective is the accuracy over all the prediction
points of the tuning days (one modelled day in two, task.TUNING), each day in its cross-validation by recording, its
matrices drawn with np.random.seed(CV_SEED + index of the day). The other days are kept for evaluation.py.

Search space (reservoir_params): the input scaling (0.01 to 2, log scale: the df/f are standardized, not in (0, 1) as
the MFCC), the leak rate (0.01 to 1, log scale, with CANOPY_LEAKY_RESERVOIRS=1; 1 otherwise), the bias scaling (0 to
0.2), the connectivity (0 to 1) and the spectral radius (0.4 to 1.6). Random reservoirs only (ESN_MODELS).

The study is written in outputs/next_phrase/calcium/hpo/<dataset>_db.sqlite3 (canopy.studies.common.run_study).
Usage: CANOPY_DATASET=cohen2020_1 CANOPY_LEAKY_RESERVOIRS=1 [CANOPY_CALCIUM_WITH_LABELS=1] [CANOPY_N_TRIALS=400]
       python -m canopy.studies.next_phrase.calcium.study random_ei 500
"""
import sys

import numpy as np

from canopy.models.reservoirs import ESN_MODELS
from canopy.settings import CALCIUM_WITH_LABELS, CV_SEED, LEAK
from canopy.studies.common import run_study
from canopy.studies.next_phrase.calcium.task import TUNING, load_task_dataset, modelled_days, reservoir_predictions


def reservoir_params(trial, model):
    """Search space of the random reservoirs on the standardized df/f (see the docstring of the module)."""
    if model not in ESN_MODELS:
        raise ValueError(f"{model}: the reservoirs on the calcium signals are random ones, {ESN_MODELS}")
    params = {"input_scaling": trial.suggest_float("input_scaling", 0.01, 2, log=True)}
    if LEAK:
        params["leaky_rate"] = trial.suggest_float("leaky_rate", 0.01, 1, log=True)
    params["bias_scaling"] = trial.suggest_float("bias_scaling", 0, 0.2, step=0.005)
    params["connectivity"] = trial.suggest_float("connectivity", 0, 1)
    params["spectral_radius"] = trial.suggest_float("spectral_radius", 0.4, 1.6, step=0.01)
    return params


def make_objective(model, size):
    points, traces, _ = load_task_dataset()
    days = modelled_days(points, traces)[TUNING]
    truth = {day: points[points.day == day].next.to_numpy() for day in days}

    def objective(trial):
        predictions = reservoir_predictions(model, reservoir_params(trial, model), size, points, traces, days, CV_SEED, CALCIUM_WITH_LABELS)
        return float(np.concatenate([predictions[day] == truth[day] for day in days]).mean())
    return objective


if __name__ == "__main__":
    run_study("next_phrase_calcium", sys.argv[1], int(sys.argv[2]), make_objective)
