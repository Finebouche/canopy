"""
Study of the reservoirs of the syllable classification (canopy.studies.syllables_classification.task), on the train
songs only (the test songs are used once, by canopy.studies.syllables_classification.evaluation).

Objective: out-of-fold frame accuracy, in a 3-fold cross-validation by song on the train songs (choose_ridge): in each
fold, the reservoirs are built (HAG learning on phrases of the fold's training songs) and the ridge readout of
canopy.studies.syllables_classification.task is trained for every coefficient of RIDGES on the fold's training songs;
the ridge coefficient is chosen on the out-of-fold frames, stored in the trial (user attribute "ridge") for the final
evaluation; it is not a hyperparameter of the search. Search space: reservoir_params (below), with the
gain of each group of input features with CANOPY_SEARCH_INPUT_GAINS=1 and the leak rate of each reservoir with
CANOPY_LEAKY_RESERVOIRS=1.

Studies: "syllables_[gains_][leak_]<model>_<size>" of the pure models (canopy.models.reservoirs.PURE_MODELS), all in
the SQLite database of the dataset, outputs/syllables_classification/hpo/marron1_db.sqlite3
(canopy.settings.database).

Usage: python -m canopy.studies.syllables_classification.study <model> <size>   (CANOPY_N_TRIALS trials, CANOPY_WORKERS
processes
  optimizing the same study)
"""
import sys

import numpy as np

from canopy.common import RIDGES, pretrain_phrases
from canopy.preprocessing.preprocessing import cv_folds
from canopy.studies.common import longest_phrase, run_study
from canopy.models.reservoirs import ESN_MODELS, HAG_MODELS, build, normal_equations, parts, ridge_readout
from canopy.settings import CV_SEED, FOLD_SEED, INPUT_GAINS, LEAK, N_FOLDS
from canopy.studies.syllables_classification.task import correct_frames, load_task_dataset


# ---- Ridge coefficient of the readout of the syllables, chosen by the 3-fold cross-validation by song on the train
# songs (out-of-fold frame accuracy; the reservoirs of fold k drawn with the seed CV_SEED + k): the objective of the
# studies, and the coefficient of the conditions in canopy.studies.syllables_classification.evaluation and
# canopy.studies.syllables_classification.certainty.
def choose_ridge(model, params, size, songs, train_songs, frame, classes):
    """Ridge coefficient of the best out-of-fold frame accuracy, in a 3-fold cross-validation by song."""
    correct = np.zeros(len(RIDGES))
    total = 0
    for k, (fit_index, val_index) in enumerate(cv_folds(train_songs, N_FOLDS, FOLD_SEED)):
        np.random.seed(CV_SEED + k)
        fit = [train_songs[i] for i in fit_index]
        reservoirs = build(model, params, size, pretrain_phrases(songs, fit, frame))
        statistics = normal_equations(reservoirs, songs, fit, target="Y")
        fold_correct, _, fold_total, _ = correct_frames(reservoirs, songs, [train_songs[i] for i in val_index],
                                                        [ridge_readout(statistics, ridge) for ridge in RIDGES], classes)
        correct += fold_correct
        total += fold_total
    best = int(np.argmax(correct))
    return float(RIDGES[best]), correct[best] / total


# ---- study
def reservoir_params(trial, model, max_length):
    """
    Search space of the reservoirs: the parameters of each part of the model (prefix "<part>:" in a hybrid), the ranges
    of hag.hpo.hpo_esn. max_length: the number of frames of the longest phrase of the train songs (bounds of the
    increments of HAG). With CANOPY_SEARCH_INPUT_GAINS=1 (INPUT_GAINS), a gain for each group of input features: the
    MFCC (input_scaling) and, relative to them, their deltas (delta_gain) and delta-deltas (delta2_gain), as canapy
    (input scaling per group of its ESN). With CANOPY_LEAKY_RESERVOIRS=1 (LEAK), the leak rate of each reservoir (1
    otherwise; canapy: 0.1), used by the HAG learning too.
    """
    params = {}
    for part, p in parts(model):
        params[p + "input_scaling"] = trial.suggest_float(p + "input_scaling", 0.01, 0.2, step=0.005)
        if INPUT_GAINS:
            params[p + "delta_gain"] = trial.suggest_float(p + "delta_gain", 0.01, 100, log=True)
            params[p + "delta2_gain"] = trial.suggest_float(p + "delta2_gain", 0.01, 100, log=True)
        if LEAK:
            params[p + "leaky_rate"] = trial.suggest_float(p + "leaky_rate", 0.01, 1, log=True)
        params[p + "bias_scaling"] = trial.suggest_float(p + "bias_scaling", 0, 0.2, step=0.005)
        if part in HAG_MODELS:
            params[p + "weight_increment"] = trial.suggest_float(p + "weight_increment", 0.001, 0.1, step=0.001)
            params[p + "use_full_instance"] = trial.suggest_categorical(p + "use_full_instance", [True, False])
            params[p + "min_increment"] = trial.suggest_int(p + "min_increment", 3, max_length)
            params[p + "max_increment"] = trial.suggest_int(p + "max_increment", params[p + "min_increment"],
                                                            max_length * 5)
            if part == "mean_hag":
                params[p + "target_rate"] = trial.suggest_float(p + "target_rate", 0.5, 1, step=0.01)
                params[p + "rate_spread"] = trial.suggest_float(p + "rate_spread", 0.01, 0.4, step=0.005)
            else:
                params[p + "variance_target"] = trial.suggest_float(p + "variance_target", 0.001, 0.02, step=0.001)
                params[p + "variance_spread"] = trial.suggest_float(p + "variance_spread", 0.001, 0.05, step=0.002)
                params[p + "intrinsic_saturation"] = trial.suggest_float(p + "intrinsic_saturation", 0.8, 0.98,
                                                                         step=0.02)
                params[p + "intrinsic_coef"] = trial.suggest_float(p + "intrinsic_coef", 0.8, 0.98, step=0.02)
        elif part in ESN_MODELS:
            params[p + "connectivity"] = trial.suggest_float(p + "connectivity", 0, 1)
            params[p + "spectral_radius"] = trial.suggest_float(p + "spectral_radius", 0.4, 1.6, step=0.01)
        else:
            raise ValueError(f"Unknown model {part}")
    return params


def make_objective(model, size):
    songs, train_songs, _, frame, classes = load_task_dataset()
    max_length = longest_phrase(songs, train_songs, frame)

    def objective(trial):
        params = reservoir_params(trial, model, max_length)
        ridge, accuracy = choose_ridge(model, params, size, songs, train_songs, frame, classes)
        trial.set_user_attr("ridge", ridge)
        return accuracy
    return objective


if __name__ == "__main__":
    run_study("syllables_classification", sys.argv[1], int(sys.argv[2]), make_objective)
