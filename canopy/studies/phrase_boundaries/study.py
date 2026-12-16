"""
Study of the reservoirs of the phrase boundaries (canopy.studies.phrase_boundaries.task), on the train songs only (the
test songs are used once, by canopy.studies.phrase_boundaries.evaluation).

Objective: F1 of the boundaries, out of fold, in a 3-fold cross-validation by song on the train songs (cross_validate):
in each fold, the reservoirs are built (HAG learning on phrases of the fold's training songs) and the ridge readout of
canopy.studies.phrase_boundaries.task is trained for every coefficient of RIDGES on the fold's training songs; the ridge
coefficient and the peak threshold are then chosen on the out-of-fold outputs of all the train songs, stored in the
trial (user attributes "ridge" and "threshold") for the final evaluation; they are not hyperparameters of the search.
Search space: reservoir_params (below), without leak.

Studies: "<model>_<size>" of the pure models (canopy.models.reservoirs.PURE_MODELS), all in the SQLite database of the
dataset, outputs/phrase_boundaries/hpo/marron1_db.sqlite3 (canopy.settings.database).

Usage: python -m canopy.studies.phrase_boundaries.study <model> <size>   (CANOPY_N_TRIALS trials, CANOPY_WORKERS
  processes optimizing the same study)
"""
import sys

import numpy as np

from canopy.common import RIDGES, pretrain_phrases
from canopy.preprocessing.preprocessing import cv_folds
from canopy.studies.common import longest_phrase, run_study
from canopy.models.reservoirs import ESN_MODELS, HAG_MODELS, build, normal_equations, parts, readout_outputs, ridge_readout
from canopy.settings import CV_SEED, FOLD_SEED, N_FOLDS
from canopy.studies.phrase_boundaries.task import THRESHOLDS, load_task_dataset, scores


# ---- Ridge coefficient and peak threshold of the readout of the boundaries, chosen by the 3-fold cross-validation by
# song on the train songs (out-of-fold F1; the reservoirs of fold k drawn with the seed CV_SEED + k): the objective of
# the studies, and those of the conditions without study in canopy.studies.phrase_boundaries.evaluation.
def cross_validate(model, params, size, songs, train_songs, frame):
    """(out-of-fold F1, ridge, threshold) of the model on the train songs, see the docstring of the module."""
    folds = cv_folds(train_songs, N_FOLDS, FOLD_SEED)
    outputs = {}  # (ridge index, wave) -> readout output
    for k, (fit_index, val_index) in enumerate(folds):
        fit = [train_songs[i] for i in fit_index]
        val = [train_songs[i] for i in val_index]
        np.random.seed(CV_SEED + k)
        reservoirs = build(model, params, size, pretrain_phrases(songs, fit, frame))
        statistics = normal_equations(reservoirs, songs, fit)
        Wouts = [ridge_readout(statistics, ridge) for ridge in RIDGES]
        for w, output in readout_outputs(reservoirs, songs, val, Wouts).items():
            for r in range(len(RIDGES)):
                outputs[r, w] = output[:, r]

    best = (-1.0, None, None)
    for r, ridge in enumerate(RIDGES):
        song_outputs = [outputs[r, w] for w in train_songs]
        for threshold in THRESHOLDS:
            f1 = scores(song_outputs, songs, train_songs, threshold, frame)["f1"]
            if f1 > best[0]:
                best = (f1, float(ridge), float(threshold))
    return best


# ---- study
def reservoir_params(trial, model, max_length):
    """
    Search space of the reservoirs: the parameters of each part of the model (prefix "<part>:" in a hybrid), the ranges
    of hag.hpo.hpo_esn. max_length: the number of frames of the longest phrase of the train songs (bounds of the
    increments of HAG). Without leak rate (leaky reservoirs: 1).
    """
    params = {}
    for part, p in parts(model):
        params[p + "input_scaling"] = trial.suggest_float(p + "input_scaling", 0.01, 0.2, step=0.005)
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
    songs, train_songs, _, frame = load_task_dataset()
    max_length = longest_phrase(songs, train_songs, frame)

    def objective(trial):
        params = reservoir_params(trial, model, max_length)
        f1, ridge, threshold = cross_validate(model, params, size, songs, train_songs, frame)
        trial.set_user_attr("ridge", ridge)
        trial.set_user_attr("threshold", threshold)
        return f1
    return objective


if __name__ == "__main__":
    run_study("phrase_boundaries", sys.argv[1], int(sys.argv[2]), make_objective)
