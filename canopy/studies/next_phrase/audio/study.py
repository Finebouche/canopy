"""
Study of the reservoirs of the prediction of the next phrase (canopy.studies.next_phrase.audio.task), on the train songs only
(the test songs are used once, by canopy.studies.next_phrase.audio.evaluation).

Objective: out-of-fold accuracy of the next phrase, in a 3-fold cross-validation by song on the train songs
(choose_ridge): in each fold, the reservoirs are built (HAG learning on phrases of the fold's training songs), the ridge
readout of canopy.studies.next_phrase.audio.task is trained on the fold's training songs for every coefficient of RIDGES and
predicts the points of the fold's validation songs; the ridge coefficient is chosen on the out-of-fold points, stored in
the trial (user attribute "ridge") for the final evaluation; it is not a hyperparameter of the search. Search space:
reservoir_params (below), with the leak rate of each reservoir with CANOPY_LEAKY_RESERVOIRS=1, and with
CANOPY_DELTAS_ONLY=1 the deltas and delta-deltas of the MFCC as inputs, without the MFCC, each with its own input gain,
and with CANOPY_MFCC_AND_DELTAS=1 the MFCC, their deltas and their delta-deltas, each with its own input gain.

Studies: "next_phrase_[calls_][deltas_|mfcc_deltas_][floor_gain_][reset_][leak_]<model>_<size>" (canopy.settings: CANOPY_WITH_CALLS=1, the calls
are phrases too; CANOPY_DELTAS_ONLY=1, the deltas only; CANOPY_MFCC_AND_DELTAS=1, the MFCC and their deltas; CANOPY_FLOOR_BAND_GAIN=1, the MFCC with the fixed floor and the gain of
the day by band on the song; CANOPY_RESET_EACH_PHRASE=1, the reservoirs reset at each phrase; CANOPY_LEAKY_RESERVOIRS=1) of the pure
models (canopy.models.reservoirs.PURE_MODELS), all in the SQLite database of the dataset,
outputs/next_phrase/audio/hpo/marron1_db.sqlite3 (canopy.settings.database). (The campaigns with the deltas of the MFCC and
their results: outputs/next_phrase/audio/ablation_deltas_leak; the studies of other readouts: bachue.)

Usage: python -m canopy.studies.next_phrase.audio.study <model> <size>   (CANOPY_N_TRIALS trials, CANOPY_WORKERS
  processes optimizing the same study)
"""
import sys

import numpy as np

from canopy.common import RIDGES, pretrain_phrases
from canopy.preprocessing.preprocessing import cv_folds
from canopy.studies.common import longest_phrase, run_study
from canopy.models.reservoirs import ESN_MODELS, HAG_MODELS, build, parts
from canopy.settings import CV_SEED, DELTAS_ONLY, FOLD_SEED, LEAK, MFCC_AND_DELTAS, N_FOLDS
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states


# ---- Ridge coefficient of the readout of the next phrase, chosen by the 3-fold cross-validation by song on the train
# songs (out-of-fold accuracy; the reservoirs of fold k drawn with the seed CV_SEED + k): the objective of the studies,
# and the coefficient of the conditions without study in canopy.studies.next_phrase.audio.evaluation,
# canopy.studies.next_phrase.analysis.certainty and canopy.studies.song_generation.generator.
def choose_ridge(model, params, size, songs, train_songs, frame, classes):
    """(ridge coefficient of the best out-of-fold accuracy, this accuracy), in a 3-fold cross-validation by song on the
    train songs (the reservoirs of fold k drawn with np.random.seed(CV_SEED + k), HAG learning on its training
    songs)."""
    correct = np.zeros(len(RIDGES))
    total = 0
    for k, (fit_index, val_index) in enumerate(cv_folds(train_songs, N_FOLDS, FOLD_SEED)):
        np.random.seed(CV_SEED + k)
        fit, val = [train_songs[i] for i in fit_index], [train_songs[i] for i in val_index]
        reservoirs = build(model, params, size, pretrain_phrases(songs, fit, frame))
        states_of = point_states(reservoirs, songs, fit + val)
        true = np.concatenate([songs[w]["next"] for w in val])
        X_val = np.vstack([states_of[w] for w in val])
        for r, ridge in enumerate(RIDGES):
            scores = fit_readout(states_of, songs, fit, classes, ridge).run(X_val)
            correct[r] += (classes[scores.argmax(axis=1)] == true).sum()
        total += len(true)
    return float(RIDGES[int(np.argmax(correct))]), correct.max() / total


# ---- study
DELTA_SCALING = (0.005, 5.0)  # (range of the input gain of the deltas and of the delta-deltas, with DELTAS_ONLY or MFCC_AND_DELTAS)


def reservoir_params(trial, model, max_length):
    """
    Search space of the reservoirs: the parameters of each part of the model (prefix "<part>:" in a hybrid), the ranges
    of hag.hpo.hpo_esn. max_length: the number of frames of the longest phrase of the train songs (bounds of the
    increments of HAG). With CANOPY_LEAKY_RESERVOIRS=1 (LEAK), the leak rate of each reservoir (1 otherwise; canapy:
    0.1), used by the HAG learning too. With CANOPY_DELTAS_ONLY=1 (DELTAS_ONLY), the inputs are the deltas and the
    delta-deltas of the MFCC, without the MFCC: each group has its own input gain, delta_scaling and delta2_scaling, in
    place of input_scaling (canopy.models.reservoirs.build), searched over DELTA_SCALING on a log scale. With
    CANOPY_MFCC_AND_DELTAS=1 (MFCC_AND_DELTAS), the inputs are the MFCC, their deltas and their delta-deltas, each group
    with its own input gain, mfcc_scaling (over the range of input_scaling) and delta_scaling and delta2_scaling (over
    DELTA_SCALING), in place of input_scaling.
    """
    params = {}
    for part, p in parts(model):
        if MFCC_AND_DELTAS:
            params[p + "mfcc_scaling"] = trial.suggest_float(p + "mfcc_scaling", 0.01, 0.2, step=0.005)
        if DELTAS_ONLY or MFCC_AND_DELTAS:
            params[p + "delta_scaling"] = trial.suggest_float(p + "delta_scaling", *DELTA_SCALING, log=True)
            params[p + "delta2_scaling"] = trial.suggest_float(p + "delta2_scaling", *DELTA_SCALING, log=True)
        else:
            params[p + "input_scaling"] = trial.suggest_float(p + "input_scaling", 0.01, 0.2, step=0.005)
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
    run_study("next_phrase", sys.argv[1], int(sys.argv[2]), make_objective)
