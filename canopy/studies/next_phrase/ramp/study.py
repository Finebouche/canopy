"""
Study of the reservoirs of the prediction of the next phrase with ramp targets (canopy.studies.next_phrase.ramp.task), on
the train songs only (the test songs are used once, by canopy.studies.next_phrase.ramp.evaluation).

Objective: the out-of-fold accuracy of the next phrase at the prediction points followed by a phrase, the phrase of the
largest output ("accuracy_no_end" of canopy.studies.next_phrase.audio.task.metrics; END left out: its ramp along the song
does not tell the end of the song, see the task), in a 3-fold cross-validation by song on the train songs
(choose_ridge). In each fold, the reservoirs are built (HAG learning on phrases of the fold's training songs), the
ridge readout of the ramp targets is trained on every frame of the fold's training songs for every coefficient of
RIDGES (one pass: the centered statistics of the states and of the targets), and its largest output over the phrases
gives the phrase predicted at each point of the fold's validation songs. The ridge coefficient is chosen on the out-of-fold points and stored in the trial (user attribute
"ridge") for the final evaluation; it is not a hyperparameter of the search.

With CANOPY_RAMP_END_ONLY=1 (END alone has its ramp, the phrases keep the one-hot target at the points: see the task), the
objective is the out-of-fold accuracy over all the prediction points, END included, the class of the largest output, as
the study of the audio task. Two coefficients are chosen together on the out-of-fold points, among all the pairs of
RIDGES: that of the phrases ("ridge") and that of the ramp of END ("ridge_end"), both stored in the trial.

With CANOPY_RAMP_END_LAST_PHRASE=1 (the ramp of END along the last phrase only), the objective is this accuracy over all
the prediction points for both readouts: the output of END then compares with those of the phrases.

Search space (reservoir_params): that of the study of the audio task on the 13 MFCC, with the leak rate of each
reservoir with CANOPY_LEAKY_RESERVOIRS=1.

Studies: "next_phrase_ramp_[end_][last_][calls_][floor_gain_][leak_]<model>_<size>" (canopy.settings), of the
pure models (canopy.models.reservoirs.PURE_MODELS), in outputs/next_phrase/ramp/hpo/<dataset>_db.sqlite3.
Usage: [CANOPY_RAMP_END_ONLY=1] [CANOPY_RAMP_END_LAST_PHRASE=1] [CANOPY_WITH_CALLS=1] [CANOPY_LEAKY_RESERVOIRS=1] python -m canopy.studies.next_phrase.ramp.study <model> <size>
  (CANOPY_N_TRIALS trials, CANOPY_WORKERS processes optimizing the same study)
"""
import sys

import numpy as np

from canopy.common import RIDGES, pretrain_phrases
from canopy.models.reservoirs import ESN_MODELS, HAG_MODELS, build, normal_equations, parts, ridge_readout
from canopy.preprocessing.preprocessing import cv_folds
from canopy.settings import CV_SEED, FOLD_SEED, LEAK, N_FOLDS, RAMP_END_LAST_PHRASE, RAMP_END_ONLY
from canopy.studies.common import longest_phrase, run_study
from canopy.studies.next_phrase.audio.task import END, fit_readout, point_states
from canopy.studies.next_phrase.ramp.task import load_task_dataset


def choose_ridge(model, params, size, songs, train_songs, frame, classes):
    """(ridge coefficients of the best out-of-fold accuracy, this accuracy), in a 3-fold cross-validation by song on the
    train songs (the reservoirs of fold k drawn with np.random.seed(CV_SEED + k), HAG learning on its training songs).
    The ramps of all the classes: {"ridge": ...}, the accuracy of the phrase of the largest output at the prediction
    points followed by a phrase (with RAMP_END_LAST_PHRASE: of the class of the largest output at all the points). With
    RAMP_END_ONLY: {"ridge": ..., "ridge_end": ...}, the accuracy of the class of the largest output at all the points."""
    correct = np.zeros((len(RIDGES), len(RIDGES))) if RAMP_END_ONLY else np.zeros(len(RIDGES))
    total = 0
    for k, (fit_index, val_index) in enumerate(cv_folds(train_songs, N_FOLDS, FOLD_SEED)):
        np.random.seed(CV_SEED + k)
        fit, val = [train_songs[i] for i in fit_index], [train_songs[i] for i in val_index]
        reservoirs = build(model, params, size, pretrain_phrases(songs, fit, frame))
        true = np.concatenate([songs[w]["next"] for w in val])
        if RAMP_END_ONLY:
            # (the outputs of the phrases, one-hot at the points, for each ridge; the output of END, its ramp at every
            # frame, for each ridge; then the class of the largest output for each pair of coefficients)
            statistics = normal_equations(reservoirs, songs, fit, "ramp_end")
            states_of = point_states(reservoirs, songs, fit + val)
            X_val = np.vstack([states_of[w] for w in val])
            phrases = [fit_readout(states_of, songs, fit, classes, ridge).run(X_val)[:, :-1] for ridge in RIDGES]
            ends = []
            for ridge in RIDGES:
                Wend = ridge_readout(statistics, ridge)
                ends.append(X_val @ Wend[:-1] + Wend[-1])
            for r, scores in enumerate(phrases):
                best, label = scores.max(axis=1), classes[:-1][scores.argmax(axis=1)]
                for e, end in enumerate(ends):
                    correct[r, e] += (np.where(end > best, END, label) == true).sum()
            total += len(true)
            continue
        statistics = normal_equations(reservoirs, songs, fit, "ramp")
        states_of = point_states(reservoirs, songs, val)
        # (the points and the classes scored: all of them when the ramp of END follows the last phrase; otherwise the
        # points followed by a phrase and the phrases, END being the last class)
        scored = np.ones(len(true), dtype=bool) if RAMP_END_LAST_PHRASE else true != END
        compared = slice(None) if RAMP_END_LAST_PHRASE else slice(None, -1)
        X_val = np.vstack([states_of[w] for w in val])[scored]
        for r, ridge in enumerate(RIDGES):
            Wout = ridge_readout(statistics, ridge)
            correct[r] += (classes[compared][(X_val @ Wout[:-1, compared] + Wout[-1, compared]).argmax(axis=1)] == true[scored]).sum()
        total += scored.sum()
    if RAMP_END_ONLY:
        r, e = np.unravel_index(np.argmax(correct), correct.shape)
        return dict(ridge=float(RIDGES[r]), ridge_end=float(RIDGES[e])), correct.max() / total
    return dict(ridge=float(RIDGES[int(np.argmax(correct))])), correct.max() / total


def reservoir_params(trial, model, max_length):
    """Search space of the reservoirs: the parameters of each part of the model (prefix "<part>:" in a hybrid), the
    ranges of hag.hpo.hpo_esn, as the study of the audio task. max_length: the number of frames of the longest phrase of
    the train songs (bounds of the increments of HAG). With LEAK, the leak rate of each reservoir (1 otherwise)."""
    params = {}
    for part, p in parts(model):
        params[p + "input_scaling"] = trial.suggest_float(p + "input_scaling", 0.01, 0.2, step=0.005)
        if LEAK:
            params[p + "leaky_rate"] = trial.suggest_float(p + "leaky_rate", 0.01, 1, log=True)
        params[p + "bias_scaling"] = trial.suggest_float(p + "bias_scaling", 0, 0.2, step=0.005)
        if part in HAG_MODELS:
            params[p + "weight_increment"] = trial.suggest_float(p + "weight_increment", 0.001, 0.1, step=0.001)
            params[p + "use_full_instance"] = trial.suggest_categorical(p + "use_full_instance", [True, False])
            params[p + "min_increment"] = trial.suggest_int(p + "min_increment", 3, max_length)
            params[p + "max_increment"] = trial.suggest_int(p + "max_increment", params[p + "min_increment"], max_length * 5)
            if part == "mean_hag":
                params[p + "target_rate"] = trial.suggest_float(p + "target_rate", 0.5, 1, step=0.01)
                params[p + "rate_spread"] = trial.suggest_float(p + "rate_spread", 0.01, 0.4, step=0.005)
            else:
                params[p + "variance_target"] = trial.suggest_float(p + "variance_target", 0.001, 0.02, step=0.001)
                params[p + "variance_spread"] = trial.suggest_float(p + "variance_spread", 0.001, 0.05, step=0.002)
                params[p + "intrinsic_saturation"] = trial.suggest_float(p + "intrinsic_saturation", 0.8, 0.98, step=0.02)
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
        ridges, accuracy = choose_ridge(model, params, size, songs, train_songs, frame, classes)
        for name, ridge in ridges.items():
            trial.set_user_attr(name, ridge)
        return accuracy
    return objective


if __name__ == "__main__":
    run_study("next_phrase_ramp", sys.argv[1], int(sys.argv[2]), make_objective)
