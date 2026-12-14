"""
Attractors of a reservoir of the next phrase: the states toward which its dynamics converge, without input or with the
input of a phrase played in a loop. The reservoir runs as x(t+1) = (1 - lr) x(t) + lr tanh(W x(t) + Win u(t) + bias)
(reservoirpy's Reservoir), here in NumPy from any initial state, checked against its own run on a test song.

Test 1 (the attractors without input): from FREE_STARTS initial states, half the states of the test songs drawn at
random, half drawn uniformly in [-1, 1], the reservoir runs FREE_STEPS steps with a constant input, zero or the mean
MFCC of the train frames (an MFCC of zero is not silence). The final states that differ by less than ATTRACTOR_GAP are
one attractor. For each one: the residual |x - F(x)| (a fixed point when close to 0), the spectral radius of the
Jacobian of F there (below 1: stable) and the time constant it gives, -frame / log(radius), and the time at which the
spread of the states falls below CONVERGED times its initial value.

Test 2 (the attractors imposed by each phrase): for each phrase class, its occurrence of median length in the train
songs (a canary phrase repeats one syllable: played in a loop, an almost periodic input) is played in a loop for
LOOP_SECONDS, from STARTS states drawn among the states of the test songs just before the start of a phrase, and the
zero state. The spread of the states (root mean square distance to their mean) against time, divided by its initial
value: if it falls toward 0, the history is forgotten and the phrase imposes a single trajectory (a limit cycle locked to
the loop). For each class: the time at which the spread falls below CONVERGED, in seconds and in phrases, the spread
left after one phrase (what remains of the history at the end of a phrase), and the gap between the states one loop
apart at the end, divided by the norm of the states (0 on a limit cycle of the period of the loop).

The reservoir is that of the best trial of the study of MODEL and SIZE (CANOPY_WITH_CALLS and CANOPY_LEAKY_RESERVOIRS as
for the studies), drawn with SEED.

Results, in outputs/next_phrase/audio/analysis/: <prefix of the study><model>_<size>_attractors_free.csv (test 1, one row per
input and attractor), ..._attractors_phrases.csv (test 2, one row per class) and ..._attractors_curves.csv (test 2,
the relative spread of each class at each frame of the loop).
Usage: CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.attractors [model] [size]
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from canopy.common import pretrain_phrases
from canopy.models.reservoirs import build, states
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import load_task_dataset

MODEL, SIZE = "random_ei", 500
SEED = 0
FREE_STARTS, FREE_STEPS = 100, 3000  # (test 1: initial states, steps with a constant input)
ATTRACTOR_GAP = 1e-3  # (test 1: largest distance between final states of one attractor)
STARTS = 40  # (test 2: initial states drawn among the test songs, the zero state added)
LOOP_SECONDS = 10.0  # (test 2: duration of the phrase played in a loop, s)
CONVERGED = 0.01  # (spread of the states relative to the initial one below which they have converged)

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else MODEL
    size = int(sys.argv[2]) if len(sys.argv) > 2 else SIZE
    if "+" in model or model == "mfcc":
        raise ValueError(f"{model}: a single reservoir is needed")
    songs, train_songs, test_songs, frame, classes = load_task_dataset()
    trial = best_trial("next_phrase", study_name("next_phrase", model, size))
    np.random.seed(SEED)
    reservoirs = build(model, trial.params, size, pretrain_phrases(songs, train_songs, frame))
    if reservoirs.input_gains[0] is not None:
        raise ValueError(f"{model}: gains on the inputs are not handled here")
    reservoir = reservoirs[0]
    W = reservoir.W.toarray() if sparse.issparse(reservoir.W) else np.asarray(reservoir.W, dtype=np.float64)
    Win = reservoir.Win.toarray() if sparse.issparse(reservoir.Win) else np.asarray(reservoir.Win, dtype=np.float64)
    bias, lr = np.ravel(np.asarray(reservoir.bias, dtype=np.float64)), float(reservoir.lr)
    step = lambda x, u: (1 - lr) * x + lr * np.tanh(x @ W.T + u @ Win.T + bias)  # (x: (n, N), u: (D,) or (n, D))
    spread = lambda x: float(np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1).mean()))

    # the states of the test songs by the reservoir itself, and the first song again by step (check of the equation)
    test_states = [np.asarray(x, dtype=np.float64) for x in states(reservoirs, [songs[w]["mfcc"] for w in test_songs])]
    x, replay = np.zeros((1, W.shape[0])), []
    for u in songs[test_songs[0]]["mfcc"]:
        x = step(x, u)
        replay.append(x[0])
    gap = float(np.abs(np.array(replay) - test_states[0]).max())
    print(f"{model} {size}: {W.shape[0]} units, leak rate {lr:.3f}, frame {1000 * frame:.1f} ms, spectral radius of W "
          f"{np.abs(np.linalg.eigvals(W)).max():.3f}; step against the reservoir's run: largest gap {gap:.1e}")
    if gap > 1e-3:
        raise RuntimeError("The NumPy step does not give the states of the reservoir")

    prefix = PREFIXES["next_phrase"]
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pool = np.vstack(test_states)

    # ---- test 1: the attractors without input (a constant input, zero or the mean MFCC)
    starts = np.vstack([pool[rng.choice(len(pool), FREE_STARTS // 2, replace=False)],
                        rng.uniform(-1, 1, (FREE_STARTS - FREE_STARTS // 2, W.shape[0]))])
    mean_input = np.vstack([songs[w]["mfcc"] for w in train_songs]).mean(axis=0)
    rows = []
    for input_name, u in [("zero", np.zeros(Win.shape[1])), ("mean MFCC", mean_input)]:
        x, spreads = starts.copy(), [spread(starts)]
        for _ in range(FREE_STEPS):
            x = step(x, u)
            spreads.append(spread(x))
        below = np.nonzero(np.array(spreads) < CONVERGED * spreads[0])[0]
        # (the attractors: the final states grouped by distance to the first state of each group)
        groups = []
        for state in x:
            for group in groups:
                if np.linalg.norm(state - group[0]) < ATTRACTOR_GAP:
                    group.append(state)
                    break
            else:
                groups.append([state])
        for group in groups:
            point = np.mean(group, axis=0)
            derivative = 1 - np.tanh(W @ point + Win @ u + bias) ** 2
            radius = float(np.abs(np.linalg.eigvals((1 - lr) * np.eye(len(point)) + lr * derivative[:, None] * W)).max())
            rows.append(dict(input=input_name, starts=len(group), attractors=len(groups), norm=float(np.linalg.norm(point)),
                             residual=float(np.linalg.norm(step(point[None], u)[0] - point)), jacobian_radius=radius,
                             time_constant=-frame / np.log(radius) if radius < 1 else np.inf,
                             convergence_time=(below[0] * frame) if len(below) else np.nan))
    free = pd.DataFrame(rows)
    free.to_csv(folder / f"{prefix}{model}_{size}_attractors_free.csv", index=False)
    print(free.round(4).to_string(index=False))

    # ---- test 2: each phrase class played in a loop from the states of the test songs at the start of a phrase
    occurrences = pd.DataFrame([dict(wave=w, label=str(songs[w]["next"][k - 1]), start=int(songs[w]["starts"][k]),
                                     length=int(songs[w]["points"][k] - songs[w]["starts"][k] + 1))
                                for w in train_songs for k in range(1, len(songs[w]["points"]))
                                if songs[w]["points"][k] > songs[w]["starts"][k] >= 0])
    before_phrases = np.array([x[songs[w]["starts"][k] - 1] for x, w in zip(test_states, test_songs)
                               for k in range(1, len(songs[w]["points"])) if songs[w]["starts"][k] > 0])
    starts = np.vstack([before_phrases[rng.choice(len(before_phrases), STARTS, replace=False)], np.zeros((1, W.shape[0]))])
    rows, curves = [], []
    for label, group in occurrences.groupby("label"):
        chosen = group.sort_values("length").iloc[len(group) // 2]
        phrase = songs[chosen.wave]["mfcc"][chosen.start:chosen.start + chosen.length]
        loop = np.tile(phrase, (int(np.ceil(LOOP_SECONDS / (len(phrase) * frame))), 1))
        x, spreads, history = starts.copy(), [spread(starts)], []
        for u in loop:
            x = step(x, u)
            spreads.append(spread(x))
            history.append(x)
        relative = np.array(spreads) / spreads[0]
        below = np.nonzero(relative < CONVERGED)[0]
        rows.append(dict(label=label, occurrences=len(group), phrase_duration=len(phrase) * frame,
                         median_duration=float(group.length.median() * frame),
                         convergence_time=(below[0] * frame) if len(below) else np.nan,
                         convergence_phrases=(below[0] / len(phrase)) if len(below) else np.nan,
                         spread_after_one_phrase=float(relative[len(phrase)]),
                         loop_gap=float(np.linalg.norm(history[-1] - history[-1 - len(phrase)], axis=1).mean()
                                        / np.linalg.norm(history[-1], axis=1).mean())))
        curves += [dict(label=label, time=t * frame, spread=float(v)) for t, v in enumerate(relative)]
    phrases = pd.DataFrame(rows).sort_values("convergence_time")
    phrases.to_csv(folder / f"{prefix}{model}_{size}_attractors_phrases.csv", index=False)
    pd.DataFrame(curves).to_csv(folder / f"{prefix}{model}_{size}_attractors_curves.csv", index=False)
    print(phrases.round(3).to_string(index=False))
