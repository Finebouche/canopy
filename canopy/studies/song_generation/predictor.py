"""
Predictor of the next phrase of the song generator (canopy.studies.song_generation.generator): the reservoirs of a
study of the next phrase (canopy.studies.next_phrase.audio.task: the MFCC of the song in input, no reset between the phrases)
and their ridge readout of the next phrase ("last" -> "last": the state at the end of each phrase), trained on all the
train songs with the coefficient of the best trial of the study (seed: the draw of the reservoirs).

  - Reservoirs run phrase by phrase from the state of each song (advance), the songs in parallel, as reservoirpy.jax
    nodes (jax_nodes).
  - Gate of the end (Predictor.end_probability): the output END of the readout calibrated by a logistic function
    (Platt's scaling) on its out-of-fold outputs at the points of the train songs (N_FOLDS folds by song, as the
    cross-validation of the studies): the output END of the readout ranks the ends of the test songs well (AUC 0.86 for
    random_ei 1000 with calls and leak) but is rarely the largest (14 % of the ends found by the argmax).
  - Choice of the next phrase (choose): drawn with probabilities proportional to the positive outputs of the readout
    raised to 1 / temperature (temperature 0: the largest output), among the labels the voice can sing.

Reservoirs: the studies of canopy.studies.next_phrase.audio.study, with the calls (CANOPY_WITH_CALLS=1) and leaky
reservoirs (CANOPY_LEAKY_RESERVOIRS=1) by default, the studies available locally; the calls are phrases too.

A component of the generator: no output file, not run directly.
"""
import math
import os

os.environ.setdefault("CANOPY_WITH_CALLS", "1")
os.environ.setdefault("CANOPY_LEAKY_RESERVOIRS", "1")

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from hag.performances.batched_reservoir import PARAMETERS, _run  # noqa: E402
from hag.performances.esn_model_evaluation import to_jax_node  # noqa: E402

from canopy.common import pretrain_phrases  # noqa: E402
from canopy.preprocessing.preprocessing import cv_folds# noqa: E402
from canopy.studies.common import conditions  # noqa: E402
from canopy.models.reservoirs import build  # noqa: E402
from canopy.settings import FOLD_SEED, N_FOLDS, PREFIXES  # noqa: E402
from canopy.studies.next_phrase.audio.study import choose_ridge  # noqa: E402
from canopy.studies.next_phrase.audio.task import END, fit_readout, load_task_dataset, point_states  # noqa: E402

LENGTH_BUCKET = 64  # (series padded to a multiple of this length: few shapes compiled by JAX)


def jax_nodes(reservoirs):
    """[(reservoirpy.jax node, its parameters, input gains)] of the reservoirs (canopy.models.reservoirs.build)."""
    gains = getattr(reservoirs, "input_gains", ()) or (None,) * len(reservoirs)
    result = []
    for reservoir, g in zip(reservoirs, gains):
        node = to_jax_node(reservoir)
        if node is None or set(node.state) != {"out"}:
            raise ValueError(f"{type(reservoir).__name__}: not a reservoirpy.jax node whose state is its output")
        parameters = {name: jnp.asarray(getattr(node, name)) for name in PARAMETERS
                      if getattr(node, name, None) is not None}
        result.append((node, parameters, g))
    return result


def advance(nodes, state, inputs):
    """
    States (len(inputs), units) of the reservoirs (jax_nodes, side by side as in canopy.models.reservoirs.states) after
    the input series (T_i, features), each from its own state, the row i of state; an empty series keeps it.
    """
    lengths = np.array([len(x) for x in inputs])
    rows = 2 ** math.ceil(math.log2(len(inputs)))  # (rows padded to a power of two, as hag's run_batched)
    steps = max(1, math.ceil(lengths.max() / LENGTH_BUCKET)) * LENGTH_BUCKET
    padded_lengths = np.zeros(rows, dtype=int)
    padded_lengths[:len(inputs)] = lengths
    result, offset = [], 0
    for node, parameters, gains in nodes:
        n = node.output_dim
        x = np.zeros((rows, steps, node.input_dim))
        for i, series in enumerate(inputs):
            x[i, :len(series)] = series if gains is None else series * gains
        state0 = np.zeros((rows, n))
        state0[:len(inputs)] = state[:, offset:offset + n]
        out = _run(parameters, jnp.asarray(x), jnp.asarray(padded_lengths), {"out": jnp.asarray(state0, dtype=float)},
                   node_type=type(node), activation=node.activation, return_all=False)
        result.append(np.asarray(out, dtype=np.float64)[:len(inputs)])
        offset += n
    return np.hstack(result)


class Predictor:
    """The reservoirs of the study of the model and their ridge readout of the next phrase, trained on the train
    songs; data: the result of canopy.studies.next_phrase.audio.task.load_task_dataset (loaded if None)."""

    def __init__(self, model="random_ei", size=1000, seed=0, data=None):
        self.songs, self.train_songs, self.test_songs, self.frame, self.classes = (
            data if data is not None else load_task_dataset())
        found = [c for c in conditions(size, "next_phrase") if c[0] == model]
        if not found:
            raise ValueError(f"no study {PREFIXES['next_phrase']}{model}_{size}")
        _, model, params, ridge, _ = found[0]
        if ridge is None:  # (the conditions without study: the coefficient chosen by cross-validation)
            ridge = choose_ridge(model, params, size, self.songs, self.train_songs, self.frame, self.classes)[0]
        self.model, self.size, self.ridge = model, size, ridge
        np.random.seed(seed)
        self.reservoirs = build(model, params, size, pretrain_phrases(self.songs, self.train_songs, self.frame))
        states = point_states(self.reservoirs, self.songs, self.train_songs)
        self.readout = fit_readout(states, self.songs, self.train_songs, self.classes, ridge)
        self.nodes = jax_nodes(self.reservoirs)
        self.units = sum(node.output_dim for node, _, _ in self.nodes)
        self.end = list(self.classes).index(END)
        self.gate = self.end_gate(states)

    def end_gate(self, states):
        """Logistic function of the output END of the readout (Platt's scaling) fitted on its out-of-fold outputs at
        the points of the train songs (states: {wave: (points, units)}), readouts of the same coefficient trained on
        the other folds."""
        outputs, ends = [], []
        waves = self.train_songs
        for fit_index, val_index in cv_folds(waves, N_FOLDS, FOLD_SEED):
            fit, val = [waves[i] for i in fit_index], [waves[i] for i in val_index]
            readout = fit_readout({w: states[w] for w in fit}, self.songs, fit, self.classes, self.ridge)
            outputs.append(np.asarray(readout.run(np.vstack([states[w] for w in val])))[:, self.end])
            ends.append(np.concatenate([self.songs[w]["next"] == END for w in val]))
        return LogisticRegression(C=1e6).fit(np.concatenate(outputs)[:, None], np.concatenate(ends))

    def outputs(self, state):
        """Outputs (songs, classes) of the readout on the states (songs, units)."""
        return np.asarray(self.readout.run(state), dtype=np.float64)

    def end_probability(self, outputs):
        """Probability of the end of the song (songs,) from the outputs of the readout (the gate of the end)."""
        return self.gate.predict_proba(outputs[:, self.end:self.end + 1])[:, 1]


def choose(outputs, allowed, temperature, rng):
    """Indices of the classes chosen from the outputs (songs, classes), among the allowed ones (classes,): drawn with
    probabilities proportional to the positive outputs raised to 1 / temperature, the largest output with temperature
    0 (or when no allowed output is positive)."""
    best = np.where(allowed, outputs, -np.inf).argmax(axis=1)
    if temperature == 0:
        return best
    weights = np.where(allowed, np.clip(outputs, 0, None), 0) ** (1 / temperature)
    return np.array([rng.choice(len(w), p=w / w.sum()) if w.sum() > 0 else b for w, b in zip(weights, best)])
