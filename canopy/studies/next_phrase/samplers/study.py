"""
Comparison of the Optuna samplers on the study of the reservoirs of the next phrase (canopy.studies.next_phrase.audio.study):
the same objective (out-of-fold accuracy of the next phrase on the train songs) and the same search space
(reservoir_params of canopy.studies.next_phrase.audio.study), optimized by TPE (the sampler of all the studies of canopy), by the random
search and by CMA-ES, each one repeated with several seeds. The objective is deterministic (the reservoirs of fold k
are drawn with the seed CV_SEED + k): the studies of a sampler differ by the seeds of the sampler only.

Samplers (CANOPY_SAMPLER; the worker w of the repetition r, CANOPY_SAMPLER_REPEAT, has the seed 1000 r + w):
  - "tpe": optuna.samplers.TPESampler(constant_liar=True), Optuna's defaults (10 random trials first, the parameters
    one by one), as canopy.studies.common.run_study before 2026-12-11;
  - "random": optuna.samplers.RandomSampler;
  - "cmaes": optuna.samplers.CmaEsSampler with its defaults (first trial random, mean at the middle of the ranges,
    standard deviation a sixth of the smallest range, population 4 + floor(3 ln n) for n parameters). CMA-ES samples
    only the numerical parameters whose range is the same in all the trials: for the HAG models, use_full_instance
    (categorical) and max_increment (its lower bound is min_increment) are drawn by a RandomSampler.
The workers of a study share its trials through its database; compare the samplers with the same CANOPY_WORKERS
(slurm/submit_samplers.sh: 8), since the trials running at the same time do not know each other's results.

Studies: "next_phrase_[calls_][reset_][leak_]<sampler>_r<repetition>_<model>_<size>" (canopy.settings) of the pure
models, in the SQLite database outputs/next_phrase/samplers/hpo/marron1_db.sqlite3; their convergence:
canopy.studies.next_phrase.samplers.convergence.

Usage: CANOPY_SAMPLER=cmaes CANOPY_SAMPLER_REPEAT=2 python -m canopy.studies.next_phrase.samplers.study <model> <size>
  (CANOPY_N_TRIALS trials, CANOPY_WORKERS processes optimizing the same study)
"""
import sys

from optuna.samplers import CmaEsSampler, RandomSampler, TPESampler

from canopy.settings import SAMPLER, SAMPLER_REPEAT
from canopy.studies.common import run_study
from canopy.studies.next_phrase.audio.study import make_objective


def make_sampler(worker_index):
    """Sampler CANOPY_SAMPLER of a worker of the repetition CANOPY_SAMPLER_REPEAT."""
    seed = 1000 * SAMPLER_REPEAT + worker_index
    if SAMPLER == "tpe":
        return TPESampler(constant_liar=True, seed=seed)
    if SAMPLER == "random":
        return RandomSampler(seed=seed)
    return CmaEsSampler(seed=seed, independent_sampler=RandomSampler(seed=seed), warn_independent_sampling=False)


if __name__ == "__main__":
    run_study("next_phrase_samplers", sys.argv[1], int(sys.argv[2]), make_objective, make_sampler)
