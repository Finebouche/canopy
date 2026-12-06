"""
Writes visualisations/résultats/comparaison_des_samplers.html: the Optuna samplers TPE, random search and CMA-ES
compared on the studies of the reservoirs of the next phrase of marron1 (canopy.studies.next_phrase.samplers.study).

Reads outputs/next_phrase/samplers/analysis/sampler_trials.csv (canopy.studies.next_phrase.samplers.convergence: the
best out-of-fold accuracy of each study after each completed trial) and embeds in the page, for each model and
sampler, the curve of each repetition (its best value after 1, 2... completed trials); the page draws their median and
their range, and the best value of each repetition after a budget of trials. The studies of
the campaigns of the next phrase (TPE, one study, with the workers of its job) are a reference, not a repetition.

Run from the root of canopy, after the convergence:
    PYTHONPATH=$PWD python -m canopy.studies.next_phrase.samplers.convergence
    PYTHONPATH=$PWD python visualisations/outils/make_samplers.py [sampler_trials.csv] [page.html]
"""
import json
import sys
from pathlib import Path

import pandas as pd

from canopy.models.reservoirs import PURE_MODELS
from canopy.settings import N_TRIALS, SAMPLERS, outputs_dir

ROOT = Path(__file__).resolve().parents[2]
TRIALS = Path(sys.argv[1]) if len(sys.argv) > 1 else outputs_dir("next_phrase_samplers", "analysis") / "sampler_trials.csv"
PAGE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "visualisations" / "résultats" / "comparaison_des_samplers.html"

trials = pd.read_csv(TRIALS)
variants = sorted(trials.variant.unique())
if len(variants) != 1 or trials.network_size.nunique() != 1:
    raise ValueError(f"{TRIALS}: one variant and one size expected, found {variants} and {sorted(trials.network_size.unique())}")
trials = trials[trials.order <= N_TRIALS]
# curves[model][sampler] = [[best after 1 trial, after 2...] of each repetition], the campaign under "campaign"
curves = {model: {sampler: [(100 * study.sort_values("order").best).round(2).tolist()
                            for _, study in by_sampler.sort_values("repeat").groupby("repeat")]
                  for sampler, by_sampler in by_model.groupby("sampler")}
          for model, by_model in trials.groupby("model")}
models = [model for model in PURE_MODELS if model in curves]
settings = dict(variant=variants[0], size=int(trials.network_size.iloc[0]), n_trials=N_TRIALS, samplers=list(SAMPLERS),
                repeats=int(trials[trials.sampler != "campaign"].repeat.nunique()), models=models)
page = (Path(__file__).with_name("samplers_template.html").read_text()
        .replace("/*CURVES*/", json.dumps(curves, separators=(",", ":"))).replace("/*SETTINGS*/", json.dumps(settings)))
PAGE.write_text(page)
complete = sum(len(curve) >= N_TRIALS for by_sampler in curves.values() for sampler, runs in by_sampler.items()
               if sampler != "campaign" for curve in runs)
print(f"{PAGE}: {len(models)} models, {complete} studies of {N_TRIALS} trials")
