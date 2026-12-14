"""
Convergence of the studies of the comparison of the Optuna samplers (canopy.studies.next_phrase.samplers.study): for
each study, the value of its completed trials in the order they finished, and the best value so far.

Reads outputs/next_phrase/samplers/hpo/marron1_db.sqlite3 (studies "<variant><sampler>_r<repetition>_<model>_<size>")
and, as a reference, the studies of the campaigns of the next phrase with the same variant, model and size
(outputs/next_phrase/audio/hpo/marron1_db.sqlite3, sampler "campaign": TPE, one study each, with the workers of its job).

Writes in outputs/next_phrase/samplers/analysis/:
  - sampler_trials.csv: one row per completed trial (variant, sampler, repeat, model, network_size, order: its rank
    by date of completion from 1, number: its Optuna number, value: its out-of-fold accuracy, best: the best value of
    the trials of the study up to this one);
  - sampler_summary.csv: one row per study and budget of BUDGETS completed trials (best: the best value among the
    first budget trials completed; empty if the study has fewer trials), with trials, the completed trials of the study.

Run from the root of canopy:
    PYTHONPATH=$PWD python -m canopy.studies.next_phrase.samplers.convergence
"""
import re

import optuna
import pandas as pd
from optuna.trial import TrialState

from canopy.models.reservoirs import PURE_MODELS
from canopy.settings import SAMPLERS, database, outputs_dir
from canopy.studies.common import storage, study_names

BUDGETS = (25, 50, 100, 200, 400)
NAME = re.compile(rf"(?P<variant>next_phrase_.*?)(?P<sampler>{'|'.join(SAMPLERS)})_r(?P<repeat>\d+)_"
                  rf"(?P<model>{'|'.join(PURE_MODELS)})_(?P<size>\d+)")

if __name__ == "__main__":
    described = {name: NAME.fullmatch(name).groupdict() for name in sorted(study_names(database("next_phrase_samplers")))
                 if NAME.fullmatch(name)}
    sources = [(database("next_phrase_samplers"), name, d) for name, d in described.items()]
    # the study of the campaigns for each variant, model and size compared
    campaigns = study_names(database("next_phrase"))
    for variant, model, size in sorted({(d["variant"], d["model"], d["size"]) for d in described.values()}):
        if f"{variant}{model}_{size}" in campaigns:
            sources.append((database("next_phrase"), f"{variant}{model}_{size}",
                            dict(variant=variant, sampler="campaign", repeat=0, model=model, size=size)))
    rows, summary = [], []
    for path, name, d in sources:
        trials = optuna.load_study(study_name=name, storage=storage(path)).get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        trials = sorted(trials, key=lambda trial: trial.datetime_complete)
        study = dict(variant=d["variant"], sampler=d["sampler"], repeat=int(d["repeat"]), model=d["model"], network_size=int(d["size"]))
        best = float("-inf")
        for order, trial in enumerate(trials, 1):
            best = max(best, trial.value)
            rows.append(dict(study, order=order, number=trial.number, value=trial.value, best=best))
            if order in BUDGETS:
                summary.append(dict(study, trials=len(trials), budget=order, best=best))
    folder = outputs_dir("next_phrase_samplers", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "sampler_trials.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(folder / "sampler_summary.csv", index=False)
    print(f"{folder}: {len(sources)} studies, {len(rows)} completed trials")
    if len(summary):
        print(summary.groupby(["variant", "model", "network_size", "budget", "sampler"]).best.agg(["count", "median", "min", "max"]).round(4).to_string())
