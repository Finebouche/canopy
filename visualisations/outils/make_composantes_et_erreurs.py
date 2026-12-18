"""
Writes visualisations/résultats/composantes_et_erreurs.html: the principal components of the states of a reservoir of
the next phrase (by default random_ei with 500 neurons) against the errors of its readout, for each dataset of DATASETS
whose analysis exists (marron1 with the fixed floor and the gain of the day by band, marron1 as recorded, llb16), chosen
at the top of the page: the definition of the error vector, a signal and the error vector along one test song, the
correlation of each component with the error vector against the one expected from the place of the predictions, the
wrong predictions against the right ones (AUC of each component, of the margin of the readout and of the errors
decoded), and the component the most related to the errors for each phrase type.

Reads, in outputs/next_phrase/audio/analysis/, the files <variant>_<model>_<size>[_day_gain_band_floor]_ of
canopy.studies.next_phrase.analysis.error_components: error_components.csv, error_components_by_phrase.csv,
error_decoding.csv, error_events.csv and error_example.csv.
Run from the root of canopy, after the analyses:
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.error_components random_ei 500 --band-floor --day-gain
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.error_components
    CANOPY_DATASET=llb16 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.error_components
    PYTHONPATH=$PWD python visualisations/outils/make_composantes_et_erreurs.py [model] [size]
"""
import json
import sys
from pathlib import Path

import pandas as pd

from canopy.common import label_colors, phrase_colors

# (name in the page, prefix of the studies, tag of the version of the MFCC, canary)
DATASETS = [("marron1, plancher + gain par bande", "next_phrase_calls_leak", "_day_gain_band_floor", "marron1"),
            ("marron1, chants enregistrés", "next_phrase_calls_leak", "", "marron1"), ("llb16, chants enregistrés", "llb16_next_phrase_leak", "", "llb16")]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "random_ei"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 500
LABELS = ("phrase", "next", "predicted")  # (columns of labels: read as text, the labels of llb16 are numbers)
ROOT = Path(__file__).resolve().parents[2]
folder = ROOT / "outputs" / "next_phrase" / "audio" / "analysis"
records = lambda frame: json.loads(frame.to_json(orient="records"))

data = []
for name, variant, tag, canary in DATASETS:
    read = lambda table: pd.read_csv(folder / f"{variant}_{MODEL}_{SIZE}{tag}_{table}.csv", dtype={column: str for column in LABELS})
    if not (folder / f"{variant}_{MODEL}_{SIZE}{tag}_error_components.csv").exists():
        continue
    components, by_phrase, events, example = read("error_components"), read("error_components_by_phrase"), read("error_events"), read("error_example")
    # (for each phrase type, the component whose AUC is the furthest from 0.5, and the AUC of the margin of the readout)
    of_components = by_phrase[by_phrase.signal != "margin"]
    best = of_components.loc[(of_components.auc - 0.5).abs().groupby(of_components.phrase).idxmax()]
    margin = by_phrase[by_phrase.signal == "margin"].set_index("phrase").auc
    labels = sorted(set(events.phrase) | set(events.next) | set(events.predicted), key=lambda label: (len(label), label))
    signals = [column for column in example if column not in ("wave", "time", "error", "prediction")]
    data.append(dict(
        name=name, components=records(components.drop(columns="frames").round(5)), decoding=records(read("error_decoding").round(4)),
        by_phrase=[dict(phrase=row.phrase, predictions=int(row.predictions), errors=int(row.errors), signal=row.signal, auc=round(row.auc, 4), significant=bool(row.significant),
                        margin=round(float(margin.loc[row.phrase]), 4)) for row in best.itertuples()],
        predictions=len(events), wrong=int(events.wrong.sum()), error_frames=int(events.length[events.wrong].sum()), frames=int(components.frames.iloc[0]),
        median_interval=float(events.length.median()),
        # (the colors of the phrases: those of the figures of marron1; for another canary, one per label of its files)
        colors={str(k): v for k, v in phrase_colors().items()} if canary == "marron1" else {**label_colors([label for label in labels if label not in ("START", "END")]), "END": "#000000"},
        example=dict(wave=example.wave.iloc[0], time=example.time.round(3).tolist(), error=example.error.astype(int).tolist(), prediction=example.prediction.astype(int).tolist(),
                     signals={signal: example[signal].round(3).tolist() for signal in signals})))

page = ROOT / "visualisations" / "résultats" / "composantes_et_erreurs.html"
page.write_text(Path(__file__).with_name("composantes_et_erreurs_template.html").read_text().replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
print(f"{page}: " + ", ".join(f"{d['name']} ({d['wrong']} wrong predictions of {d['predictions']})" for d in data))
