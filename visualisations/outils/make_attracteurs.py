"""
Writes the pages of the attractors of a reservoir of the next phrase (by default random_ei with 500 neurons), one per
canary of CANARIES whose analyses exist: visualisations/résultats/attracteurs.html for marron1 (studies
next_phrase_calls_leak) and attracteurs_llb16.html for llb16 (studies llb16_next_phrase_leak), each with the choice of
the canary at its top, from the results of canopy.studies.next_phrase.analysis.slow_points.

Reads, in outputs/next_phrase/audio/analysis/, the files <variant>_<model>_<size>_ of this analysis: test_points.csv (the
transitions of the test songs, phrase heard to next phrase, right or wrong for the readout) and slow_points.csv (the
fixed and slow points of each phrase), and those of canopy.studies.next_phrase.analysis.
phrase_states for each phrase studied, phrase_<phrase>_: occurrences.csv, separability.csv, baselines.csv, pca.csv and
pca_paths.csv, and the same for the denoised songs and for the MFCC with a fixed floor of each mel band and the gain
of the day by band on the song, where they exist (phrase_<phrase>_denoised_, phrase_<phrase>_day_gain_band_floor_), the
phrase of CANARIES shown first
(its next phrases that follow MIN_SHARE of its occurrences at least, PATHS occurrences of each drawn at random, every
other point; the day of recording
of each song, from its name; two variants of the phrase, the two clusters of the mean of its occurrences on the first
three components; the three components of the other versions rotated together onto those of the songs as recorded,
so that the figure keeps its orientation from one version to another), and embeds them in the page with the colors of the phrases (canopy.common.phrase_colors).
And, where they exist, for the songs as recorded and for the floor and the gain of the day (<variant>_<model>_<size>_ and
<variant>_<model>_<size>_day_gain_band_floor_): separating_planes.csv (canopy.studies.next_phrase.analysis.separating_planes: the
planes of the data and of the readout between the two most frequent next phrases of each phrase, rotated as the paths),
and error_components.csv, error_components_by_phrase.csv, error_decoding.csv and error_events.csv
(canopy.studies.next_phrase.analysis.error_components: the principal components against the errors of the readout).

The other canaries have the songs as recorded only (no denoising, floor nor gain of the day: canopy.datasets.load.load_dataset).

Run from the root of canopy, after the analyses (for llb16: CANOPY_DATASET=llb16 without CANOPY_WITH_CALLS, and
phrase_states with its phrase of CANARIES in place of N):
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.slow_points
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.phrase_states N
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.phrase_states N --denoised
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.phrase_states all
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.phrase_states all --band-floor --pca-only
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.phrase_states all --day-gain --band-floor --pca-only
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.separating_planes all [--band-floor --day-gain]
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.error_components [--band-floor --day-gain]
    PYTHONPATH=$PWD python visualisations/outils/make_attracteurs.py [model] [size]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.cluster import KMeans

from canopy.common import label_colors, phrase_colors
from canopy.preprocessing.preprocessing import recording_day

# (canary: the prefix of its studies, the phrase shown first, its page)
CANARIES = dict(marron1=("next_phrase_calls_leak", "N", "attracteurs.html"), llb16=("llb16_next_phrase_leak", "8", "attracteurs_llb16.html"))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "random_ei"
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 500
LABELS = ("before", "heard", "next", "predicted", "label", "cycle_predicted", "usual")  # (columns of labels: read as text, the labels of llb16 are numbers)
PATHS, MEAN_BIN = 30, 0.05  # (the paths drawn per next phrase, bins of the mean paths (s))
MIN_MEAN = 10  # (occurrences of a next phrase, at least, for its mean path)
QUARTILE_WINDOW = 0.8  # (the last seconds of the phrase over which the quartiles of each next phrase are given, frame by frame)
MIN_SHARE = 0.1  # (share of the occurrences of a phrase, at least, for a next phrase to be shown)
ROOT = Path(__file__).resolve().parents[2]
folder = ROOT / "outputs" / "next_phrase" / "audio" / "analysis"
available = {canary: page for canary, (variant, _, page) in CANARIES.items() if (folder / f"{variant}_{MODEL}_{SIZE}_test_points.csv").exists()}

for canary, page in available.items():
    variant, focus, _ = CANARIES[canary]
    read = lambda name: pd.read_csv(folder / f"{variant}_{MODEL}_{SIZE}_{name}.csv", dtype={column: str for column in LABELS})
    points, slow = read("test_points"), read("slow_points")
    # (the transitions: [phrase heard, next phrase, right predictions, wrong predictions])
    transitions = [[heard, following, int(group.right.sum()), int((~group.right).sum())]
                   for (heard, following), group in points.assign(right=points.predicted == points.next).groupby(["heard", "next"])]
    # (the wrong predictions of each transition: [phrase heard, next phrase, phrase predicted, count])
    wrong = points[points.predicted != points.next].groupby(["heard", "next", "predicted"]).size().sort_values(ascending=False)
    records = lambda frame: json.loads(frame.to_json(orient="records"))
    data = dict(
        variant=variant, model=MODEL, size=SIZE, transitions=transitions, wrong=[[*key, int(n)] for key, n in wrong.items()],
        slow=records(slow), canary=canary, canaries=[[name, page] for name, page in available.items()])
    # (the colors of the phrases: those of the figures of marron1; for another canary, one per label of its files, in their order)
    labels = sorted(set(points.heard) | set(points.next) | set(points.predicted) | set(slow.label), key=lambda label: (len(label), label))
    data["colors"] = {str(k): v for k, v in phrase_colors().items()} if canary == "marron1" else {**label_colors([label for label in labels if label not in ("START", "END")]), "END": "#000000"}
    # each phrase studied (the files phrase_<phrase>_ found), for the songs as recorded, denoised, and with the fixed floor
    # of each mel band and the gain of the day by band on the song (phrase_<phrase>_, phrase_<phrase>_denoised_ and
    # phrase_<phrase>_day_gain_band_floor_): its occurrences, the separability of its two next phrases against time, and its states in
    # its first three principal components (occurrences drawn at random, and the mean path of each next
    # phrase aligned on the end)
    studied = sorted(f.name[len(f"{variant}_{MODEL}_{SIZE}_phrase_"):-len("_occurrences.csv")]
                     for f in folder.glob(f"{variant}_{MODEL}_{SIZE}_phrase_*_occurrences.csv")
                     if not any(tag in f.name for tag in ("_denoised", "_band_floor", "_background_mean", "_day_gain")))
    data["focus"], data["focus_denoised"], data["focus_day_gain"], data["focus_default"] = {}, {}, {}, focus
    # (the principal components of all the states against the errors of the readout, for the versions that have them:
    # the signals, the errors decoded, the signal the furthest from 0.5 and the margin for each phrase, and the numbers of
    # predictions, of wrong ones and of frames of error)
    data["errors"], planes_of = {}, {}
    for version, tag in [("focus", ""), ("focus_day_gain", "_day_gain_band_floor")]:
        stem = f"{tag[1:]}_" if tag else ""
        if (folder / f"{variant}_{MODEL}_{SIZE}{tag}_error_components.csv").exists():
            by_phrase, events = read(f"{stem}error_components_by_phrase"), read(f"{stem}error_events")
            by_phrase["phrase"] = by_phrase.phrase.astype(str)
            components = by_phrase[by_phrase.signal != "margin"]
            best = components.loc[(components.auc - 0.5).abs().groupby(components.phrase).idxmax()]
            margin = by_phrase[by_phrase.signal == "margin"].set_index("phrase")
            data["errors"][version] = dict(
                components=records(read(f"{stem}error_components").round(5)), decoding=records(read(f"{stem}error_decoding").round(4)),
                by_phrase=[dict(phrase=row.phrase, predictions=int(row.predictions), errors=int(row.errors), signal=row.signal, auc=round(row.auc, 4), significant=bool(row.significant),
                                margin=round(float(margin.auc.loc[row.phrase]), 4)) for row in best.itertuples()],
                predictions=len(events), wrong=int(events.wrong.sum()), frames=int(events.length[events.wrong].sum()), median_interval=float(events.length.median()))
        if (folder / f"{variant}_{MODEL}_{SIZE}{tag}_separating_planes.csv").exists():
            planes_of[version] = read(f"{stem}separating_planes").astype({"phrase": str, "next_a": str, "next_b": str})
    optional = lambda name: records(read(name)) if (folder / f"{variant}_{MODEL}_{SIZE}_{name}.csv").exists() else []
    for phrase in studied:
        reference = {}  # (the frames of the phrase on the components of the songs as recorded, by space)
        for version, tag in [("focus", ""), ("focus_denoised", "_denoised"), ("focus_day_gain", "_day_gain_band_floor")]:
            if not (folder / f"{variant}_{MODEL}_{SIZE}_phrase_{phrase}{tag}_occurrences.csv").exists():
                continue
            occurrences, paths = read(f"phrase_{phrase}{tag}_occurrences"), read(f"phrase_{phrase}{tag}_pca_paths")
            # (without the frames of the first second of each song, left out of the principal components: the reservoir
            # starts there from a null state, far from its usual states; listed: the next phrases of the occurrences in the
            # paths, those numbered by occurrence)
            listed = paths.next.unique()
            paths = paths[~paths.warm_up.astype(bool)] if "warm_up" in paths else paths
            # (the same orientation for all the versions: the three components of each other version are rotated together
            # (orthogonal Procrustes, on the frames of the phrase) onto those of the songs as recorded; axes: the share of
            # variance along each axis shown, that of the components for the songs as recorded)
            # (the same for the components of all the states of all the songs, all1 to all3, and for those of the states at the
            # end of the phrase, end1 to end3, in the subspace of the readout, wout1 to wout3, and for the demixed components,
            # dpca1 to dpca3, whose axes are only flipped, when computed: rotations[space])
            explained = read(f"phrase_{phrase}{tag}_pca")
            spaces = [("pc", "explained")] + [(space, f"explained_{space}") for space in ("all", "end", "wout", "dpca") if f"{space}1" in paths]
            rotations, axes = {}, {}
            for space, column in spaces:
                keys, axes[space] = [f"{space}{k}" for k in (1, 2, 3)], explained[column].to_numpy()[:3]
                if version == "focus":
                    reference[space] = paths[paths.time >= 0][["occurrence", "time", *keys]]
                    rotations[space] = np.eye(3)
                elif space in reference:
                    matched = reference[space].merge(paths[paths.time >= 0], on=["occurrence", "time"], suffixes=("_reference", ""))
                    rotations[space] = orthogonal_procrustes(matched[keys].to_numpy(), matched[[f"{k}_reference" for k in keys]].to_numpy())[0]
                    if space == "dpca":  # (the demixed axes have a meaning, time or next phrase: their signs only)
                        rotations[space] = np.diag(np.sign(np.diag(rotations[space])) + (np.diag(rotations[space]) == 0))
                    paths[keys] = paths[keys].to_numpy() @ rotations[space]
                    axes[space] = (rotations[space] ** 2 * axes[space][:, None]).sum(axis=0)
                else:
                    rotations[space] = np.eye(3)
            # (the next phrases that follow MIN_SHARE of the occurrences at least, the most frequent first)
            counts = paths.drop_duplicates("occurrence").next.value_counts()
            compared = counts[counts >= MIN_SHARE * counts.sum()].index.tolist()
            paths = paths[paths.next.isin(compared)].copy()
            rng = np.random.default_rng(0)
            drawn = {g: rng.choice(sorted(paths[paths.next == g].occurrence.unique()), min(PATHS, paths[paths.next == g].occurrence.nunique()), replace=False)
                     for g in compared}
            paths["bin"] = (paths.to_end / MEAN_BIN).round() * MEAN_BIN
            # (the day of recording of each song, from its name, in days since the first one)
            dates = pd.to_datetime(occurrences.wave.map(recording_day))
            occurrences["day"] = (dates - dates.min()).dt.days
            occurrences["date"] = dates.dt.strftime("%d/%m")
            # (the occurrences of the next phrases shown, indexed by their number in the paths)
            compared_occurrences = occurrences[occurrences.next.isin(listed)].reset_index(drop=True)
            compared_occurrences = compared_occurrences[compared_occurrences.next.isin(compared)]
            # (two groups of paths: two clusters (k-means) of the mean of each occurrence on the first three components
            # during the phrase, the group 1 the larger one)
            means_during = paths[paths.time >= 0].groupby("occurrence")[["pc1", "pc2", "pc3"]].mean().reindex(compared_occurrences.index)
            clusters = KMeans(2, n_init=10, random_state=0).fit_predict(means_during.fillna(means_during.mean()).to_numpy())
            compared_occurrences = compared_occurrences.assign(variant=np.where(clusters == np.bincount(clusters).argmax(), 1, 2))
            # (the readout on the space of the three components, the other components at their mean at the end of the phrase:
            # the score of each class, offset + pc @ coefficients; with the components of another version rotated by R,
            # pc' = pc R, the coefficients become coefficients R; agreement: the share of the ends of the phrase whose class
            # on this plane is the one the readout predicts from their full state; absent without readout_map.csv)
            readout, readouts = None, {}
            if (folder / f"{variant}_{MODEL}_{SIZE}_phrase_{phrase}{tag}_readout_map.csv").exists():
                scores = read(f"phrase_{phrase}{tag}_readout_map")
                ends = paths[paths.to_end == 0].drop_duplicates("occurrence").set_index("occurrence")
                predicted = compared_occurrences.predicted.astype(str).reindex(ends.index).to_numpy()
                for space in rotations:
                    offset, columns = "offset" if space == "pc" else f"offset_{space}", [f"{space}{k}" for k in (1, 2, 3)]
                    if offset in scores:
                        coefficients = scores[columns].to_numpy() @ rotations[space]
                        on_plane = scores.label.astype(str).to_numpy()[(scores[offset].to_numpy() + ends[columns].to_numpy() @ coefficients.T).argmax(axis=1)]
                        readouts["readout" if space == "pc" else f"readout_{space}"] = dict(
                            labels=scores.label.astype(str).tolist(), offset=scores[offset].round(5).tolist(), coefficients=coefficients.round(5).tolist(),
                            agreement=round(float(np.mean(on_plane == predicted)), 4), ends=len(ends))
                readout = readouts.pop("readout")
            # (the planes of the data and of the readout between the two most frequent next phrases, on three components:
            # [offset, n1, n2, n3], the normals rotated as the paths, n R; and each number of components, with the whole state)
            planes = None
            if version in planes_of and (planes_of[version].phrase == phrase).any():
                rows = planes_of[version][planes_of[version].phrase == phrase]
                measures = ["accuracy_data", "accuracy_readout", "accuracy_projected", "agreement", "agreement_projected", "angle", "angle_projected", "angle_patterns"]
                planes = dict(a=rows.next_a.iloc[0], b=rows.next_b.iloc[0], test=int(rows.test.iloc[0]),
                              sizes=[dict(space=row.space, components=int(row.components), **{m: None if pd.isna(getattr(row, m)) else round(float(getattr(row, m)), 4) for m in measures}) for row in rows.itertuples()])
                for row in rows[(rows.components == 3) & rows.space.isin(rotations)].itertuples():
                    planes[row.space] = {kind: [round(float(getattr(row, f"{kind}_offset")), 6), *(np.array([getattr(row, f"{kind}{k}") for k in (1, 2, 3)]) @ rotations[row.space]).round(6).tolist()]
                                         for kind in ("data", "readout", "projected")}
            keys = [f"{space}{k}" for space in rotations for k in (1, 2, 3)]
            # (the quartiles of each next phrase on each axis, frame by frame over the last QUARTILE_WINDOW seconds of the
            # phrase, on all its occurrences: to_end the time before the end, q25, q50 and q75 by axis)
            step = paths.groupby("occurrence").time.diff().median()
            last = paths[(paths.time >= 0) & (paths.to_end >= -QUARTILE_WINDOW - step / 2)].assign(frame=lambda f: (f.to_end / step).round().astype(int))
            quartiles = {}
            for g in compared:
                if last[last.next == g].occurrence.nunique() >= MIN_MEAN:
                    by_frame = last[last.next == g].groupby("frame")[keys]
                    quartiles[g] = dict(to_end=(by_frame.size().index.to_numpy() * step).round(4).tolist(),
                                        **{f"q{round(100 * q)}": by_frame.quantile(q).round(3).to_dict("list") for q in (0.25, 0.5, 0.75)})
            data[version][phrase] = dict(readout=readout, **readouts, planes=planes,
                phrase=phrase, compared=compared, first_day=str(dates.min().date()), axes=axes["pc"].round(4).tolist(),
                **{f"axes_{space}": axes[space].round(4).tolist() for space in axes if space != "pc"},
                occurrences=records(compared_occurrences[["next", "duration", "syllables", "before", "day", "date", "variant"]]),
                # (the separability and the references, absent for the phrases run with --pca-only)
                separability=optional(f"phrase_{phrase}{tag}_separability"), baselines=optional(f"phrase_{phrase}{tag}_baselines"),
                pca=records(read(f"phrase_{phrase}{tag}_pca")),
                # (one frame in two, counted from the end, so that the last frame, where the readout predicts, is kept)
                paths=[dict(next=g, day=int(compared_occurrences.day[i]), date=compared_occurrences.date[i], predicted=str(compared_occurrences.predicted[i]),
                            **{c: paths[paths.occurrence == i].iloc[::-2].iloc[::-1][c].round(3).tolist() for c in keys + ["time"]})
                       for g in compared for i in drawn[g]],
                means={g: paths[(paths.next == g) & (paths.time >= 0) & (paths.to_end >= -1.2)].groupby("bin")[keys].mean()
                       .round(4).reset_index().to_dict("list") for g in compared if paths[paths.next == g].occurrence.nunique() >= MIN_MEAN},
                quartiles=quartiles)
    (ROOT / "visualisations" / "résultats" / page).write_text(Path(__file__).with_name("attracteurs_template.html").read_text()
                                                             .replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":"))))
    print(f"{page}: {len(points)} test points, {len(transitions)} transitions, {len(slow)} phrases, {len(data['focus'])} with their states")
