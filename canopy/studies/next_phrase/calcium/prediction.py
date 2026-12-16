"""
Prediction of the next phrase from the calcium signals of the HVC neurons of Cohen et al. 2020, for one of the three
imaged canaries (CANOPY_DATASET=cohen2020_1, 2 or 3; canopy.datasets.convert_cohen2020: the df/f of each ROI and the
annotations, no audio). The question is that of the next phrase from the audio, asked to the neurons: do they hold
something about the next phrase beyond the labels of the phrases already sung?

The ROIs are annotated day by day, so there is one model per day, on the days and the prediction points of
canopy.studies.next_phrase.calcium.task (the end of each phrase that the video covers; the target: the next phrase, or
END). This file reads the signals directly, without reservoir: study.py and evaluation.py run a reservoir on them.

The inputs of a point, read by a ridge readout on one-hot targets (the ridge chosen among RIDGES by a cross-validation
by recording on the train recordings):
  - "labels 1": the label of the phrase that ends (one-hot);
  - "labels 2": the same and the pair it forms with the phrase before (one-hot of the pairs seen in the train
    recordings);
  - "rois": for each ROI, its mean df/f over the phrase and over its last LAST seconds, standardized on the train
    recordings;
  - "rois + labels 1" and "rois + labels 2": both.
And one model of the labels that sees more data, since the labels are the same every day: "labels 2, all days", the
most frequent phrase after the pair (then after the phrase alone, then of all) in all the recordings of the bird but
the test ones.

Each day is evaluated by a cross-validation by recording (FOLDS folds, every point predicted once). The control of
"rois + labels 2": the same model with the inputs of the ROIs permuted between the points of the same pair of labels
(SHUFFLES times), which keeps what the ROIs say about the phrases already sung and removes what they say about the next
one; P: the share of the permutations that do as well as the ROIs, counting them.

Results, in outputs/next_phrase/calcium/performances/:
  - <dataset>_calcium_prediction_days.csv: one row per day and model (day, rois, recordings, points, model, accuracy);
  - <dataset>_calcium_prediction.csv: one row per model, over all the days: points, accuracy (of all the points), and
    for "rois + labels 2" shuffled_accuracy (mean of the permutations), shuffled_high (their highest) and p.
Usage: CANOPY_DATASET=cohen2020_1 python -m canopy.studies.next_phrase.calcium.prediction
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from canopy.settings import DATASET_NAME, outputs_dir
from canopy.studies.next_phrase.calcium.task import FOLDS, load_task_dataset, modelled_days, one_hot, readout

SHUFFLES = 50
SEED = 0

if __name__ == "__main__":
    points, traces, every = load_task_dataset()
    # (the inputs of the ROIs at each point: their mean df/f over the phrase, then over its last LAST seconds)
    signals = [np.concatenate([traces[row.recording][row.first:row.stop].mean(axis=0), traces[row.recording][row.late:row.stop].mean(axis=0)]) for row in points.itertuples()]

    rng = np.random.default_rng(SEED)
    models = ["labels 1", "labels 2", "labels 2, all days", "rois", "rois + labels 1", "rois + labels 2"]
    days, right, shuffled = [], {model: [] for model in models}, []
    for day in modelled_days(points, traces):
        of_day = points[points.day == day]
        rois = signals[of_day.index[0]].shape[0] // 2
        index, groups = of_day.index.to_numpy(), of_day.recording.to_numpy()
        x = np.array([signals[i] for i in index])
        classes = sorted(of_day.next.unique())
        y = one_hot(of_day.next, classes)
        predicted = {model: np.empty(len(of_day), dtype=object) for model in models}
        permuted = np.empty((SHUFFLES, len(of_day)), dtype=object)
        for train, test in GroupKFold(FOLDS).split(x, groups=groups):
            mean, std = x[train].mean(axis=0), x[train].std(axis=0) + 1e-12
            z = (x - mean) / std
            first = one_hot(of_day.label, sorted(of_day.label.iloc[train].unique()))
            second = np.hstack([first, one_hot(of_day.pair, sorted(of_day.pair.iloc[train].unique()))])
            inputs = {"labels 1": first, "labels 2": second, "rois": z, "rois + labels 1": np.hstack([z, first]), "rois + labels 2": np.hstack([z, second])}
            for model, a in inputs.items():
                predicted[model][test] = np.asarray(classes)[readout(a[train], y[train], a[test], groups[train]).argmax(axis=1)]
            # (the labels on all the days: the counts of all the recordings of the bird but the test ones)
            seen = every[~every.recording.isin(set(groups[test]))]
            most_frequent = lambda values: values.value_counts().index[0]
            after_pair, after_label, overall = seen.groupby("pair").next.agg(most_frequent), seen.groupby("label").next.agg(most_frequent), most_frequent(seen.next)
            predicted["labels 2, all days"][test] = [after_pair.get(pair, after_label.get(label, overall)) for pair, label in zip(of_day.pair.iloc[test], of_day.label.iloc[test])]
            # (the control: the inputs of the ROIs permuted between the points of the same pair of labels, train and test)
            for s in range(SHUFFLES):
                order = np.arange(len(of_day))
                for same in of_day.groupby("pair").indices.values():
                    order[same] = rng.permutation(same)
                a = np.hstack([z[order], second])
                permuted[s, test] = np.asarray(classes)[readout(a[train], y[train], a[test], groups[train]).argmax(axis=1)]
        truth = of_day.next.to_numpy()
        for model in models:
            right[model].append(predicted[model] == truth)
            days.append(dict(day=day, rois=rois, recordings=of_day.recording.nunique(), points=len(of_day), model=model, accuracy=(predicted[model] == truth).mean()))
        shuffled.append(permuted == truth[None, :])
        print(f"{day}: {rois} ROIs, {len(of_day)} points | " + ", ".join(f"{model} {100 * (predicted[model] == truth).mean():.1f}" for model in models), flush=True)

    days = pd.DataFrame(days)
    null = np.hstack(shuffled).mean(axis=1)  # (the accuracy of each permutation over all the days)
    summary = pd.DataFrame([dict(model=model, days=days.day.nunique(), points=len(np.concatenate(right[model])), accuracy=np.concatenate(right[model]).mean()) for model in models])
    observed = summary.set_index("model").accuracy["rois + labels 2"]
    summary.loc[summary.model == "rois + labels 2", ["shuffled_accuracy", "shuffled_high", "p"]] = null.mean(), null.max(), (1 + (null >= observed).sum()) / (1 + SHUFFLES)
    target = outputs_dir("next_phrase_calcium", "performances")
    target.mkdir(parents=True, exist_ok=True)
    days.to_csv(target / f"{DATASET_NAME}_calcium_prediction_days.csv", index=False)
    summary.to_csv(target / f"{DATASET_NAME}_calcium_prediction.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print("Saved to", target)
