"""
The treatments of the drift between the days of recording of marron1 (a low noise added from May 23 to 28, a song at a
lower level from May 24 to 31), compared on the same measures: what does each one leave of the day in the states of a
reservoir, what does it cost to the prediction of the next phrase, and how much does this prediction lose when the test
songs are quieter than those of the training?

Every treatment is measured with the same reservoir, that of the best trial of the study of MODEL and SIZE on the MFCC
as recorded (CANOPY_WITH_CALLS and CANOPY_LEAKY_RESERVOIRS as for the studies): no treatment has a reservoir optimized
for it, so the gaps of accuracy do not rank the treatments.

Treatments (TREATMENTS and treated_spectra; their MFCC: the dB of the mel bands, no floor of the dB below the maximum of
the song, 13 coefficients, MinMax-scaled on the train songs; whatever a treatment estimates comes from the train songs):
  - those of canopy.datasets.load.load_dataset (REPOSITORY, their arguments there): raw (500-8000 Hz), denoised, floor (the
    fixed floor of each mel band, canopy.preprocessing.denoising.mel_band_floor), floor_band_gain (below);
  - gain_floor: the recordings divided by the single gain of their day (canopy.preprocessing.denoising.day_gains), then the floor of the
    recordings divided so;
  - highpass: the band of the MFCC from 1300 Hz, above the low noise;
  - background: the dB of each mel band minus the median of the band over the background frames of the recording
    (outside its annotated segments, BACKGROUND_MARGIN frames away; MIN_BACKGROUND frames at least, the recording left
    as it is otherwise), plus the median of these medians over the train recordings;
  - band_gain_floor: the dB of each mel band minus the gain of the day of the recording in this band
    (canopy.preprocessing.denoising.day_band_gains), then the fixed floor of the recordings so corrected; floor_band_gain: the other
    order, the fixed floor of the recordings as they are, then the gain of the day in each band on the cells above the
    floor only (the song: the background, the same every day, stays at the floor); floor_gain: this order with the
    single gain of the day (canopy.preprocessing.denoising.day_gains) in place of the gain by band.

Measures:
  - accuracy of the next phrase on the test songs, SEEDS seeds (the same reservoirs for all the treatments), the ridge
    readout of the final evaluation trained again on the treated train songs; also on the test songs of the days of the
    low noise (NOISY_DAYS) and on the others. The gap to raw, summed over the seeds, with the interval that holds
    INTERVAL % of BOOTSTRAPS draws of the test songs with replacement (the same songs for both: the seeds only change
    the reservoir, the test songs are the larger source of error);
  - sensitivity to the level, seed 0: the test recordings divided by ATTENUATIONS dB before the treatment, whose
    estimates stay those of the train recordings as they are (a level that the training has not seen: a bird further
    from the microphone); the accuracy lost, with the same interval;
  - the day left in the states, seed 0, all the songs: for each phrase type with MIN_OCCURRENCES occurrences at least,
    the mean state of each occurrence over the frames of the phrase, on the first COMPONENTS principal components of
    the states of all the frames of the phrase. For each contrast of CONTRASTS, two periods of recording that share no
    day (noise: the low noise alone, both periods at the low level; level: the low level alone, neither period with the
    low noise; control_...: two periods of June, where neither changes: what two periods without known defect give),
    with MIN_OCCURRENCES occurrences and MIN_DAYS days in each period: the period decoded from these means (balanced
    accuracy of a logistic regression, each day left out in turn: a day never seen), and the two k-means groups of the
    first CLUSTER_COMPONENTS against the period (adjusted Rand index).

Results, in outputs/next_phrase/audio/analysis/ (the rows of the treatments run replace those of the files, the others stay):
  - day_drift_methods_songs.csv: one row per treatment, seed, attenuation (dB; 0: the test songs as they are, all the
    seeds; ATTENUATIONS: seed 0) and test song (points: its prediction points; right: those predicted right);
  - day_drift_methods_phrases.csv: one row per treatment, phrase and contrast (decoded, rand);
  - day_drift_methods.csv: one row per treatment, from the two files above (accuracy: mean and standard deviation over
    the seeds; seeds_above_raw; gap_raw, gap_raw_low, gap_raw_high; accuracy_noisy_days, accuracy_other_days;
    loss_<dB>, loss_<dB>_low, loss_<dB>_high for each attenuation; for each contrast, the median over the phrases of
    decoded and rand, the number of phrases whose rand is above SEPARATED and the number of phrases).
Usage (about three minutes per treatment; without argument, all of them; check: no measure, the MFCC of the treatments of
REPOSITORY against those of canopy.datasets.load.load_dataset):
    CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.day_drift_methods [treatments separated by commas | check]
"""
import sys
import warnings

import librosa
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from canopy.common import pretrain_phrases
from canopy.preprocessing.denoising import (BACKGROUND_MARGIN, BAND_FLOOR_FRAMES_PERCENTILE, BAND_FLOOR_PERCENTILES,
                                          BAND_FLOOR_SPLIT, DENOISE_LOW_BAND, DENOISE_OVER, DENOISE_WINDOW, MIN_BACKGROUND,
                                          day_band_gains, day_gains, denoised, noise_profile)
from canopy.datasets.load import annotations_of_songs, load_songs
from canopy.preprocessing.preprocessing import SONGS_SAMPLING_RATE, canary_mfcc_config, recording_day, scaled
from canopy.models.reservoirs import build, state_chunks
from canopy.settings import PREFIXES, outputs_dir, study_name
from canopy.studies.common import best_trial
from canopy.studies.next_phrase.audio.task import fit_readout, load_task_dataset, point_states

MODEL, SIZE, SEEDS = "random_ei", 500, 10
# (the treatments: the band of their MFCC (Hz, BAND without it) and their steps, in the order of treated_spectra)
BAND = (500, 8000)
TREATMENTS = dict(raw={}, denoised=dict(denoise=True), floor=dict(floor=True), gain_floor=dict(gain="day", floor=True), floor_gain=dict(gain="day", floor="first"),
                  highpass=dict(band=(1300, 8000)), background=dict(background=True), band_gain_floor=dict(gain="band", floor=True),
                  floor_band_gain=dict(gain="band", floor="first"))
# (the treatments that canopy.datasets.load.load_dataset computes too, with its arguments)
REPOSITORY = dict(raw={}, denoised=dict(denoise=True), floor=dict(band_floor=True), floor_band_gain=dict(band_floor=True, day_gain=True))
NOISY_DAYS = ("2016-05-23", "2016-05-28")  # (first and last day of the low noise)
ATTENUATIONS, BOOTSTRAPS, INTERVAL = (3, 5, 10), 2000, 95  # (dB taken from the test recordings; draws of the test songs; % of them in an interval)
# (contrasts: first and last day of each of their two periods)
CONTRASTS = dict(noise=(("2016-05-24", "2016-05-28"), ("2016-05-29", "2016-05-31")), level=(("2016-05-29", "2016-05-31"), ("2016-06-06", "2016-06-16")),
                 control_ends=(("2016-06-06", "2016-06-08"), ("2016-06-14", "2016-06-16")), control_halves=(("2016-06-06", "2016-06-10"), ("2016-06-11", "2016-06-16")))
MIN_OCCURRENCES, MIN_DAYS, COMPONENTS, CLUSTER_COMPONENTS, SEPARATED = 20, 2, 6, 3, 0.3


def treated_spectra(steps, audios, train_songs, annotations, attenuated=(), attenuations=()):
    """({recording: (mel bands, frames) what the treatment steps (an entry of TREATMENTS) gives to the DCT of the MFCC}, the
    configuration of these MFCC) for the recordings audios {wave: audio at SONGS_SAMPLING_RATE} of marron1; whatever the
    treatment estimates comes from the recordings train_songs. Each recording of attenuated is given once more for each
    of attenuations (dB), under the key (wave, dB): its sound divided by this level, the estimates of the treatment
    unchanged (those of train_songs as they are)."""
    config = dict(canary_mfcc_config(SONGS_SAMPLING_RATE), top_db=None)
    config["fmin"], config["fmax"] = steps.get("band", BAND)
    hop = config["hop_length"] / SONGS_SAMPLING_RATE
    wave_of = lambda key: key if isinstance(key, str) else key[0]
    # (the annotated segments of each recording, SIL and TRASH are not segments: as canopy.preprocessing.denoising.mel_band_floor)
    segments = {wave: rows[["start", "end"]].to_numpy() for wave, rows in annotations[annotations.wave.isin(set(audios)) & ~annotations.syll.isin(["SIL", "TRASH"])].groupby("wave")}
    if steps.get("denoise"):  # (as canopy.datasets.load.load_dataset with denoise=True)
        n_fft = int(2 ** round(np.log2(SONGS_SAMPLING_RATE * DENOISE_WINDOW)))

        def clean(wave, audio):
            profile = noise_profile(audio, SONGS_SAMPLING_RATE, segments.get(wave, np.empty((0, 2))), n_fft, median=True)
            return audio if profile is None else denoised(audio, profile, n_fft, over=DENOISE_OVER, min_frequency=config["fmin"], rate=SONGS_SAMPLING_RATE,
                                                          transient_bands=(DENOISE_LOW_BAND, (config["fmin"], config["fmax"])))

        audios = dict(zip(audios, Parallel(n_jobs=-1)(delayed(clean)(wave, audio) for wave, audio in audios.items())))
    if steps.get("gain") == "day":
        gains, _ = day_gains({wave: audios[wave] for wave in train_songs}, config, annotations_of_songs())
        if steps.get("floor") != "first":  # (the whole recording divided by it)
            audios = {wave: (audio / 10 ** (gains[recording_day(wave)] / 20)).astype(audio.dtype) for wave, audio in audios.items()}

    def mel_db(audio):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="n_fft=.* is too large for input signal")
            return librosa.power_to_db(librosa.feature.melspectrogram(y=audio, sr=SONGS_SAMPLING_RATE, **{key: config[key] for key in ("win_length", "hop_length", "n_fft", "fmin", "fmax")}),
                                       top_db=None)

    spectra = dict(zip(audios, Parallel(n_jobs=-1)(delayed(mel_db)(audio) for audio in audios.values())))
    spectra.update({(wave, level): spectra[wave] - np.float32(level) for wave in attenuated for level in attenuations})
    # (the background frames of each recording: outside its segments, BACKGROUND_MARGIN frames away; None with too few of them)
    outside_of = {}
    for wave in audios:
        outside = np.ones(spectra[wave].shape[1], bool)
        for start, end in segments.get(wave, ()):
            outside[max(int(np.floor(start / hop)) - BACKGROUND_MARGIN, 0):int(np.ceil(end / hop)) + BACKGROUND_MARGIN + 1] = False
        outside_of[wave] = outside if outside.sum() >= MIN_BACKGROUND else None
    if steps.get("gain") == "band":
        gains = day_band_gains({wave: audios[wave] for wave in train_songs}, config, annotations_of_songs())
        if steps.get("floor") != "first":
            spectra = {key: (spectrum - gains.loc[recording_day(wave_of(key))].to_numpy()[:, None]).astype(spectrum.dtype) for key, spectrum in spectra.items()}
    if steps.get("background"):
        noises = {key: np.median(spectrum[:, outside_of[wave_of(key)]], axis=1) for key, spectrum in spectra.items() if outside_of[wave_of(key)] is not None}
        reference = np.median([noises[wave] for wave in train_songs if wave in noises], axis=0)
        spectra = {key: (spectrum - (noises[key] - reference)[:, None]).astype(spectrum.dtype) if key in noises else spectrum for key, spectrum in spectra.items()}
    if steps.get("floor"):  # (the rule of canopy.preprocessing.denoising.mel_band_floor, on the spectra of the train recordings so treated)
        levels = [np.percentile(spectra[wave][:, outside_of[wave]], BAND_FLOOR_FRAMES_PERCENTILE, axis=1) for wave in train_songs if outside_of[wave] is not None]
        centres = librosa.mel_frequencies(n_mels=len(levels[0]) + 2, fmin=config["fmin"], fmax=config["fmax"])[1:-1]
        floor = np.where(centres < BAND_FLOOR_SPLIT, *(np.percentile(levels, q, axis=0) for q in BAND_FLOOR_PERCENTILES)).astype(np.float32)
        if steps["floor"] == "first":  # (the gain of the day, single or by band, on the cells above the floor only: the background, the same every day, is not moved)
            spectra = {key: np.where(spectrum > floor[:, None], spectrum - np.asarray(gains.loc[recording_day(wave_of(key))]).reshape(-1, 1), floor[:, None]).astype(spectrum.dtype)
                       for key, spectrum in spectra.items()}
        spectra = {key: np.maximum(spectrum, floor[:, None]) for key, spectrum in spectra.items()}
    return spectra, config


if __name__ == "__main__":
    requested = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "check" else list(REPOSITORY if sys.argv[1:] == ["check"] else TREATMENTS)
    unknown = sorted(set(requested) - set(TREATMENTS))
    if unknown:
        raise SystemExit(f"unknown treatments {unknown}: {', '.join(TREATMENTS)}")
    trial = best_trial("next_phrase", study_name("next_phrase", MODEL, SIZE))
    ridge = float(pd.read_csv(outputs_dir("next_phrase", "performances") / f"{PREFIXES['next_phrase']}hpo.csv").query("condition == @MODEL and network_size == @SIZE").ridge.iloc[0])
    annotations = annotations_of_songs()
    song_rows, phrase_rows = [], []
    for method in requested:
        # ---- the songs with the MFCC of the treatment, and the test songs attenuated under the keys (wave, dB)
        songs, train_songs, test_songs, frame, classes = load_task_dataset()  # (the prediction points; its MFCC replaced below)
        recorded = load_songs()[0]
        spectra, config = treated_spectra(TREATMENTS[method], {wave: recorded[wave]["audio"] for wave in songs}, train_songs, annotations, test_songs, ATTENUATIONS)
        songs = scaled({key: dict(songs[key if isinstance(key, str) else key[0]],
                                  mfcc=librosa.feature.mfcc(S=spectrum, sr=config["sr"], n_mfcc=config["n_mfcc"], lifter=config["lifter"]).T) for key, spectrum in spectra.items()}, train_songs)
        for song in songs.values():
            song["mfcc"] = np.ascontiguousarray(song["mfcc"])
        del recorded, spectra
        if sys.argv[1:] == ["check"]:  # (against the MFCC of canopy.datasets.load.load_dataset for the same treatment)
            reference = load_task_dataset(**REPOSITORY[method])[0]
            gaps = [np.abs(songs[wave]["mfcc"] - reference[wave]["mfcc"]).max() for wave in reference]
            print(f"{method}: {len(gaps)} recordings, MFCC scaled to (0, 1): largest gap with those of load_dataset {max(gaps):.2e}", flush=True)
            continue

        # ---- the accuracy of the next phrase of each seed; for the seed 0, the test songs attenuated and the states during each phrase type
        waves = train_songs + test_songs
        attenuated = [(w, level) for level in ATTENUATIONS for w in test_songs]
        for seed in range(SEEDS):
            np.random.seed(seed)
            reservoirs = build(MODEL, trial.params, SIZE, pretrain_phrases(songs, train_songs, frame))
            states_of = point_states(reservoirs, songs, waves + (attenuated if seed == 0 else []))
            readout = fit_readout({w: x for w, x in states_of.items() if isinstance(w, str)}, songs, train_songs, classes, ridge)
            rights = {key: classes[np.asarray(readout.run(states_of[key])).argmax(axis=1)] == songs[key]["next"] for key in test_songs + (attenuated if seed == 0 else [])}
            song_rows += [dict(method=method, seed=seed, attenuation=0 if isinstance(key, str) else key[1], wave=key if isinstance(key, str) else key[0],
                               points=len(right), right=int(right.sum())) for key, right in rights.items()]
            print(f"{method}, seed {seed}: {np.concatenate([rights[w] for w in test_songs]).mean():.4f}" + "".join(
                f", -{level} dB {np.concatenate([rights[w, level] for w in test_songs]).mean():.4f}" for level in ATTENUATIONS if seed == 0), flush=True)
            if seed:
                continue
            # (by phrase type: number, sum and scatter of the states of the frames of its occurrences, and (song, mean state) of each one)
            sums, occurrences = {}, {}
            for part, part_states in state_chunks(reservoirs, songs, waves):
                for x, w in zip(part_states, part):
                    s = songs[w]
                    for k in range(1, len(s["points"])):
                        phrase, start, end = str(s["next"][k - 1]), int(s["starts"][k]), int(s["points"][k])
                        if not 0 <= start <= end:
                            continue
                        during = np.asarray(x[start:end + 1], dtype=np.float64)
                        count, total, squares = sums.get(phrase, (0, 0.0, 0.0))
                        sums[phrase] = (count + len(during), total + during.sum(axis=0), squares + during.T @ during)
                        occurrences.setdefault(phrase, []).append((w, during.mean(axis=0)))
            for phrase in sorted(sums):
                if len(occurrences[phrase]) < MIN_OCCURRENCES:
                    continue
                count, total, squares = sums[phrase]
                centre = total / count
                axes = np.linalg.eigh(squares / count - np.outer(centre, centre))[1][:, ::-1][:, :COMPONENTS]
                days = np.array([recording_day(w) for w, _ in occurrences[phrase]])
                means = (np.array([mean for _, mean in occurrences[phrase]]) - centre) @ axes
                for contrast, periods in CONTRASTS.items():
                    side = np.select([(first <= days) & (days <= last) for first, last in periods], [0, 1], default=-1)
                    if min((side == 0).sum(), (side == 1).sum()) < MIN_OCCURRENCES or min(len(set(days[side == k])) for k in (0, 1)) < MIN_DAYS:
                        continue
                    compared = side >= 0
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        guess = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
                                                  means[compared], side[compared], groups=days[compared], cv=LeaveOneGroupOut())
                    clusters = KMeans(2, n_init=10, random_state=0).fit_predict(means[compared][:, :CLUSTER_COMPONENTS])
                    phrase_rows.append(dict(method=method, phrase=phrase, contrast=contrast, decoded=np.mean([np.mean(guess[side[compared] == k] == k) for k in (0, 1)]),
                                            rand=adjusted_rand_score(side[compared], clusters)))
    if sys.argv[1:] == ["check"]:
        raise SystemExit

    # ---- the files: the rows of the treatments run replace those of the files, then one row per treatment from both
    folder = outputs_dir("next_phrase", "analysis")
    folder.mkdir(parents=True, exist_ok=True)
    order = list(TREATMENTS)
    tables = {}
    for name, rows in (("songs", song_rows), ("phrases", phrase_rows)):
        table, path = pd.DataFrame(rows), folder / f"day_drift_methods_{name}.csv"
        if path.exists() and set(table.columns) <= set(pd.read_csv(path, nrows=0).columns):  # (a file of an earlier version of the measures is replaced)
            table = pd.concat([pd.read_csv(path).query("method not in @table.method.unique()"), table], ignore_index=True)
        tables[name] = table.sort_values("method", key=lambda column: column.map(order.index), kind="stable").reset_index(drop=True)
        tables[name].round(5).to_csv(path, index=False)
    by_song = tables["songs"].assign(noisy=lambda t: t.wave.map(lambda w: NOISY_DAYS[0] <= recording_day(w) <= NOISY_DAYS[1]))
    plain = by_song[by_song.attenuation == 0]
    accuracy = lambda rows: rows.right.sum() / rows.points.sum()
    by_seed = plain.groupby(["method", "seed"]).apply(accuracy).unstack("method")
    draws = np.random.default_rng(0).integers(0, plain.wave.nunique(), (BOOTSTRAPS, plain.wave.nunique()))  # (of the test songs, the same for every gap)

    def gap(rows, reference):
        """(gap of accuracy, low and high ends of its interval) between two sets of rows of the same test songs: the points
        predicted right summed over their seeds, the songs drawn with replacement."""
        counts = pd.concat([rows.groupby("wave")[["right", "points"]].sum(), reference.groupby("wave")[["right", "points"]].sum()], axis=1, keys=["a", "b"]).to_numpy()
        drawn = counts[draws].sum(axis=1)
        of_draws = drawn[:, 0] / drawn[:, 1] - drawn[:, 2] / drawn[:, 3]
        return [counts[:, 0].sum() / counts[:, 1].sum() - counts[:, 2].sum() / counts[:, 3].sum(), *np.percentile(of_draws, [(100 - INTERVAL) / 2, (100 + INTERVAL) / 2])]

    summary = []
    for method, of_method in by_song.groupby("method", sort=False):
        own = of_method[of_method.attenuation == 0]
        row = dict(method=method, accuracy=by_seed[method].mean(), accuracy_std=by_seed[method].std(), seeds=own.seed.nunique())
        if "raw" in by_seed:
            row["seeds_above_raw"] = int((by_seed[method] > by_seed["raw"]).sum())
            row["gap_raw"], row["gap_raw_low"], row["gap_raw_high"] = gap(own[own.seed.isin(plain[plain.method == "raw"].seed.unique())], plain[(plain.method == "raw") & plain.seed.isin(own.seed.unique())])
        row["accuracy_noisy_days"], row["accuracy_other_days"] = accuracy(own[own.noisy]), accuracy(own[~own.noisy])
        for level in ATTENUATIONS:
            row[f"loss_{level}"], row[f"loss_{level}_low"], row[f"loss_{level}_high"] = gap(of_method[of_method.attenuation == level], own[own.seed == 0])
        for contrast in CONTRASTS:
            of_phrases = tables["phrases"].query("method == @method and contrast == @contrast")
            row.update({f"decoded_{contrast}": of_phrases.decoded.median(), f"rand_{contrast}": of_phrases["rand"].median(),
                        f"separated_{contrast}": int((of_phrases["rand"] > SEPARATED).sum()), f"phrases_{contrast}": len(of_phrases)})
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.round(5).to_csv(folder / "day_drift_methods.csv", index=False)
    print(summary.round(3).T.to_string())
