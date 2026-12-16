"""
Writes visualisations/résultats/clusters_des_canaris.html: one UMAP in 3D of the phrases of the ten canaries together
(marron1 with its calls, llb3, llb11, llb16, markowitz1 to 6), with a filter on the canaries shown, from their MFCC as
they are or from the MFCC of their denoised recordings.

Phrases: the annotated segments, silences (SIL) and noises (TRASH) ignored, the consecutive segments of the same label
merged (canopy.preprocessing.preprocessing.song_phrases). JOINT_POINTS phrases of each canary, drawn at random, are reduced together
by one UMAP in 3D (15 neighbors, min_dist 0.1).

Description of a phrase: its rhythm, without the mean of its MFCC. The trajectory x(t) of its 13 MFCC (those of
canopy.datasets.load without floor of the dB, with a quarter of their usual time between two frames) is nearly
periodic, a syllable repeated. Its cadence f0 is the inverse of its period: the smallest lag, of at least MIN_PERIOD s
and at most half of the phrase, where the autocorrelation of the trajectory (all the MFCC together, centered) has a
local maximum of at least RELATIVE_PEAK times its highest one, if this maximum reaches PERIODIC; a phrase without such
a period counts as one period. The description holds the moduli |c_k| of its Fourier coefficients at the HARMONICS
first harmonics of the cadence, c_k = mean over t of (x(t) - mean of x) exp(-2 i pi k f0 t), over a whole number of
periods: they depend neither on where the phrase starts in the syllable nor on the mean of the MFCC. Each is
multiplied by sqrt(2) (the RMS amplitude of the harmonic) and divided, for each MFCC, by the standard deviation of the
mean of this MFCC over the phrases drawn of the canary (the level and the microphone of its recordings set aside). The
last value is the logarithm of the cadence, standardized over the phrases drawn of the canary. Checks (2026-12): on
the phrases of at least 3 annotated syllables, the period is within 15 % of the annotated one for 99.5 % (llb3), 99.7 %
(llb11) and 96.3 % (llb16) of the periodic phrases; among the 15 nearest neighbors of a phrase of its canary, 97.0 %
are of its class with this description, 93.5 % with the mean of the 13 MFCC that the page used before.

Denoised MFCC (the page "Débruitage des canaris"): the same description from each recording after the removal of its
background noise (canopy.preprocessing.denoising.denoised, OVER times the noise subtracted, nothing kept below the lowest frequency
of the MFCC, the short noises over all the frequencies detected between LOW_BAND[0] and LOW_BAND[1] Hz and subtracted).
The noise of a recording: the median
power of each frequency over its frames outside the phrases, divided by ln 2 (noise_profile). A recording without
enough such frames (the phrases cover it): the QUANTILE of the power of each frequency over all its frames, divided by
-ln(1 - QUANTILE) (the mean power of a steady noise seen in at least this share of the frames), then by the median, in
the recordings of its canary with both estimates, of the ratio of this estimate to the first one (the song raises it).
The same phrases are reduced by a second UMAP, turned (orthogonal Procrustes) to lie as close as possible to the first.
For each canary and each version, in the space of the descriptions of the JOINT_POINTS phrases of all the
canaries: the share of the NEIGHBORS nearest neighbors of a phrase that are of its class among those of its canary, and
the share that are of its canary.

The page: the choice of the MFCC, the points colored by family of the page "Classes de phrases des canaris" (classes_des_canaris/groupes.json:
the classes that sound alike from one canary to another) or by canary, and the choice of the canaries shown (the UMAP
stays the one of the ten canaries). A click on a point reads the recording of its song in canopy/datasets/data (not
tracked), plays the phrase and draws its spectrogram: the page must then be served from the root of canopy
(python -m http.server); opened as a file, it plays the phrase without its spectrogram.

Written in visualisations/résultats/clusters_des_canaris/ (not tracked): embeddings.pkl, the phrases of each canary, the
descriptions of those drawn and the UMAP, read instead of being computed unless "rebuild" is given (computed: a few minutes, all the recordings are
read and denoised), and denoised/<canary>/<point>.ogg, the phrase of each point of the UMAP cut from its denoised
recording (with LISTEN_CONTEXT seconds around it, LISTEN_MAX seconds of the phrase at most), written when the
embeddings are computed: the page plays it instead of the recording when the denoised MFCC are chosen. The recordings
and the caches of the MFCC must be in canopy/datasets/data.

Run from the root of canopy: PYTHONPATH=$PWD python visualisations/outils/make_clusters_canaris.py [rebuild]
"""
import colorsys
import json
import os
import pickle
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import umap
from joblib import Parallel, delayed
from scipy.linalg import orthogonal_procrustes
from sklearn.neighbors import NearestNeighbors

from canopy.datasets.load import DATASETS, annotations_of, load_dataset, recordings_of
from canopy.preprocessing.preprocessing import song_phrases, songs_mfcc
from canopy.preprocessing.denoising import denoised, noise_profile

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "clusters_des_canaris.html"
CACHE = PAGE.with_suffix("") / "embeddings.pkl"  # (visualisations/résultats/clusters_des_canaris/embeddings.pkl)
CLIPS = PAGE.with_suffix("") / "denoised"  # (the denoised phrase of each point: <canary>/<point>.ogg)
LISTEN_CONTEXT, LISTEN_MAX = 0.3, 6.0  # s played by the page before and after a phrase, and of the phrase at most
GROUPS = ROOT / "visualisations" / "résultats" / "classes_des_canaris" / "groupes.json"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
IGNORED = ("SIL", "TRASH")
JOINT_POINTS, SEED = 2000, 0
WINDOW, OVER, QUANTILE = 0.023, 2.0, 0.1  # (denoising: window in s, noise subtracted in mean powers, quantile of the power)
LOW_BAND = (150, 500)  # (denoising, Hz below the song: the band where the short noises over all the frequencies are detected)
NEIGHBORS = 15
HARMONICS = 4  # harmonics of the cadence in the description of a phrase
MIN_PERIOD, RELATIVE_PEAK, PERIODIC = 0.02, 0.7, 0.3  # (period of a phrase: s at least, share of the highest peak of the autocorrelation, autocorrelation at least)
VERSIONS = {"features": "umap3", "denoised": "umap3_denoised"}  # (descriptions of the phrases drawn of a canary: their UMAP)
# hue of each family, in the order of groupes.json: neighboring hues for the families of the same kind (blue: flat
# notes, 1 to 3; green: rising, 4 to 7; red to orange: falling and fast trills, 8 to 11; violet: modulated trills, 12
# and 13; pink: trills with harmonics, 14 and 15), a hue apart for the last one (those of make_transitions_canaris.py)
HUES = [195, 212, 230, 88, 108, 128, 150, 352, 6, 20, 34, 258, 275, 305, 325, 55]


def recording_phrases(path, phrases, config, profile=None, clips=(), spans=()):
    """For the recording at path: ({version: [(mean of the MFCC (13), moduli of the Fourier coefficients (HARMONICS, 13),
    cadence (Hz)) of each phrase of spans [(start, end)]]}, as recorded ("features") and denoised with its noise profile
    ("denoised"), None without profile; the estimate of this profile from the QUANTILE of the power of each frequency
    over all the frames; the profile). profile: the one to use, instead of that of the frames outside the phrases
    [(start, end, label)]. clips [(path, start, end)]: the extracts (s) of the denoised recording written (Ogg Vorbis,
    at the level of the recording). See the docstring of the module for the description of a phrase."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != config["sr"]:
        raise ValueError(f"{path.name}: {rate} Hz, not the {config['sr']} Hz of the MFCC of its dataset")
    audio, n_fft = audio.mean(axis=1), int(2 ** round(np.log2(rate * WINDOW)))
    estimate = np.quantile(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2, QUANTILE, axis=1) / -np.log(1 - QUANTILE)
    profile = noise_profile(audio, rate, phrases, n_fft, median=True) if profile is None else profile
    if profile is None:
        return None, estimate, None
    if not spans:  # (no phrase drawn in this recording: only its noise, for the recordings of its canary without one)
        return {}, estimate, profile
    clean = denoised(audio, profile, n_fft, over=OVER, min_frequency=config["fmin"], rate=rate, transient_bands=(LOW_BAND, (config["fmin"], config["fmax"])))
    for clip, start, end in clips:
        sf.write(clip, np.clip(clean[int(start * rate):int(end * rate)], -1, 1), rate, format="OGG", subtype="VORBIS")
    fine = dict(config, hop_length=round(config["hop_length"] / 4))
    frame, pad, orders = fine["hop_length"] / rate, fine["n_fft"] // 2, np.arange(1, HARMONICS + 1)
    described = {version: [] for version in VERSIONS}
    for version, signal in (("features", audio), ("denoised", clean)):
        for start, end in spans:
            # the trajectory of the phrase: the MFCC of the frames whose center is in it (of the frame nearest to its
            # middle for a phrase shorter than the time between two frames)
            first = max(0, int(start * rate) - pad)
            x = songs_mfcc([signal[first:int(end * rate) + pad]], fine, nb_jobs=1)[0].astype(float)
            times = (first + np.arange(len(x)) * fine["hop_length"]) / rate
            inside = (times >= start) & (times < end)
            x = x[inside] if inside.any() else x[[np.argmin(np.abs(times - (start + end) / 2))]]
            # its period: from the autocorrelation of the trajectory (each lag over its own number of frames), or the phrase
            T, low = len(x), int(np.ceil(MIN_PERIOD / frame))
            period = T * frame
            if T // 2 > low + 1:
                r = np.fft.irfft(np.abs(np.fft.rfft(x - x.mean(axis=0), n=2 * T, axis=0)) ** 2, axis=0)[:T].sum(axis=1)
                r = r / (T - np.arange(T)) / max(r[0] / T, 1e-20)
                lags = np.arange(low, T // 2)
                peaks = lags[(r[lags] > r[lags - 1]) & (r[lags] >= r[lags + 1])]
                if len(peaks) and r[peaks].max() > 0:
                    lag = peaks[r[peaks] >= RELATIVE_PEAK * r[peaks].max()][0]
                    if r[lag] >= PERIODIC:  # (the place of the peak between the lags: the top of the parabola through its three values)
                        curve = r[lag - 1] - 2 * r[lag] + r[lag + 1]
                        period = (lag + (0.5 * (r[lag - 1] - r[lag + 1]) / curve if curve != 0 else 0.0)) * frame
            # the moduli of its Fourier coefficients at the harmonics of the cadence, over a whole number of periods (0
            # for the harmonics above half of the rate of the frames)
            length = min(T, max(1, int(round(int(T * frame / period + 1e-9) * period / frame))))
            moduli = np.abs(np.exp(-2j * np.pi * np.outer(orders / period, np.arange(length) * frame)) @ (x[:length] - x[:length].mean(axis=0))) / length
            moduli[orders / period >= 0.5 / frame] = 0
            described[version].append((x.mean(axis=0), moduli, 1 / period))
    return described, estimate, profile


# the phrases of each canary: {canary: dict(info (song, phrase index, start, end), labels, paths, features (the
# descriptions of its phrases drawn), denoised (those from the denoised recordings), estimated (number of recordings
# denoised with the profile estimated from all their frames))}, and "joint", the phrases drawn in all the canaries
# (canary and index of each one among the phrases of its canary), the UMAP of their descriptions (umap3) and that of
# their denoised descriptions (umap3_denoised), from the cache or computed
if CACHE.exists() and "rebuild" not in sys.argv[1:]:
    embeddings = pickle.loads(CACHE.read_bytes())
else:
    embeddings, picks, chosen, points = {}, np.random.default_rng(SEED), [], 0
    for canary in CANARIES:
        wav_paths = recordings_of(canary)
        by_song, config = dict(tuple(annotations_of(canary).groupby("wave"))), dict(DATASETS[canary].mfcc, deltas=False)
        waves = sorted(load_dataset(top_db=None, dataset=canary, all_recordings=True)[0])  # (its annotated recordings)
        phrases = {wave: song_phrases(by_song[wave], wave, IGNORED, True) if wave in by_song else [] for wave in waves}
        info = [(wave, index, float(start), float(end)) for wave in waves for index, (start, end, _) in enumerate(phrases[wave])]
        labels = [str(label) for wave in waves for _, _, label in phrases[wave]]
        # the phrases drawn for the UMAP (spans: those of each recording), and in each recording the extracts to write:
        # the phrase of each point (its number in the UMAP of all the canaries), as the page plays it (times rounded as
        # in the page)
        chosen.append(np.sort(picks.choice(len(info), min(JOINT_POINTS, len(info)), replace=False)))
        (CLIPS / canary).mkdir(parents=True, exist_ok=True)
        clips, spans = {wave: [] for wave in waves}, {wave: [] for wave in waves}
        for point, (wave, _, start, end) in enumerate((info[k] for k in chosen[-1]), start=points):
            clips[wave].append((CLIPS / canary / f"{point}.ogg", max(0, round(start, 2) - LISTEN_CONTEXT), min(round(end, 2), round(start, 2) + LISTEN_MAX) + LISTEN_CONTEXT))
            spans[wave].append((start, end))
        points += len(chosen[-1])
        # each recording denoised and its phrases drawn described; those without frames outside the phrases, in a second
        # pass, with the estimate of their profile corrected by its median ratio to the profile in the other recordings
        # of the canary
        results = dict(zip(waves, Parallel(n_jobs=-1)(delayed(recording_phrases)(wav_paths[wave], phrases[wave], config, clips=clips[wave], spans=spans[wave]) for wave in waves)))
        without = [wave for wave in waves if results[wave][0] is None]
        if without:
            ratios = np.array([estimate / profile for _, estimate, profile in results.values() if profile is not None and profile.min() > 0])
            ratio = np.median(ratios, axis=0)
            results.update(zip(without, Parallel(n_jobs=-1)(delayed(recording_phrases)(wav_paths[wave], phrases[wave], config, results[wave][1] / ratio, clips[wave], spans[wave]) for wave in without)))
        embeddings[canary] = dict(info=info, labels=np.array(labels), paths={w: str(p) for w, p in wav_paths.items()}, estimated=len(without))
        for version in VERSIONS:
            # (the phrases drawn, in their order: the recordings in the order of waves, their phrases in the order of spans)
            means, moduli, cadences = (np.array(part) for part in zip(*(phrase for wave in waves for phrase in results[wave][0].get(version, []))))
            assert len(means) == len(chosen[-1]), canary
            log_cadences = np.log(cadences)
            embeddings[canary][version] = np.hstack([(np.sqrt(2) * moduli / means.std(axis=0)).reshape(len(moduli), -1),
                                                     ((log_cadences - log_cadences.mean()) / log_cadences.std())[:, None]]).astype(np.float32)
        print(f"{canary}: {len(info)} phrases of {len(waves)} songs, {len(without)} songs denoised with the profile estimated from all their frames", flush=True)
    embeddings["joint"] = dict(canary=np.concatenate([np.full(len(phrases), k) for k, phrases in enumerate(chosen)]), phrase=np.concatenate(chosen))
    for version, name in VERSIONS.items():
        X = np.vstack([embeddings[canary][version] for canary in CANARIES])
        embeddings["joint"][name] = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32)
        print(f"all the canaries, {version}: {len(X)} phrases embedded together", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(embeddings))
joint = embeddings["joint"]

# the UMAP of the denoised features turned (rotation, reflection) and moved to lie as close as possible to the other one
centers = {name: joint[name].astype(float).mean(axis=0) for name in VERSIONS.values()}
rotation, _ = orthogonal_procrustes(joint["umap3_denoised"] - centers["umap3_denoised"], joint["umap3"] - centers["umap3"])
places = dict(umap3=joint["umap3"].astype(float), umap3_denoised=(joint["umap3_denoised"] - centers["umap3_denoised"]) @ rotation + centers["umap3"])

# for each canary and each version: among the NEIGHBORS nearest neighbors of its phrases drawn, in the space of the
# descriptions of the phrases drawn of all the canaries, the share (%) of its canary, and among those of its canary the share
# of the class of the phrase
classes = np.array([f"{b} {embeddings[CANARIES[b]]['labels'][k]}" for b, k in zip(joint["canary"], joint["phrase"])])
neighbors = {}
for version in VERSIONS:
    X = np.vstack([embeddings[canary][version] for canary in CANARIES])
    nearest = NearestNeighbors(n_neighbors=NEIGHBORS + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    same_canary, same_class = joint["canary"][nearest] == joint["canary"][:, None], classes[nearest] == classes[:, None]
    neighbors[version] = [dict(canary=round(100 * float(same_canary[joint["canary"] == k].mean()), 1), cls=round(100 * float(same_class[joint["canary"] == k].sum() / same_canary[joint["canary"] == k].sum()), 1))
                          for k in range(len(CANARIES))]
    print(f"{version}: neighbors of the same canary {np.mean([n['canary'] for n in neighbors[version]]):.1f} %, of the same class among them {np.mean([n['cls'] for n in neighbors[version]]):.1f} %")

# the families and their colors: the hue of each one, at a middle lightness
groups = json.loads(GROUPS.read_text())
assert len(groups) <= len(HUES), "a hue is missing in HUES for the last families of groupes.json"
for number, family in enumerate(groups, start=1):  # (a family without name, or with the name of an earlier one: its number in the page of the classes)
    family["name"] = family["name"] or f"famille {number}"
    if family["name"] in [other["name"] for other in groups[:number - 1]]:
        family["name"] += f" (famille {number})"
families = []
for hue, family in zip(HUES, groups):
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.52, 0.72)
    families.append(dict(name=family["name"], color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}"))

# each canary: its classes (name and index of its family, -1 without family), the songs of its points and their folder
canaries, class_of, song_of = [], [], []
for k, canary in enumerate(CANARIES):
    entry = embeddings[canary]
    family_of = {name: f for f, family in enumerate(groups) for name in family["classes"].get(canary, [])}
    names = sorted(set(entry["labels"]), key=lambda name: (family_of.get(name, len(groups)), name))
    waves = sorted({entry["info"][phrase][0] for phrase in joint["phrase"][joint["canary"] == k]})
    folders = {str(Path(entry["paths"][wave]).parent) for wave in waves}
    assert len(folders) == 1, folders  # (the recordings of a canary in one folder: its address from the page)
    canaries.append(dict(name=canary, songs=len({wave for wave, *_ in entry["info"]}), phrases=len(entry["info"]), estimated=entry["estimated"], audio=os.path.relpath(folders.pop(), PAGE.parent) + "/",
                         waves=waves, classes=[dict(name=name, family=family_of.get(name, -1)) for name in names]))
    class_of.append({name: c for c, name in enumerate(names)})
    song_of.append({wave: s for s, wave in enumerate(waves)})

# each point: its canary, its class and its song (their index in the lists of its canary), its start and its end (s),
# and its place in the UMAP (u) and in that of the denoised features (d)
pairs = list(zip(joint["canary"].tolist(), joint["phrase"].tolist()))
points = dict(b=joint["canary"].tolist(), c=[class_of[b][embeddings[CANARIES[b]]["labels"][k]] for b, k in pairs], s=[song_of[b][embeddings[CANARIES[b]]["info"][k][0]] for b, k in pairs],
              t=[[round(embeddings[CANARIES[b]]["info"][k][2], 2) for b, k in pairs], [round(embeddings[CANARIES[b]]["info"][k][3], 2) for b, k in pairs]],
              u=np.round(places["umap3"], 2).T.tolist(), d=np.round(places["umap3_denoised"], 2).T.tolist())
page = (Path(__file__).with_name("clusters_canaris_template.html").read_text().replace("/*POINTS*/", json.dumps(points, separators=(",", ":")))
        .replace("/*CANARIES*/", json.dumps(canaries, ensure_ascii=False, separators=(",", ":"))).replace("/*FAMILIES*/", json.dumps(families, ensure_ascii=False))
        .replace("/*NEIGHBORS*/", json.dumps(dict(features=neighbors["features"], denoised=neighbors["denoised"], count=NEIGHBORS)))
        # (version: in the addresses of the denoised phrases, so that a browser reads them again after they are written again)
        .replace("/*LISTEN*/", json.dumps(dict(context=LISTEN_CONTEXT, max=LISTEN_MAX, clips=os.path.relpath(CLIPS, PAGE.parent) + "/", version=int(CACHE.stat().st_mtime)))))
PAGE.write_text(page)
print(f"{PAGE}: {len(pairs)} phrases, {PAGE.stat().st_size / 1e6:.1f} MB")
