"""
Writes visualisations/résultats/clusters_des_canaris.html: one UMAP in 3D of the phrases of the ten canaries together
(marron1 with its calls, llb3, llb11, llb16, markowitz1 to 6), with a filter on the canaries shown, from their MFCC as
they are or from the MFCC of their denoised recordings.

Phrases: the annotated segments, silences (SIL) and noises (TRASH) ignored, the consecutive segments of the same label
merged (canopy.datasets.songs.song_phrases). Each phrase is described by the mean of its 13 MFCC (those of
canopy.datasets.vocalizations, without floor of the dB), standardized over the phrases of its own canary (the level and
the microphone of its recordings set aside). JOINT_POINTS phrases of each canary, drawn at random, are reduced together
by one UMAP in 3D (15 neighbors, min_dist 0.1).

Denoised MFCC (the page "Débruitage des canaris"): the same MFCC of each recording after the removal of its background
noise (canopy.datasets.vocalizations.denoised, OVER times the noise subtracted). The noise of a recording: the median
power of each frequency over its frames outside the phrases, divided by ln 2 (noise_profile). A recording without
enough such frames (the phrases cover it): the QUANTILE of the power of each frequency over all its frames, divided by
-ln(1 - QUANTILE) (the mean power of a steady noise seen in at least this share of the frames), then by the median, in
the recordings of its canary with both estimates, of the ratio of this estimate to the first one (the song raises it).
The same phrases are reduced by a second UMAP, turned (orthogonal Procrustes) to lie as close as possible to the first.
For each canary and each version, in the space of the 13 standardized MFCC of the JOINT_POINTS phrases of all the
canaries: the share of the NEIGHBORS nearest neighbors of a phrase that are of its class among those of its canary, and
the share that are of its canary.

The page: the choice of the MFCC, the points colored by family of the page "Classes de phrases des canaris" (classes_des_canaris/groupes.json:
the classes that sound alike from one canary to another) or by canary, and the choice of the canaries shown (the UMAP
stays the one of the ten canaries). A click on a point reads the recording of its song in canopy/datasets (not
tracked), plays the phrase and draws its spectrogram: the page must then be served from the root of canopy
(python -m http.server); opened as a file, it plays the phrase without its spectrogram.

Written in visualisations/résultats/clusters_des_canaris/: embeddings.pkl (not tracked), the phrases of each canary and
the UMAP, read instead of being computed unless "rebuild" is given (computed: a few minutes, all the recordings are
read and denoised). The recordings and the caches of the MFCC must be in canopy/datasets.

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
from sklearn.preprocessing import StandardScaler

from canopy.datasets.songs import song_phrases, songs_mfcc
from canopy.datasets.vocalizations import CANARY, denoised, load_vocalizations, noise_profile

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "clusters_des_canaris.html"
CACHE = PAGE.with_suffix("") / "embeddings.pkl"  # (visualisations/résultats/clusters_des_canaris/embeddings.pkl)
GROUPS = ROOT / "visualisations" / "résultats" / "classes_des_canaris" / "groupes.json"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
IGNORED = ("SIL", "TRASH")
JOINT_POINTS, SEED = 2000, 0
WINDOW, OVER, QUANTILE = 0.023, 2.0, 0.1  # (denoising: window in s, noise subtracted in mean powers, quantile of the power)
NEIGHBORS = 15
VERSIONS = {"features": "umap3", "denoised": "umap3_denoised"}  # (features of the phrases of a canary: UMAP of the phrases drawn)
# hue of each family, in the order of groupes.json (those of make_transitions_canaris.py)
HUES = [210, 0, 28, 135, 275, 52, 320, 165, 188, 240, 90, 345, 300, 15]


def denoised_mfcc(path, phrases, config, profile=None):
    """(MFCC (frames, 13) of the recording at path denoised with its noise profile, None without profile; the estimate
    of this profile from the QUANTILE of the power of each frequency over all the frames; the profile). profile: the
    one to use, instead of that of the frames outside the phrases [(start, end, label)]."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != config["sr"]:
        raise ValueError(f"{path.name}: {rate} Hz, not the {config['sr']} Hz of the MFCC of its dataset")
    audio, n_fft = audio.mean(axis=1), int(2 ** round(np.log2(rate * WINDOW)))
    estimate = np.quantile(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2, QUANTILE, axis=1) / -np.log(1 - QUANTILE)
    profile = noise_profile(audio, rate, phrases, n_fft, median=True) if profile is None else profile
    if profile is None:
        return None, estimate, None
    return songs_mfcc([denoised(audio, profile, n_fft, over=OVER)], config, nb_jobs=1)[0].astype(np.float32), estimate, profile


# the phrases of each canary: {canary: dict(info (song, phrase index, start, end), labels, paths, features, denoised
# (the features from the denoised recordings), estimated (number of recordings denoised with the profile estimated from
# all their frames))}, and "joint", the phrases drawn in all the canaries (canary and index of each one among the
# phrases of its canary), their UMAP (umap3) and that of their denoised features (umap3_denoised), from the cache or
# computed
if CACHE.exists() and "rebuild" not in sys.argv[1:]:
    embeddings = pickle.loads(CACHE.read_bytes())
else:
    embeddings = {}
    for canary in CANARIES:
        vocalizations = load_vocalizations(CANARY if canary == "marron1" else canary)
        by_song, frame, config = dict(tuple(vocalizations["annotations"].groupby("wave"))), vocalizations["frame"], dict(vocalizations["settings"].mfcc, deltas=False)
        waves = sorted(vocalizations["songs"])
        phrases = {wave: song_phrases(by_song[wave], wave, IGNORED, True) if wave in by_song else [] for wave in waves}
        # the denoised MFCC of each recording; those without frames outside the phrases, in a second pass, with the
        # estimate of their profile corrected by its median ratio to the profile in the other recordings of the canary
        results = dict(zip(waves, Parallel(n_jobs=-1)(delayed(denoised_mfcc)(vocalizations["wav_paths"][wave], phrases[wave], config) for wave in waves)))
        without = [wave for wave in waves if results[wave][0] is None]
        if without:
            ratios = np.array([estimate / profile for _, estimate, profile in results.values() if profile is not None and profile.min() > 0])
            ratio = np.median(ratios, axis=0)
            results.update(zip(without, Parallel(n_jobs=-1)(delayed(denoised_mfcc)(vocalizations["wav_paths"][wave], phrases[wave], config, results[wave][1] / ratio) for wave in without)))
        mfccs = dict(features={wave: vocalizations["songs"][wave]["mfcc"][:, :13] for wave in waves}, denoised={wave: results[wave][0] for wave in waves})
        info, labels, means = [], [], {version: [] for version in VERSIONS}
        for wave in waves:
            for index, (start, end, label) in enumerate(phrases[wave]):
                first = int(np.clip(np.floor(start / frame), 0, len(mfccs["features"][wave]) - 1))
                last = int(np.clip(np.floor(end / frame) + 1, first + 1, len(mfccs["features"][wave])))
                info.append((wave, index, float(start), float(end)))
                labels.append(str(label))
                for version in VERSIONS:
                    assert len(mfccs[version][wave]) == len(mfccs["features"][wave]), wave
                    means[version].append(mfccs[version][wave][first:last].mean(axis=0))
        embeddings[canary] = dict(info=info, labels=np.array(labels), paths={w: str(p) for w, p in vocalizations["wav_paths"].items()}, estimated=len(without),
                                  **{version: StandardScaler().fit_transform(np.array(means[version])).astype(np.float32) for version in VERSIONS})
        print(f"{canary}: {len(info)} phrases of {len(waves)} songs, {len(without)} songs denoised with the profile estimated from all their frames", flush=True)
    picks = np.random.default_rng(SEED)
    chosen = [(k, np.sort(picks.choice(len(embeddings[canary]["info"]), min(JOINT_POINTS, len(embeddings[canary]["info"])), replace=False))) for k, canary in enumerate(CANARIES)]
    embeddings["joint"] = dict(canary=np.concatenate([np.full(len(phrases), k) for k, phrases in chosen]), phrase=np.concatenate([phrases for _, phrases in chosen]))
    for version, name in VERSIONS.items():
        X = np.vstack([embeddings[CANARIES[k]][version][phrases] for k, phrases in chosen])
        embeddings["joint"][name] = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32)
        print(f"all the canaries, {version}: {len(X)} phrases embedded together", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(embeddings))
joint = embeddings["joint"]

# the UMAP of the denoised features turned (rotation, reflection) and moved to lie as close as possible to the other one
centers = {name: joint[name].astype(float).mean(axis=0) for name in VERSIONS.values()}
rotation, _ = orthogonal_procrustes(joint["umap3_denoised"] - centers["umap3_denoised"], joint["umap3"] - centers["umap3"])
places = dict(umap3=joint["umap3"].astype(float), umap3_denoised=(joint["umap3_denoised"] - centers["umap3_denoised"]) @ rotation + centers["umap3"])

# for each canary and each version: among the NEIGHBORS nearest neighbors of its phrases drawn, in the space of the 13
# MFCC of the phrases drawn of all the canaries, the share (%) of its canary, and among those of its canary the share
# of the class of the phrase
classes = np.array([f"{b} {embeddings[CANARIES[b]]['labels'][k]}" for b, k in zip(joint["canary"], joint["phrase"])])
neighbors = {}
for version in VERSIONS:
    X = np.vstack([embeddings[canary][version][joint["phrase"][joint["canary"] == k]] for k, canary in enumerate(CANARIES)])
    nearest = NearestNeighbors(n_neighbors=NEIGHBORS + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]
    same_canary, same_class = joint["canary"][nearest] == joint["canary"][:, None], classes[nearest] == classes[:, None]
    neighbors[version] = [dict(canary=round(100 * float(same_canary[joint["canary"] == k].mean()), 1), cls=round(100 * float(same_class[joint["canary"] == k].sum() / same_canary[joint["canary"] == k].sum()), 1))
                          for k in range(len(CANARIES))]
    print(f"{version}: neighbors of the same canary {np.mean([n['canary'] for n in neighbors[version]]):.1f} %, of the same class among them {np.mean([n['cls'] for n in neighbors[version]]):.1f} %")

# the families and their colors: the hue of each one, at a middle lightness
groups = json.loads(GROUPS.read_text())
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
        .replace("/*NEIGHBORS*/", json.dumps(dict(features=neighbors["features"], denoised=neighbors["denoised"], count=NEIGHBORS))))
PAGE.write_text(page)
print(f"{PAGE}: {len(pairs)} phrases, {PAGE.stat().st_size / 1e6:.1f} MB")
