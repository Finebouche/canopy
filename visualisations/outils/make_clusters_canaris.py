"""
Writes visualisations/résultats/clusters_des_canaris.html: the clusters of the phrases of the ten canaries (marron1
with its calls, llb3, llb11, llb16, markowitz1 to 6) and the phrases whose label does not fit their cluster.

Phrases: the annotated segments, silences (SIL) and noises (TRASH) ignored, the consecutive segments of the same label
merged (canopy.datasets.songs.song_phrases). Each phrase is described by the mean of its 13 MFCC (those of
canopy.datasets.vocalizations, without floor of the dB), standardized over the phrases of its canary, then reduced by
UMAP in 2D and in 3D (15 neighbors, min_dist 0.1) and by t-SNE in 3D (perplexity 30), each canary on its own. All the
canaries together: JOINT_POINTS phrases of each canary drawn at random, with the same description (standardized over the
phrases of their own canary: the level and the microphone of a recording set aside), reduced by one UMAP in 2D and one
in 3D; in the page, colored by family or by canary.

Outliers (the criteria of the notebook "2. Outliers study"): a phrase is kept when, in the UMAP in 3D and in the t-SNE
in 3D both, none of its K nearest phrases has its label, at least MIN_OTHER of them share one other label (in the UMAP:
the label it "sounds like"), and the nearest phrase of its label is further than for PERCENTILE % of the phrases. A
song whose phrases sound like their label less than half of the time is "suspicious" (its annotations may be shifted in
time): its outliers are listed last. At most MAX_OUTLIERS outliers per canary are written, those furthest from their
label in the UMAP first.

The page: the choice of the canaries and of the views (2D, 3D, both); for each canary, the UMAP of MAX_POINTS phrases
drawn at random (and its outliers), colored by class, one hue per family of the page "Classes de phrases des canaris"
(classes_des_canaris/groupes.json); and the list of its outliers: a click on one shows and plays it next to an example
of its label and an example of the label it sounds like (the examples of the page "Classes de phrases des canaris",
classes_des_canaris/<canary>/<class>_<k>.ogg and .webp: run make_classes_canaris.py first), and marks it in the UMAP.
A click on any other point reads the recording of its song in canopy/datasets (not tracked), plays the phrase and draws
its spectrogram: the page must then be served from the root of canopy (python -m http.server), with the recordings.

Written in visualisations/résultats/clusters_des_canaris/: <canary>/<song>_<phrase>.ogg (Ogg Vorbis, the outlier with
CONTEXT seconds before and after, cut to MAX_SECONDS, resampled to RATE Hz, peak-normalized) and .webp (its
spectrogram, 0 to MAX_HZ Hz, dB relative to its maximum, from -DB_RANGE to 0), and embeddings.pkl (not tracked): the
phrases of each canary, their UMAP and t-SNE, read instead of being computed unless "rebuild" is given (about eight
minutes for the ten canaries). The recordings and the caches of the MFCC must be in canopy/datasets.

Run from the root of canopy: PYTHONPATH=$PWD python visualisations/outils/make_clusters_canaris.py [rebuild]
"""
import colorsys
import json
import os
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import umap
from scipy.signal import resample_poly
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from canopy.datasets.songs import song_phrases
from canopy.datasets.vocalizations import CANARY, load_vocalizations

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "clusters_des_canaris.html"
ASSETS = PAGE.with_suffix("")  # (visualisations/résultats/clusters_des_canaris/)
CACHE = ASSETS / "embeddings.pkl"
CLASSES = ROOT / "visualisations" / "résultats" / "classes_des_canaris"  # (the examples of each class, and groupes.json)
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
IGNORED = ("SIL", "TRASH")
K, MIN_OTHER, PERCENTILE = 10, 8, 99  # (neighbors of a phrase, of a single other label at least, percentile of the distance to its label)
MAX_POINTS, MAX_OUTLIERS, JOINT_POINTS, SEED = 5000, 40, 2000, 0
RATE, CONTEXT, MAX_SECONDS = 22050, 0.12, 2.0  # (those of the examples of make_classes_canaris.py)
N_FFT, HOP, MAX_HZ, DB_RANGE = 512, 128, 10000, 70
# hue of each family, in the order of groupes.json (those of make_transitions_canaris.py)
HUES = [210, 0, 28, 135, 275, 52, 320, 165, 188, 240, 90, 345, 300, 15]

# the phrases of each canary and their embeddings: {canary: dict(info (song, phrase index, start, end), labels, paths,
# features, umap2, umap3, tsne3)}, and "joint" (the phrases of all the canaries together: canary and index of each one
# among the phrases of its canary, umap2, umap3), from the cache or computed
if CACHE.exists() and "rebuild" not in sys.argv[1:]:
    embeddings = pickle.loads(CACHE.read_bytes())
else:
    embeddings = {}
    for canary in CANARIES:
        vocalizations = load_vocalizations(CANARY if canary == "marron1" else canary)
        by_song, frame = dict(tuple(vocalizations["annotations"].groupby("wave"))), vocalizations["frame"]
        info, labels, means = [], [], []
        for wave in sorted(vocalizations["songs"]):
            mfcc = vocalizations["songs"][wave]["mfcc"][:, :13]
            for index, (start, end, label) in enumerate(song_phrases(by_song[wave], wave, IGNORED, True) if wave in by_song else []):
                first = int(np.clip(np.floor(start / frame), 0, len(mfcc) - 1))
                last = int(np.clip(np.floor(end / frame) + 1, first + 1, len(mfcc)))
                info.append((wave, index, float(start), float(end)))
                labels.append(str(label))
                means.append(mfcc[first:last].mean(axis=0))
        X = StandardScaler().fit_transform(np.array(means))
        embeddings[canary] = dict(
            info=info, labels=np.array(labels), paths={w: str(p) for w, p in vocalizations["wav_paths"].items()}, features=X.astype(np.float32),
            umap2=umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32),
            umap3=umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32),
            tsne3=TSNE(n_components=3, perplexity=30, init="pca", random_state=0).fit_transform(X).astype(np.float32))
        print(f"{canary}: {len(info)} phrases of {len(vocalizations['songs'])} songs embedded", flush=True)
    picks = np.random.default_rng(SEED)
    chosen = [(k, np.sort(picks.choice(len(embeddings[canary]["info"]), min(JOINT_POINTS, len(embeddings[canary]["info"])), replace=False))) for k, canary in enumerate(CANARIES)]
    X = np.vstack([embeddings[CANARIES[k]]["features"][phrases] for k, phrases in chosen])
    embeddings["joint"] = dict(
        canary=np.concatenate([np.full(len(phrases), k) for k, phrases in chosen]), phrase=np.concatenate([phrases for _, phrases in chosen]),
        umap2=umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32),
        umap3=umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32))
    print(f"all the canaries: {len(X)} phrases embedded together", flush=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(embeddings))

families = json.loads((CLASSES / "groupes.json").read_text())
rng = np.random.default_rng(SEED)
joint = embeddings["joint"]
data = {}
for canary in CANARIES:
    entry = embeddings[canary]
    info, labels = entry["info"], entry["labels"]
    songs = np.array([wave for wave, *_ in info])

    # the classes in the order of the families, each with its color: the hue of its family, a shade per class
    classes = []
    for hue, family in zip(HUES, families):
        names = [c for c in family["classes"].get(canary, []) if c in set(labels)]
        for k, name in enumerate(names):
            lightness = 0.52 if len(names) == 1 else 0.36 + 0.36 * k / (len(names) - 1)
            r, g, b = colorsys.hls_to_rgb(hue / 360, lightness, 0.72)
            classes.append(dict(name=name, color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}", family=family["name"]))
    classes += [dict(name=name, color="#8a8983", family="") for name in sorted(set(labels) - {c["name"] for c in classes})]
    index = {c["name"]: k for k, c in enumerate(classes)}
    for c in classes:
        c["n"] = int((labels == c["name"]).sum())
        # (the examples of the class written by make_classes_canaris.py, relative to visualisations/résultats/)
        c["examples"] = sorted(f"classes_des_canaris/{canary}/{p.stem}" for p in (CLASSES / canary).glob(re.sub(r"[^A-Za-z0-9_-]", "_", c["name"]) + "_[0-9].ogg"))

    # the outliers: in each space, no phrase of their label among their K nearest phrases, at least MIN_OTHER of them
    # of a single other label, and the nearest phrase of their label further than for PERCENTILE % of the phrases
    flags, like, share, far = {}, {}, {}, {}
    for space in ("umap3", "tsne3"):
        Y = entry[space]
        nearest = NearestNeighbors(n_neighbors=K + 1).fit(Y).kneighbors(Y)[1][:, 1:]  # (without the phrase itself)
        to_same = np.full(len(Y), np.inf)
        for label in np.unique(labels):
            members = np.flatnonzero(labels == label)
            if len(members) > 1:
                to_same[members] = NearestNeighbors(n_neighbors=2).fit(Y[members]).kneighbors(Y[members])[0][:, 1]
        majority = [Counter(labels[n]).most_common(1)[0] for n in nearest]
        like[space], share[space] = np.array([label for label, _ in majority]), np.array([count for _, count in majority])
        far[space] = to_same / np.percentile(to_same[np.isfinite(to_same)], PERCENTILE)
        flags[space] = (labels[nearest] != labels[:, None]).all(axis=1) & (far[space] > 1) & (share[space] >= MIN_OTHER)
    outlier = flags["umap3"] & flags["tsne3"]
    # songs whose phrases sound like their label less than half of the time: their annotations shifted in time?
    agreement = pd.Series(like["umap3"] == labels).groupby(songs).mean()
    suspicious = set(agreement[agreement < 0.5].index)
    kept = sorted(np.flatnonzero(outlier), key=lambda k: (songs[k] in suspicious, -far["umap3"][k]))[:MAX_OUTLIERS]

    # the points drawn: MAX_POINTS phrases at random, and the outliers kept
    drawn = np.sort(rng.choice(len(info), min(MAX_POINTS, len(info)), replace=False))
    drawn = np.array(sorted(set(drawn) | set(kept)))
    position = {int(k): p for p, k in enumerate(drawn)}
    # the songs of the points of the page (those of the canary alone, and its phrases among all the canaries together)
    together = joint["phrase"][joint["canary"] == CANARIES.index(canary)]
    waves = sorted(set(songs[drawn]) | set(songs[together]))
    entry["wave"] = {wave: k for k, wave in enumerate(waves)}
    folders = {str(Path(entry["paths"][wave]).parent) for wave in waves}
    assert len(folders) == 1, folders  # (the recordings of a canary in one folder: its address from the page)

    # the extract and the spectrogram of each outlier kept (the former files of the canary removed)
    (ASSETS / canary).mkdir(parents=True, exist_ok=True)
    for former in (ASSETS / canary).iterdir():
        if former.suffix in (".ogg", ".webp"):
            former.unlink()
    outliers = []
    for k in kept:
        wave, phrase, start, end = info[k]
        path = entry["paths"][wave]
        rate = sf.info(path).samplerate
        stop = min(end, start + MAX_SECONDS)
        clip, _ = sf.read(path, start=max(0, int((start - CONTEXT) * rate)), stop=int((stop + CONTEXT) * rate), dtype="float32", always_2d=True)
        clip = clip.mean(axis=1)
        clip = resample_poly(clip, RATE, rate).astype(np.float32) if rate != RATE else clip
        fade = min(len(clip) // 4, int(0.01 * RATE))
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            clip[:fade] *= ramp
            clip[-fade:] *= ramp[::-1]
        clip *= 0.9 / max(np.abs(clip).max(), 1e-9)
        name = f"{re.sub(r'[^A-Za-z0-9_-]', '_', Path(wave).stem)}_{phrase}"
        sf.write(ASSETS / canary / f"{name}.ogg", clip, RATE, format="OGG", subtype="VORBIS")
        # spectrogram: low frequencies at the bottom, 2 frequency bins per row
        power = np.abs(librosa.stft(clip, n_fft=N_FFT, hop_length=HOP)) ** 2
        bins = int(MAX_HZ / (RATE / N_FFT)) + 1
        db = 10 * np.log10(power[:bins] / max(power[:bins].max(), 1e-12) + 1e-12)
        db = db[: bins // 2 * 2].reshape(bins // 2, 2, -1).mean(axis=1)
        plt.imsave(ASSETS / canary / f"{name}.webp", np.flipud(db), cmap="magma", vmin=-DB_RANGE, vmax=0, format="webp", pil_kwargs={"quality": 70})
        outliers.append(dict(file=f"clusters_des_canaris/{canary}/{name}", song=wave, phrase=phrase, start=round(start, 2), duration=round(end - start, 2),
                             label=index[labels[k]], like=index[like["umap3"][k]], share=int(share["umap3"][k]),
                             suspicious=wave in suspicious, point=position[int(k)]))

    entry["index"] = index
    data[canary] = dict(
        songs=len(set(songs)), phrases=len(info), found=int(outlier.sum()), suspicious=len(suspicious), classes=classes,
        audio=os.path.relpath(folders.pop(), PAGE.parent) + "/", waves=waves,
        # class, song, start and end (s) of each point
        c=[index[label] for label in labels[drawn]], s=[entry["wave"][songs[k]] for k in drawn], t=[[round(info[k][2], 2) for k in drawn], [round(info[k][3], 2) for k in drawn]],
        u2=np.round(entry["umap2"][drawn].astype(float), 2).T.tolist(), u3=np.round(entry["umap3"][drawn].astype(float), 2).T.tolist(), outliers=outliers)
    print(f"{canary}: {len(info)} phrases, {len(classes)} classes, {int(outlier.sum())} outliers ({len(kept)} written), {len(suspicious)} suspicious songs")

# the legend of the families: the hue of each one, at a middle lightness
legend = []
for hue, family in zip(HUES, families):
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.52, 0.72)
    legend.append(dict(name=family["name"], color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}"))
# all the canaries together: canary, class (its index among the classes of its canary), song (its index among the songs
# of its canary), start and end (s) of each phrase, and its place
entries, pairs = [embeddings[canary] for canary in CANARIES], list(zip(joint["canary"].tolist(), joint["phrase"].tolist()))
together = dict(b=joint["canary"].tolist(), c=[entries[b]["index"][entries[b]["labels"][k]] for b, k in pairs], s=[entries[b]["wave"][entries[b]["info"][k][0]] for b, k in pairs],
                t=[[round(entries[b]["info"][k][2], 2) for b, k in pairs], [round(entries[b]["info"][k][3], 2) for b, k in pairs]],
                u2=np.round(joint["umap2"].astype(float), 2).T.tolist(), u3=np.round(joint["umap3"].astype(float), 2).T.tolist())
page = (Path(__file__).with_name("clusters_canaris_template.html").read_text().replace("/*JOINT*/", json.dumps(together, separators=(",", ":")))
        .replace("/*DATA*/", json.dumps(data, ensure_ascii=False, separators=(",", ":"))).replace("/*FAMILIES*/", json.dumps(legend, ensure_ascii=False))
        .replace("/*SETTINGS*/", json.dumps(dict(k=K, min_other=MIN_OTHER, percentile=PERCENTILE, max_points=MAX_POINTS, max_outliers=MAX_OUTLIERS, joint_points=JOINT_POINTS))))
PAGE.write_text(page)
print(f"{PAGE}: {PAGE.stat().st_size / 1e6:.1f} MB")
