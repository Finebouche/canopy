"""
Writes visualisations/résultats/clusters_des_canaris.html: one UMAP in 3D of the phrases of the ten canaries together
(marron1 with its calls, llb3, llb11, llb16, markowitz1 to 6), with a filter on the canaries shown.

Phrases: the annotated segments, silences (SIL) and noises (TRASH) ignored, the consecutive segments of the same label
merged (canopy.datasets.songs.song_phrases). Each phrase is described by the mean of its 13 MFCC (those of
canopy.datasets.vocalizations, without floor of the dB), standardized over the phrases of its own canary (the level and
the microphone of its recordings set aside). JOINT_POINTS phrases of each canary, drawn at random, are reduced together
by one UMAP in 3D (15 neighbors, min_dist 0.1).

The page: the points colored by family of the page "Classes de phrases des canaris" (classes_des_canaris/groupes.json:
the classes that sound alike from one canary to another) or by canary, and the choice of the canaries shown (the UMAP
stays the one of the ten canaries). A click on a point reads the recording of its song in canopy/datasets (not
tracked), plays the phrase and draws its spectrogram: the page must then be served from the root of canopy
(python -m http.server); opened as a file, it plays the phrase without its spectrogram.

Written in visualisations/résultats/clusters_des_canaris/: embeddings.pkl (not tracked), the phrases of each canary and
the UMAP, read instead of being computed unless "rebuild" is given. The recordings and the caches of the MFCC must be
in canopy/datasets.

Run from the root of canopy: PYTHONPATH=$PWD python visualisations/outils/make_clusters_canaris.py [rebuild]
"""
import colorsys
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import umap
from sklearn.preprocessing import StandardScaler

from canopy.datasets.songs import song_phrases
from canopy.datasets.vocalizations import CANARY, load_vocalizations

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "visualisations" / "résultats" / "clusters_des_canaris.html"
CACHE = PAGE.with_suffix("") / "embeddings.pkl"  # (visualisations/résultats/clusters_des_canaris/embeddings.pkl)
GROUPS = ROOT / "visualisations" / "résultats" / "classes_des_canaris" / "groupes.json"
CANARIES = ["marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7))]
IGNORED = ("SIL", "TRASH")
JOINT_POINTS, SEED = 2000, 0
# hue of each family, in the order of groupes.json (those of make_transitions_canaris.py)
HUES = [210, 0, 28, 135, 275, 52, 320, 165, 188, 240, 90, 345, 300, 15]

# the phrases of each canary: {canary: dict(info (song, phrase index, start, end), labels, paths, features)}, and "joint",
# the phrases drawn in all the canaries (canary and index of each one among the phrases of its canary) and their UMAP
# (umap3), from the cache or computed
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
        embeddings[canary] = dict(info=info, labels=np.array(labels), paths={w: str(p) for w, p in vocalizations["wav_paths"].items()},
                                  features=StandardScaler().fit_transform(np.array(means)).astype(np.float32))
        print(f"{canary}: {len(info)} phrases of {len(vocalizations['songs'])} songs", flush=True)
    picks = np.random.default_rng(SEED)
    chosen = [(k, np.sort(picks.choice(len(embeddings[canary]["info"]), min(JOINT_POINTS, len(embeddings[canary]["info"])), replace=False))) for k, canary in enumerate(CANARIES)]
    X = np.vstack([embeddings[CANARIES[k]]["features"][phrases] for k, phrases in chosen])
    embeddings["joint"] = dict(
        canary=np.concatenate([np.full(len(phrases), k) for k, phrases in chosen]), phrase=np.concatenate([phrases for _, phrases in chosen]),
        umap3=umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(X).astype(np.float32))
    print(f"all the canaries: {len(X)} phrases embedded together", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(embeddings))

# the families and their colors: the hue of each one, at a middle lightness
groups = json.loads(GROUPS.read_text())
families = []
for hue, family in zip(HUES, groups):
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.52, 0.72)
    families.append(dict(name=family["name"], color=f"#{round(255 * r):02x}{round(255 * g):02x}{round(255 * b):02x}"))

# each canary: its classes (name and index of its family, -1 without family), the songs of its points and their folder
joint = embeddings["joint"]
canaries, class_of, song_of = [], [], []
for k, canary in enumerate(CANARIES):
    entry = embeddings[canary]
    family_of = {name: f for f, family in enumerate(groups) for name in family["classes"].get(canary, [])}
    names = sorted(set(entry["labels"]), key=lambda name: (family_of.get(name, len(groups)), name))
    waves = sorted({entry["info"][phrase][0] for phrase in joint["phrase"][joint["canary"] == k]})
    folders = {str(Path(entry["paths"][wave]).parent) for wave in waves}
    assert len(folders) == 1, folders  # (the recordings of a canary in one folder: its address from the page)
    canaries.append(dict(name=canary, songs=len({wave for wave, *_ in entry["info"]}), phrases=len(entry["info"]), audio=os.path.relpath(folders.pop(), PAGE.parent) + "/",
                         waves=waves, classes=[dict(name=name, family=family_of.get(name, -1)) for name in names]))
    class_of.append({name: c for c, name in enumerate(names)})
    song_of.append({wave: s for s, wave in enumerate(waves)})

# each point: its canary, its class and its song (their index in the lists of its canary), its start and its end (s),
# and its place in the UMAP
pairs = list(zip(joint["canary"].tolist(), joint["phrase"].tolist()))
points = dict(b=joint["canary"].tolist(), c=[class_of[b][embeddings[CANARIES[b]]["labels"][k]] for b, k in pairs], s=[song_of[b][embeddings[CANARIES[b]]["info"][k][0]] for b, k in pairs],
              t=[[round(embeddings[CANARIES[b]]["info"][k][2], 2) for b, k in pairs], [round(embeddings[CANARIES[b]]["info"][k][3], 2) for b, k in pairs]],
              u=np.round(joint["umap3"].astype(float), 2).T.tolist())
page = (Path(__file__).with_name("clusters_canaris_template.html").read_text().replace("/*POINTS*/", json.dumps(points, separators=(",", ":")))
        .replace("/*CANARIES*/", json.dumps(canaries, ensure_ascii=False, separators=(",", ":"))).replace("/*FAMILIES*/", json.dumps(families, ensure_ascii=False)))
PAGE.write_text(page)
print(f"{PAGE}: {len(pairs)} phrases, {PAGE.stat().st_size / 1e6:.1f} MB")
