<p align="center"><h1 align="center">canopy</h1></p>
<p align="center">
	<em>Reservoir computing with Hebbian adaptive growth (HAG) on canary songs</em>
</p>
<br>

## 🔗 Table of Contents

- [📍 Overview](#-overview)
- [🗂 Repository structure](#-repository-structure)
- [🚀 Setup](#-setup)
- [▶️ Usage](#️-usage)
- [🎗 License](#-license)

---

## 📍 Overview

Experiments of [HAG](https://github.com/Finebouche/hag) (Hebbian adaptive growth of reservoirs) on the songs of the
canary marron1 ([M1-2016-spring](https://zenodo.org/records/6521932): 459 annotated songs recorded at 44.1 kHz), from
their MFCC:

- **next-phrase prediction**: the reservoir runs over the whole song and, at the end of each phrase, the readout
  predicts the label of the next one (and the boundaries between the phrases);
- **syllable classification**: the label of every frame, as [canapy](https://github.com/birds-canopy/canapy) (Trouvain &
  Hinaut).

HAG reservoirs (mean HAG, variance HAG) are compared with random reservoirs (ESN) and hybrids, their hyperparameters
optimized with Optuna on the train songs, and evaluated on the test songs with paired comparisons over seeds.

---
## 🗂 Repository structure

| Folder | Content |
|:--|:--|
| `canopy/datasets` | The loading of all the datasets, one call for all of them (`load.py`: `load_dataset`, their annotations, their recordings and the caches of their MFCC), the scripts that fetch the data (`download_<source>.py`, `convert_<source>.py`) and the corrections of the annotations; the data are in `canopy/datasets/data` |
| `canopy/preprocessing` | What the loading computes from the files (`preprocessing.py`: MFCC, phrases, train/test split by song, scaling), and the denoising and the corrections of the drift of the recordings (`denoising.py`) |
| `canopy/datasets/data/marron1` | The dataset: its annotations (`annotations/`, tracked), those of the Zenodo record corrected (5 shifted songs, 21 relabeled phrases then 41 relabeled segments, see `load.py`); its audio and MFCC caches (not tracked) |
| `canopy` | Shared parts: the settings of the studies from the variables `CANOPY_*`, their names and their output folders (`settings.py`), the ridge coefficients, the colors of the labels and the HAG pretraining phrases (`common.py`) |
| `canopy/models` | Reservoirs of the tasks (`reservoirs.py`, in JAX); the readouts trained online and of order 2 are studied in [bachue](https://github.com/Finebouche/bachue) |
| `canopy/studies` | One folder per study, self-contained: each file imports only the shared modules (`settings`, `common`, `datasets`, `models`, `studies/common.py`) and the files of its own study (`tests/test_layout.py`). `common.py`: the shared parts of the studies (storage of the Optuna studies, search space of the reservoirs, run of a study, conditions of the evaluations, paired comparisons, certainty along the phrases) |
| `canopy/studies/phrase_boundaries` | Phrase boundaries: `task.py` (targets, ridge readout, scores), `study.py` (study of the reservoirs, with its cross-validation by song), `evaluation.py` (final evaluation on the test songs) |
| `canopy/studies/next_phrase` | Prediction of the next phrase: from the audio in `audio/` (`task.py`, `study.py`, `evaluation.py`; outputs in `outputs/next_phrase/audio/`); its analyses in `analysis/` (the certainty along the phrases, `certainty.py`, and the hidden states of the reservoirs tested as the HVC neurons of Cohen et al. 2020, `hidden_states.py` and `context_tests.py`, and the drift between the days of recording of marron1, `day_gain.py`, with its treatments compared, `day_drift_methods.py`; for the article 2, from 2026-12-19: the overlapping annotated phrases and the input heard at the prediction points, `boundaries.py` (the corrected points: `CANOPY_CLEAN_BOUNDARIES=1`), the phrases of the ten canaries without their audio, `annotations.py`, the predictions point by point of the models of the annotations, `label_predictions.py`, the prediction before the end of the phrase and what the annotations tell at the same moment, `anticipation.py`, the paired comparisons with the intervals of the test songs, `comparisons.py`, the acoustic features at the branch points, `branch_points.py`, and the transitions from day to day, `syntax_days.py`; the quick tests of these analyses and of the boundaries in `tests/`); its controls on the labels of the phrases (`phrase_labels/`, with the n-grams, `ngrams.py`) and of the syllables (`syllable_labels/`), with outputs in folders of the same names; the Optuna samplers compared on its studies (`samplers/`: TPE, random search and CMA-ES, `study.py`, and their convergence, `convergence.py`; `slurm/submit_samplers.sh`) |
| `canopy/studies/syllables_classification` | Syllable classification, frame by frame, as canapy: `task.py`, `study.py`, `evaluation.py`, `certainty.py` and the reference of canapy itself (`canapy_reference.py`) |
| `canopy/studies/syllable_generation` | Generation of syllables: single syllables cut from the phrases of marron1 (`syllables.py`), the low-dimensional WaveGAN of Pagliarini et al. (2021) in PyTorch (`wavegan.py`, trained on a GPU of PlaFRIM with `slurm/submit_gan.sh`), the ESN decoder of the syllable type (`decoder.py`) and the Hebbian sensorimotor model of Pagliarini, Leblois & Hinaut (2021) (`sensorimotor.py`) |
| `canopy/studies/song_generation` | Generation of songs phrase by phrase (components in `predictor.py`, `working_memory.py`, `recorded_voice.py`, assembled in `generator.py`, compared with marron1 in `comparison.py`): the predictor of the next phrase chooses the next phrase of the song its reservoir hears, a working memory holds it while a voice sings it; stage 1, recorded phrases of the train songs as the voice (`python -m canopy.studies.song_generation.generator`, results in `outputs/song_generation/`), then the GAN |
| `outputs/<study>` | One folder per study: `hpo/` (one Optuna database per dataset, `marron1_db.sqlite3`, with all the studies of the reservoirs, tracked with Git LFS), `performances/` (the result CSVs of the final evaluations), `analysis/`, `figures/`; `outputs/next_phrase/audio/ablation_deltas_leak` (the deltas of the MFCC), `outputs/syllable_generation` (the runs of the GAN), `outputs/song_generation` |
| `visualisations` | HTML pages that gather the results and explanations of a paper, `papiers.html` (the six papers planned), `cours/` (explanations and state of the art) and `résultats/` (the results: `effet_des_annotations.html`, `modes_de_lecture.html`); listed in `visualisations/index.html` |
| `slurm` | Jobs on PlaFRIM: HPO, evaluations (`submit_canary.sh`, `submit_next_phrase.sh`, `submit_syllables.sh`, `canary.sbatch`) |
| `ETAT_DES_TRAVAUX.md` | State of the work (in French): what was tested, the conclusions, what to rerun with the final annotations |
| `notebooks` | The notebooks, each with the module of its figures: `1. Exploration.ipynb` (`exploration_plots.py`: statistics of the songs, split, next-phrase prediction along a song, space of the phrases), `2. Outliers study.ipynb` (`outliers_plots.py`: the mislabeled segments of several species), `3. Génération de syllabes.ipynb` (`syllable_generation_plots.py`: the syllables of the GAN), `4. Neurones de HVC.ipynb` (`cohen2020_plots.py`: the calcium signals of the HVC neurons of Cohen et al. 2020, with their phrases); their first cell makes the root of canopy the working directory |

---
## 🚀 Setup

The environment (`environment.yml`) installs, in editable mode, next to the repository:

- reservoirpy (`../../Autres/reservoirpy`): a branch based on `v0.4.3-dev` with `HAGReservoir` and the solvers of
  `Ridge` (branch `ridge-solvers` of the fork, reservoirpy PR #261);
- then hag (`../hag`, branch `main`, the [hag repository](https://github.com/Finebouche/hag)) and canopy, without
  their dependencies (hag pins another version of reservoirpy).

```bash
micromamba env create -f environment.yml
micromamba activate canopy_env
pip install --no-deps -e ../hag -e .
```

The environment of hag (`hag_env`) works too, with `PYTHONPATH=$PWD`.

The audio (~855 MB) is downloaded from Zenodo at the first loading of the songs, and the MFCC are computed once and
cached (`canopy/datasets/data/marron1/boundary_features_*.pkl`).

---
## ▶️ Usage

From the root of the repository (`PYTHONPATH=$PWD`), for example:

```bash
CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.audio.study mean_hag 1000
CANOPY_WITH_CALLS=1 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.audio.evaluation 500,1000 10
python -m canopy.studies.syllables_classification.evaluation 250,500,1000 10
python -m pytest tests/   # (quick tests: no audio, a few seconds)
```

The analyses of the article 2 (articles/article2_groove), for a canary with its audio (`CANOPY_WITH_CALLS=1` for marron1):

```bash
python -m canopy.studies.next_phrase.analysis.boundaries                       # overlapping annotations, ten canaries
python -m canopy.studies.next_phrase.analysis.label_predictions all            # models of the annotations, ten canaries
python -m canopy.studies.next_phrase.analysis.syntax_days                      # transitions from day to day, ten canaries
CANOPY_DATASET=llb3 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.anticipation
CANOPY_DATASET=llb3 python -m canopy.studies.next_phrase.analysis.branch_points
CANOPY_DATASET=llb3 CANOPY_CLEAN_BOUNDARIES=1 python -m canopy.studies.next_phrase.analysis.context_tests sound
CANOPY_DATASET=llb3 CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.splits
python -m canopy.studies.next_phrase.analysis.comparisons                      # after the above, all the canaries
python articles/article2_groove/article_data.py && CANOPY_WITH_CALLS=1 python articles/article2_groove/figures.py
```

The variables `CANOPY_*` (variants of the studies, their storage) are documented in `canopy/settings.py`. On PlaFRIM, the whole experiments are submitted with the scripts of `slurm/` (`PYTHONPATH` = the checkout and
hag, `HAG_DIR`, default `~/hag_core`).

---
## 🎗 License

MIT
