"""
Settings of the canary tasks, from the variables of the environment: the variants of the studies of the reservoirs and
their names, their storage, the cross-validation.

  CANOPY_LEAKY_RESERVOIRS=1: leaky reservoirs, the leak rate in the search (next phrase and syllables; studies
      "..._leak_");
  CANOPY_WITH_CALLS=1: the calls are phrases too (next phrase; studies "next_phrase_calls_");
  CANOPY_FLOOR_BAND_GAIN=1: the MFCC of the next phrase with the fixed floor of each mel band and the gain of the day by
      band on the song (canopy.datasets.load.load_dataset with band_floor=True and day_gain=True; "next_phrase_..._floor_gain_"):
      the drift between the days of recording of marron1 removed;
  CANOPY_DELTAS_ONLY=1: the reservoirs of the next phrase hear the deltas and delta-deltas of the MFCC, not the MFCC,
      each group with its own input gain in the search ("next_phrase_..._deltas_"): a constant level of the song, which
      only shifts the MFCC, leaves the deltas unchanged;
  CANOPY_MFCC_AND_DELTAS=1: the reservoirs of the next phrase hear the MFCC, their deltas and their delta-deltas (the
      deltas delayed, as with CANOPY_DELTAS_ONLY), each of the three groups with its own input gain in the search
      (mfcc_scaling, delta_scaling, delta2_scaling; "next_phrase_..._mfcc_deltas_");
  CANOPY_CLEAN_BOUNDARIES=1: the prediction points of the next phrase from the audio without any input of the next phrase
      nor, with CANOPY_RESET_EACH_PHRASE=1, of the previous one (canopy.preprocessing.preprocessing.prediction_times:
      the earliest of the end of a phrase and the start of the next one, the overlaps of annotated phrases removed;
      "next_phrase_..._clean_"); without it, the annotated ends (the results before 2026-12-19, kept);
  CANOPY_RESET_EACH_PHRASE=1: the reservoirs hear the current phrase only, from a zero state (next phrase;
      "next_phrase_reset_");
  CANOPY_SEARCH_INPUT_GAINS=1: the gain of each group of input features in the search (syllables; "syllables_gains_");
  CANOPY_LABELS_WITH_DURATIONS=1: the reservoirs reading the labels also read the duration of each phrase and the
    silence before it (next phrase from the labels; studies "next_phrase_labels_..._durations_");
  CANOPY_SAMPLER: the Optuna sampler of the comparison of the samplers on the next phrase, "tpe" (default), "random"
    or "cmaes", and CANOPY_SAMPLER_REPEAT: its repetition, 0 (default), 1... (canopy.studies.next_phrase.samplers;
    studies "next_phrase_..._<sampler>_r<repetition>_"); the other studies always use TPE;
  CANOPY_SPLIT_BY_DAY=1: the train/test split and the folds of the studies by day of recording instead of by song
    (canopy.preprocessing.preprocessing.split_canary_songs and cv_folds; studies "days_..."; the results are the same:
    canopy.studies.next_phrase.analysis.splits);
  CANOPY_N_TRIALS: trials of a study (400); CANOPY_WORKERS: processes optimizing a study (1);
  CANOPY_JOB_STUDIES_DIR: folder of the Optuna database of a job (set by slurm/canary.sbatch, in /dev/shm during the
      job);
    without it, the database of the dataset of each study, outputs/<study>/hpo/marron1_db.sqlite3;
  CANOPY_RIDGE_SOLVER: solver of reservoirpy's Ridge, the readout of the next phrase ("svd": the singular value
    decomposition of the centered states, stable with the smallest coefficients);
  CANOPY_DATASET: the canary of the studies, "marron1" (default), or "llb3", "llb11" or "llb16" (three other canaries,
    Cohen et al. 2022, eLife; canopy.datasets.load.load_dataset), or "markowitz1" to "markowitz6" (six Waterslager canaries,
    Markowitz et al. 2013, PLoS Comput. Biol.; canopy.datasets.convert_markowitz2013), or "cohen2020_1" to "cohen2020_3" (the three
    canaries imaged by Cohen et al. 2020, Nature; canopy.datasets.convert_cohen2020: annotations without audio). Only the next
    phrase from the audio (not for cohen2020_1 to 3), from the labels and
    from the syllables run on them (DATASET_STUDIES), without calls (they have none); their Optuna studies, in
    outputs/<study>/hpo/<dataset>_db.sqlite3, and their results are prefixed with "<dataset>_" (PREFIXES,
    DATASET_PREFIX);
  CANOPY_XENO_CANTO_KEY: the personal key of the API of xeno-canto (https://xeno-canto.org/account), read by
    canopy.datasets.download_xeno_canto to list the recordings it downloads.
(CANOPY_TASK: the study optimized by slurm/canary.sbatch, "boundaries", "next_phrase" or "syllables"; the scripts of the
studies do not read it.)

The studies of canopy.studies ("phrase_boundaries", "next_phrase", "next_phrase_labels", "next_syllable",
"next_phrase_samplers", "syllables_classification")
write in one folder each,
outputs/<study> (outputs_dir; the controls next_phrase_labels and next_syllable and the comparison of the samplers
next_phrase_samplers, code in canopy.studies.next_phrase.phrase_labels, .syllables and .samplers, in outputs/next_phrase/phrase_labels,
outputs/next_phrase/syllable_labels and outputs/next_phrase/samplers): hpo/ (one Optuna database per dataset with all the Optuna studies of the reservoirs,
database), performances/ (the results of the final evaluations), analysis/, figures/; the generations, in
outputs/syllable_generation and outputs/song_generation.
Optuna studies: PREFIXES[study] + "<model>_<size>" (study_name): the phrase boundaries without prefix,
"next_phrase_[calls_][deltas_|mfcc_deltas_][floor_gain_][clean_][reset_][leak_]", "next_phrase_labels_[calls_][durations_][leak_]",
"next_syllable_calls_[phrases_][change_][leak_]", "next_phrase_[calls_][reset_][leak_]<sampler>_r<repetition>_" and
"syllables_[gains_][leak_]".
"""
import os
from pathlib import Path

from canopy.common import OUTPUTS

LEAK = os.environ.get("CANOPY_LEAKY_RESERVOIRS") == "1"
CALLS = os.environ.get("CANOPY_WITH_CALLS") == "1"
DELTAS_ONLY = os.environ.get("CANOPY_DELTAS_ONLY") == "1"
MFCC_AND_DELTAS = os.environ.get("CANOPY_MFCC_AND_DELTAS") == "1"
if DELTAS_ONLY and MFCC_AND_DELTAS:
    raise ValueError("CANOPY_DELTAS_ONLY=1 and CANOPY_MFCC_AND_DELTAS=1: the deltas without or with the MFCC, not both")
FLOOR_BAND_GAIN = os.environ.get("CANOPY_FLOOR_BAND_GAIN") == "1"
RESET = os.environ.get("CANOPY_RESET_EACH_PHRASE") == "1"
CLEAN_BOUNDARIES = os.environ.get("CANOPY_CLEAN_BOUNDARIES") == "1"
INPUT_GAINS = os.environ.get("CANOPY_SEARCH_INPUT_GAINS") == "1"
LABELS_WITH_DURATIONS = os.environ.get("CANOPY_LABELS_WITH_DURATIONS") == "1"
# (CANOPY_CALCIUM_WITH_LABELS=1: the readout of the reservoirs on the calcium signals also reads the labels of the last two
# phrases, canopy.studies.next_phrase.calcium; studies "next_phrase_calcium_labels_...")
CALCIUM_WITH_LABELS = os.environ.get("CANOPY_CALCIUM_WITH_LABELS") == "1"
# (CANOPY_RAMP_END_ONLY=1: in the study of the next phrase with ramp targets, canopy.studies.next_phrase.ramp, END alone
# has its ramp along the song; the phrases keep the one-hot target at the prediction points; studies "next_phrase_ramp_end_...")
RAMP_END_ONLY = os.environ.get("CANOPY_RAMP_END_ONLY") == "1"
# (CANOPY_RAMP_END_LAST_PHRASE=1: in the same study, the ramp of END rises along the last phrase of the song only, as
# those of the phrases, instead of along the whole song; studies "next_phrase_ramp_[end_]last_...")
RAMP_END_LAST_PHRASE = os.environ.get("CANOPY_RAMP_END_LAST_PHRASE") == "1"
# (canopy.studies.next_phrase.syllable_labels: the readout trained on the next syllable of every step, "syllables", or on the next
# phrase at the ends of the phrases only, "phrases"; the score of its studies at the ends of the phrases, "raw" or
# knowing that the phrase changes, "change_known")
SYLLABLE_READOUT = os.environ.get("CANOPY_SYLLABLE_READOUT", "syllables")
SYLLABLE_SCORE = os.environ.get("CANOPY_SYLLABLE_SCORE", "raw")
if SYLLABLE_READOUT not in ("syllables", "phrases") or SYLLABLE_SCORE not in ("raw", "change_known"):
    raise ValueError(f"CANOPY_SYLLABLE_READOUT={SYLLABLE_READOUT} (syllables or phrases), "
                     f"CANOPY_SYLLABLE_SCORE={SYLLABLE_SCORE} (raw or change_known)")
SAMPLER = os.environ.get("CANOPY_SAMPLER", "tpe")
SAMPLERS = ("tpe", "random", "cmaes")
SAMPLER_REPEAT = int(os.environ.get("CANOPY_SAMPLER_REPEAT", 0))
if SAMPLER not in SAMPLERS:
    raise ValueError(f"CANOPY_SAMPLER={SAMPLER}: one of {SAMPLERS}")
N_TRIALS = int(os.environ.get("CANOPY_N_TRIALS", 400))
WORKERS = int(os.environ.get("CANOPY_WORKERS", 1))
JOB_STUDIES = os.environ.get("CANOPY_JOB_STUDIES_DIR")
RIDGE_SOLVER = os.environ.get("CANOPY_RIDGE_SOLVER", "svd")
XENO_CANTO_KEY = os.environ.get("CANOPY_XENO_CANTO_KEY")

DATASET_NAME = os.environ.get("CANOPY_DATASET", "marron1")
# (cohen2020_1 to 3: the canaries imaged by Cohen et al. 2020, annotations without audio, for the studies of the labels only)
DATASETS = ("marron1", "llb3", "llb11", "llb16", *(f"markowitz{bird}" for bird in range(1, 7)), *(f"cohen2020_{bird}" for bird in range(1, 4)))
DATASET_STUDIES = ("next_phrase", "next_phrase_labels", "next_syllable", "next_phrase_calcium", "next_phrase_ramp")  # (the studies which run on the other datasets than marron1)
if DATASET_NAME not in DATASETS:
    raise ValueError(f"CANOPY_DATASET={DATASET_NAME}: one of {DATASETS}")
if DATASET_NAME != "marron1" and CALLS:
    raise ValueError(f"CANOPY_DATASET={DATASET_NAME} has no calls: CANOPY_WITH_CALLS=1 is for marron1 only")
DATASET_PREFIX = "" if DATASET_NAME == "marron1" else f"{DATASET_NAME}_"  # (names of the studies and of the results)
DATABASE_NAME = f"{DATASET_NAME}_db.sqlite3"

N_FOLDS = 3  # (cross-validation by song on the train songs, by day with CANOPY_SPLIT_BY_DAY=1: canopy.preprocessing.preprocessing.cv_folds)
FOLD_SEED = 0
CV_SEED = 1000  # (the matrices of fold k drawn with np.random.seed(CV_SEED + k), the same for all the trials)

PREFIXES = {"phrase_boundaries": "",  # (the boundary studies have no variant: no leak)
            "next_phrase": "next_phrase_" + "calls_" * CALLS + "deltas_" * DELTAS_ONLY + "mfcc_deltas_" * MFCC_AND_DELTAS + "floor_gain_" * FLOOR_BAND_GAIN + "clean_" * CLEAN_BOUNDARIES + "reset_" * RESET + "leak_" * LEAK,
            "next_phrase_labels": ("next_phrase_labels_" + "calls_" * CALLS + "durations_" * LABELS_WITH_DURATIONS
                                   + "leak_" * LEAK),
            "next_syllable": ("next_syllable_" + "calls_" * CALLS + "phrases_" * (SYLLABLE_READOUT == "phrases")
                              + "change_" * (SYLLABLE_SCORE == "change_known") + "leak_" * LEAK),
            "next_phrase_samplers": ("next_phrase_" + "calls_" * CALLS + "reset_" * RESET + "leak_" * LEAK
                                     + f"{SAMPLER}_r{SAMPLER_REPEAT}_"),
            "next_phrase_calcium": "next_phrase_calcium_" + "labels_" * CALCIUM_WITH_LABELS + "leak_" * LEAK,
            # (the next phrase from the audio with ramp targets, canopy.studies.next_phrase.ramp: on the 13 MFCC, without the
            # variants with their deltas)
            "next_phrase_ramp": "next_phrase_ramp_" + "end_" * RAMP_END_ONLY + "last_" * RAMP_END_LAST_PHRASE + "calls_" * CALLS + "floor_gain_" * FLOOR_BAND_GAIN + "leak_" * LEAK,
            "syllables_classification": "syllables_" + "gains_" * INPUT_GAINS + "leak_" * LEAK}


# (CANOPY_SPLIT_BY_DAY=1: the split by day of recording, canopy.preprocessing.preprocessing.SPLIT_BY_DAY; studies "days_...")
SPLIT_BY_DAY = os.environ.get("CANOPY_SPLIT_BY_DAY") == "1"
PREFIXES = {study: DATASET_PREFIX + "days_" * SPLIT_BY_DAY + prefix for study, prefix in PREFIXES.items()}


def study_name(study, model, size):
    """Name of the Optuna study of the reservoirs of a model and size, for a study of canopy.studies."""
    return f"{PREFIXES[study]}{model}_{size}"


# (the folders of the studies of canopy.studies.next_phrase, in the code as in the outputs: the next phrase from the
# audio, its controls on the labels of the phrases and of the syllables, and the comparison of its samplers)
STUDY_FOLDERS = {"next_phrase": "next_phrase/audio", "next_phrase_labels": "next_phrase/phrase_labels",
                 "next_syllable": "next_phrase/syllable_labels", "next_phrase_samplers": "next_phrase/samplers",
                 "next_phrase_calcium": "next_phrase/calcium", "next_phrase_ramp": "next_phrase/ramp"}


def outputs_dir(study, kind=None):
    """outputs/<folder of the study>[/<kind>] (kind: "hpo", "performances" or "analysis"; the folder: the name of the
    study, or STUDY_FOLDERS)."""
    folder = OUTPUTS / STUDY_FOLDERS.get(study, study)
    return folder / kind if kind else folder


def database(study):
    """Optuna database of the dataset for a study: outputs/<study>/hpo/<dataset>_db.sqlite3, all its Optuna studies."""
    return outputs_dir(study, "hpo") / DATABASE_NAME


def studies_database(study):
    """Optuna database read and written: that of the job (CANOPY_JOB_STUDIES_DIR) if set, else that of the dataset."""
    return Path(JOB_STUDIES) / DATABASE_NAME if JOB_STUDIES else database(study)
