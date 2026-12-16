#!/bin/bash
# Comparison of the canaries on PlaFRIM (visualisations/résultats/comparaison_canaris.html): for each canary of
# DATASETS (the others than marron1, whose studies are done), the reservoirs MODEL of SIZES neurons, with and without
# leak, on every input of the prediction of the next phrase:
#   - the audio (canopy.studies.next_phrase);
#   - the labels of the phrases, with and without their durations (canopy.studies.next_phrase.phrase_labels);
#   - the labels of the syllables, in the three variants of canopy.studies.next_phrase.syllable_labels (readout of the
#     syllables read as is or knowing that the phrase changes, readout of the phrases).
# The whole campaign holds on BORA_NODES whole bora nodes and SUROIT_NODES whole suroit nodes at most (sbatch
# --exclusive, one job array per kind of node, BORA_NODES and SUROIT_NODES jobs at once), one study per node with as
# many workers as its memory allows (CANOPY_WORKERS=auto, CANOPY_WORKER_MEM_GB from the size of the inputs of the canary):
#   1. the studies, the longest first, split between the two arrays (each line of a task file sets its study,
#      CANOPY_TASK, and its variables);
#   2. the merges of their parts into the database of each canary (one small job);
#   3. the final evaluations on the test songs (NB_SEEDS seeds), on the same nodes: one job per condition of the audio
#      (mfcc and each size), per canary and variant of the labels and of the syllables;
#   4. the merges of the evaluations of the audio (one small job).
# Run from the root of a checkout of canopy with, for each canary, its MFCC cache and its annotations
# (canopy/datasets/data/<dataset>/mfcc_no_floor.pkl and *.csv, no audio) and its syllable counts
# (outputs/next_phrase/syllable_labels/analysis/<dataset>_syllable_counts.csv, canopy.studies.next_phrase.syllable_labels.segmentation).
# AUDIO=0: the canaries of annotations without audio (cohen2020_1 to 3), the labels and the syllables only, no MFCC cache.
#   [DATASETS="llb3 llb11"] [MODEL=random_ei] [SIZES="500 1000"] [NB_SEEDS=10] [BORA_NODES=4] [SUROIT_NODES=4]
#       [AUDIO=1] [BEGIN=now] bash slurm/submit_canaries.sh
set -euo pipefail
read -r -a DATASETS <<< "${DATASETS:-llb11 llb3 llb16 markowitz5 markowitz4 markowitz6 markowitz3 markowitz2 markowitz1}"
read -r -a SIZES <<< "${SIZES:-1000 500}"
MODEL=${MODEL:-random_ei}
NB_SEEDS=${NB_SEEDS:-10}
AUDIO=${AUDIO:-1}
SIZE_LIST=$(IFS=,; echo "${SIZES[*]}")
cd "$(dirname "$0")/.."
mkdir -p slurm/logs slurm/tasks
for dataset in "${DATASETS[@]}"; do
    [ "$AUDIO" = 0 ] || [ -f "canopy/datasets/data/$dataset/mfcc_no_floor.pkl" ] || { echo "canopy/datasets/data/$dataset/mfcc_no_floor.pkl missing" >&2; exit 1; }
    [ -f "outputs/next_phrase/syllable_labels/analysis/${dataset}_syllable_counts.csv" ] || { echo "${dataset}_syllable_counts.csv missing" >&2; exit 1; }
done
stamp=$(date +%Y%m%d_%H%M%S)
SYLLABLE_VARIANTS=("CANOPY_SYLLABLE_READOUT=syllables CANOPY_SYLLABLE_SCORE=raw"
                   "CANOPY_SYLLABLE_READOUT=syllables CANOPY_SYLLABLE_SCORE=change_known"
                   "CANOPY_SYLLABLE_READOUT=phrases CANOPY_SYLLABLE_SCORE=raw")

# job arrays of the tasks of the file $1, its lines split between bora and suroit (one in two), on whole nodes; $2: name,
# $3: sbatch options of the dependency; prints the ids of the two arrays, "bora:suroit"
arrays() {
    local ids=() kind nodes part n
    for kind in bora suroit; do
        nodes=$([ $kind = bora ] && echo "${BORA_NODES:-4}" || echo "${SUROIT_NODES:-4}")
        part="${1%.txt}_$kind.txt"
        awk -v k=$([ $kind = bora ] && echo 1 || echo 0) 'NR % 2 == k' "$1" > "$part"
        n=$(wc -l < "$part")
        ids+=("$(sbatch --parsable --constraint=$kind --exclusive --mem=0 --time=2-00:00:00 --begin="${BEGIN:-now}" $3 \
            --array=0-$((n - 1))%$nodes --job-name="canaries-$2" \
            --export=ALL,CANOPY_TASK_FILE="$part",CANOPY_WORKERS=auto slurm/canary.sbatch)")
    done
    echo "${ids[0]}:${ids[1]}"
}

# 1. the studies, the longest first: the audio (memory of a worker: 11 GB for the 188 MB of MFCC of marron1 at 1000
#    neurons, in proportion), the syllables (12 GB for the 112 790 syllables of marron1), then the labels
STUDIES=slurm/tasks/canaries_studies_$stamp.txt
{
    [ "$AUDIO" = 0 ] || for size in "${SIZES[@]}"; do for dataset in "${DATASETS[@]}"; do for leak in 1 0; do
        bytes=$(stat -c %s "canopy/datasets/data/$dataset/mfcc_no_floor.pkl")
        memory=$(( (11 * bytes + 187999999) / 188000000 )); [ "$memory" -ge 11 ] || memory=11
        echo "$MODEL $size CANOPY_TASK=next_phrase CANOPY_DATASET=$dataset CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKER_MEM_GB=$memory"
    done; done; done
    for size in "${SIZES[@]}"; do for dataset in "${DATASETS[@]}"; do for variant in "${SYLLABLE_VARIANTS[@]}"; do for leak in 1 0; do
        syllables=$(awk -F, 'NR > 1 {n += $6} END {print n}' "outputs/next_phrase/syllable_labels/analysis/${dataset}_syllable_counts.csv")
        memory=$(( (12 * syllables + 112789) / 112790 )); [ "$memory" -ge 12 ] || memory=12
        echo "$MODEL $size CANOPY_TASK=next_syllable CANOPY_DATASET=$dataset $variant CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKER_MEM_GB=$memory"
    done; done; done; done
    for size in "${SIZES[@]}"; do for dataset in "${DATASETS[@]}"; do for durations in 0 1; do for leak in 1 0; do
        echo "$MODEL $size CANOPY_TASK=next_phrase_labels CANOPY_DATASET=$dataset CANOPY_LABELS_WITH_DURATIONS=$durations CANOPY_LEAKY_RESERVOIRS=$leak"
    done; done; done; done
} > "$STUDIES"
studies=$(arrays "$STUDIES" studies "")
echo "studies: arrays ${studies/:/ and } ($(wc -l < "$STUDIES") studies, $STUDIES)"

# 2. the merges of the parts of each canary into its databases, after both arrays
merge=$(sbatch --parsable --constraint="bora|suroit" --cpus-per-task=1 --mem=8G --time=02:00:00 \
    --dependency=afterany:${studies/:/:} --job-name=canaries-merge-studies --output=slurm/logs/%x-%j.out \
    --wrap="for dataset in ${DATASETS[*]}; do for study in $([ "$AUDIO" = 0 ] || echo next_phrase) next_phrase_labels next_syllable; do CANOPY_DATASET=\$dataset bash slurm/merge_studies.sh \$study; done; done")
echo "merges of the studies: job $merge"

# 3. the final evaluations, one process per node (all its cores)
EVALUATIONS=slurm/tasks/canaries_evaluations_$stamp.txt
{
    [ "$AUDIO" = 0 ] || for dataset in "${DATASETS[@]}"; do for leak in 1 0; do for size in "${SIZES[@]}"; do
        echo "$MODEL $size CANOPY_JOB_MODE=next_phrase CANOPY_DATASET=$dataset CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1"
    done; echo "mfcc 0 CANOPY_JOB_MODE=next_phrase CANOPY_DATASET=$dataset CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1"; done; done
    for dataset in "${DATASETS[@]}"; do for variant in "${SYLLABLE_VARIANTS[@]}"; do for leak in 1 0; do
        echo "$SIZE_LIST $NB_SEEDS CANOPY_JOB_MODE=next_syllable CANOPY_DATASET=$dataset $variant CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1"
    done; done; done
    for dataset in "${DATASETS[@]}"; do for durations in 0 1; do for leak in 1 0; do
        echo "$SIZE_LIST $NB_SEEDS CANOPY_JOB_MODE=next_phrase_labels CANOPY_DATASET=$dataset CANOPY_LABELS_WITH_DURATIONS=$durations CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1"
    done; done; done
} > "$EVALUATIONS"
evaluations=$(arrays "$EVALUATIONS" evaluations "--dependency=afterok:$merge")
echo "evaluations: arrays ${evaluations/:/ and } ($(wc -l < "$EVALUATIONS") jobs, $EVALUATIONS)"

# 4. the merges of the evaluations of the audio (one part per condition, canopy.studies.next_phrase.audio.evaluation merge)
[ "$AUDIO" = 1 ] || exit 0
final=$(sbatch --parsable --constraint="bora|suroit" --cpus-per-task=1 --mem=8G --time=01:00:00 \
    --dependency=afterany:${evaluations/:/:} --job-name=canaries-merge-evaluations --output=slurm/logs/%x-%j.out \
    --wrap="module load micromamba; export MAMBA_ROOT_PREFIX=\$HOME/micromamba; eval \"\$(micromamba shell hook -s bash)\"; micromamba activate hag_env; export PYTHONPATH=\$PWD:\${HAG_DIR:-\$HOME/hag_core}; for dataset in ${DATASETS[*]}; do for leak in 1 0; do CANOPY_DATASET=\$dataset CANOPY_LEAKY_RESERVOIRS=\$leak python -m canopy.studies.next_phrase.audio.evaluation merge; done; done")
echo "merges of the evaluations of the audio: job $final"
