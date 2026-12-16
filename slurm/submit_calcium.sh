#!/bin/bash
# Reservoirs driven by the calcium signals of the HVC neurons of Cohen et al. 2020 on PlaFRIM
# (canopy.studies.next_phrase.calcium): for each imaged canary of DATASETS, the reservoirs MODEL of SIZES neurons, with
# and without leak, their readout with and without the labels of the last two phrases (CANOPY_CALCIUM_WITH_LABELS):
#   1. the studies, one job each on NODES zonda nodes at most (16 cores, 8 workers), the largest canary first;
#   2. the merge of their parts into the database of each canary (one small job);
#   3. the evaluations on the days kept out of the studies (NB_SEEDS seeds), one job per canary, input and leak, for all
#      the sizes.
# Run from the root of a checkout of canopy with, for each canary, its annotations and its signals
# (canopy/datasets/data/<dataset>/*.csv and dff/, canopy.datasets.convert_cohen2020):
#   [DATASETS="cohen2020_1"] [MODEL=random_ei] [SIZES="500 1000"] [NB_SEEDS=10] [NODES=4] [BEGIN=now] bash slurm/submit_calcium.sh
set -euo pipefail
read -r -a DATASETS <<< "${DATASETS:-cohen2020_1 cohen2020_2 cohen2020_3}"
read -r -a SIZES <<< "${SIZES:-1000 500}"
MODEL=${MODEL:-random_ei}
NB_SEEDS=${NB_SEEDS:-10}
NODES=${NODES:-4}
SIZE_LIST=$(IFS=,; echo "${SIZES[*]}")
cd "$(dirname "$0")/.."
mkdir -p slurm/logs slurm/tasks
for dataset in "${DATASETS[@]}"; do
    [ -f "canopy/datasets/data/$dataset/dff/_recordings.csv" ] || { echo "canopy/datasets/data/$dataset/dff/_recordings.csv missing" >&2; exit 1; }
done
stamp=$(date +%Y%m%d_%H%M%S)

# 1. the studies
STUDIES=slurm/tasks/calcium_studies_$stamp.txt
for dataset in "${DATASETS[@]}"; do for size in "${SIZES[@]}"; do for labels in 0 1; do for leak in 1 0; do
    echo "$MODEL $size CANOPY_TASK=next_phrase_calcium CANOPY_DATASET=$dataset CANOPY_CALCIUM_WITH_LABELS=$labels CANOPY_LEAKY_RESERVOIRS=$leak"
done; done; done; done > "$STUDIES"
n=$(wc -l < "$STUDIES")
studies=$(sbatch --parsable --constraint=zonda --cpus-per-task=16 --mem=48G --time=12:00:00 --begin="${BEGIN:-now}" \
    --array=0-$((n - 1))%$NODES --job-name=calcium-studies \
    --export=ALL,CANOPY_TASK_FILE="$STUDIES",CANOPY_WORKERS=8 slurm/canary.sbatch)
echo "studies: array $studies ($n studies, $STUDIES)"

# 2. the merge of the parts of each canary into its database, after the array
merge=$(sbatch --parsable --constraint=zonda --cpus-per-task=1 --mem=8G --time=01:00:00 \
    --dependency=afterany:$studies --job-name=calcium-merge-studies --output=slurm/logs/%x-%j.out \
    --wrap="for dataset in ${DATASETS[*]}; do CANOPY_DATASET=\$dataset bash slurm/merge_studies.sh next_phrase_calcium; done")
echo "merge of the studies: job $merge"

# 3. the evaluations, all the sizes of a canary, input and leak in one job
EVALUATIONS=slurm/tasks/calcium_evaluations_$stamp.txt
for dataset in "${DATASETS[@]}"; do for labels in 0 1; do for leak in 1 0; do
    echo "$MODEL $SIZE_LIST CANOPY_JOB_MODE=next_phrase_calcium CANOPY_DATASET=$dataset CANOPY_CALCIUM_WITH_LABELS=$labels CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1"
done; done; done > "$EVALUATIONS"
n=$(wc -l < "$EVALUATIONS")
evaluations=$(sbatch --parsable --constraint=zonda --cpus-per-task=8 --mem=24G --time=12:00:00 \
    --dependency=afterok:$merge --array=0-$((n - 1))%$NODES --job-name=calcium-evaluations \
    --export=ALL,CANOPY_TASK_FILE="$EVALUATIONS" slurm/canary.sbatch "$NB_SEEDS")
echo "evaluations: array $evaluations ($n jobs, $EVALUATIONS)"
