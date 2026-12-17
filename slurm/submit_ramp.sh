#!/bin/bash
# Prediction of the next phrase with ramp targets on PlaFRIM (canopy.studies.next_phrase.ramp): for the canary
# CANOPY_DATASET (default marron1, with its calls: CANOPY_WITH_CALLS=1), the reservoirs MODELS of SIZES neurons, with and
# without leak (LEAKS), and the readouts READOUTS: "all" (the ramps of all the classes), "end" (the ramp of END alone,
# CANOPY_RAMP_END_ONLY=1), "all_last" and "end_last" (the same two with the ramp of END along the last phrase only,
# CANOPY_RAMP_END_LAST_PHRASE=1):
#   1. the studies, one job each on NODES zonda nodes at most (16 cores, 8 workers);
#   2. the merge of their parts into the database of the canary (one small job);
#   3. the evaluations on the test songs (NB_SEEDS seeds), one job per readout and leak, for all the sizes.
# CANOPY_FLOOR_BAND_GAIN applies as in the audio study.
# Run from the root of a checkout of canopy with the audio of the canary (canopy/datasets/data/<dataset>/audio):
#   [MODELS="random_ei"] [SIZES="500 1000"] [LEAKS="1 0"] [READOUTS="all end all_last end_last"] [NB_SEEDS=10] [NODES=4] [BEGIN=now] bash slurm/submit_ramp.sh
set -euo pipefail
read -r -a MODELS <<< "${MODELS:-random_ei}"
read -r -a SIZES <<< "${SIZES:-1000 500}"
read -r -a LEAKS <<< "${LEAKS:-1 0}"
read -r -a READOUTS <<< "${READOUTS:-all}"
# the variables of the study of each readout
VARIABLES=()
for readout in "${READOUTS[@]}"; do
    case "$readout" in
        all) VARIABLES+=("CANOPY_RAMP_END_ONLY=0 CANOPY_RAMP_END_LAST_PHRASE=0") ;;
        end) VARIABLES+=("CANOPY_RAMP_END_ONLY=1 CANOPY_RAMP_END_LAST_PHRASE=0") ;;
        all_last) VARIABLES+=("CANOPY_RAMP_END_ONLY=0 CANOPY_RAMP_END_LAST_PHRASE=1") ;;
        end_last) VARIABLES+=("CANOPY_RAMP_END_ONLY=1 CANOPY_RAMP_END_LAST_PHRASE=1") ;;
        *) echo "unknown readout $readout (all, end, all_last, end_last)" >&2; exit 1 ;;
    esac
done
NB_SEEDS=${NB_SEEDS:-10}
NODES=${NODES:-4}
SIZE_LIST=$(IFS=,; echo "${SIZES[*]}")
export CANOPY_DATASET=${CANOPY_DATASET:-marron1}
if [ "$CANOPY_DATASET" = marron1 ]; then export CANOPY_WITH_CALLS=${CANOPY_WITH_CALLS:-1}; fi
cd "$(dirname "$0")/.."
mkdir -p slurm/logs slurm/tasks
stamp=$(date +%Y%m%d_%H%M%S)

# 1. the studies
STUDIES=slurm/tasks/ramp_studies_$stamp.txt
for size in "${SIZES[@]}"; do for model in "${MODELS[@]}"; do for leak in "${LEAKS[@]}"; do for variables in "${VARIABLES[@]}"; do
    echo "$model $size CANOPY_TASK=next_phrase_ramp CANOPY_LEAKY_RESERVOIRS=$leak $variables"
done; done; done; done > "$STUDIES"
n=$(wc -l < "$STUDIES")
studies=$(sbatch --parsable --constraint=zonda --cpus-per-task=16 --mem=96G --time=1-00:00:00 --begin="${BEGIN:-now}" \
    --array=0-$((n - 1))%$NODES --job-name=ramp-studies \
    --export=ALL,CANOPY_TASK_FILE="$STUDIES",CANOPY_WORKERS=8 slurm/canary.sbatch)
echo "studies: array $studies ($n studies, $STUDIES)"

# 2. the merge of the parts into the database of the canary, after the array
merge=$(sbatch --parsable --constraint=zonda --cpus-per-task=1 --mem=8G --time=01:00:00 \
    --dependency=afterany:$studies --job-name=ramp-merge-studies --output=slurm/logs/%x-%j.out \
    --export=ALL --wrap="bash slurm/merge_studies.sh next_phrase_ramp")
echo "merge of the studies: job $merge"

# 3. the evaluations, all the sizes of a readout and a leak in one job
EVALUATIONS=slurm/tasks/ramp_evaluations_$stamp.txt
for variables in "${VARIABLES[@]}"; do for leak in "${LEAKS[@]}"; do
    echo "$SIZE_LIST $NB_SEEDS CANOPY_JOB_MODE=next_phrase_ramp CANOPY_LEAKY_RESERVOIRS=$leak CANOPY_WORKERS=1 $variables"
done; done > "$EVALUATIONS"
n=$(wc -l < "$EVALUATIONS")
evaluations=$(sbatch --parsable --constraint=zonda --cpus-per-task=8 --mem=32G --time=12:00:00 \
    --dependency=afterok:$merge --array=0-$((n - 1))%$NODES --job-name=ramp-evaluations \
    --export=ALL,CANOPY_TASK_FILE="$EVALUATIONS" slurm/canary.sbatch)
echo "evaluations: array $evaluations ($n jobs, $EVALUATIONS)"
