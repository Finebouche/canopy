#!/bin/bash
# Comparison of the Optuna samplers on the next phrase (canopy.studies.next_phrase.samplers.study) on PlaFRIM: one job
# per study (a sampler, a repetition, a pure model, a size; job array), every sampler with the same 8 workers of 2
# threads, then the merge of their parts into outputs/next_phrase/samplers/hpo/marron1_db.sqlite3. Run from the root of
# a checkout of canopy with the MFCC cache and the annotations:
#   [CANOPY_WITH_CALLS=1] [CANOPY_LEAKY_RESERVOIRS=1] [SAMPLERS="tpe random cmaes"] [REPEATS=5] [PURE="..."] [SIZES=500]
#       [MAX_RUNNING=12] [CONSTRAINT="zonda|bora"] [BEGIN=20:00] bash slurm/submit_samplers.sh
# (BEGIN: start of the studies, sbatch --begin, default now)
# A study of 400 trials at 500 neurons: about 10 to 12 hours of worker, 1 h 30 with 8 workers.
set -euo pipefail
read -r -a SAMPLERS <<< "${SAMPLERS:-tpe random cmaes}"
read -r -a SIZES <<< "${SIZES:-500}"
read -r -a PURE <<< "${PURE:-mean_hag var_hag random_ee random_ei}"
REPEATS=${REPEATS:-5}
NODES=(--constraint="${CONSTRAINT:-zonda|bora}")  # CPU nodes, no GPU nor big memory
cd "$(dirname "$0")/.."
mkdir -p slurm/logs slurm/tasks

TASKS=slurm/tasks/samplers_$(date +%Y%m%d_%H%M%S).txt
for size in "${SIZES[@]}"; do for model in "${PURE[@]}"; do for ((repeat = 0; repeat < REPEATS; repeat++)); do
    for sampler in "${SAMPLERS[@]}"; do echo "$model $size CANOPY_SAMPLER=$sampler CANOPY_SAMPLER_REPEAT=$repeat"; done
done; done; done > "$TASKS"
n=$(wc -l < "$TASKS")
studies=$(sbatch --parsable "${NODES[@]}" --cpus-per-task=16 --mem=64G --time=12:00:00 --begin="${BEGIN:-now}" \
    --array=0-$((n - 1))%"${MAX_RUNNING:-12}" --job-name=samplers \
    --export=ALL,CANOPY_TASK=next_phrase_samplers,CANOPY_WORKERS=8,CANOPY_TASK_FILE="$TASKS" slurm/canary.sbatch)
echo "studies: job array $studies ($n studies, $TASKS)"
merge=$(sbatch --parsable "${NODES[@]}" --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterany:$studies \
    --job-name=samplers-merge --output=slurm/logs/%x-%j.out --wrap="bash slurm/merge_studies.sh next_phrase_samplers")
echo "merge of the studies: job $merge (after $studies)"
