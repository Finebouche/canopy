#!/bin/bash
# Full canary experiment (default: the phrase boundaries, canopy.studies.phrase_boundaries.study and
# canopy.studies.phrase_boundaries.evaluation), run from the root of a checkout of canopy:
#   1. optimization of the pure models (canopy.models.reservoirs.PURE_MODELS) at each size of SIZES, job array;
#   2. final evaluation with NB_SEEDS seeds and the paired comparisons (after 1), the hybrids <hag>+<esn> of each size
#      combining the parts optimized alone at half the size (they are not optimized).
# CANOPY_N_TRIALS trials per study (Optuna, TPE; canopy.settings). With CANOPY_TASK=syllables, the studies optimize
# the frame accuracy of the syllable classification ("syllables_<model>_<size>") and the final evaluation is
# slurm/submit_syllables.sh.
# With CANOPY_TASK=next_phrase, they optimize the accuracy of the prediction of the next phrase
# ("next_phrase_<model>_<size>") and the final evaluation is slurm/submit_next_phrase.sh.
# With CANOPY_SEARCH_INPUT_GAINS=1 (syllables), the gain of each group of input features is searched too, and with
# CANOPY_LEAKY_RESERVOIRS=1 (syllables, next_phrase), the leak rate of each reservoir.
# With CANOPY_DATASET=llb3 (next_phrase only), the studies run on the songs of the canary llb3 (canopy.settings): its
# annotations and its MFCC cache, canopy/datasets/data/llb3/*.csv and mfcc_no_floor.pkl, must be in the checkout.
# BEGIN: start of the studies (sbatch --begin, e.g. 20:00, the PlaFRIM charter; default now).
# Usage: [CANOPY_TASK=syllables|next_phrase] [CANOPY_DATASET=llb3] [CANOPY_SEARCH_INPUT_GAINS=1]
#        [CANOPY_LEAKY_RESERVOIRS=1] [PURE="..."] [SIZES="..."] [CONSTRAINT="bora|suroit"] [BEGIN=20:00] bash slurm/submit_canary.sh
set -euo pipefail
NB_SEEDS=${NB_SEEDS:-10}
MAX_RUNNING=${MAX_RUNNING:-12}
read -r -a SIZES <<< "${SIZES:-250 500 1000}"
# models (space-separated list, PURE environment variable)
read -r -a PURE <<< "${PURE:-mean_hag var_hag random_ee random_ee_dense}"
NODES=(--constraint="${CONSTRAINT:-zen4|zen3|zonda}" --exclude="sirocco[21-25],enbata[01-02]")  # (CONSTRAINT: the nodes)
cd "$(dirname "$0")/.."
mkdir -p slurm/logs slurm/tasks

# the MFCC caches, once, before the jobs (canopy/datasets/data/marron1/boundary_features_44100.pkl, and ..._no_floor.pkl of the
# next-phrase prediction)
set +u
module load micromamba
export MAMBA_ROOT_PREFIX=$HOME/micromamba
eval "$(micromamba shell hook -s bash)"
micromamba activate hag_env
set -u
if [ "${CANOPY_DATASET:-marron1}" = marron1 ]; then
    PYTHONPATH=$PWD:${HAG_DIR:-$HOME/hag_core} python -c "from canopy.common import load_dataset; load_dataset(); load_dataset(top_db=None)" > /dev/null
else  # (another canary: its cache must be there, no audio on PlaFRIM)
    PYTHONPATH=$PWD:${HAG_DIR:-$HOME/hag_core} python -c "from canopy.common import load_dataset; load_dataset(top_db=None, dataset='$CANOPY_DATASET')" > /dev/null
fi

stamp=$(date +%Y%m%d_%H%M%S)
PURE_TASKS=slurm/tasks/canary_pure_$stamp.txt
for size in "${SIZES[@]}"; do for model in "${PURE[@]}"; do echo "$model $size"; done; done > "$PURE_TASKS"

n=$(wc -l < "$PURE_TASKS")
pure=$(sbatch --parsable "${NODES[@]}" --begin="${BEGIN:-now}" --array=0-$((n - 1))%$MAX_RUNNING --job-name=canary-pure \
    --export=ALL,CANOPY_TASK_FILE="$PURE_TASKS" slurm/canary.sbatch)
echo "pure models: job array $pure ($n studies, $PURE_TASKS)"

if [ "${CANOPY_TASK:-boundaries}" = syllables ]; then
    # syllable classification: one job per condition, submitted once the studies exist (slurm/submit_syllables.sh)
    evaluation=$(sbatch --parsable "${NODES[@]}" --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterok:$pure \
        --job-name=submit-syllables --output=slurm/logs/%x-%j.out --wrap="bash slurm/merge_studies.sh syllables_classification; bash slurm/submit_syllables.sh $(IFS=,; echo "${SIZES[*]}") $NB_SEEDS")
    echo "final evaluation (syllable classification, one job per condition): submitted by job $evaluation, after $pure"
elif [ "${CANOPY_TASK:-boundaries}" = next_phrase ]; then
    evaluation=$(sbatch --parsable "${NODES[@]}" --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterok:$pure \
        --job-name=submit-next-phrase --output=slurm/logs/%x-%j.out --wrap="bash slurm/merge_studies.sh next_phrase; bash slurm/submit_next_phrase.sh $(IFS=,; echo "${SIZES[*]}") $NB_SEEDS")
    echo "final evaluation (next phrase, one job per condition): submitted by job $evaluation, after $pure"
else
    merge=$(sbatch --parsable "${NODES[@]}" --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency=afterok:$pure \
        --job-name=merge-studies --output=slurm/logs/%x-%j.out --wrap="bash slurm/merge_studies.sh phrase_boundaries")
    evaluation=$(sbatch --parsable "${NODES[@]}" --job-name=canary-evaluate --dependency=afterok:$merge \
        --export=ALL,CANOPY_JOB_MODE=evaluate,CANOPY_WORKERS=1 --output=slurm/logs/%x-%j.out \
        slurm/canary.sbatch "$(IFS=,; echo "${SIZES[*]}")" "$NB_SEEDS")
    echo "final evaluation: job $evaluation, after $pure"
fi
