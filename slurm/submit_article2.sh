#!/bin/bash
# The analyses of the article 2 (articles/article2_groove) that need the MFCC of a canary, on PlaFRIM, for the canaries
# whose audio is not public (markowitz1 to 6, shared by their authors; the other four were run on 2026-12-19): one job
# per canary, its analyses one after the other (canopy.studies.next_phrase.analysis):
#   - anticipation: the prediction before the end of the phrase, the predictions point by point of the network on the
#     audio with the annotated and the corrected prediction points (3 seeds, about 1 h for the largest canary);
#   - branch_points: the acoustic features at the branch points (without the rhythm of the syllables if the checkout has
#     no audio: the MFCC cache is enough for the rest);
#   - context_tests sound: the dependence of the mean MFCC of a phrase on its context, all the songs;
#   - splits: the gain of the audio with whole days in test;
#   - context_tests reservoir: the same tests on the units of the network (test songs).
# Run from the root of a checkout of canopy with, for each canary, its MFCC cache and its annotations
# (canopy/datasets/data/<dataset>/mfcc_no_floor.pkl and *.csv) and the Optuna databases of the studies (Git LFS). The
# results are written in outputs/next_phrase/audio/analysis/; then, on any machine:
#   python -m canopy.studies.next_phrase.analysis.comparisons
#   python articles/article2_groove/article_data.py && CANOPY_WITH_CALLS=1 python articles/article2_groove/figures.py
#   [DATASETS="markowitz1 markowitz2"] [CONSTRAINT=bora] bash slurm/submit_article2.sh
set -euo pipefail
read -r -a DATASETS <<< "${DATASETS:-markowitz1 markowitz2 markowitz3 markowitz4 markowitz5 markowitz6}"
cd "$(dirname "$0")/.."
mkdir -p slurm/logs
for dataset in "${DATASETS[@]}"; do
    [ -f "canopy/datasets/data/$dataset/mfcc_no_floor.pkl" ] || { echo "canopy/datasets/data/$dataset/mfcc_no_floor.pkl missing" >&2; exit 1; }
    sbatch --job-name="article2-$dataset" --constraint="${CONSTRAINT:-bora}" --cpus-per-task=8 --mem=32G --time=12:00:00 \
        --output="slurm/logs/article2_${dataset}_%j.out" \
        --export=ALL,CANOPY_DATASET="$dataset",OPENBLAS_NUM_THREADS=1,OMP_NUM_THREADS=1 \
        --wrap="set -e; export PYTHONPATH=\$PWD:\${HAG_DIR:-\$HOME/hag_core}
CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.anticipation
python -m canopy.studies.next_phrase.analysis.branch_points
CANOPY_CLEAN_BOUNDARIES=1 python -m canopy.studies.next_phrase.analysis.context_tests sound
CANOPY_LEAKY_RESERVOIRS=1 python -m canopy.studies.next_phrase.analysis.splits
CANOPY_LEAKY_RESERVOIRS=1 CANOPY_CLEAN_BOUNDARIES=1 python -m canopy.studies.next_phrase.analysis.context_tests reservoir"
done
