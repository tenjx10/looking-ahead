#!/bin/bash -l
#$ -P cs599b1
#$ -N cross_prediction
#$ -l h_rt=08:00:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=24G
#$ -j y
#$ -o /projectnb/cs599b1/students/$USER/lookahead/logs/

# One predictor per job; pass both target-result files to reuse the loaded model.
# qsub -o "$LA/logs" jobs/cross_prediction.sh --predictor Llama-3.1-8B-Instruct --target-results ...
set -e
module load miniconda
conda activate lookahead
source /projectnb/cs599b1/students/$USER/lookahead/env.sh
cd "$LA/repo"
python -u -m scripts.run_cross_prediction "$@"
