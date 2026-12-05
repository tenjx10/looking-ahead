#!/bin/bash -l
#$ -P cs599b1
#$ -N run_prompts
#$ -l h_rt=04:00:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=24G
#$ -j y
#$ -o /projectnb/cs599b1/students/$USER/lookahead/logs/
 
# Usage (from the repo root): qsub jobs/run_prompts.sh --model Qwen3.5-4B --start 30 --limit 70 --tag main
 
module load miniconda
conda activate lookahead
source /projectnb/cs599b1/students/$USER/lookahead/env.sh
set -e
cd $LA/repo
python -u -m scripts.run_prompts "$@"

