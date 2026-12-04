#!/bin/bash -l
#$ -P cs599b1
#$ -N run_updates
#$ -l h_rt=08:00:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=24G
#$ -j y
#$ -o /projectnb/cs599b1/students/$USER/lookahead/logs/

# usage (from the repo root): qsub jobs/run_updates.sh --lr 3e-4 --steps 20 --limit 30
module load miniconda
conda activate lookahead
source /projectnb/cs599b1/students/$USER/lookahead/env.sh
set -e
cd $LA/repo
python -u -m scripts.run_updates "$@"

