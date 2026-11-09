#!/bin/bash -l

#$ -P cs599b1
#$ -N self_prediction
#$ -l h_rt=02:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -l gpu_memory=24G
#$ -j y
#$ -o /projectnb/cs599b1/students/$USER/lookahead/logs/

set -e

module load miniconda
conda activate lookahead

source /projectnb/cs599b1/students/$USER/lookahead/env.sh
cd $LA/repo

python -u -m scripts.run_self_prediction
