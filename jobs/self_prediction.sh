#!/bin/bash -l

#$ -P cs599b1
#$ -N self_prediction
#$ -V
#$ -l h_rt=02:00:00
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -pe omp 4
#$ -j y
#$ -cwd

set -e

module load miniconda
conda activate lookahead

cd /projectnb/cs599b1/students/ecapp/lookahead/repo

python -u -m scripts.run_self_prediction
