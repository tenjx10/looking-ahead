#!/bin/bash -l
#$ -P cs599b1
#$ -N check_qwen
#$ -l h_rt=00:30:00
#$ -pe omp 4
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_memory=24G
#$ -j y
#$ -o /projectnb/cs599b1/students/$USER/lookahead/logs/

module load miniconda
conda activate lookahead
source /projectnb/cs599b1/students/$USER/lookahead/env.sh
cd $LA/repo
python scripts/check_qwen.py "${1:-Qwen3.5-0.8B}"
