#!/bin/bash -l
#$ -P cs599b1
#$ -N analyze_cross
#$ -l h_rt=01:00:00
#$ -j y

# Submit after prediction jobs finish:
# qsub -o "$LA/logs" jobs/analyze_cross_prediction.sh --target-results ... --predictions ...
# CPU only; the scheduler's default single slot is sufficient.
set -e
module load miniconda
conda activate lookahead
source "/projectnb/cs599b1/students/$USER/lookahead/env.sh"
cd "$LA/repo"
python -u -m scripts.analyze_cross_prediction "$@"
