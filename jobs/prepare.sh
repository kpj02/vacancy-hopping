#!/bin/bash
# Relax the vacancy (prepare.py), then compute the NEB path (neb.py). The
# first time, it also runs setup.sh. Submit from the repository directory:
#
#     sbatch jobs/prepare.sh
#
#SBATCH --job-name=si-prepare
#SBATCH --account=your-project
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -eo pipefail
[ -d env ] || ./setup.sh  # needs internet access on the compute node
source env.sh
python prepare.py
python neb.py
