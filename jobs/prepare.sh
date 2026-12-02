#!/bin/bash
# Relax the vacancy (prepare.py), then compute the NEB path (neb.py).
# Submit from the vacancy/ directory:
#
#     sbatch jobs/prepare.sh
#
# TODO for Arrhenius: your NAISS project, and check the partition name and
# how GPUs are requested in the user documentation.
#SBATCH --job-name=si-prepare
#SBATCH --account=naiss20XX-X-XXX
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -eo pipefail
source env.sh
python prepare.py
python neb.py
