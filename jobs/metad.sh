#!/bin/bash
# Metadynamics run (run_metad.py) followed by its analysis (plot_fes.py).
# Submit from the repository directory; the first argument is the output
# directory, the rest is passed on to run_metad.py:
#
#     sbatch jobs/metad.sh metad_300K
#     sbatch jobs/metad.sh metad_600K --temperature 600
#
#SBATCH --job-name=si-metad
#SBATCH --account=your-project
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -eo pipefail
source env.sh
outdir=${1:-metad}
shift || true
python run_metad.py --outdir "$outdir" "$@"
python plot_fes.py --outdir "$outdir"
