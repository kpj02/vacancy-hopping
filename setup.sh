#!/bin/bash
# One-time setup: create the conda environment in ./env and download the
# MACE model to ./models (to start over: rm -rf env models). Needs internet.
#
# Run it on the same kind of node as the jobs: the GPU nodes of Arrhenius
# are ARM (aarch64), and an environment created on an x86 login node does
# not run there.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source env.sh

# Download caches go to .cache here, deleted at the end, instead of to
# ~/.conda/pkgs and ~/.cache/pip in the home directory.
export CONDA_PKGS_DIRS=$PWD/.cache/conda PIP_CACHE_DIR=$PWD/.cache/pip
trap 'rm -rf .cache' EXIT
# Lets conda pick the CUDA build of PyTorch even on a node without a GPU.
export CONDA_OVERRIDE_CUDA=12.9
conda env create --prefix ./env --file environment.yml
model=models/mace-mpa-0-medium.model
[ -f $model ] || curl --fail --location --create-dirs --output $model \
    https://github.com/ACEsuit/mace-mp/releases/download/mace_mpa_0/mace-mpa-0-medium.model

conda activate ./env
python -c "import plumed, torch, mace; plumed.Plumed(); \
print('CUDA available:', torch.cuda.is_available(), '(False on a node without a GPU)')"
