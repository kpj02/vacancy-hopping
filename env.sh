# Use the environment that setup.sh created:  source env.sh

# Only conda comes from a module (Arrhenius GPU partition); everything else
# is in ./env. Do not also load the Python/PyTorch/PLUMED modules: their
# PYTHONPATH would mix other builds of the same packages into ./env.
command -v conda >/dev/null || module load GPU/Miniforge/26.9.4-1-eb
eval "$(conda shell.bash hook)"
env_dir="$(dirname "${BASH_SOURCE[0]}")/env"
if [ -d "$env_dir" ]; then conda activate "$env_dir"; fi
