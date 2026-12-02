# Use the environment that setup.sh created:  source env.sh

# TODO for Arrhenius: the name of the conda module (`module avail`; at NSC
# it is Miniforge/<version>).
command -v conda >/dev/null || module load Miniforge
eval "$(conda shell.bash hook)"
env_dir="$(dirname "${BASH_SOURCE[0]}")/env"
if [ -d "$env_dir" ]; then conda activate "$env_dir"; fi
