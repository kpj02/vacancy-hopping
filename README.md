# Vacancy migration in silicon with metadynamics

A vacancy in diamond-lattice silicon moves between lattice sites. Forces
come from the MACE-MPA-0 machine-learned potential, the bias from PLUMED,
and ASE ties them together through `ase.calculators.plumed`. The cell has 64
sites and 63 atoms. The collective variable is the position of the vacancy
projected on the (001) plane, from smooth occupancies of the vacant site and
its four neighbour sites, so any neighbour may hop; see `common.py`.

## Setup

```bash
./setup.sh          # once: conda env in ./env, MACE model in ./models
source env.sh       # in every new shell
```

Clone the repository into project storage, not the home directory: the
environment and the model (several GB) are created inside it.

`setup.sh` needs internet access. Run it on the same kind of node as the
jobs: the GPU nodes on Arrhenius are ARM (aarch64), and an environment
created on an x86 node will not run there.

The job scripts use `your-project` as a stand-in Slurm account. Replace it,
or override it without editing: `export SBATCH_ACCOUNT=<account>` once in
your shell profile, or `sbatch --account=<account> jobs/prepare.sh`.

## Running

From this directory:

```bash
sbatch jobs/prepare.sh                  # prepare.py + neb.py -> prep/, neb/
sbatch jobs/metad.sh metad_300K         # run_metad.py + plot_fes.py
sbatch jobs/metad.sh metad_600K --temperature 600
```

- `prepare.py`: lattice constant, relaxed cells before and after one
  hop, and the atoms and site weights that define the vacancy position
  (`prep/vacancy.json`).
- `neb.py`: minimum-energy path and 0 K energy barrier of one hop
  (`neb/neb.json`).
- `run_metad.py`: Langevin MD with MACE (or SW) forces plus a well-tempered
  PLUMED bias on the vacancy position (x, y), and a wall that keeps the
  vacancy on the five tracked sites.
- `plot_fes.py`: where the vacancy went, the free energy F(x, y) with the
  NEB path, the bias at several times, where the atoms around the vacancy
  went in 2D and 3D, and checks (`<outdir>/fes.png`, `bias.png`,
  `bias3d.png`, `atoms.png`, `sites3d.png`). It does not need MACE, so it
  also runs on a laptop with the results copied there.

## Testing without a GPU

`prepare.py --potential sw` uses the cheap Stillinger-Weber potential (from
matscipy) instead of MACE; `neb.py` and `run_metad.py` then use it too. The
whole chain runs on a laptop in a small environment without PyTorch:

```bash
conda create -n vacancy-test -c conda-forge python=3.13 ase matplotlib-base \
    "plumed=*=nompi*" py-plumed matscipy
conda activate vacancy-test
python prepare.py --potential sw
python neb.py
python run_metad.py --outdir test_sw --steps 20000
python plot_fes.py --outdir test_sw
```
