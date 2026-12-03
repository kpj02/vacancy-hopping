# Vacancy hop in silicon with metadynamics

One atom next to a vacancy in diamond-lattice silicon hops into it. Forces
come from the MACE-MPA-0 machine-learned potential, the bias from PLUMED,
and ASE ties them together through `ase.calculators.plumed`. The cell has 64
sites and 63 atoms. The collective variable λ goes from 0 (before the hop) to
1 (after); see `common.py`.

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

- `prepare.py`: MACE lattice constant, relaxed cells before and after the
  hop, and which atoms define λ (`prep/hop.json`).
- `neb.py`: minimum-energy path and 0 K energy barrier (`neb/neb.json`).
- `run_metad.py`: Langevin MD with MACE forces plus a well-tempered PLUMED
  bias on λ.
- `plot_fes.py`: bias at several times, free energy F(λ) against the NEB
  path, and checks (`<outdir>/fes.png`). It does not need MACE, so it also
  runs on a laptop with the results copied there.
