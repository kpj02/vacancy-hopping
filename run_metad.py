"""Well-tempered metadynamics of the vacancy hop: Langevin MD with MACE
forces and a PLUMED bias on the hop coordinate lambda (see common.py).
Starts from prep/initial.traj.

    python run_metad.py --outdir metad_300K
    python run_metad.py --outdir metad_600K --temperature 600

Writes to <outdir>/: HILLS and COLVAR (lambda and the bias every 10 steps)
from PLUMED, md.traj and md.log every 100 steps, and params.json.
"""
import argparse
import json
import os

import numpy as np
from ase import units
from ase.calculators.plumed import Plumed
from ase.io import read
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import thermalize_momenta

from common import load_mace, plumed_hop_coordinate

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--temperature', type=float, default=300.0, help='K')
parser.add_argument('--steps', type=int, default=250_000, help='of 2 fs')
parser.add_argument('--height', type=float, default=0.01,
                    help='initial hill height, eV')
parser.add_argument('--sigma', type=float, default=0.02,
                    help='hill width in lambda (1 = one hop, 2.35 Å)')
parser.add_argument('--pace', type=int, default=100,
                    help='steps between hills')
parser.add_argument('--biasfactor', type=float, default=10.0)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--outdir', default='metad')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
with open(f'{args.outdir}/params.json', 'w') as f:
    json.dump(vars(args), f, indent=2)

with open('prep/hop.json') as f:
    hop = json.load(f)
setup = [
    'UNITS LENGTH=A ENERGY=eV',
    *plumed_hop_coordinate(hop),
    f'metad: METAD ARG=lam SIGMA={args.sigma} HEIGHT={args.height} '
    f'PACE={args.pace} BIASFACTOR={args.biasfactor} FILE={args.outdir}/HILLS',
    f'PRINT ARG=lam,metad.bias STRIDE=10 FILE={args.outdir}/COLVAR',
]

atoms = read('prep/initial.traj')
rng = np.random.default_rng(args.seed)
thermalize_momenta(atoms, temperature_K=args.temperature, rng=rng)
dt = 2 * units.fs
with Plumed(calc=load_mace('float32'), input=setup, timestep=dt, atoms=atoms,
            kT=units.kB * args.temperature,
            log=f'{args.outdir}/plumed.log') as atoms.calc:
    # fixcm=False: the crystal may drift as a whole, which lambda ignores.
    Langevin(atoms, timestep=dt, temperature_K=args.temperature,
             friction=0.01 / units.fs, fixcm=False, rng=rng,
             trajectory=f'{args.outdir}/md.traj',
             logfile=f'{args.outdir}/md.log', loginterval=100).run(args.steps)
