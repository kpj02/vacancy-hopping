"""Well-tempered metadynamics of the vacancy: Langevin MD with the potential
chosen in prepare.py and a PLUMED bias on the in-plane vacancy position
(x, y) (see common.py). Starts from prep/initial.traj.

    python run_metad.py --outdir metad_300K
    python run_metad.py --outdir metad_600K --temperature 600

Writes to <outdir>/: HILLS and COLVAR (x, y, W and the biases every 10
steps) from PLUMED, md.traj and md.log every 100 steps, and params.json.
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

from common import load_calculator, plumed_vacancy_position

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--temperature', type=float, default=300.0, help='K')
parser.add_argument('--steps', type=int, default=500_000, help='of 2 fs')
parser.add_argument('--height', type=float, default=0.01,
                    help='initial hill height, eV')
parser.add_argument('--sigma', type=float, default=0.1,
                    help='hill width in x and y, Å')
parser.add_argument('--pace', type=int, default=100,
                    help='steps between hills')
parser.add_argument('--biasfactor', type=float, default=10.0)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--outdir', default='metad')
args = parser.parse_args()
os.makedirs(args.outdir, exist_ok=True)
with open(f'{args.outdir}/params.json', 'w') as f:
    json.dump(vars(args), f, indent=2)

with open('prep/vacancy.json') as f:
    vac = json.load(f)
setup = [
    'UNITS LENGTH=A ENERGY=eV',
    *plumed_vacancy_position(vac),
    f'metad: METAD ARG=vx,vy SIGMA={args.sigma},{args.sigma} '
    f'HEIGHT={args.height} PACE={args.pace} BIASFACTOR={args.biasfactor} '
    f'FILE={args.outdir}/HILLS',
    # Keeps the vacancy on the five tracked sites: W is about 1 there and
    # falls towards 0 if it leaves them.
    'wall: LOWER_WALLS ARG=w AT=0.6 KAPPA=20',
    f'PRINT ARG=vx,vy,w,metad.bias,wall.bias STRIDE=10 '
    f'FILE={args.outdir}/COLVAR',
]

atoms = read('prep/initial.traj')
rng = np.random.default_rng(args.seed)
thermalize_momenta(atoms, temperature_K=args.temperature, rng=rng)
dt = 2 * units.fs
with Plumed(calc=load_calculator(vac['potential'], 'float32'), input=setup,
            timestep=dt, atoms=atoms, kT=units.kB * args.temperature,
            log=f'{args.outdir}/plumed.log') as atoms.calc:
    # fixcm=False: the crystal may drift as a whole; the sites move with it.
    Langevin(atoms, timestep=dt, temperature_K=args.temperature,
             friction=0.01 / units.fs, fixcm=False, rng=rng,
             trajectory=f'{args.outdir}/md.traj',
             logfile=f'{args.outdir}/md.log', loginterval=100).run(args.steps)
