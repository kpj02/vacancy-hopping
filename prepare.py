"""Set up the vacancy hop: relax bulk silicon with MACE, make a 2x2x2 cubic
cell (64 sites) with one vacancy, and relax it before and after the hop.

    python prepare.py

Writes prep/initial.traj, prep/final.traj and prep/hop.json: the atoms j, k
and m that define the hop (see common.py), and a few numbers.
"""
import json
import os

import numpy as np
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from common import hop_coordinate, load_mace

os.makedirs('prep', exist_ok=True)
calc = load_mace()

# Lattice constant and energy per atom of MACE silicon.
unit = bulk('Si', 'diamond', a=5.43, cubic=True)
unit.calc = calc
BFGS(FrechetCellFilter(unit), logfile='prep/relax.log').run(fmax=1e-4)
a0 = unit.cell.lengths()[0]
e_bulk = unit.get_potential_energy() / len(unit)

# The last site of the perfect crystal becomes the vacancy V, so removing it
# leaves the indices of all other atoms unchanged.
perfect = bulk('Si', 'diamond', a=a0, cubic=True).repeat(2)
v = len(perfect) - 1


def neighbours(i):
    """The four nearest neighbours of site i in the perfect crystal."""
    d = perfect.get_distances(i, range(len(perfect)), mic=True)
    return [int(n) for n in np.argsort(d)[1:5]]


j, *k = neighbours(v)                     # j hops; k: V's other neighbours
m = [n for n in neighbours(j) if n != v]  # S's other neighbours
hop = {'j': j, 'k': k, 'm': m}


def relax(atoms):
    # Random displacements let the vacancy distort to its lowest-energy,
    # lower-symmetry structure.
    atoms.rattle(stdev=0.02, seed=1)
    atoms.calc = calc
    BFGS(atoms, logfile='prep/relax.log').run(fmax=0.005)
    return atoms.get_potential_energy()


initial = perfect[:-1]
final = perfect[:-1]
final.positions[j] = perfect.positions[v]
e_initial, e_final = relax(initial), relax(final)
initial.write('prep/initial.traj')
final.write('prep/final.traj')

e_vacancy = e_initial - len(initial) * e_bulk
with open('prep/hop.json', 'w') as f:
    json.dump({**hop, 'a0': a0, 'e_vacancy_formation': e_vacancy}, f, indent=2)

print(f'a0 = {a0:.4f} Å, vacancy formation energy = {e_vacancy:.3f} eV')
print(f'atom {j} hops; E(after) - E(before) = {e_final - e_initial:+.4f} eV '
      '(should be ~0: the two states are equivalent)')
print(f'lambda before {hop_coordinate(initial, hop):+.3f}, '
      f'after {hop_coordinate(final, hop):+.3f}')
