"""Set up the vacancy: relax bulk silicon, make a 2x2x2 cubic cell (64
sites) with one vacancy, and relax it before and after one hop (the end
points for neb.py).

    python prepare.py                  # MACE
    python prepare.py --potential sw   # Stillinger-Weber, to test cheaply

Writes prep/initial.traj, prep/final.traj and prep/vacancy.json: the atoms
and site weights that define the vacancy position (see common.py), the
potential (which neb.py and run_metad.py then use too), and a few numbers.
"""
import argparse
import json
import os

import numpy as np
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

from common import load_calculator, vacancy_position

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--potential', choices=['mace', 'sw'], default='mace')
args = parser.parse_args()
os.makedirs('prep', exist_ok=True)
calc = load_calculator(args.potential)

# Lattice constant and energy per atom of silicon with this potential.
unit = bulk('Si', 'diamond', a=5.43, cubic=True)
unit.calc = calc
BFGS(FrechetCellFilter(unit), logfile='prep/relax.log').run(fmax=1e-4)
a0 = unit.cell.lengths()[0]
e_bulk = unit.get_potential_energy() / len(unit)

# The perfect crystal, shifted so that its last site, which becomes the
# vacancy V, is in the middle of the cell: the atoms around it then do not
# straddle the cell boundary. Removing the last site leaves the indices of
# all other atoms unchanged.
perfect = bulk('Si', 'diamond', a=a0, cubic=True).repeat(2)
v = len(perfect) - 1
perfect.translate(perfect.cell.sum(axis=0) / 2 - perfect.positions[v])
perfect.wrap()


def nearest(i, n):
    """The n sites nearest to site i in the perfect crystal."""
    d = perfect.get_distances(i, range(len(perfect)), mic=True)
    return [int(x) for x in np.argsort(d)[1:n + 1]]


near = nearest(v, 4)         # atoms on V's neighbour sites N1-N4
frame = nearest(v, 16)[4:]   # V's 12 second neighbours
weights = [np.full(12, 1 / 12)]        # V: centre of the 12
for n in near:                         # N_i: centre of V and its 3 others
    w = np.full(12, 1 / 48)
    w[[frame.index(x) for x in nearest(n, 4) if x != v]] += 1 / 4
    weights.append(w)
b = [[0.0, 0.0]] + [perfect.get_distance(v, n, mic=True, vector=True)[:2]
                    for n in near]
vac = {'near': near, 'frame': frame, 'atoms': near + frame,
       'weights': np.array(weights).tolist(), 'b': np.array(b).tolist()}


def relax(atoms, site):
    # Start with the four neighbours of the empty site moved 0.3 Å towards
    # it, plus small random displacements. From the ideal positions the
    # forces vanish for Stillinger-Weber, which then keeps the vacancy
    # unrelaxed, about 1.5 eV too high.
    d = atoms.positions - site
    r = np.linalg.norm(d, axis=1, keepdims=True)
    atoms.positions -= np.where(r < 2.6, 0.3 * d / r, 0)
    atoms.rattle(stdev=0.02, seed=1)
    atoms.calc = calc
    BFGS(atoms, logfile='prep/relax.log').run(fmax=0.005)
    return atoms.get_potential_energy()


initial = perfect[:-1]
final = perfect[:-1]
final.positions[near[0]] = perfect.positions[v]  # its neighbour hopped in
e_initial = relax(initial, perfect.positions[v])
e_final = relax(final, perfect.positions[near[0]])
initial.write('prep/initial.traj')
final.write('prep/final.traj')

e_vacancy = e_initial - len(initial) * e_bulk
# d0 of the occupancies (see common.py): how far the four neighbours of the
# vacancy lean into it in the relaxed structure, so that they count as
# fully on their sites, while any further move towards the vacancy counts.
sites = np.array(weights) @ initial.positions[frame]
lean = np.linalg.norm(initial.positions[near] - sites[1:], axis=1)
vac['d0'] = lean.mean()
# Where the relaxed vacancy sits in (x, y): on V before the hop and on N1
# after it, and by symmetry the same fraction of the way to every N_i.
xy_before = np.array(vacancy_position(initial, vac)[:2])
xy_after = np.array(vacancy_position(final, vac)[:2])
out = xy_after @ b[1] / (b[1] @ b[1])
basins = [xy_before] + [out * np.array(bi) for bi in b[1:]]
with open('prep/vacancy.json', 'w') as f:
    json.dump({**vac, 'basins': np.array(basins).tolist(),
               'potential': args.potential, 'a0': a0,
               'e_vacancy_formation': e_vacancy}, f, indent=2)

print(f'a0 = {a0:.4f} Å, vacancy formation energy = {e_vacancy:.3f} eV')
print(f'E(after) - E(before) the hop = {e_final - e_initial:+.4f} eV '
      '(should be ~0: the two states are equivalent)')
for name, atoms in (('before', initial), ('after', final)):
    x, y, W = vacancy_position(atoms, vac)
    print(f'vacancy {name}: x = {x:+.3f} Å, y = {y:+.3f} Å, W = {W:.3f}')
print('the neighbours of the vacancy lean into it by',
      ' '.join(f'{x:.3f}' for x in lean), f'Å: d0 = {vac["d0"]:.3f} Å')
print(f'after the hop the vacancy sits {out:.0%} of the way to N1 at '
      f'{b[1][0]:+.3f}, {b[1][1]:+.3f} Å (should be about 100%)')
