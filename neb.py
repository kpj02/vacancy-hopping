"""Minimum-energy path of one vacancy hop with the nudged elastic band method
(NEB): the 0 K reference for the metadynamics free energy.

    python neb.py          # after prepare.py

Writes neb/path.traj (the converged band) and neb/neb.json (vacancy
position x, y and energy of each image).
"""
import json
import os

from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE

from common import load_calculator, vacancy_position

os.makedirs('neb', exist_ok=True)
with open('prep/vacancy.json') as f:
    vac = json.load(f)
initial, final = read('prep/initial.traj'), read('prep/final.traj')

images = [initial] + [initial.copy() for _ in range(7)] + [final]
calc = load_calculator(vac['potential'])
for image in images:
    image.calc = calc  # shared, so the model is loaded only once
neb = NEB(images, climb=True, method='improvedtangent',
          allow_shared_calculator=True)
neb.interpolate(mic=True)
converged = FIRE(neb, logfile='neb/neb.log').run(fmax=0.02, steps=1000)

e0 = initial.get_potential_energy()
energy = [image.get_potential_energy() - e0 for image in images]
x, y, _ = zip(*(vacancy_position(image, vac) for image in images))
write('neb/path.traj', images)
with open('neb/neb.json', 'w') as f:
    json.dump({'x': x, 'y': y, 'energy': energy}, f, indent=2)

print(f'NEB converged: {converged}\n   x (Å)   y (Å)   E (eV)')
for row in zip(x, y, energy):
    print('{:7.3f} {:7.3f} {:8.4f}'.format(*row))
print(f'barrier = {max(energy):.3f} eV')
if min(energy) < -0.01:
    print('WARNING: images lie below the end points, so these are not the '
          'lowest states; check the relaxation in prepare.py')
