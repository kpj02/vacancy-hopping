"""Minimum-energy path of the hop with the nudged elastic band method (NEB):
the 0 K reference for the metadynamics free energy.

    python neb.py          # after prepare.py

Writes neb/path.traj (the converged band) and neb/neb.json (lambda and
energy of each image).
"""
import json
import os

from ase.io import read, write
from ase.mep import NEB
from ase.optimize import FIRE

from common import hop_coordinate, load_mace

os.makedirs('neb', exist_ok=True)
with open('prep/hop.json') as f:
    hop = json.load(f)
initial, final = read('prep/initial.traj'), read('prep/final.traj')

images = [initial] + [initial.copy() for _ in range(7)] + [final]
calc = load_mace()
for image in images:
    image.calc = calc  # shared, so the model is loaded only once
neb = NEB(images, climb=True, method='improvedtangent',
          allow_shared_calculator=True)
neb.interpolate(mic=True)
converged = FIRE(neb, logfile='neb/neb.log').run(fmax=0.02, steps=1000)

e0 = initial.get_potential_energy()
energy = [image.get_potential_energy() - e0 for image in images]
lam = [hop_coordinate(image, hop) for image in images]
write('neb/path.traj', images)
with open('neb/neb.json', 'w') as f:
    json.dump({'lambda': lam, 'energy': energy}, f, indent=2)

print(f'NEB converged: {converged}\n lambda  E (eV)')
for x, e in zip(lam, energy):
    print(f'{x:7.3f} {e:7.4f}')
print(f'barrier = {max(energy):.3f} eV')
