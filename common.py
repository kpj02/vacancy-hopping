"""The potential and the vacancy-position collective variable.

The CV is where the vacancy is, projected on the (001) plane. Five lattice
sites are tracked: the vacant site V and its four neighbour sites N1-N4.
Each site s gets an occupancy, a smooth count of the atoms on it,

    o_s = sum over atoms of f(|r - R_s|),
    f(d) = 1 for d < d0,  exp(-(d - d0)^2 / (2 rho^2)) beyond,

about 1 with an atom on the site and 0 when it is empty. d0 is measured
by prepare.py: how far the neighbours of the vacancy lean into it in the
relaxed structure, so that they count as fully on their sites while any
further move towards the vacancy shows up in the CV. The vacancy
position is the average of the site positions weighted by their emptiness
w_s = 1 - o_s:

    (x, y) = sum_s w_s b_s / W,    W = sum_s w_s,

where b_s is the in-plane vector from V to site s. So (x, y) = (0, 0) with
the vacancy on V and b_i once it has moved to N_i; seen along [001] the four
N_i are the corners (+-a/4, +-a/4) of a square. No atom is singled out:
any neighbour may hop into the vacancy.

The sites move with the crystal: V is the centre of its 12 second
neighbours, N_i the centre of N_i's four neighbour sites (V and three of
those 12). W is about 1 while the vacancy is on one of the five sites and
drops towards 0 if it leaves them, which run_metad.py prevents with a wall.
"""
from pathlib import Path

import numpy as np
from ase.geometry import find_mic

MODEL = Path(__file__).parent / 'models' / 'mace-mpa-0-medium.model'
RHO = 0.4  # Å, width of the occupancy Gaussians beyond d0


def load_calculator(potential='mace', dtype='float64'):
    """The potential as an ASE calculator.

    'mace': MACE-MPA-0, on the GPU if there is one; float64 for relaxations
    and NEB, float32 is enough for MD.
    'sw': the Stillinger-Weber potential for silicon (from matscipy), cheap
    enough to test everything on a laptop.
    """
    # Imported here, so that each potential needs only its own package.
    if potential == 'sw':
        from matscipy.calculators.manybody import Manybody, StillingerWeber
        from matscipy.calculators.manybody.explicit_forms.stillinger_weber \
            import Stillinger_Weber_PRB_31_5262_Si
        return Manybody(**StillingerWeber(Stillinger_Weber_PRB_31_5262_Si))
    from mace.calculators import mace_mp
    return mace_mp(model=str(MODEL), default_dtype=dtype)


def vacancy_position(atoms, vac):
    """x, y and W of one configuration, computed as in the PLUMED input.
    Like PLUMED, it needs positions that are not wrapped into the cell
    (ASE does not wrap them during MD)."""
    pos = atoms.positions
    sites = np.array(vac['weights']) @ pos[vac['frame']]
    d = pos[vac['atoms']] - sites[:, None]
    d = find_mic(d.reshape(-1, 3), atoms.cell, atoms.pbc)[0].reshape(d.shape)
    beyond = np.maximum(np.linalg.norm(d, axis=2) - vac['d0'], 0)
    w = 1 - np.exp(-beyond ** 2 / (2 * RHO ** 2)).sum(axis=1)
    x, y = w @ np.array(vac['b']) / w.sum()
    return x, y, w.sum()


def plumed_vacancy_position(vac):
    """PLUMED input lines defining x, y and W, labelled vx, vy and w."""
    def ids(indices):  # PLUMED counts atoms from 1
        return ','.join(str(i + 1) for i in indices)

    lines = []
    for s, weights in enumerate(vac['weights']):
        lines += [
            f's{s}: CENTER ATOMS={ids(vac["frame"])} NOPBC '
            f'WEIGHTS={",".join(f"{x:.12g}" for x in weights)}',
            f'o{s}: COORDINATION GROUPA=s{s} GROUPB={ids(vac["atoms"])} '
            f'SWITCH={{GAUSSIAN R_0={RHO} D_0={vac["d0"]:.12g}}}',
        ]
    o = [f'o{s}' for s in range(len(vac['weights']))]
    W = '+'.join(f'(1-{os})' for os in o)

    def mean(k):  # sum_s w_s b_s along axis k, divided by W
        terms = '+'.join(f'(1-{os})*({b[k]:.12g})'
                         for os, b in zip(o, vac['b']))
        return f'({terms})/({W})'

    args = f'ARG={",".join(o)} VAR={",".join(o)} PERIODIC=NO'
    return lines + [f'w: CUSTOM {args} FUNC={W}',
                    f'vx: CUSTOM {args} FUNC={mean(0)}',
                    f'vy: CUSTOM {args} FUNC={mean(1)}']
