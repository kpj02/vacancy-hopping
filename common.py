"""The MACE model and the hop coordinate, shared by the scripts.

The hop: atom j jumps from its lattice site S into the neighbouring vacant
site V. The collective variable lambda is 0 with j on S and 1 with j on V.
It is built from the centres of two groups of atoms:

    c_m = centre of the other three neighbours of S (atoms m)
    c_k = centre of the other three neighbours of V (atoms k)

In the perfect crystal c_m = S - (V - S)/3 and c_k = V + (V - S)/3, so
projecting j onto the line from c_m to c_k gives 1/5 at S and 4/5 at V,
rescaled to 0 and 1. Only positions relative to nearby atoms enter, so
lambda ignores the drift of the crystal as a whole.
"""
from pathlib import Path

from ase.geometry import find_mic

MODEL = Path(__file__).parent / 'models' / 'mace-mpa-0-medium.model'


def load_mace(dtype='float64'):
    """MACE-MPA-0, on the GPU if there is one. float64 for relaxations and
    NEB; float32 is enough for MD."""
    from mace.calculators import mace_mp  # here, so plot_fes.py needs no MACE
    return mace_mp(model=str(MODEL), default_dtype=dtype)


def hop_coordinate(atoms, hop):
    """lambda of one configuration, computed as in plumed_hop_coordinate."""
    rj = atoms.positions[hop['j']]

    def centre(indices):  # made whole around atom j
        d, _ = find_mic(atoms.positions[indices] - rj, atoms.cell, atoms.pbc)
        return rj + d.mean(axis=0)

    cm, ck = centre(hop['m']), centre(hop['k'])
    a, b = rj - cm, ck - cm
    return (5 * (a @ b) / (b @ b) - 1) / 3


def plumed_hop_coordinate(hop):
    """PLUMED input lines defining lambda, labelled lam."""
    def ids(indices):  # PLUMED counts atoms from 1
        return ','.join(str(i + 1) for i in indices)

    return [
        f'cm: CENTER ATOMS={ids(hop["m"])}',
        f'ck: CENTER ATOMS={ids(hop["k"])}',
        f'a: DISTANCE ATOMS=cm,{hop["j"] + 1} COMPONENTS',  # r_j - c_m
        'b: DISTANCE ATOMS=cm,ck COMPONENTS',               # c_k - c_m
        'lam: CUSTOM ARG=a.x,a.y,a.z,b.x,b.y,b.z VAR=ax,ay,az,bx,by,bz '
        'FUNC=(5*(ax*bx+ay*by+az*bz)/(bx*bx+by*by+bz*bz)-1)/3 PERIODIC=NO',
    ]
