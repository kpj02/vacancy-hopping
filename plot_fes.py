"""Analyse a run_metad.py run: the bias at several times, and the free energy
along lambda compared with the NEB energy path. Writes <outdir>/fes.png.

    python plot_fes.py --outdir metad_300K
    python plot_fes.py --outdir metad_300K --times 10 50 200 500

Needs ASE, numpy and matplotlib but not MACE, so it also runs on a laptop
with the results copied there.
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ase.io import Trajectory

from common import hop_coordinate

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--outdir', default='metad')
parser.add_argument('--times', type=float, nargs='+',
                    help='snapshot times in ps (default: 6, log-spaced)')
args = parser.parse_args()


def read_json(fname):
    with open(fname) as f:
        return json.load(f)


def read_plumed(fname):
    """A PLUMED output file, as a dict of columns named as in its header."""
    with open(fname) as f:
        fields = f.readline().split()[2:]  # '#! FIELDS time lam ...'
    return dict(zip(fields, np.loadtxt(fname, ndmin=2).T))


run = read_json(f'{args.outdir}/params.json')
hop = read_json('prep/hop.json')
neb = read_json('neb/neb.json')
hills = read_plumed(f'{args.outdir}/HILLS')
colvar = read_plumed(f'{args.outdir}/COLVAR')
t, lam = colvar['time'], colvar['lam']


def hill_sum(x, time):
    """Sum at points x of the hills in HILLS deposited before time.

    PLUMED's hills are Gaussians cut off at dp2 = 6.25 (3.5 sigma), shifted
    and rescaled to reach zero there. In well-tempered runs it writes each
    height times gamma/(gamma-1), so this sum is -F, not the bias B.
    """
    h = {key: col[hills['time'] < time - 1e-6] for key, col in hills.items()}
    dp2 = 0.5 * ((x[:, None] - h['lam']) / h['sigma_lam']) ** 2
    cut = np.exp(-6.25)
    kernel = np.where(dp2 < 6.25, (np.exp(-dp2) - cut) / (1 - cut), 0.0)
    return kernel @ h['height']


gamma = run['biasfactor']
times = args.times or np.geomspace(t[-1] / 32, t[-1], 6)
x = np.linspace(-0.4, 1.4, 361)
sums = [hill_sum(x, time) for time in times]
biases = [(gamma - 1) / gamma * s for s in sums]
fes = [s.max() - s for s in sums]  # F = -sum, shifted to a minimum of 0

# Hops: lambda goes from below 0.25 to above 0.75 or back.
settled = (lam < 0.25) | (lam > 0.75)
hop_times = t[settled][1:][np.diff(lam[settled] > 0.5)]

# How far the other atoms got from where they started, after removing the
# drift of the crystal (ASE does not wrap positions during MD). More than
# ~1 Å means something other than the intended hop happened.
frames = Trajectory(f'{args.outdir}/md.traj')
disp = np.array([frame.positions for frame in frames]) - frames[0].positions
disp -= disp.mean(axis=1, keepdims=True)
moved = np.delete(np.linalg.norm(disp, axis=2), hop['j'], axis=1).max()

f = fes[-1]
top = f[(x > 0.25) & (x < 0.75)].max()
print(f'{len(hop_times)} hops'
      + (f', the first at {hop_times[0]:.1f} ps' if len(hop_times) else ''))
print(f'free-energy barrier at {times[-1]:.0f} ps: '
      f'{top - f[x < 0.5].min():.3f} eV from lambda=0, '
      f'{top - f[x > 0.5].min():.3f} eV from lambda=1; '
      f'NEB energy barrier {max(neb["energy"]):.3f} eV')
print(f'check: lambda at t=0 from PLUMED {lam[0]:.6f}, '
      f'from hop_coordinate {hop_coordinate(frames[0], hop):.6f}')
print(f'check: largest displacement of an atom other than j: {moved:.2f} Å'
      + ('  WARNING: another atom left its site' if moved > 1 else ''))

fig, ax = plt.subplot_mosaic([['t', 't'], ['b', 'f']], figsize=(11, 7.5),
                             height_ratios=[1, 1.4], layout='constrained')
colors = plt.cm.Blues(np.linspace(0.35, 1, len(times)))
ax['t'].plot(t, lam, color='#2a78d6', lw=0.5)
for time, b, fe, c in zip(times, biases, fes, colors):
    ax['t'].axvline(time, color=c, ls='--')
    ax['b'].plot(x, b, color=c, lw=2, label=f'{time:.0f} ps')
    ax['f'].plot(x, fe, color=c, lw=2)
e = np.array(neb['energy'])
ax['f'].plot(neb['lambda'], e - e.min(), 'o--', color='#eb6834',
             label='NEB energy (0 K)')
ax['t'].set(xlabel='time (ps)', ylabel='λ',
            title=f'{run["temperature"]:g} K, γ = {gamma:g}: hop coordinate '
                  '(dashed: snapshot times)')
ax['b'].set(xlabel='λ', ylabel='B (eV)', title='bias potential')
ax['f'].set(xlabel='λ', ylabel='F (eV)', ylim=(-0.02, 2 * max(top, e.max())),
            title='free energy from the bias')
for a in ax.values():
    a.grid(alpha=0.3, lw=0.5)
    a.spines[['top', 'right']].set_visible(False)
ax['b'].legend(frameon=False)
ax['f'].legend(frameon=False)
fig.savefig(f'{args.outdir}/fes.png', dpi=150)
