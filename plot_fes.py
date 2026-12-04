"""Analyse a run_metad.py run: where the vacancy went in the plane, the bias
at several times, and the free-energy surface F(x, y) compared with the NEB
path. Writes <outdir>/fes.png, bias.png, bias3d.png (the final bias as 3D
level curves), atoms.png (where the atoms around the vacancy went) and
sites3d.png (the same in 3D, with the lattice sites around the vacancy).

    python plot_fes.py --outdir metad_300K
    python plot_fes.py --outdir metad_300K --times 50 200 1000

Needs ASE, numpy and matplotlib but not MACE, so it also runs on a laptop
with the results copied there.
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from matplotlib.colors import ListedColormap

from common import vacancy_position

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('--outdir', default='metad')
parser.add_argument('--times', type=float, nargs='+',
                    help='times in ps of the bias maps (default: 4, '
                         'log-spaced)')
args = parser.parse_args()
# One colour scale for all figures: viridis without its palest yellow,
# which is hard to see on white.
cmap = ListedColormap(plt.cm.viridis(np.linspace(0, 0.92, 256)))


def read_json(fname):
    with open(fname) as f:
        return json.load(f)


def read_plumed(fname):
    """A PLUMED output file, as a dict of columns named as in its header."""
    with open(fname) as f:
        fields = f.readline().split()[2:]  # '#! FIELDS time vx ...'
    return dict(zip(fields, np.loadtxt(fname, ndmin=2).T))


run = read_json(f'{args.outdir}/params.json')
vac = read_json('prep/vacancy.json')
neb = read_json('neb/neb.json')
hills = read_plumed(f'{args.outdir}/HILLS')
colvar = read_plumed(f'{args.outdir}/COLVAR')
t, x, y = colvar['time'], colvar['vx'], colvar['vy']
basins = np.array(vac['basins'])  # relaxed vacancy on V and on N1-N4


def hill_sum(points, time=np.inf):
    """Sum at points (n x 2) of the hills in HILLS deposited before time.

    PLUMED's hills are Gaussians cut off at dp2 = 6.25 (3.5 sigma), shifted
    and rescaled to reach zero there. In well-tempered runs it writes each
    height times gamma/(gamma-1), so this sum is -F, not the bias B.
    """
    h = {key: col[hills['time'] < time - 1e-6] for key, col in hills.items()}
    centres = np.column_stack([h['vx'], h['vy']])
    sigmas = np.column_stack([h['sigma_vx'], h['sigma_vy']])
    cut = np.exp(-6.25)
    total = np.zeros(len(points))
    for i in range(0, len(centres), 200):  # in chunks, to save memory
        dp2 = 0.5 * (((points[:, None] - centres[i:i + 200])
                      / sigmas[i:i + 200]) ** 2).sum(axis=2)
        kernel = np.where(dp2 < 6.25, (np.exp(-dp2) - cut) / (1 - cut), 0.0)
        total += kernel @ h['height'][i:i + 200]
    return total


g = np.linspace(-2, 2, 101)
grid = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
gamma = run['biasfactor']
times = args.times or np.geomspace(t[-1] / 16, t[-1], 4)
biases = [(gamma - 1) / gamma * hill_sum(grid, time).reshape(len(g), -1)
          for time in times]
top = hill_sum(grid).max()


def free_energy(points):  # F = -sum of hills, shifted to a minimum of 0
    return top - hill_sum(points)


fes = free_energy(grid).reshape(len(g), -1)

# Which basin the vacancy is in (within 0.4 Å of one), and when it moved.
dist = np.linalg.norm(np.column_stack([x, y])[:, None] - basins, axis=2)
on = np.where(dist.min(axis=1) < 0.4, dist.argmin(axis=1), -1)
settled = on >= 0
hop_times = t[settled][1:][np.diff(on[settled]) != 0]
visits = np.bincount(on[settled], minlength=len(basins)) / settled.sum()

# F along the straight lines from the V basin to each N_i basin (s = 0 to
# 1); the NEB hop is the one to N1, so its images are placed on that line.
s = np.linspace(-0.25, 1.25, 151)
ends = basins[1:] - basins[0]
lines = [free_energy(basins[0] + s[:, None] * end) for end in ends]
barriers = [line[(s > 0.2) & (s < 0.8)].max() - line[abs(s) < 0.2].min()
            for line in lines]
s_neb = ((np.column_stack([neb['x'], neb['y']]) - basins[0]) @ ends[0]
         / (ends[0] @ ends[0]))
frames = read(f'{args.outdir}/md.traj', ':')
x0, y0, w0 = vacancy_position(frames[0], vac)

print(f'{len(hills["time"])} hills over {t[-1]:g} ps; the vacancy moved '
      f'{len(hop_times)} times'
      + (f', first at {hop_times[0]:.1f} ps' if len(hop_times) else ''))
print('fraction of time on V, N1-N4:',
      ' '.join(f'{p:.2f}' for p in visits))
print('F in the V, N1-N4 basins (about equal if converged):',
      ' '.join(f'{f:.3f}' for f in free_energy(basins)), 'eV')
print('free-energy barrier V -> N1-N4:',
      ' '.join(f'{b:.3f}' for b in barriers), 'eV; NEB energy barrier '
      f'{max(neb["energy"]):.3f} eV')
print(f'check: x, y, W at t=0 from PLUMED {x[0]:.4f} {y[0]:.4f} '
      f'{colvar["w"][0]:.4f}, from vacancy_position {x0:.4f} {y0:.4f} '
      f'{w0:.4f}')
print(f'check: W between {colvar["w"].min():.2f} and {colvar["w"].max():.2f};'
      f' wall active {np.mean(colvar["wall.bias"] > 0):.1%} of the time')

# fes.png: where the vacancy went, the free-energy surface, and the cut
# along the NEB hop.
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
paths = ax[0].scatter(x, y, c=t, s=1, cmap=cmap)
fig.colorbar(paths, ax=ax[0], label='time (ps)')
levels = np.linspace(0, 2 * max(*barriers, 0.05), 21)
surface = ax[1].contourf(g, g, fes, levels=levels, cmap=cmap,
                         extend='max')
fig.colorbar(surface, ax=ax[1], label='F (eV)')
ax[1].plot(neb['x'], neb['y'], 'o-', color='#eb6834', ms=4, label='NEB path')
ax[1].legend(frameon=False, loc='upper left')
for a, title in zip(ax[:2], ['vacancy position', 'free energy F(x, y)']):
    a.plot(*basins.T, 'o', mfc='none', mec='k', ms=10)
    a.set(xlabel='x (Å)', ylabel='y (Å)', title=title, aspect='equal',
          xlim=(g[0], g[-1]), ylim=(g[0], g[-1]))
ax[2].plot(s, lines[0], color=cmap(0.3), lw=2, label='F, metadynamics')
e = np.array(neb['energy'])
ax[2].plot(s_neb, e - e.min(), 'o--', color='#eb6834',
           label='NEB energy (0 K)')
ax[2].set(xlabel='fraction of the way from the V to the N1 basin', ylabel='eV',
          title=f'hop V → N1, {vac["potential"]}, {run["temperature"]:g} K')
ax[2].legend(frameon=False)
ax[2].grid(alpha=0.3, lw=0.5)
fig.savefig(f'{args.outdir}/fes.png', dpi=150)

# bias.png: the bias potential at the chosen times, on one colour scale.
fig, ax = plt.subplots(1, len(times), figsize=(4 * len(times), 4),
                       layout='constrained', squeeze=False)
levels = np.linspace(0, max(b.max() for b in biases), 21)
for a, time, b in zip(ax[0], times, biases):
    bias = a.contourf(g, g, b, levels=levels, cmap=cmap)
    a.plot(*basins.T, 'o', mfc='none', mec='k', ms=10)
    a.set(xlabel='x (Å)', ylabel='y (Å)', title=f'bias at {time:.0f} ps',
          aspect='equal')
fig.colorbar(bias, ax=ax[0], label='B (eV)')
fig.savefig(f'{args.outdir}/bias.png', dpi=150)

# bias3d.png: level curves of the final bias, each drawn at its own height,
# projected faintly on the floor, with the five sites and the NEB path
# (densified so that it follows the bias).
bias = (gamma - 1) / gamma * (top - fes)
pts = np.column_stack([neb['x'], neb['y']])
path = np.vstack([np.linspace(a, b, 10, endpoint=False)
                  for a, b in zip(pts[:-1], pts[1:])] + [pts[-1:]])
on_surface = (gamma - 1) / gamma * hill_sum(np.vstack([basins, path]))
floor = -0.3 * bias.max()
norm = plt.Normalize(0, bias.max())
levels = np.linspace(0.03, 0.97, 24) * bias.max()
X, Y = np.meshgrid(g, g)
fig = plt.figure(figsize=(8, 6), layout='constrained')
ax = fig.add_subplot(projection='3d', computed_zorder=False)
ax.contour(X, Y, bias, levels=levels, zdir='z', offset=floor, cmap=cmap,
           norm=norm, linewidths=0.6, alpha=0.5)
ax.contour(X, Y, bias, levels=levels, cmap=cmap, norm=norm, linewidths=1.3)
ax.plot(*path.T, on_surface[5:] + 0.005, color='#eb6834', lw=2.5,
        label='NEB path')
ax.scatter(*basins.T, on_surface[:5] + 0.01, color='k', s=14,
           depthshade=False)
names = ['V', 'N1', 'N2', 'N3', 'N4']
for (bx, by), bz, name in zip(basins, on_surface, names):
    ax.text(bx, by, bz + 0.06, name, ha='center', fontsize=11)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_pane_color((1, 1, 1, 0))
ax.set(xlabel='x (Å)', ylabel='y (Å)', zlabel='B (eV)',
       zlim=(floor, 1.15 * bias.max()),
       title=f'bias after {t[-1]:.0f} ps, {vac["potential"]}, '
             f'{run["temperature"]:g} K')
ax.set_box_aspect((1, 1, 0.6))
ax.view_init(elev=30, azim=-60)
ax.legend(frameon=False, loc='upper left')
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
             shrink=0.6, pad=0.1, label='B (eV)')
fig.savefig(f'{args.outdir}/bias3d.png', dpi=200)

# atoms.png: the four atoms around V in the same plane as the CV, relative
# to the centre of the 12-atom frame (that is, to V), every 100 steps.
near = np.array([f.positions[vac['near']] - f.positions[vac['frame']].mean(0)
                 for f in frames])
fig, ax = plt.subplots(figsize=(5.5, 5), layout='constrained')
for k, color in enumerate(cmap(np.linspace(0, 1, 4))):
    ax.scatter(*near[:, k, :2].T, s=2, color=color,
               label=f'atom {vac["near"][k]}')
ax.plot(*np.array(vac['b']).T, 'o', mfc='none', mec='k', ms=10)
ax.set(xlabel='x (Å)', ylabel='y (Å)', aspect='equal', xlim=(g[0], g[-1]),
       ylim=(g[0], g[-1]), title='the four atoms around V (circles: sites)')
ax.legend(frameon=False, markerscale=4, loc='upper center')
fig.savefig(f'{args.outdir}/atoms.png', dpi=150)

# sites3d.png: the same atoms in 3D around V, with the sites (circles, at
# t = 0), the bonds V-N_i (dashed) and the 12 frame atoms (grey). Shadows on
# the floor and lines dropped from the sites help to read the depth. Each
# time the vacancy moved from V to N_i, the atom from N_i moved into V.
p0 = frames[0].positions
rel = p0[vac['frame']] - p0[vac['frame']].mean(0)
sites = np.array(vac['weights']) @ rel
seq = on[settled][np.r_[True, np.diff(on[settled]) != 0]]  # basins in order
moves = [int(np.sum((seq[:-1] == 0) & (seq[1:] == i))) for i in range(1, 5)]
print('times each atom moved into V:',
      ', '.join(f'atom {a}: {n}' for a, n in zip(vac['near'], moves)))
lim = 1.1 * np.abs(rel).max()
colors = cmap(np.linspace(0, 1, 4))
fig = plt.figure(figsize=(7, 6.5), layout='constrained')
ax = fig.add_subplot(projection='3d', computed_zorder=False)  # drawn in order
for k, color in enumerate(colors):  # first what lies on the floor
    ax.scatter(*near[::3, k, :2].T, -lim, s=2, color=color, alpha=0.05,
               depthshade=False)
ax.scatter(*sites[:, :2].T, -lim, s=60, facecolors='none', edgecolors='0.6',
           depthshade=False)
for site in sites:
    ax.plot(*np.array([site, [*site[:2], -lim]]).T, color='0.6', lw=0.8,
            ls=':')
for site, weights in zip(sites[1:], vac['weights'][1:]):
    for m in np.flatnonzero(np.array(weights) > 0.1):  # N_i's 3 frame atoms
        ax.plot(*np.array([site, rel[m]]).T, color='0.6', lw=1)
ax.scatter(*rel.T, color='0.75', s=25, depthshade=False, label='frame atoms')
for site in sites[1:]:
    ax.plot(*np.array([sites[0], site]).T, color='0.3', lw=1.2, ls='--')
for k, color in enumerate(colors):
    ax.scatter(*near[:, k].T, s=3, color=color, alpha=0.35,
               label=f'atom {vac["near"][k]} (from {names[k + 1]}): '
                     f'into V {moves[k]}×')
ax.scatter(*sites.T, s=200, facecolors='none', edgecolors='k', lw=1.5,
           depthshade=False)
for site, name in zip(sites[1:], names[1:]):
    ax.text(*(site * 1.3), name, ha='center', va='center', fontsize=12)
ax.text(*(sites[0] + [0, 0, -0.6]), 'V', ha='center', va='center',
        fontsize=12)
ax.set(xlabel='x (Å)', ylabel='y (Å)', zlabel='z (Å)', xlim=(-lim, lim),
       ylim=(-lim, lim), zlim=(-lim, lim))
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_pane_color((0.99, 0.99, 0.99, 1))  # lighter than the default
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=25, azim=-70)
ax.set_title(f'atoms around the vacancy site V, {vac["potential"]}, '
             f'{run["temperature"]:g} K')
legend = ax.legend(frameon=False, loc='upper left')
for handle in legend.legend_handles:  # equal, opaque markers in the legend
    handle.set_sizes([30])
    handle.set_alpha(1)
fig.savefig(f'{args.outdir}/sites3d.png', dpi=200)
