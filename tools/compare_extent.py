#!/usr/bin/env python3
r"""compare_extent.py SIMDIR UNOSAT_LOCAL.geojson OUT.png [--hmin 0.2] [--cell 4]
   maximum simulated inundation (all frames) vs observed (UNOSAT) extent in the 2 km window.
   Scores: hit rate H = A_obs∩sim/A_obs, false-alarm ratio F = A_sim\obs / A_sim, CSI = A∩/(A∪)."""
import sys, os, json, argparse, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from shapely.geometry import shape
from shapely import contains_xy
ap = argparse.ArgumentParser(); ap.add_argument('sim'); ap.add_argument('obs'); ap.add_argument('out')
ap.add_argument('--hmin', type=float, default=0.2); ap.add_argument('--cell', type=float, default=4.0)
ap.add_argument('--title', default='')
ap.add_argument('--gauge', default='1064.5,1849.7', help='x,y of the Syabrubesi gauge (local), empty = none')
ap.add_argument('--exclude', default='', help='boxes x0,x1,y0,y1;... removed from BOTH maps before scoring')
a = ap.parse_args()
T = open(os.path.join(a.sim, 'terrain.vtk')).read().split('\n'); tnx, tny, _ = map(int, T[4].split()[1:])
Q = np.array([l.split() for l in T[6:6+tnx*tny]], float).reshape(tny, tnx, 3)
Lx = Q[0, -1, 0] - Q[0, 0, 0]; Ly = Q[-1, 0, 1] - Q[0, 0, 1]; gx0 = Q[0, 0, 0]; gy0 = Q[0, 0, 1]
c = a.cell; nxg = int(Lx/c); nyg = int(Ly/c)
X, Y = np.meshgrid(gx0 + (np.arange(nxg) + 0.5)*c, gy0 + (np.arange(nyg) + 0.5)*c)
obs = contains_xy(shape(json.load(open(a.obs))['features'][0]['geometry']), X, Y)
sim = np.zeros((nyg, nxg), bool)
fr = sorted(f for f in os.listdir(a.sim) if f.startswith('frame_') and f.endswith('.vtk'))
for f in fr:
    L_ = open(os.path.join(a.sim, f)).read().split('\n'); m = int(L_[4].split()[1])
    P = np.array([l.split() for l in L_[5:5+m]], float).reshape(-1, 3)
    k = L_.index('SCALARS depth float 1'); h = np.array(L_[k+2:k+2+m], float)
    if 'SCALARS free_surface float 1' in L_:                 # 3D output: all points count, drop spray
        k = L_.index('SCALARS depth float 1'); keep = h < 150
    else:
        keep = h > a.hmin
    P = P[keep]
    i = np.clip(((P[:, 0]-gx0)/c).astype(int), 0, nxg-1); j = np.clip(((P[:, 1]-gy0)/c).astype(int), 0, nyg-1)
    for di in (-1, 0, 1):                                     # each point wets its 3x3 cells (≈ its own area)
        for dj in (-1, 0, 1):
            sim[np.clip(j+dj, 0, nyg-1), np.clip(i+di, 0, nxg-1)] = True
ex = np.zeros((nyg, nxg), bool)
for b in filter(None, a.exclude.split(';')):
    x0, x1, y0, y1 = map(float, b.split(',')); ex |= (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
obs &= ~ex; sim &= ~ex
inter = (sim & obs).sum(); A_obs = obs.sum(); A_sim = sim.sum(); uni = (sim | obs).sum()
H = inter/A_obs; F = (A_sim - inter)/A_sim; CSI = inter/uni
print(f'observed {A_obs*c*c/1e6:.3f} km2, simulated {A_sim*c*c/1e6:.3f} km2, overlap {inter*c*c/1e6:.3f} km2')
print(f'hit rate H = {H:.2f}   false-alarm ratio F = {F:.2f}   CSI = {CSI:.2f}')
# figure
sh = LightSource(315, 45).hillshade(Q[:, :, 2], dx=Q[0, 1, 0]-Q[0, 0, 0], dy=Q[1, 0, 1]-Q[0, 0, 1])
ext = (gx0, gx0 + Lx, gy0, gy0 + Ly)
cls = np.zeros((nyg, nxg)); cls[obs & ~sim] = 1; cls[sim & ~obs] = 2; cls[sim & obs] = 3
cm = ListedColormap([(0, 0, 0, 0), (0.85, 0.2, 0.2, 0.75), (0.2, 0.45, 0.95, 0.6), (0.15, 0.75, 0.3, 0.75)])
fig, ax = plt.subplots(figsize=(8, 8.4*Ly/Lx if Ly > Lx else 8.4))
for b in filter(None, a.exclude.split(';')):
    x0, x1, y0, y1 = map(float, b.split(','))
    ax.add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ls='--', ec='k', lw=1))
ax.imshow(sh, extent=ext, origin='lower', cmap='gray', vmin=-0.3, vmax=1.1)
ax.imshow(cls, extent=ext, origin='lower', cmap=cm, vmin=0, vmax=3, interpolation='nearest')
ap_g = [float(v) for v in a.gauge.split(',')] if a.gauge else []
if ap_g: ax.plot(ap_g[0], ap_g[1], 'k^', ms=9); ax.annotate('Syabrubesi gauge', (ap_g[0], ap_g[1]), (ap_g[0]+80, ap_g[1]+30), fontsize=9)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=cm(3), label='flooded in both'), Patch(color=cm(1), label='observed only (missed)'),
                   Patch(color=cm(2), label='simulated only (false alarm)')], loc='lower right', fontsize=9)
ax.set_title(f'{a.title}\nobserved (UNOSAT) vs simulated max. extent:  H = {H:.2f},  F = {F:.2f},  CSI = {CSI:.2f}', fontsize=11)
ax.set_xlabel('x [m] (east)'); ax.set_ylabel('y [m] (north)')
fig.tight_layout(); fig.savefig(a.out, dpi=100)
