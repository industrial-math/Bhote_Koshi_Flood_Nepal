#!/usr/bin/env python3
"""render_mp4.py DIR3D DIRSWE TOUT OUT.mp4 [--mode compare|swe|3d] [--fps 10]"""
import sys, os, argparse, subprocess, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
ap = argparse.ArgumentParser(); ap.add_argument('d3'); ap.add_argument('dswe'); ap.add_argument('tout', type=float)
ap.add_argument('out'); ap.add_argument('--mode', default='compare'); ap.add_argument('--fps', type=int, default=10); ap.add_argument('--maxframes', type=int, default=100000); ap.add_argument('--title', default='Syabrubesi flood (Bhote Koshi inflow 10 m/s, 40 m deep)')
a = ap.parse_args()
def load(fn):
    f = open(fn).read().split('\n'); n = int(f[4].split()[1])
    P = np.array([l.split() for l in f[5:5+n]], float).reshape(-1, 3)
    i = f.index('VECTORS velocity float'); V = np.array([l.split() for l in f[i+1:i+1+n]], float).reshape(-1, 3)
    S = {}
    for k, l in enumerate(f):
        if l.startswith('SCALARS'): S[l.split()[1]] = np.array(f[k+2:k+2+n], float)
    return P, V, S
def terrain(fn):
    f = open(fn).read().split('\n'); nx, ny, _ = map(int, f[4].split()[1:])
    Q = np.array([l.split() for l in f[6:6+nx*ny]], float).reshape(ny, nx, 3); return Q
T = terrain(os.path.join(a.dswe if a.mode != '3d' else a.d3, 'terrain.vtk'))
h = T[0, 1, 0] - T[0, 0, 0]; shade = LightSource(315, 45).hillshade(T[:, :, 2], dx=h, dy=h)
ext = (T[0, 0, 0], T[0, -1, 0], T[0, 0, 1], T[-1, 0, 1])
def frames(d): return sorted(f for f in os.listdir(d) if f.startswith('frame_') and f.endswith('.vtk'))
models = {'compare': [('3D FPM (dx = 8 m)', a.d3), ('FPM-SWE (dx = 4 m)', a.dswe)], 'swe': [('FPM-SWE (dx = 4 m)', a.dswe)], '3d': [('3D FPM (dx = 8 m)', a.d3)]}[a.mode]
nfr = min([len(frames(d)) for _, d in models] + [a.maxframes])
fields = [('speed', 'surface speed [m/s]', 40, 'turbo'), ('depth', 'depth [m]', 50, 'viridis')]
tmp = a.out + '_png'; os.makedirs(tmp, exist_ok=True)
nc = len(models)
for k in range(nfr):
    fig, axs = plt.subplots(2, nc, figsize=(6.4*nc, 11.5), squeeze=False)
    for c, (name, d) in enumerate(models):
        P, V, S = load(os.path.join(d, f'frame_{k:04d}.vtk'))
        if 'free_surface' in S: m = (S['free_surface'] > 0.5) & (S['depth'] < 150)
        else: m = S['depth'] > 0.05
        for r, (key, lab, vmax, cm) in enumerate(fields):
            ax = axs[r, c]; ax.imshow(shade, extent=ext, origin='lower', cmap='gray', vmin=-0.3, vmax=1.1)
            sc = ax.scatter(P[m, 0], P[m, 1], c=S[key][m], s=1.2, cmap=cm, vmin=0, vmax=vmax, linewidths=0)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal')
            ax.set_title(f'{name} — {lab}', fontsize=11); ax.tick_params(labelsize=8)
            cb = fig.colorbar(sc, ax=ax, shrink=0.85); cb.ax.tick_params(labelsize=8)
    sep = '    ' if nc > 1 else '\n'
    fig.suptitle(f'{a.title}{sep}t = {k*a.tout:5.1f} s', fontsize=14 if nc > 1 else 12)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f'{tmp}/f_{k:04d}.png', dpi=80); plt.close(fig)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', f'{tmp}/f_%04d.png',
                '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', a.out], check=True)
print('wrote', a.out, nfr, 'frames')
