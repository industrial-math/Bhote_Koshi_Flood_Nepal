#!/usr/bin/env python3
"""render_2p.py RUNDIR OUT.mp4 [--tout 20] [--fps 8] [--every 1]
   two-phase FPM-SWE movie: depth | speed | phases (solid = brown, water = blue) over the hillshaded terrain"""
import os, argparse, subprocess, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('out'); ap.add_argument('--tout', type=float, default=20.0)
ap.add_argument('--fps', type=int, default=8); ap.add_argument('--every', type=int, default=1); a = ap.parse_args()
T = open(os.path.join(a.run, 'terrain.vtk')).read().split('\n'); nx, ny, _ = map(int, T[4].split()[1:])
Q = np.array([l.split() for l in T[6:6+nx*ny]], float).reshape(ny, nx, 3)
sh = LightSource(315, 45).hillshade(Q[:, :, 2], dx=Q[0, 1, 0]-Q[0, 0, 0], dy=Q[1, 0, 1]-Q[0, 0, 1])
ext = (Q[0, 0, 0], Q[0, -1, 0], Q[0, 0, 1], Q[-1, 0, 1])
fr = sorted(f for f in os.listdir(a.run) if f.startswith('frame_'))[::a.every]
tmp = a.out + '_png'; os.makedirs(tmp, exist_ok=True)
for k, f in enumerate(fr):
    L = open(os.path.join(a.run, f)).read().split('\n'); n = int(L[4].split()[1])
    P = np.array([l.split() for l in L[5:5+n]], float).reshape(-1, 3)
    i = L.index('VECTORS velocity float'); V = np.array([l.split() for l in L[i+1:i+1+n]], float).reshape(-1, 3)
    S = {l.split()[1]: np.array(L[j+2:j+2+n], float) for j, l in enumerate(L) if l.startswith('SCALARS')}
    m = S['depth'] > 0.2 if n else np.zeros(0, bool)
    fig, axs = plt.subplots(1, 3, figsize=(15, 9.6))
    for ax, (key, lab) in zip(axs, [('depth', 'depth [m]'), ('speed', 'speed [m/s]'), ('phase', 'solid (brown) / water (blue)')]):
        ax.imshow(sh, extent=ext, origin='lower', cmap='gray', vmin=-0.3, vmax=1.1)
        if n and m.any():
            if key == 'phase':
                s = S['phase_solid'][m] > 0.5
                ax.scatter(P[m][~s, 0], P[m][~s, 1], s=0.4, c='#2a6fdb', lw=0); ax.scatter(P[m][s, 0], P[m][s, 1], s=0.4, c='#8b5a2b', lw=0)
            else:
                val = S['depth'][m] if key == 'depth' else np.hypot(V[m, 0], V[m, 1])
                sc = ax.scatter(P[m, 0], P[m, 1], c=val, s=0.6, lw=0, cmap='viridis' if key == 'depth' else 'turbo', vmin=0, vmax=50 if key == 'depth' else 40)
                fig.colorbar(sc, ax=ax, shrink=0.6)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.set_title(lab); ax.tick_params(labelsize=7)
    t = float(f[6:10])*a.tout
    fig.suptitle(f'Two-phase FPM-SWE, Gyirong/Rasuwagadhi → Syabrubesi, 26 Aug 2026 event    t = {t:6.0f} s', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f'{tmp}/f_{k:04d}.png', dpi=72); plt.close(fig)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', f'{tmp}/f_%04d.png', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', a.out], check=True)
print('wrote', a.out, len(fr), 'frames')
