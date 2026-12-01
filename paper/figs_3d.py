import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
R = '/home/claude/out_nested3d_r2p_A90/'
T = open(R+'terrain.vtk').read().split('\n'); nx, ny, _ = map(int, T[4].split()[1:])
Q = np.array([l.split() for l in T[6:6+nx*ny]], float).reshape(ny, nx, 3)
sh = LightSource(315, 45).hillshade(Q[:, :, 2], dx=8, dy=8)
def frame(fn):
    L = open(fn).read().split('\n'); n = int(L[4].split()[1])
    P = np.array([l.split() for l in L[5:5+n]], float).reshape(-1, 3)
    i = L.index('VECTORS velocity float'); V = np.array([l.split() for l in L[i+1:i+1+n]], float).reshape(-1, 3)
    S = {l.split()[1]: np.array(L[j+2:j+2+n], float) for j, l in enumerate(L) if l.startswith('SCALARS')}
    return P, V, S
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.0))
for c, (fr, t) in enumerate([(20, 100), (40, 200), (70, 350)]):
    P, V, S = frame(R+f'frame_{fr:04d}.vtk'); m = (S['free_surface'] > 0.5) & (S['depth'] < 150)
    for r, (key, cm, vmax, lab) in enumerate([('speed', 'turbo', 40, 'speed [m/s]'), ('depth', 'viridis', 50, 'depth [m]')]):
        ax = axs[r, c]; ax.imshow(sh, extent=(0, 2000, 0, 2000), origin='lower', cmap='gray', vmin=-0.2, vmax=1.1)
        sc = ax.scatter(P[m, 0], P[m, 1], c=np.minimum(S[key][m], vmax), s=0.4, cmap=cm, vmin=0, vmax=vmax, lw=0)
        ax.set_xlim(200, 2000); ax.set_ylim(200, 2000); ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f't = {t} s', fontsize=9)
        if c == 2: fig.colorbar(sc, ax=axs[r, :].tolist(), shrink=0.85, pad=0.01).set_label(lab, fontsize=8)
fig.savefig('figs/nested3d_maps.pdf', dpi=220, bbox_inches='tight'); fig.savefig('/tmp/n3.png', dpi=70, bbox_inches='tight'); print('ok')
