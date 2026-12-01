# figs_sat_corridor.py -- before/after imagery at Betrawati, Trishuli Bazar/Bidur and Devighat with the UNOSAT extent and
# the maximum simulated extent of the 3-h corridor run (Newtonian, 12 m)
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from pyproj import Transformer
from shapely.geometry import shape
from matplotlib.colors import LightSource
R = '/home/claude/'; U = '/mnt/user-data/uploads/'
tr = Transformer.from_crs(4326, 32645, always_xy=True); OX, OY = 309000.0, 3080000.0
obs = shape(json.load(open(R + 'valid/unosat_corridor_local.geojson'))['features'][0]['geometry'])
def read_pgm(p):
    with open(p, 'rb') as f:
        assert f.readline().strip() == b'P5'; nx, ny = map(int, f.readline().split()); f.readline()
        a = np.frombuffer(f.read(), np.uint8).reshape(ny, nx)[::-1]          # row 0 = south
    return a
def sim_mask(case, d=R + 'res1121/results/maps/'):
    from scipy.ndimage import binary_closing, binary_opening, binary_fill_holes
    a = read_pgm(d + f'{case}.pgm'); m = (a == 255) | (a == 170)
    m = binary_opening(binary_closing(m, iterations=2), iterations=1)          # display only: close gaps, drop isolated cells
    return binary_fill_holes(m)
SIM = sim_mask('corr3h_newt'); SIMV = sim_mask('corr3h_pit1'); C = 24.0
D3 = sim_mask('w3d_betrawati', R + 'res1122/results/maps/')
D3[:int(14180/C) + 1, :] = False; D3[int(16180/C) - 1:, :] = False; D3[:, :int(11012/C) + 1] = False; D3[:, int(13012/C) - 1:] = False                      # map cell [m]
xc = (np.arange(SIM.shape[1]) + 0.5)*C; yc = (np.arange(SIM.shape[0]) + 0.5)*C
Z = np.loadtxt(R + 'corridor_hma_carved24_12m.asc', skiprows=6)[::-1]
def outline(ax, g, **kw):
    for p in getattr(g, 'geoms', [g]): x, y = p.exterior.xy; ax.plot(x, y, **kw)
def window(lon, lat, size):
    x, y = tr.transform(lon, lat); x -= OX; y -= OY; h = size/2; return (x - h, x + h, y - h, y + h)
def overlay(ax, ext):
    outline(ax, obs, color='r', lw=1.0)
    i0, i1 = int(ext[0]/C) - 2, int(ext[1]/C) + 2; j0, j1 = int(ext[2]/C) - 2, int(ext[3]/C) + 2
    ax.contour(xc[i0:i1], yc[j0:j1], SIM[j0:j1, i0:i1].astype(float), levels=[0.5], colors='yellow', linewidths=1.0)
    ax.contour(xc[i0:i1], yc[j0:j1], SIMV[j0:j1, i0:i1].astype(float), levels=[0.5], colors='cyan', linewidths=0.7, linestyles='--')
    if D3[j0:j1, i0:i1].any():
        ax.contour(xc[i0:i1], yc[j0:j1], D3[j0:j1, i0:i1].astype(float), levels=[0.5], colors='magenta', linewidths=0.8)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
sites = [("Betrawati", 85.18, 27.97, U + '4b952075-image.webp', U + '907bd062-image.webp',
          'PlanetScope, 27 May 2026', 'WorldView Legion, 7 Sep 2026'),
         ("Bidur / Trishuli Bazar", 85.1466, 27.9182, U + 'd0e87c03-image.webp', U + 'a4f6d20d-image.webp',
          'WorldView Legion, 5 Feb 2026', 'WorldView-2, 8 Sep 2026')]
fig, axs = plt.subplots(3, 2, figsize=(7.4, 11.0))
for r, (nm, lon, lat, pre, post, dpre, dpost) in enumerate(sites):
    ext = window(lon, lat, 1200*1.7)
    for c, (img, d) in enumerate(((pre, dpre), (post, dpost))):
        ax = axs[r, c]; ax.imshow(Image.open(img).convert('RGB'), extent=ext)
        if c == 1: overlay(ax, ext)
        else: ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'({"abcd"[2*r+c]}) {nm}: {d}' + (' (pre-event)' if c == 0 else ''), fontsize=7.5)
# Devighat: no image pair -> hillshade, 3 x 3 km around the probe (and the Trishuli Bazar probe for orientation)
for c, (cx, cy, nm) in enumerate(((6552.0, 5400.0, 'Devighat'), (7860.0, 8028.0, 'Trishuli Bazar'))):
    ax = axs[2, c]; h = 1500.0; ext = (cx - h, cx + h, cy - h, cy + h)
    i0, i1 = int(ext[0]/12), int(ext[1]/12); j0, j1 = int(ext[2]/12), int(ext[3]/12)
    ax.imshow(LightSource(315, 45).hillshade(Z[j0:j1, i0:i1], dx=12, dy=12), extent=ext, origin='lower', cmap='gray', vmin=-0.2, vmax=1.1)
    overlay(ax, ext); ax.plot(cx, cy, 'k^', ms=7, mfc='y')
    ax.set_title(f'({"ef"[c]}) {nm}: terrain (HMA/Copernicus), 3 x 3 km', fontsize=7.5)
axs[0, 1].plot([], [], 'r-', label='UNOSAT extent'); axs[0, 1].plot([], [], '-', color='yellow', label='two-phase, Newtonian (max., 3 h)')
axs[0, 1].plot([], [], '--', color='cyan', label='two-phase, viscoplastic (max., 3 h)'); axs[0, 1].plot([], [], '-', color='magenta', label='nested 3D FPM (max.)'); axs[0, 1].legend(fontsize=6, loc='lower right', framealpha=0.85)
fig.text(0.5, 0.008, 'Imagery: © Planet Labs PBC (Crisis Response Program) and © Vantor (Open Data Program), CC BY-NC 4.0; via trishuli-flood-trace. Image windows 2.04 x 2.04 km.',
         ha='center', fontsize=5.8)
fig.tight_layout(rect=(0, 0.015, 1, 1)); fig.savefig('figs/satellite_corridor.pdf', dpi=150); fig.savefig('/tmp/satc.png', dpi=70); print('ok')
