# figs_sat.py -- Timure and Syabrubesi before/after with the UNOSAT extent and the maximum simulated extents of the
# reach runs (Qp = 90 000 m3/s, dx = 12 m, 2100 s): two-phase Newtonian, two-phase viscoplastic (Aspen Pit 1) and,
# inside the Syabrubesi window, the nested 3D FPM (8 m, 400 s). Same overlays as figs_sat_corridor.py.
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from pyproj import Transformer
from shapely.geometry import shape
from scipy.ndimage import binary_closing, binary_opening, binary_fill_holes
R = '/home/claude/'; U = '/mnt/user-data/uploads/'; S = U + 'Bhote_koshi/fpm_flood/trishuli-flood-trace/web/data/sites/'
tr = Transformer.from_crs(4326, 32645, always_xy=True); RX, RY = 333800.0, 3114600.0     # reach (Rasuwa) origin
obs = shape(json.load(open(R + 'valid/unosat_rasuwa_local.geojson'))['features'][0]['geometry'])
def pgm_mask(case, fill=True, op=1):
    with open(R + f'res1122/results/maps/{case}.pgm', 'rb') as f:
        f.readline(); nx, ny = map(int, f.readline().split()); f.readline()
        a = np.frombuffer(f.read(), np.uint8).reshape(ny, nx)[::-1]
    m = binary_opening(binary_closing((a == 255) | (a == 170), iterations=2), iterations=op)   # display only
    return binary_fill_holes(m) if fill else m
C = 8.0
NEWT, VISC, D3 = pgm_mask('res_swe_dx12'), pgm_mask('nn_a03_pit1'), pgm_mask('res_3d_dx8', op=2)
def clip(m, x0, x1, y0, y1):
    m = m.copy(); m[:int(y0/C) + 2, :] = False; m[int(y1/C) - 2:, :] = False; m[:, :int(x0/C) + 2] = False; m[:, int(x1/C) - 2:] = False; return m
D3 = clip(D3, 2416, 4416, 768, 2768) | clip(pgm_mask('w3d_timure', op=2), 5496, 7896, 12000, 14400)
xc = (np.arange(NEWT.shape[1]) + 0.5)*C; yc = (np.arange(NEWT.shape[0]) + 0.5)*C
def outline(ax, g, **kw):
    for p in getattr(g, 'geoms', [g]): x, y = p.exterior.xy; ax.plot(x, y, **kw)
def overlay(ax, ext, with3d):
    outline(ax, obs, color='r', lw=1.0)
    i0, i1 = max(int(ext[0]/C) - 2, 0), int(ext[1]/C) + 2; j0, j1 = max(int(ext[2]/C) - 2, 0), int(ext[3]/C) + 2
    ax.contour(xc[i0:i1], yc[j0:j1], NEWT[j0:j1, i0:i1].astype(float), levels=[0.5], colors='yellow', linewidths=1.0)
    ax.contour(xc[i0:i1], yc[j0:j1], VISC[j0:j1, i0:i1].astype(float), levels=[0.5], colors='cyan', linewidths=0.7, linestyles='--')
    if with3d:
        ax.contour(xc[i0:i1], yc[j0:j1], D3[j0:j1, i0:i1].astype(float), levels=[0.5], colors='magenta', linewidths=0.8)
def window(lon, lat, size):
    x, y = tr.transform(lon, lat); x -= RX; y -= RY; h = size/2; return (x - h, x + h, y - h, y + h)
sites = [("Timure", 85.374, 28.268, 1200*2.0, U + '4464359d-image.webp', U + '7ed780ce-image.webp',
          'PlanetScope, 27 May 2026', 'Pelican, 1 Sep 2026', True),
         ("Syabrubesi", 85.3394, 28.1683, 1200*1.7, S + 'syabrubesi_pre.webp', S + 'syabrubesi_post.webp',
          'PlanetScope, 27 May 2026', 'WorldView Legion, 7 Sep 2026', True)]
fig, axs = plt.subplots(2, 2, figsize=(7.4, 7.5))
for r, (nm, lon, lat, size, pre, post, dpre, dpost, w3) in enumerate(sites):
    ext = window(lon, lat, size)
    for c, (img, d) in enumerate(((pre, dpre), (post, dpost))):
        ax = axs[r, c]; ax.imshow(Image.open(img).convert('RGB'), extent=ext)
        if c == 1: overlay(ax, ext, w3)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'({"abcd"[2*r+c]}) {nm}: {d}' + (' (pre-event)' if c == 0 else ''), fontsize=7.5)
ax = axs[1, 1]
ax.plot([], [], 'r-', label='UNOSAT extent'); ax.plot([], [], '-', color='yellow', label='two-phase, Newtonian (max.)')
ax.plot([], [], '--', color='cyan', label='two-phase, viscoplastic (max.)'); ax.plot([], [], '-', color='magenta', label='nested 3D FPM (max.)')
ax.legend(fontsize=6, loc='lower right', framealpha=0.85)
fig.text(0.5, 0.005, 'Imagery: © Planet Labs PBC (Crisis Response Program) and © Vantor (Open Data Program), CC BY-NC 4.0; via trishuli-flood-trace.',
         ha='center', fontsize=6)
fig.tight_layout(rect=(0, 0.015, 1, 1)); fig.savefig('figs/satellite_syabrubesi.pdf', dpi=150); fig.savefig('/tmp/sat.png', dpi=70); print('ok')
