import os, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy.spatial import cKDTree
plt.rcParams.update({'font.size': 9})
R = '/home/claude/'
def terrain(d):
    T = open(d+'/terrain.vtk').read().split('\n'); nx, ny, _ = map(int, T[4].split()[1:])
    return np.array([l.split() for l in T[6:6+nx*ny]], float).reshape(ny, nx, 3)
def frame(fn):
    L = open(fn).read().split('\n'); n = int(L[4].split()[1])
    P = np.array([l.split() for l in L[5:5+n]], float).reshape(-1, 3)
    i = L.index('VECTORS velocity float'); V = np.array([l.split() for l in L[i+1:i+1+n]], float).reshape(-1, 3)
    S = {l.split()[1]: np.array(L[j+2:j+2+n], float) for j, l in enumerate(L) if l.startswith('SCALARS')}
    return P, V, S
x0, y0 = 333800, 3114600
Q = terrain(R+'r2p_A90'); sh = LightSource(315, 45).hillshade(Q[:, :, 2], dx=8, dy=8)
ext = (0, Q[0, -1, 0], 0, Q[-1, 0, 1])
path = np.load(R+'dem/rasuwa_hma_carved_8m.asc.path.npy'); px = path[:, 0]-x0; py = path[:, 1]-y0
s = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
obs = json.load(open(R+'valid/unosat_rasuwa_local.geojson'))['features'][0]['geometry']
def polys(g):
    cs = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
    return [np.array(p[0]) for p in cs]
gx, gy = 3481, 2618
# ---- E1 study area ----
fig, ax = plt.subplots(figsize=(4.2, 6.6))
ax.imshow(sh, extent=ext, origin='lower', cmap='gray', vmin=-0.2, vmax=1.1)
for p in polys(obs): ax.fill(p[:, 0], p[:, 1], color='r', alpha=0.45, lw=0)
ax.plot(px, py, 'b-', lw=0.6)
ax.add_patch(plt.Rectangle((2416, 768), 2000, 2000, fill=False, ec='m', lw=1.2))
ax.plot(gx, gy, 'k^', ms=6); ax.annotate('Syabrubesi\ngauge', (gx, gy), (300, 3700), fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.5))
ax.annotate('inflow\n(below Gyirong Port /\nRasuwagadhi)', (px[0], py[0]-50), (600, 12600), fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.6))
ax.text(4500, 1700, '3D\nwindow', color='m', fontsize=8)
ax.text(300, 300, 'Trishuli\n(outflow)', fontsize=8)
ax.set_xlabel('x [m]  (UTM 45N − 333 800)'); ax.set_ylabel('y [m]  (UTM 45N − 3 114 600)')
fig.tight_layout(); fig.savefig('figs/study_area.pdf', dpi=200); plt.close(fig)
# ---- E3 front position vs time ----
tree = cKDTree(np.c_[px, py]); sg = s[np.argmin(np.hypot(px-gx, py-gy))]
runs = [('r2p_B_d5', r'$\delta=5^\circ$, $Q_p$=45k', 20.0), ('r2p_A_long', r'$\delta=2^\circ$, $Q_p$=45k', 20.0), ('r2p_A90', r'$\delta=2^\circ$, $Q_p$=90k', 20.0)]
fig, ax = plt.subplots(figsize=(4.6, 3.2)); res = {}
for d, lab, tout in runs:
    fr = sorted(f for f in os.listdir(R+d) if f.startswith('frame')); T_ = []; S_ = []
    for f in fr:
        P, V, S = frame(R+d+'/'+f)
        if len(P) == 0: continue
        m = S['depth'] > 1.0; dist, j = tree.query(P[m, :2]); sj = s[j][dist < 300]
        T_.append(int(f[6:10])*tout); S_.append(np.percentile(sj, 99.5)/1000 if len(sj) else 0)
    ax.plot(T_, S_, '-', label=lab); res[d] = (T_, S_)
ax.axhline(sg/1000, color='k', lw=0.6); ax.text(30, sg/1000+0.25, 'Syabrubesi gauge', fontsize=8)
ax.axvspan(120 + 360, 120 + 960, color='g', alpha=0.15, label='observed arrival window')
ax.set_xlabel('t [s] (inflow peak at t = 120 s)'); ax.set_ylabel('front position along river [km]'); ax.set_xlim(0, 1800); ax.set_ylim(0, 18)
ax.legend(fontsize=7, loc='lower right'); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig('figs/front_time.pdf'); plt.close(fig)
print('gauge at s = %.0f m' % sg)
# ---- E6 hydrographs at the 3D window ----
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for d, lab, c in [('r2p_A_long', '$Q_p$ = 45k', 'C0'), ('r2p_A90', '$Q_p$ = 90k', 'C1')]:
    x = np.genfromtxt(R+d+'/xsec.csv', delimiter=',', dtype=None, names=True, encoding=None); x = x[x['section'] == 'window_N']
    k = 3; Qs = np.convolve(x['Q_s'], np.ones(2*k+1)/(2*k+1), 'same'); Qf = np.convolve(x['Q_f'], np.ones(2*k+1)/(2*k+1), 'same')
    x = x[k:-k]; Qs = Qs[k:-k]; Qf = Qf[k:-k]
    ax.plot(x['t'], (Qs+Qf)/1000, '-', color=c, label=lab+': mixture'); ax.plot(x['t'], Qs/1000, '--', color=c, lw=0.8, label=lab+': solid')
    print(d, 'peak mixture Q %.0f at t=%.0f, solid frac at peak %.2f' % ((Qs+Qf).max(), x['t'][np.argmax(Qs+Qf)], Qs[np.argmax(Qs+Qf)]/(Qs+Qf).max()))
ax.set_xlabel('t [s]  (runs end at 1800 s / 1727 s)'); ax.set_ylabel(r'discharge into the window [10$^3$ m$^3$/s]'); ax.legend(fontsize=7); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig('figs/hydrograph_window.pdf'); plt.close(fig)
print('ok')
