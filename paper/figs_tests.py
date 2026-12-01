import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3})
D = 'data/'; g = 9.81
# --- Fig 1: 3D hydrostatic ---
p = np.genfromtxt(D+'hydro3d_p.csv', delimiter=',', names=True); v = np.genfromtxt(D+'hydro3d_vt.csv', delimiter=',', names=True)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
H = 0.8; ax[0].plot(1000*g*(H - p['z']), p['z'], 'k-', lw=1, label=r'$\rho g (H-z)$')
ax[0].plot(p['p'], p['z'], 'o', ms=2, mfc='none', color='C0', label='FPM 3D')
ax[0].set_xlabel('pressure [Pa]'); ax[0].set_ylabel('z [m]'); ax[0].legend(fontsize=8)
ax[1].semilogy(v['t'], v['vmax'], 'C0-'); ax[1].set_xlabel('t [s]'); ax[1].set_ylabel(r'max $|\mathbf{v}|$ [m/s]'); ax[1].set_ylim(1e-12, 1e-6)
ax[0].set_title('(a)'); ax[1].set_title('(b)')
fig.tight_layout(); fig.savefig('figs/hydrostatic3d.pdf'); plt.close(fig)
err = np.abs(p['p'] - 1000*g*(H - p['z']))[p['fs'] == 0]
print('hydro3d: mean |p - rho g h| / (rho g H) = %.2e, max |v| end %.2e' % (err.mean()/(1000*g*H), v['vmax'][-1]))
# --- Fig 2: dam break ---
h0 = 10; x0 = 50; t = 2.0; c = np.sqrt(g*h0)
def R(x):
    xi = (x - x0)/t; return np.where(xi <= -c, h0, np.where(xi >= 2*c, 0, (2*c - xi)**2/(9*g)))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
xx = np.linspace(0, 140, 800); ax[0].plot(xx, R(xx), 'k-', lw=1.2, label='Ritter')
for dx, col in [('1.0', 'C1'), ('0.5', 'C2'), ('0.25', 'C0')]:
    d = np.genfromtxt(D+f'dambreak_dx{dx}.csv', delimiter=',', names=True); m = abs(d['y'] - 10) < 7
    ax[0].plot(d['x'][m], d['h'][m], '.', ms=1, color=col, label=f'FPM-SWE, dx = {dx} m')
ax[0].set_xlim(0, 120); ax[0].set_xlabel('x [m]'); ax[0].set_ylabel('h [m]'); ax[0].legend(fontsize=7, markerscale=6); ax[0].set_title('(a) t = 2 s')
cv = np.genfromtxt(D+'dambreak_conv.csv', delimiter=',', names=True)
ax[1].loglog(cv['dx'], cv['err'], 'o-C0', label='mean $|h-h_R|/h_0$'); ax[1].loglog(cv['dx'], cv['err'][0]*(cv['dx']/cv['dx'][0]), 'k--', lw=0.8, label='slope 1')
ax[1].set_xlabel('dx [m]'); ax[1].set_ylabel('error'); ax[1].legend(fontsize=8); ax[1].set_title('(b) convergence')
fig.tight_layout(); fig.savefig('figs/dambreak.pdf'); plt.close(fig)
r = np.log(cv['err'][:-1]/cv['err'][1:])/np.log(cv['dx'][:-1]/cv['dx'][1:]); print('dam-break errors', cv['err'], 'rates', r)
# --- Fig 3: lake at rest ---
l = np.genfromtxt(D+'lake.csv', delimiter=',', names=True)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ax.semilogy(l['t'], np.maximum(l['umax_1p'], 1e-16), label='single phase')
ax.semilogy(l['t'], np.maximum(l['umax_2p_f'], 1e-16), label='two-phase, fluid')
ax.semilogy(l['t'], np.maximum(l['umax_2p_s'], 1e-16), label='two-phase, solid')
ax.set_xlabel('t [s]'); ax.set_ylabel(r'max $|\mathbf{u}|$ [m/s]'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig('figs/lake.pdf'); plt.close(fig)
print('lake: final umax 1p %.2e 2p_f %.2e 2p_s %.2e' % (l['umax_1p'][-1], l['umax_2p_f'][-1], l['umax_2p_s'][-1]))
# --- Fig 4: two-phase dam break profiles (phase depths from binned volumes, channel width 20 m) ---
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
for ax, tag, lab in zip(axs, ['d15', 'd02'], [r'$\delta = 15^\circ$', r'$\delta = 2^\circ$']):
    d = np.genfromtxt(D+f'twophase_dambreak_{tag}.csv', delimiter=',', dtype=None, names=True, encoding=None)
    bins = np.arange(0, 200, 5.0); xc = 0.5*(bins[1:] + bins[:-1])
    for tt, ls in [(5.0, ':'), (10.0, '--'), (20.0, '-')]:
        for ph, col in [('s', '#8b5a2b'), ('f', '#2a6fdb')]:
            m = (d['t'] == tt) & (d['phase'] == ph)
            hv, _ = np.histogram(d['x'][m], bins, weights=d['V'][m]); ax.plot(xc, hv/(5.0*20.0), ls, color=col, lw=1.2)
    ax.plot([], [], '-', color='#8b5a2b', label='solid $h_s$'); ax.plot([], [], '-', color='#2a6fdb', label='fluid $h_f$')
    for tt, ls in [(5, ':'), (10, '--'), (20, '-')]: ax.plot([], [], ls, color='gray', label=f't = {tt} s')
    ax.set_ylabel('depth [m]'); ax.set_title(lab, fontsize=9); ax.legend(fontsize=7, ncol=5)
axs[1].set_xlabel('x [m]'); fig.tight_layout(); fig.savefig('figs/twophase_dambreak.pdf'); plt.close(fig)
print('figs ok')
