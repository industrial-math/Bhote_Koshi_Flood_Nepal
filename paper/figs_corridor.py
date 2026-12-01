# figs_corridor.py -- corridor overview map and probe time series (Gyirong -> Devighat)
import json, numpy as np, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from shapely.geometry import shape
R = '/home/claude/'
Z = np.loadtxt(R + 'corridor_hma_carved24_12m.asc', skiprows=6)[::-1][::4, ::4]; h = 48.0
P = np.genfromtxt(R + 'corridor_hma_carved24_12m_path.csv', delimiter=',', names=True)
obs = shape(json.load(open(R + 'valid/unosat_corridor_local.geojson'))['features'][0]['geometry'])
probes = [("Syabrubesi", 28296, 37212), ("Betrawati", 12012, 15180), ("Trishuli Bazar", 7860, 8028), ("Devighat", 6552, 5400)]
fig = plt.figure(figsize=(11, 7.2))
ax = fig.add_axes([0.04, 0.07, 0.42, 0.88])
ext = (0, Z.shape[1]*h/1000, 0, Z.shape[0]*h/1000)
ax.imshow(LightSource(315, 45).hillshade(Z, dx=h, dy=h), extent=ext, origin='lower', cmap='gray', vmin=-0.2, vmax=1.1)
geoms = obs.geoms if hasattr(obs, 'geoms') else [obs]
for g in geoms:
    x, y = g.exterior.xy; ax.fill(np.array(x)/1000, np.array(y)/1000, color='tab:red', alpha=0.55, lw=0)
ax.plot(P['x']/1000, P['y']/1000, color='tab:blue', lw=0.8)
for (nm, x0, y0, w, hh, c) in [("reach model", 24800, 34600, 8200, 14400, 'k'), ("3D Syabrubesi", 27216, 35368, 2000, 2000, 'm'),
                              ("3D Betrawati", 11012, 14180, 2000, 2000, 'm'), ("3D Trishuli-Devighat", 5000, 4000, 3500, 5500, 'm')]:
    ax.add_patch(plt.Rectangle((x0/1000, y0/1000), w/1000, hh/1000, fill=False, ec=c, lw=1.0, ls='--' if c == 'k' else '-'))
for nm, x, y in probes:
    ax.plot(x/1000, y/1000, 'y^', ms=7, mec='k'); ax.annotate(nm, (x/1000, y/1000), (x/1000 + 1.2, y/1000 - 0.4), fontsize=8,
                                                             bbox=dict(fc='w', alpha=0.7, lw=0, pad=1))
ax.plot(31.8, 49.0, 'ko', ms=5); ax.annotate('inflow (border)', (31.8, 49.0), (20.5, 46.6), fontsize=8, bbox=dict(fc='w', alpha=0.7, lw=0, pad=1))
ax.set_xlabel('x [km] (UTM 45N $-$ 309 km)'); ax.set_ylabel('y [km] (UTM 45N $-$ 3080 km)')
ax.set_title('(a) corridor, observed extent (red), river path, 3D windows', fontsize=9)
# (b) probe time series of the viscoplastic run, arrival of the Newtonian run, observations
ax2 = fig.add_axes([0.56, 0.55, 0.42, 0.40])
rows = list(csv.DictReader(open('/home/claude/res1121/results/corr3h_newt/probes.csv')))
rowsv = list(csv.DictReader(open('/home/claude/res1121/results/corr3h_pit1/probes.csv')))
t0 = 8*60 + 42   # t = 0 <-> 08:42 NPT
cols = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
for (nm, _, _), c in zip(probes, cols):
    key = nm.replace(' ', '')
    r = [x for x in rows if x['probe'] == key]; t = np.array([float(x['t']) for x in r]); d = np.array([float(x['h']) for x in r])
    dm = np.array([d[(t > ti - 60) & (t <= ti)].mean() for ti in t])   # trailing 60-s mean
    ax2.plot(t0 + t/60, dm, color=c, label=nm)
    r = [x for x in rowsv if x['probe'] == key]; tv = np.array([float(x['t']) for x in r]); dv = np.array([float(x['h']) for x in r])
    dmv = np.array([dv[(tv > ti - 60) & (tv <= ti)].mean() for ti in tv]); ax2.plot(t0 + tv/60, dmv, color=c, ls='--', lw=0.8)
ax2.axvspan(8*60+50, 9*60, color='tab:blue', alpha=0.15); ax2.axvspan(9*60+20, 9*60+30, color='tab:orange', alpha=0.2)
ax2.axvline(10*60+30, color='tab:orange', ls=':', lw=1)
ax2.text(10*60+32, 44, 'Betrawati\npeak\n(Geopera)', fontsize=7, color='tab:orange')
ax2.set_xticks(range(9*60, 11*60+46, 30)); ax2.set_xticklabels([f'{m//60:02d}:{m%60:02d}' for m in range(9*60, 11*60+46, 30)], fontsize=8)
ax2.set_xlim(8*60+40, 11*60+45); ax2.set_ylabel('depth (60-s mean) [m]'); ax2.legend(fontsize=7, loc='center right', bbox_to_anchor=(1.0, 0.62)); ax2.grid(alpha=0.3)
ax2.set_title('(b) probe depths (60-s mean), 3-h runs: Newtonian (solid), viscoplastic (dashed);\n    shaded: observed loss of the gauges', fontsize=8)
# (c) longitudinal bed profile
ax3 = fig.add_axes([0.56, 0.08, 0.42, 0.34])
s = np.r_[0, np.cumsum(np.hypot(np.diff(P['x']), np.diff(P['y'])))]/1000
ax3.plot(s, P['zbed'], 'k', lw=1)
for nm, x, y in probes:
    k = np.argmin(np.hypot(P['x']-x, P['y']-y)); ax3.plot(s[k], P['zbed'][k], 'y^', mec='k')
    dy = {'Trishuli Bazar': 380, 'Devighat': 150}.get(nm, 80); dx = {'Trishuli Bazar': -2, 'Devighat': 1.5}.get(nm, 0.5)
    ax3.annotate(nm, (s[k], P['zbed'][k]), (s[k]+dx, P['zbed'][k]+dy), fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.4))
ax3.set_xlabel('distance along the river [km]'); ax3.set_ylabel('bed elevation [m]'); ax3.grid(alpha=0.3)
ax3.set_title('(c) river profile (carved HMA/Copernicus terrain)', fontsize=9)
fig.savefig('figs/corridor.pdf'); fig.savefig('/tmp/corridor.png', dpi=80); print('ok')
