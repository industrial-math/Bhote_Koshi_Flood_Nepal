#!/usr/bin/env python3
"""corridor_post.py RUNDIR PATH_CSV [--tout 30]
   front position along the river vs time (points with depth > base + 2 m) and arrival times at the probes
   (60-s running mean of the probe depth rising 3 m above its value at t < 60 s)"""
import os, sys, argparse, numpy as np
from scipy.spatial import cKDTree
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('path'); ap.add_argument('--tout', type=float, default=30.0)
a = ap.parse_args()
P_ = np.genfromtxt(a.path, delimiter=',', names=True); px, py = P_['x'], P_['y']
s = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]; tree = cKDTree(np.c_[px, py])
pr = np.genfromtxt(os.path.join(a.run, 'probes.csv'), delimiter=',', dtype=None, names=True, encoding=None)
print('probe arrivals (rise of the 60-s mean depth by 3 m):')
for name in dict.fromkeys(pr['probe']):
    m = pr['probe'] == name; t = pr['t'][m]; h = pr['h'][m]
    h0 = h[t < 60].mean() if (t < 60).any() else 0.0
    hm = np.array([h[(t > ti-60) & (t <= ti)].mean() for ti in t])
    k = np.argmax(hm > h0 + 3.0) if (hm > h0 + 3.0).any() else None
    print(f'  {name:14s} base {h0:5.2f} m  ' + (f'arrival t = {t[k]:6.0f} s ({(t[k]-120)/60:5.1f} min after the inflow peak), max h {h.max():5.1f} m' if k is not None else f'no arrival yet (t_end {t[-1]:.0f} s)'))
print('front (99.5th percentile of the along-river position of points deeper than 10 m, within 400 m of the river):')
for f in sorted(x for x in os.listdir(a.run) if x.startswith('frame'))[::5]:
    L = open(os.path.join(a.run, f)).read().split('\n'); n = int(L[4].split()[1])
    if n < 10: continue
    P = np.array([l.split() for l in L[5:5+n]], float); k = L.index('SCALARS depth float 1'); h = np.array(L[k+2:k+2+n], float)
    d, j = tree.query(P[h > 10.0, :2]); sj = s[j][d < 400]
    if len(sj): print(f'  t = {int(f[6:10])*a.tout:6.0f} s   front {np.percentile(sj, 99.5)/1000:6.1f} km')
