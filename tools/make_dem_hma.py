#!/usr/bin/env python3
"""make_dem_hma.py OUT.asc --hma HMA.tif --cop COP.tif --bounds XMIN YMIN XMAX YMAX [--h 8] [--epsg 32645]
                    [--carve --inlet north --outlet west --W 20 --bank 1.0]
NASA HMA 8 m DEM (ellipsoidal heights) on a metric grid, holes filled with Copernicus GLO-30 shifted by a smooth
local HMA-minus-Copernicus offset (datum + bias), optional removal of adverse slopes along the river (least-cost
path from the inlet edge to the outlet edge, cumulative minimum, channel of width W cut along it).
Heights stay in the HMA (WGS84 ellipsoid) datum; only height differences matter for the flow models."""
import argparse, numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--hma', required=True); ap.add_argument('--cop', required=True, nargs='+', help='one or more Copernicus GLO-30 tiles')
ap.add_argument('--bounds', nargs=4, type=float, required=True); ap.add_argument('--h', type=float, default=8.0)
ap.add_argument('--epsg', type=int, default=32645); ap.add_argument('--carve', action='store_true')
ap.add_argument('--inlet', default='north'); ap.add_argument('--outlet', default='west')
ap.add_argument('--W', type=float, default=20.0); ap.add_argument('--bank', type=float, default=1.0)
a = ap.parse_args()
x0, y0, x1, y1 = a.bounds; h = a.h
nx = int(round((x1 - x0)/h)) + 1; ny = int(round((y1 - y0)/h)) + 1
tr = from_origin(x0 - h/2, y0 + (ny - 1)*h + h/2, h, h)           # row 0 = north, cell centres on the grid
def warp(fn, nod):
    Z = np.full((ny, nx), np.nan, np.float64)
    with rasterio.open(fn) as s:
        reproject(rasterio.band(s, 1), Z, dst_transform=tr, dst_crs=f'EPSG:{a.epsg}', resampling=Resampling.bilinear,
                  src_nodata=nod if nod is not None else s.nodata, dst_nodata=np.nan)
    return Z
H = warp(a.hma, -9999.0)
C = np.full_like(H, np.nan)
for fn in a.cop:
    Ci = warp(fn, None); C = np.where(np.isfinite(C), C, Ci)
ok = np.isfinite(H) & np.isfinite(C); void = ~np.isfinite(H)
d = np.where(ok, H - C, 0.0); w = ok.astype(float)
s = 50.0/h                                                         # ~50 m smoothing of the offset field
off = gaussian_filter(d, s)/np.maximum(gaussian_filter(w, s), 1e-6)
far = gaussian_filter(w, s) < 1e-3; off[far] = np.median(d[ok])
Z = np.where(void, C + off, H)
gap = ~np.isfinite(Z)
if gap.any():                          # no HMA and no Copernicus: fill by iterative neighbour averaging (Laplace-like)
    print(f'filling {100*gap.mean():.1f} % without any DEM by interpolation (provisional)')
    Zf = np.where(gap, np.nanmean(Z), Z)
    from scipy.ndimage import uniform_filter
    for _ in range(400):
        Zs = uniform_filter(Zf, 5); Zf[gap] = Zs[gap]
    Z = Zf
print(f'{nx} x {ny} nodes, h = {h} m; HMA holes {100*void.mean():.1f} % filled; median HMA-COP offset {np.median(d[ok]):.2f} m')
if a.carve:
    from skimage.graph import route_through_array
    from scipy.spatial import cKDTree
    def edge(side):
        if side == 'north': return [(0, c) for c in range(nx)]
        if side == 'south': return [(ny-1, c) for c in range(nx)]
        if side == 'west':  return [(r, 0) for r in range(ny)]
        return [(r, nx-1) for r in range(ny)]
    ein = min(edge(a.inlet), key=lambda rc: Z[rc]); eout = min(edge(a.outlet), key=lambda rc: Z[rc])
    sc = max(15.0, (np.nanmax(Z) - np.nanmin(Z))/60.0)          # keeps exp() finite for large relief
    path, _ = route_through_array(np.exp((Z - Z.min())/sc), ein, eout, fully_connected=True, geometric=True)
    path = np.array(path); zp = Z[path[:, 0], path[:, 1]]; zc = np.minimum.accumulate(zp)
    print(f'river path {len(path)} cells ({len(path)*h/1000:.1f} km), {Z[ein]:.1f} -> {Z[eout]:.1f} m; adverse steps removed: max {np.max(zp-zc):.1f} m, '
          f'{np.mean(zp-zc > 0.5)*100:.0f} % of the path lowered by > 0.5 m')
    rr, cc = np.mgrid[0:ny, 0:nx]
    dist, k = cKDTree(path*h).query(np.c_[rr.ravel()*h, cc.ravel()*h], distance_upper_bound=400.0)
    k = np.minimum(k, len(path)-1); cut = zc[k] + a.bank*np.maximum(dist - a.W/2, 0.0)
    cut[~np.isfinite(dist)] = np.inf
    Z = np.minimum(Z, cut.reshape(ny, nx))
    np.save(a.out + '.path.npy', np.c_[x0 + path[:, 1]*h, y0 + (ny - 1 - path[:, 0])*h, zc])
    with open(a.out.replace('.asc', '') + '_path.csv', 'w') as f:            # local coordinates, thinned to ~4 h
        f.write('x,y,zbed\n')
        for k in range(0, len(path), 4): f.write(f'{path[k, 1]*h:.1f},{(ny - 1 - path[k, 0])*h:.1f},{zc[k]:.2f}\n')
        f.write(f'{path[-1, 1]*h:.1f},{(ny - 1 - path[-1, 0])*h:.1f},{zc[-1]:.2f}\n')
with open(a.out, 'w') as f:
    f.write(f'ncols {nx}\nnrows {ny}\nxllcenter {x0:.2f}\nyllcenter {y0:.2f}\ncellsize {h}\nNODATA_value -9999\n')
    for r in range(ny): f.write(' '.join(f'{v:.2f}' for v in Z[r]) + '\n')
print('wrote', a.out)
