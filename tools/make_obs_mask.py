#!/usr/bin/env python3
"""make_obs_mask.py LOCAL.geojson OUT.txt --Lx LX --Ly LY --cell C
Rasterises an observed flood extent (already clipped and shifted to local model coordinates with clip_unosat.py)
into the plain-text mask read by cluster/post.jl: first line 'nx ny cell 0 0', then ny rows of '0'/'1' from south to north.
Masks used in the paper:
  python3 tools/clip_unosat.py unosat_extent.geojson valid/unosat_rasuwa_local.geojson   --x0 333800 --y0 3114600 --Lx 8200  --Ly 14400
  python3 tools/make_obs_mask.py valid/unosat_rasuwa_local.geojson   valid/obs_rasuwa_4m.txt    --Lx 8200  --Ly 14400 --cell 4
  python3 tools/clip_unosat.py unosat_extent.geojson valid/unosat_corridor_local.geojson --x0 309000 --y0 3080000 --Lx 33000 --Ly 49000
  python3 tools/make_obs_mask.py valid/unosat_corridor_local.geojson valid/obs_corridor_12m.txt --Lx 33000 --Ly 49000 --cell 12
needs: numpy shapely"""
import json, argparse, numpy as np
from shapely.geometry import shape
from shapely import contains_xy
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--Lx', type=float, required=True); ap.add_argument('--Ly', type=float, required=True)
ap.add_argument('--cell', type=float, default=4.0)
a = ap.parse_args()
g = shape(json.load(open(a.src))['features'][0]['geometry'])
nx, ny, c = int(a.Lx/a.cell), int(a.Ly/a.cell), a.cell
xc = (np.arange(nx) + 0.5)*c; tot = 0
with open(a.out, 'w') as f:
    f.write(f"{nx} {ny} {c} 0.0 0.0\n")
    for j in range(ny):
        m = contains_xy(g, xc, np.full(nx, (j + 0.5)*c)); tot += m.sum()
        f.write(''.join('1' if v else '0' for v in m) + '\n')
print(f'{a.out}: {nx} x {ny} cells of {c} m, observed area {tot*c*c/1e6:.3f} km2')
