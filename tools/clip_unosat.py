#!/usr/bin/env python3
"""clip_unosat.py EXTENT.geojson OUT_local.geojson [--x0 336216 --y0 3115368 --L 2000 | --Lx 8200 --Ly 14400] [--epsg 32645]
Clip the observed (UNOSAT) flood extent (lon/lat GeoJSON, e.g. trishuli-flood-trace/web/data/unosat_extent.geojson)
to the model window and convert it to the local model coordinates (metres from the window origin)."""
import json, argparse, numpy as np
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union
from shapely import transform as stransform
from pyproj import Transformer
ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out')
ap.add_argument('--x0', type=float, default=336216.0); ap.add_argument('--y0', type=float, default=3115368.0)
ap.add_argument('--L', type=float, default=2000.0); ap.add_argument('--Lx', type=float, default=None); ap.add_argument('--Ly', type=float, default=None); ap.add_argument('--epsg', type=int, default=32645)
a = ap.parse_args(); Lx = a.Lx or a.L; Ly = a.Ly or a.L
tr = Transformer.from_crs(4326, a.epsg, always_xy=True)
g = unary_union([shape(f['geometry']) for f in json.load(open(a.src))['features'] if f.get('geometry')])
g = stransform(g, lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])])
loc = stransform(g.intersection(box(a.x0, a.y0, a.x0 + Lx, a.y0 + Ly)), lambda c: c - [a.x0, a.y0])
json.dump({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {'source': a.src,
          'crs': f'local metres, origin EPSG:{a.epsg} ({a.x0},{a.y0})'}, 'geometry': mapping(loc)}]}, open(a.out, 'w'))
print(f'observed extent in the window: {loc.area/1e6:.3f} km2 -> {a.out}')
