# Observed flood extent

The validation uses the satellite-derived mudflow/rockflow extent of UNITAR-UNOSAT, product FL20260826NPL
(26–28 August 2026). It is available from UNOSAT and, as GeoJSON, from the community repository
https://github.com/IbaadGEO/trishuli-flood-trace (`web/data/unosat_extent.geojson`).
It is not redistributed here; please obtain it from these sources and cite UNOSAT.

Build the masks read by `cluster/post.jl`:
```bash
python3 tools/clip_unosat.py unosat_extent.geojson valid/unosat_rasuwa_local.geojson   --x0 333800 --y0 3114600 --Lx 8200  --Ly 14400
python3 tools/make_obs_mask.py valid/unosat_rasuwa_local.geojson   valid/obs_rasuwa_4m.txt    --Lx 8200  --Ly 14400 --cell 4
python3 tools/clip_unosat.py unosat_extent.geojson valid/unosat_corridor_local.geojson --x0 309000 --y0 3080000 --Lx 33000 --Ly 49000
python3 tools/make_obs_mask.py valid/unosat_corridor_local.geojson valid/obs_corridor_12m.txt --Lx 33000 --Ly 49000 --cell 12
```
