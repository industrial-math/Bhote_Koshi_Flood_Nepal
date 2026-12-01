# Terrain files

The terrain grids are not stored in git (up to 90 MB each). Build them with `tools/make_dem_hma.py` from public data,
or download the files used in the paper from the Zenodo record (DOI to be added).

## Source data
- **NASA High Mountain Asia 8 m DEM** (Shean 2017, NSIDC, doi:10.5067/KXOVQ9L172S2), tile `HMA_DEM8m_MOS_20170716_tile-675.tif`.
- **Copernicus GLO-30 DEM** (ESA, doi:10.5270/ESA-c5d3d65), tiles `Copernicus_DSM_COG_10_N28_00_E085_00_DEM.tif` and
  `Copernicus_DSM_COG_10_N27_00_E085_00_DEM.tif`. These are used only to fill the voids of the HMA DEM.
  Credit: "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018,
  provided under COPERNICUS by the European Union and ESA; all rights reserved".

## Build commands
All grids use UTM zone 45N (EPSG:32645). The local model coordinates are metres from the lower-left grid node.
`--carve` removes adverse steps along the river: it finds the least-cost path from the inlet edge to the outlet edge,
takes the cumulative minimum of the bed along it and cuts a channel of width `--W`. Use `W >= 2 dx`.
```bash
pip install numpy scipy rasterio pyproj scikit-image
H=hma/HMA_DEM8m_MOS_20170716_tile-675.tif; C28=Copernicus_DSM_COG_10_N28_00_E085_00_DEM.tif; C27=Copernicus_DSM_COG_10_N27_00_E085_00_DEM.tif

# reach border -> below Syabrubesi (8.2 x 14.4 km, 8 m), origin (333800, 3114600)
python3 tools/make_dem_hma.py terrain/rasuwa_hma_carved_8m.asc --hma $H --cop $C28 \
        --bounds 333800 3114600 342000 3129000 --h 8 --carve --inlet north --outlet south --W 10
# 3D window Syabrubesi (2 x 2 km, 8 m), origin (336216, 3115368)
python3 tools/make_dem_hma.py terrain/syab_hma_carved_8m.asc --hma $H --cop $C28 \
        --bounds 336216 3115368 338216 3117368 --h 8 --carve --inlet north --outlet west --W 16
# corridor border -> Devighat (33 x 49 km, 12 m), origin (309000, 3080000); also writes *_path.csv (river path)
python3 tools/make_dem_hma.py terrain/corridor_hma_carved24_12m.asc --hma $H --cop $C28 $C27 \
        --bounds 309000 3080000 342000 3129000 --h 12 --carve --inlet north --outlet west --W 24
# 3D windows Betrawati (2 x 2 km) and Trishuli Bazar-Devighat (3.5 x 5.5 km), 8 m
python3 tools/make_dem_hma.py terrain/w_betrawati_carved_8m.asc --hma $H --cop $C28 $C27 \
        --bounds 320012 3094180 322012 3096180 --h 8 --carve --inlet north --outlet west --W 16
python3 tools/make_dem_hma.py terrain/w_trishuli_devighat_carved_8m.asc --hma $H --cop $C28 $C27 \
        --bounds 314000 3084000 317500 3089500 --h 8 --carve --inlet north --outlet south --W 16
```
The 3D window at Timure is cut from `rasuwa_hma_carved_8m.asc` at run time (`dem_window` in `cluster/runs.jl`).

The carving parameters of the window grids (`--outlet`, `--W`) are given as they were set up for the paper. Check
the river path (`*_path.csv`) after building.
