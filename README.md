# bhotekoshi-fpm

Meshfree **Finite Pointset Method (FPM)** solvers for debris floods in steep mountain valleys, and all scripts used
for the paper

> S. Tiwari, A. Klar: *A meshfree two-phase shallow-water and nested three-dimensional Finite Pointset Method for
> Himalayan debris floods: application to the 26 August 2026 Bhote Koshi event*, submitted to Computers & Fluids.

The code simulates the debris flood of 26 August 2026 from the Rasuwagadhi/Gyirong border through Syabrubesi,
Betrawati and Trishuli Bazar to Devighat (Nepal) and compares it with the satellite-derived flood extent.

## Models
- **Two-phase FPM-SWE** (`src/fpm_swe2p.jl`): depth-averaged solid and fluid point clouds with constant volumes
  (exact mass conservation per phase), buoyancy, terminal-velocity drag, buoyancy-reduced Coulomb friction for the
  solid, Manning friction for the fluid. Optional **viscoplastic fluid phase** (O'Brien–Julien quadratic rheology)
  whose yield stress and viscosity follow the computed solid fraction.
- **Single-phase FPM-SWE** (`src/fpm_swe.jl`) with Manning or Voellmy friction.
- **3D incompressible FPM** (`src/fpm3d_flood.jl`): Chorin projection, terrain wall points from a DEM, terrain-aware
  free-surface detection, inflow hydrographs, spray removal.
- **Nesting**: 3D windows driven by the two-phase discharge (`src/nested3d.jl`, `src/nested_corridor.jl`).

All derivatives use weighted least squares (generalized finite differences) on the moving points, with a Tikhonov
regularisation of the second-order coefficients only. The solvers are multithreaded (`julia -t N`).

## Requirements
- Julia ≥ 1.10, standard library only for the solvers, batch runs, evaluation and tests (tested with Julia 1.13).
  The scripts in `animation/` use the `Plots` package and ffmpeg for movies.
- Python 3 with numpy, scipy, rasterio, pyproj, shapely, scikit-image, matplotlib — only for building terrain grids,
  observation masks and some plots (`tools/`).

## Quick start
```bash
git clone https://github.com/<user>/bhotekoshi-fpm.git && cd bhotekoshi-fpm
julia -t 4 tests/runtests.jl        # verification tests (hydrostatics, dam break, two-phase dam break)
```
Single runs from the Julia REPL (`julia -t auto`), after building the terrain (see `terrain/README.md`):
```julia
include("src/fpm_swe2p.jl")
run_swe2p(ParamsSWE2P(dem = "terrain/rasuwa_hma_carved_8m.asc", dx = 12.0, T = 2100.0, tout = 20.0,
          alpha_in = 0.3, delta_deg = 2.0, U_T = 5.0,
          hydrograph = [(0.0, 2000.0), (120.0, 90000.0), (1500.0, 2000.0)],
          fluid_rheology = :newtonian,            # or :quadratic (viscoplastic)
          probes = [("Syabrubesi", 3481.0, 2618.0)], outdir = "runs/reach_dx12"))
```
All runs of the paper are defined in `cluster/runs.jl` and can be submitted on a Slurm cluster (`cluster/README.md`).
Output is written as legacy VTK point files (`frame_XXXX.vtk`, readable with ParaView) plus CSV time series.

## Repository layout
| folder | content |
|---|---|
| `src/` | solvers and nesting |
| `cluster/` | case definitions, Slurm scripts, evaluation (`post.jl`: arrival times, discharges, CSI scores, maps) |
| `tools/` | terrain from NASA HMA + Copernicus (`make_dem_hma.py`), observation masks, extent comparison, rendering |
| `animation/` | movies from the VTK frames |
| `tests/` | verification tests |
| `terrain/`, `valid/` | instructions to build the input data (data not stored in git) |

## Data
Terrain: NASA High Mountain Asia 8 m DEM (NSIDC) and Copernicus GLO-30 (ESA). Observed extent: UNITAR-UNOSAT
FL20260826NPL. See `terrain/README.md` and `valid/README.md` for sources, credits and build commands. The prepared
input files are available on Zenodo (DOI to be added).

## Citation and licence
Please cite the paper above (see `CITATION.cff`). The code is released under the MIT licence (`LICENSE`).
Parts of the code were developed with the assistance of a generative AI system (Claude, Anthropic) and were
reviewed and tested by the authors.
