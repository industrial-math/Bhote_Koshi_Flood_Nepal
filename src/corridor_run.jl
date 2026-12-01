# corridor_run.jl -- two-phase FPM-SWE from Gyirong Port / Rasuwagadhi to Devighat (about 66 km of river)
#
# 1) Terrain (Terminal, once; needs: pip3 install numpy scipy rasterio pyproj scikit-image):
#      cd ~/Bhote_koshi/fpm_flood
#      python3 tools/make_dem_hma.py corridor_hma_carved24_12m.asc \
#          --hma hma/HMA_DEM8m_MOS_20170716_tile-675.tif \
#          --cop ../Copernicus_DSM_COG_10_N28_00_E085_00_DEM.tif ../Copernicus_DSM_COG_10_N27_00_E085_00_DEM.tif \
#          --bounds 309000 3080000 342000 3129000 --h 12 --carve --inlet north --outlet west --W 24
#    (origin of the local coordinates: UTM 45N (309000, 3080000); 2751 x 4084 nodes, ~100 MB)
#
# 2) Run (REPL, julia -t auto):
#      cd(expanduser("~/Bhote_koshi/fpm_flood")); include("corridor_run.jl")
#      run_corridor(12.0)                        # dx = 12 m, 5400 s, river base flow 500 m3/s (several hours on 12 threads)
#      run_corridor(12.0; base_Q=0.0)            # dry valley (for comparison)
#    then in Terminal:  python3 tools/corridor_post.py corr_Q90k_dx12 corridor_hma_carved24_12m_path.csv --tout 30
#
# Notes
#  - dx must resolve the gorge: the valley bottom is 60-120 m wide between Syabrubesi and Betrawati. With dx = 24 m
#    (2-3 points across) the flow is artificially dammed and the front stalls. Use dx <= 12 m.
#  - The carved channel width W (24 m above) must be at least 2 dx, otherwise points cannot pass DEM steps.
#  - The terrain script also writes <dem>_path.csv (river path, local coordinates), needed for the base flow.
#  - Observed onsets: Gyirong Port 08:44, Syabrubesi gauge 08:50-09:00, Betrawati gauge 09:20-09:30 (telemetry loss);
#    Geopera's reconstruction puts the PEAK at Betrawati at about 10:30.
#    (t = 0 of the run ~ 08:42, the inflow peak at t = 120 s ~ 08:44).
include(joinpath(@__DIR__, "fpm_swe2p.jl"))

const PROBES_CORRIDOR = [("Syabrubesi", 28296.0, 37212.0), ("Betrawati", 12012.0, 15180.0),
                         ("TrishuliBazar", 7860.0, 8028.0), ("Devighat", 6552.0, 5400.0)]

function run_corridor(dx = 12.0; Qp = 90000.0, T = 5400.0, tout = 30.0, delta = 2.0, U_T = 5.0, alpha = 0.3,
                      base_Q = 500.0, dem = joinpath(@__DIR__, "..", "terrain", "corridor_hma_carved24_12m.asc"), outdir = nothing)
    outdir = something(outdir, joinpath(@__DIR__, "corr_Q$(round(Int, Qp/1000))k_dx$(round(Int, dx))"))
    run_swe2p(ParamsSWE2P(dem = dem, dx = dx, T = T, tout = tout, alpha_in = alpha, delta_deg = delta, U_T = U_T,
                          hydrograph = [(0.0, 2000.0), (120.0, Qp), (1500.0, 2000.0)],
                          base_Q = base_Q, base_path = replace(dem, ".asc" => "_path.csv"),
                          probes = PROBES_CORRIDOR, outdir = outdir))
end

# arrival times (first time the mixture depth exceeds 0.5 m at each probe)
function arrivals(dir)
    for l in readlines(joinpath(dir, "probes.csv"))[2:end]
        c = split(l, ","); t = parse(Float64, c[1]); nm = c[2]; h = parse(Float64, c[3])
        if h > 0.5 && !(nm in keys(_seen)); _seen[nm] = t; end
    end
    for (k, v) in sort(collect(_seen); by = x -> x[2]); @printf("%-14s t = %6.0f s  (%.1f min after the inflow peak)\n", k, v, (v - 120)/60); end
    empty!(_seen)
end
const _seen = Dict{String,Float64}()
