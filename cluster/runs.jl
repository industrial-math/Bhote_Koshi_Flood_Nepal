# runs.jl -- all runs of the resolution study and the non-Newtonian sensitivity study (RHRK Elwetritsch or any machine)
#
#   julia -t 32 runs.jl list            # list the cases
#   julia -t 32 runs.jl res_swe_dx8     # run one case; output in runs/<case>/
#
# Common set-up (paper, Section 5): Gyirong/Rasuwagadhi -> Syabrubesi reach on the HMA 8 m terrain, inflow hydrograph
# 2000 -> 90 000 m3/s (t = 120 s) -> 2000 m3/s (t = 1500 s), solid fraction 0.3, delta = 2 deg, U_T = 5 m/s, n = 0.04.
#
# Resolution study (Table "tab:resolution"):
#   res_swe_dx12 / dx8 / dx6   two-phase FPM-SWE, dx = 12 (reference = paper), 8 and 6 m
#   res_3d_dx8 / dx6 / dx4     nested 3D FPM in the 2 km Syabrubesi window, all driven by the SAME inflow
#                              (flux through the window's northern edge in res_swe_dx12), so only the 3D spacing changes
# Non-Newtonian sensitivity (Section "Role of the non-Newtonian fluid phase"), FPM-SWE dx = 12 m:
#   nn_a03_pit1                O'Brien-Julien quadratic rheology, Aspen Pit 1 coefficients, alpha_in = 0.3
#   nn_a03_weak / nn_a03_strong   yield stress and viscosity x 0.1 / x 10 (same exponents)
#   nn_a04_newt / nn_a04_pit1  alpha_in = 0.4, Newtonian / quadratic
#   nn_a05_newt / nn_a05_pit1  alpha_in = 0.5, Newtonian / quadratic
#   (the Newtonian reference at alpha_in = 0.3 is res_swe_dx12)
#   corr_newt / corr_pit1      whole corridor to Devighat (66 km), dx = 12 m, 5400 s, base flow 500 m3/s
const ROOT = @__DIR__
# Output directory: $FPM_RUNS if set (e.g. export FPM_RUNS=/scratch/$USER/fpm_runs), otherwise ./runs
const RUNSDIR = get(ENV, "FPM_RUNS", joinpath(@__DIR__, "runs"))
mkpath(RUNSDIR)
const HYD90 = [(0.0, 2000.0), (120.0, 90000.0), (1500.0, 2000.0)]
# (a1 [Pa], a2 [Pa s]) with b1 = 25.7, b2 = 22.1  (tau_y = a1 exp(b1 Cv), eta = a2 exp(b2 Cv))
const RHEO = Dict("pit1" => (0.0181, 0.0036), "weak" => (0.00181, 0.00036), "strong" => (0.181, 0.036))
const PROBE_SYAB = [("Syabrubesi", 3481.0, 2618.0)]
const XSEC_WIN = [("window_N", 2416.0, 2768.0, 4416.0, 2768.0)]   # northern edge of the 2 km 3D window
const PROBES_CORRIDOR = [("Syabrubesi", 28296.0, 37212.0), ("Betrawati", 12012.0, 15180.0),
                         ("TrishuliBazar", 7860.0, 8028.0), ("Devighat", 6552.0, 5400.0)]

const CASES = Dict(
    "res_swe_dx12" => (:rasuwa, 12.0, 0.3, "newt"),
    "res_swe_dx8"  => (:rasuwa,  8.0, 0.3, "newt"),
    "res_swe_dx6"  => (:rasuwa,  6.0, 0.3, "newt"),
    "res_3d_dx8"   => (:nested,  8.0, 0.0, ""),
    "res_3d_dx6"   => (:nested,  6.0, 0.0, ""),
    "res_3d_dx4"   => (:nested,  4.0, 0.0, ""),
    "nn_a03_pit1"   => (:rasuwa, 12.0, 0.3, "pit1"),
    "nn_a03_weak"   => (:rasuwa, 12.0, 0.3, "weak"),
    "nn_a03_strong" => (:rasuwa, 12.0, 0.3, "strong"),
    "nn_a04_newt"   => (:rasuwa, 12.0, 0.4, "newt"),
    "nn_a04_pit1"   => (:rasuwa, 12.0, 0.4, "pit1"),
    "nn_a05_newt"   => (:rasuwa, 12.0, 0.5, "newt"),
    "nn_a05_pit1"   => (:rasuwa, 12.0, 0.5, "pit1"),
    "corr_newt" => (:corridor, 12.0, 0.3, "newt"),
    "corr_pit1" => (:corridor, 12.0, 0.3, "pit1"),
    # 3-hour corridor runs on the final terrain (N27 included): flood reaches Betrawati, Trishuli Bazar and Devighat
    "corr3h_newt"     => (:corridor3h, 12.0, 0.3, "newt"),
    "corr3h_pit1"     => (:corridor3h, 12.0, 0.3, "pit1"),
    "corr3h_newt_dx8" => (:corridor3h,  8.0, 0.3, "newt"),
    # nested 3D windows (8 m): Timure at the border (inflow = border hydrograph), Betrawati and Trishuli Bazar-Devighat
    # (inflow = flux of the 3-h Newtonian corridor run corr3h_newt through the window's northern edge)
    "w3d_timure"            => (:timure3d, 8.0, 0.3, ""),
    "w3d_betrawati"         => (:corr3d,   8.0, 0.3, "betrawati"),
    "w3d_trishuli_devighat" => (:corr3d,   8.0, 0.3, "trishuli_devighat"))

case = isempty(ARGS) ? "list" : ARGS[1]
if case == "list" || !haskey(CASES, case)
    case == "list" || println("unknown case '$case'")
    for k in sort(collect(keys(CASES))); println("  ", rpad(k, 15), CASES[k]); end
    exit(case == "list" ? 0 : 1)
end
kind, dx, alpha, rheo = CASES[case]
outdir = joinpath(RUNSDIR, case)
# smoke test: FPM_TEST_T=20 julia runs.jl <case>  -> only 20 s of simulated time, output in runs/test_<case>
TT = parse(Float64, get(ENV, "FPM_TEST_T", "0")); TT > 0 && (outdir = joinpath(RUNSDIR, "test_" * case))
Tof(T) = TT > 0 ? TT : T
println("case $case: $kind, dx = $dx m, alpha_in = $alpha, rheology = $rheo, threads = $(Threads.nthreads()), output -> $outdir")

if kind === :timure3d
    include(joinpath(ROOT, "..", "src", "fpm3d_flood.jl"))
    # 2.4 x 2.4 km window around Timure, cut from the reach terrain; its northern edge is the border inflow section
    win = (339296.0, 3126600.0, 341696.0, 3129000.0)
    mkpath(outdir); open(joinpath(outdir, "nesting.txt"), "w") do io
        println(io, "inflow=border hydrograph HYD90 from 6000 m3/s (3D t=0 = SWE t=5.5 s)\nrho=1420\nv_in=10\nx_offset=$(win[1] - 333800.0)\ny_offset=$(win[2] - 3114600.0)")
    end
    run_flood(Params3(; dem = joinpath(ROOT, "..", "terrain", "rasuwa_hma_carved_8m.asc"), dem_window = win, dx = dx, T = Tof(400.0),
                      tout = 5.0, rho = 0.3*2400 + 0.7*1000, v_in = 10.0,
                      # border hydrograph, started at 6000 m3/s (t = 5.5 s of HYD90) so that the first inflow layer is resolved
                      hydrograph = [(0.0, 6000.0), (114.5, 90000.0), (1494.5, 2000.0)], depth_in = 0.0, t_ramp = 0.0,
                      cfl = parse(Float64, get(ENV, "FPM_CFL3D", "0.2")), outdir = outdir))
elseif kind === :corr3d
    include(joinpath(ROOT, "..", "src", "nested_corridor.jl"))
    swe = joinpath(RUNSDIR, "corr3h_newt")
    isfile(joinpath(swe, "DONE")) || error("the corridor 3D windows need the finished run $swe")
    run_window(rheo, swe; dx = dx, T = Tof(3600.0), tout = 10.0, swe_tout = 30.0, terrain_dir = joinpath(ROOT, "..", "terrain"),
               outdir = outdir, cfl = parse(Float64, get(ENV, "FPM_CFL3D", "0.2")))
elseif kind === :nested
    include(joinpath(ROOT, "..", "src", "nested3d.jl"))
    swe = joinpath(RUNSDIR, TT > 0 && isdir(joinpath(RUNSDIR, "test_res_swe_dx12")) && !isdir(joinpath(RUNSDIR, "res_swe_dx12")) ? "test_res_swe_dx12" : "res_swe_dx12")
    isfile(joinpath(swe, "xsec.csv")) || error("the nested 3D runs need the finished run $swe")
    hyd, rho, vin, t0 = swe_inflow(swe)
    mkpath(outdir); open(joinpath(outdir, "nesting.txt"), "w") do io
        println(io, "swe_run=res_swe_dx12\nt0_swe=$t0\nrho=$rho\nv_in=$vin\nx_offset=2416.0\ny_offset=768.0")
    end
    run_flood(Params3(; dem = joinpath(ROOT, "..", "terrain", "syab_hma_carved_8m.asc"), dx = dx, T = Tof(400.0), tout = 5.0,
                      rho = rho, v_in = vin, hydrograph = hyd, depth_in = 0.0, t_ramp = 0.0, cfl = parse(Float64, get(ENV, "FPM_CFL3D", "0.2")), outdir = outdir))
else
    include(joinpath(ROOT, "..", "src", "fpm_swe2p.jl"))
    rk = rheo == "newt" ? (; fluid_rheology = :newtonian) :
         (; fluid_rheology = :quadratic, tauy_a1 = RHEO[rheo][1], tauy_b1 = 25.7, eta_a2 = RHEO[rheo][2], eta_b2 = 22.1)
    if kind === :rasuwa
        P = ParamsSWE2P(; dem = joinpath(ROOT, "..", "terrain", "rasuwa_hma_carved_8m.asc"), dx = dx, T = Tof(2100.0), tout = 20.0,
                        alpha_in = alpha, delta_deg = 2.0, U_T = 5.0, hydrograph = HYD90,
                        probes = PROBE_SYAB, xsec = XSEC_WIN, outdir = outdir, rk...)
    else
        dem = joinpath(ROOT, "..", "terrain", "corridor_hma_carved24_12m.asc")
        P = ParamsSWE2P(; dem = dem, dx = dx, T = Tof(kind === :corridor3h ? 10800.0 : 5400.0), tout = 30.0, alpha_in = alpha, delta_deg = 2.0, U_T = 5.0,
                        hydrograph = HYD90, base_Q = 500.0, base_path = replace(dem, ".asc" => "_path.csv"),
                        probes = PROBES_CORRIDOR, outdir = outdir, rk...)
    end
    run_swe2p(P)
end
# DONE only if the run reached its end time (a stopped run, e.g. a 3D blow-up, leaves no DONE and is resubmitted)
Tend = kind in (:nested, :timure3d) ? Tof(400.0) : kind === :corr3d ? Tof(3600.0) : kind === :rasuwa ? Tof(2100.0) : kind === :corridor3h ? Tof(10800.0) : Tof(5400.0)
tout = kind in (:nested, :timure3d) ? 5.0 : kind === :corr3d ? 10.0 : kind === :rasuwa ? 20.0 : 30.0
nfr = count(f -> startswith(f, "frame_") && endswith(f, ".vtk"), readdir(outdir))
if nfr >= floor(Int, Tend/tout + 1e-6)
    open(joinpath(outdir, "DONE"), "w") do io; println(io, "finished"); end
    println("case $case finished")
else
    println("case $case STOPPED EARLY: $nfr frames, about t = $((nfr - 1)*tout) s of $Tend s (see the warning above)")
    exit(2)
end
