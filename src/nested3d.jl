# nested3d.jl -- 3D FPM run of the 2 km Syabrubesi window, driven by the two-phase FPM-SWE run upstream.
# The inflow through the window's northern edge (section "window_N" in <swe_run>/xsec.csv) becomes the
# inflow hydrograph Q(t) of fpm3d_flood.jl; the 3D fluid is the debris-flood MIXTURE with the density from
# the SWE solid fraction (rho = a rho_s + (1-a) rho_f).
# REPL:  cd(expanduser("~/Bhote_koshi/fpm_flood")); include("nested3d.jl")
#        run_nested("r2p_A_d2"; dx=8.0, T=300.0)
include(joinpath(@__DIR__, "fpm3d_flood.jl"))

function swe_inflow(swe_dir; section = "window_N", rho_s = 2400.0, rho_f = 1000.0, Qstart = 6000.0, smooth = 3)
    L = readlines(joinpath(swe_dir, "xsec.csv")); t = Float64[]; Qs = Float64[]; Qf = Float64[]; um = Float64[]
    for l in L[2:end]
        c = split(l, ","); c[2] == section || continue
        push!(t, parse(Float64, c[1])); push!(Qs, parse(Float64, c[3])); push!(Qf, parse(Float64, c[4])); push!(um, parse(Float64, c[5]))
    end
    Q = Qs .+ Qf
    Qm = [sum(Q[max(1, k-smooth):min(end, k+smooth)])/length(max(1, k-smooth):min(length(Q), k+smooth)) for k in eachindex(Q)]
    k0 = findfirst(>(Qstart), Qm); k0 === nothing && error("no inflow above $Qstart m3/s in $swe_dir")
    t0 = t[k0]; hyd = [(t[k] - t0, max(Qm[k], 0.0)) for k in k0:length(t)]
    a = sum(max.(Qs[k0:end], 0.0))/max(sum(max.(Q[k0:end], 0.0)), 1e-9)
    upk = um[k0:end][argmax(Qm[k0:end])]
    @printf("SWE inflow at %s: starts at SWE t = %.0f s, peak %.0f m3/s, mean solid fraction %.2f, speed at peak %.1f m/s\n",
            section, t0, maximum(Qm[k0:end]), a, upk)
    return hyd, a*rho_s + (1 - a)*rho_f, max(upk, 3.0), t0
end

function run_nested(swe_dir; dx = 8.0, T = 300.0, tout = 5.0, dem = joinpath(@__DIR__, "..", "terrain", "syab_hma_carved_8m.asc"), kw...)
    hyd, rho, vin, t0 = swe_inflow(swe_dir)
    @printf("3D FPM nested run: mixture density %.0f kg/m3, inflow speed %.1f m/s, 3D t = 0 <-> SWE t = %.0f s\n", rho, vin, t0)
    run_flood(Params3(; dem = dem, dx = dx, T = T, tout = tout, rho = rho, v_in = vin, hydrograph = hyd, depth_in = 0.0,
                      t_ramp = 0.0, cfl = 0.2, outdir = joinpath(@__DIR__, "out_nested3d_" * basename(rstrip(swe_dir, '/'))), kw...))
end
