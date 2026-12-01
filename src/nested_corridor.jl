# nested_corridor.jl -- 3D FPM windows along the Gyirong -> Devighat corridor, driven by the two-phase FPM-SWE run
#
# The SWE corridor run (corridor_run.jl, output e.g. corr_Q90k_dx12/) links the windows: for each window the
# mixture discharge, solid fraction and speed crossing the window's upstream edge are taken from the SWE frames
# and imposed as the inflow hydrograph of the 3D model (one-way nesting).
#
# Windows (8 m terrain files, same folder):
#   syabrubesi          w_syabrubesi_carved_8m.asc          2 x 2 km, inflow from the north
#   betrawati           w_betrawati_carved_8m.asc           2 x 2 km, inflow from the north
#   trishuli_devighat   w_trishuli_devighat_carved_8m.asc   3.5 x 5.5 km (Trishuli Bazar, Tadi confluence, Devighat)
#
# REPL (julia -t auto), after the corridor run has finished (or at least passed the window):
#   cd(expanduser("~/Bhote_koshi/fpm_flood")); include("nested_corridor.jl")
#   inflow_table("corr_Q90k_dx12")                     # discharge into each window from the SWE run (check first)
#   run_window("betrawati", "corr_Q90k_dx12")          # one window  -> out3d_betrawati/
#   run_all_windows("corr_Q90k_dx12")                  # all three
# Then animate with animate_3d.jl:  make_3d_movie("out3d_betrawati"; tout=5.0)
include(joinpath(@__DIR__, "fpm3d_flood.jl"))
using Printf

# corridor-run local coordinates: origin UTM 45N (309000, 3080000)
const CORR_X0 = 309000.0; const CORR_Y0 = 3080000.0
const WINDOWS = Dict(
    #  name               => (terrain file,                        window origin UTM (x0, y0),   size,          inflow edge = window north edge)
    "syabrubesi"        => ("w_syabrubesi_carved_8m.asc",          (336216.0, 3115368.0),      (2000.0, 2000.0)),
    "betrawati"         => ("w_betrawati_carved_8m.asc",           (320012.0, 3094180.0),      (2000.0, 2000.0)),
    "trishuli_devighat" => ("w_trishuli_devighat_carved_8m.asc",   (314000.0, 3084000.0),      (3500.0, 5500.0)))

# inflow line (north edge of the window) in corridor coordinates
function inflow_line(name)
    _, (x0, y0), (Lx, Ly) = WINDOWS[name]
    return (x0 - CORR_X0, y0 + Ly - CORR_Y0, x0 + Lx - CORR_X0, y0 + Ly - CORR_Y0)
end

# minimal reader of the two-phase VTK frames
function read_frame_2p(fn)
    L = readlines(fn); k = findfirst(l -> startswith(l, "POINTS"), L); n = parse(Int, split(L[k])[2])
    x = zeros(n); y = zeros(n); u = zeros(n); v = zeros(n); S = Dict{String,Vector{Float64}}()
    for i in 1:n; t = split(L[k+i]); x[i] = parse(Float64, t[1]); y[i] = parse(Float64, t[2]); end
    j = k + n + 1
    while j <= length(L)
        if startswith(L[j], "VECTORS")
            for i in 1:n; t = split(L[j+i]); u[i] = parse(Float64, t[1]); v[i] = parse(Float64, t[2]); end; j += n + 1
        elseif startswith(L[j], "SCALARS")
            S[split(L[j])[2]] = [parse(Float64, L[j+1+i]) for i in 1:n]; j += n + 2
        else
            j += 1
        end
    end
    return x, y, u, v, S
end

# discharge through a line from the SWE frames: Q = sum V u_n / b over the points within a band of width b
function swe_flux(dir, line; tout = 30.0, band = 36.0)
    x1, y1, x2, y2 = line; Lx = x2 - x1; Ly = y2 - y1; L = hypot(Lx, Ly); tx = Lx/L; ty = Ly/L
    nx_ = ty; ny_ = -tx                                   # normal pointing to the right of the line direction (south for a W->E line)
    files = sort(filter(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(dir)))
    t = Float64[]; Q = Float64[]; Qs = Float64[]; U = Float64[]
    for f in files
        x, y, u, v, S = read_frame_2p(joinpath(dir, f)); vol = S["volume"]; sol = S["phase_solid"]
        q = 0.0; qs = 0.0; un = 0.0; w = 0.0
        for i in eachindex(x)
            a = ((x[i]-x1)*tx + (y[i]-y1)*ty); d = (x[i]-x1)*nx_ + (y[i]-y1)*ny_
            (0 <= a <= L && abs(d) <= band/2) || continue
            vn = u[i]*nx_ + v[i]*ny_; q += vol[i]*vn/band; sol[i] > 0.5 && (qs += vol[i]*vn/band); un += vol[i]*vn; w += vol[i]
        end
        push!(t, parse(Int, f[7:10])*tout); push!(Q, q); push!(Qs, qs); push!(U, w > 0 ? un/w : 0.0)
    end
    return t, Q, Qs, U
end

function inflow_table(dir; tout = 30.0)
    for name in ("syabrubesi", "betrawati", "trishuli_devighat")
        t, Q, Qs, U = swe_flux(dir, inflow_line(name); tout = tout); k = argmax(Q)
        @printf("%-18s peak Q = %8.0f m3/s at SWE t = %6.0f s, solid fraction %.2f, mean speed %.1f m/s; Q > 3000 m3/s from t = %s s\n",
                name, Q[k], t[k], Q[k] > 0 ? Qs[k]/Q[k] : 0.0, U[k], (j = findfirst(>(3000.0), Q); j === nothing ? "-" : string(Int(t[j]))))
    end
end

function run_window(name, swe_dir; dx = 8.0, T = 600.0, tout = 5.0, Qstart = 3000.0, rho_s = 2400.0, rho_f = 1000.0,
                    swe_tout = 30.0, terrain_dir = joinpath(@__DIR__, "..", "terrain"), outdir = joinpath(@__DIR__, "out3d_$(name)"), cfl = 0.2, kw...)
    dem, _, _ = WINDOWS[name]
    t, Q, Qs, U = swe_flux(swe_dir, inflow_line(name); tout = swe_tout)
    k0 = findfirst(>(Qstart), Q); k0 === nothing && error("SWE discharge into $name never exceeds $Qstart m3/s (run longer?)")
    hyd = [(t[k] - t[k0], max(Q[k], 0.0)) for k in k0:length(t)]
    kp = argmax(Q); a = Q[kp] > 0 ? clamp(Qs[kp]/Q[kp], 0.0, 0.9) : 0.3
    rho = a*rho_s + (1 - a)*rho_f; vin = clamp(U[kp], 3.0, 25.0)
    @printf("window %s: inflow from SWE t = %.0f s, peak %.0f m3/s, solid fraction %.2f -> rho = %.0f kg/m3, v_in = %.1f m/s\n",
            name, t[k0], Q[kp], a, rho, vin)
    mkpath(outdir); open(joinpath(outdir, "inflow_$(name).csv"), "w") do io
        println(io, "t_3d,t_swe,Q,Qs,u"); for k in k0:length(t); @printf(io, "%.1f,%.1f,%.1f,%.1f,%.2f\n", t[k]-t[k0], t[k], Q[k], Qs[k], U[k]); end
    end
    open(joinpath(outdir, "nesting.txt"), "w") do io
        _, (x0, y0), _ = WINDOWS[name]
        println(io, "swe_run=$(basename(rstrip(swe_dir, '/')))\nt0_swe=$(t[k0])\nrho=$rho\nv_in=$vin\nx_offset=$(x0 - CORR_X0)\ny_offset=$(y0 - CORR_Y0)")
    end
    run_flood(Params3(; dem = joinpath(terrain_dir, dem), dx = dx, T = T, tout = tout, rho = rho, v_in = vin, hydrograph = hyd,
                      depth_in = 0.0, t_ramp = 0.0, cfl = cfl, outdir = outdir, kw...))
end

run_all_windows(swe_dir; kw...) = for n in ("syabrubesi", "betrawati", "trishuli_devighat"); run_window(n, swe_dir; kw...); end
