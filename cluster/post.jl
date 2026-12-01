# post.jl -- evaluate all finished runs in runs/ (Julia standard library only)
#
#   julia -t 8 post.jl            # -> results/resolution.csv, results/nonnewtonian.csv, results/corridor.csv,
#                                 #    results/tables.tex, results/maps/<case>.pgm, results/<case>/{probes,xsec,arrival}.csv
#
# Scores of the maximum inundation (all output frames) against the satellite-derived UNOSAT extent:
#   H = hit rate, F = false-alarm ratio, CSI = critical success index (overlap / union).
#   Every point marks the scoring cells within +-dx of its position (the area it represents incl. the smoothing support,
#   identical to the scoring of the paper at dx = 12 m); SWE points count if depth > 0.2 m, 3D points if not spray
#   (and, in the *_hdx scores, only if the flow column at the point is deeper than one spacing dx).
# Regions (local coordinates of the Rasuwa terrain): whole reach; upper = north of the window (y > 2768 m);
#   lower = y <= 2768 m; window = the 2 km Syabrubesi box x 2416..4416, y 768..2768, without the Langtang Khola reach
#   and the SW side valley (as in the paper; the score including them is also written).
# Arrival at a probe: the 60-s running mean of the probe depth rises 2 m above its initial value (Rasuwa reach), or the 60-s mean
#   rises 3 m above its value before t = 60 s (corridor, with base flow). Minutes are counted from the inflow peak (t = 120 s).
# Deposit: solid points slower than 0.5 m/s in the last frame (area and fraction of the solid volume in the domain).
using Printf, Base.Threads
const ROOT = @__DIR__
const RUNS = get(ENV, "FPM_RUNS", joinpath(ROOT, "runs")); const RES = joinpath(ROOT, "results")
mkpath(joinpath(RES, "maps"))

struct Mask; nx::Int; ny::Int; c::Float64; m::BitMatrix; end
function read_mask(path)
    L = readlines(path); h = split(L[1]); nx = parse(Int, h[1]); ny = parse(Int, h[2]); c = parse(Float64, h[3])
    m = falses(nx, ny)
    for j in 1:ny, (i, ch) in enumerate(L[1+j]); ch == '1' && (m[i, j] = true); end
    Mask(nx, ny, c, m)
end

# minimal VTK (legacy ASCII polydata) reader: points + requested scalars
function read_vtk(path, names)
    L = readlines(path); k = findfirst(l -> startswith(l, "POINTS"), L); n = parse(Int, split(L[k])[2])
    P = Matrix{Float64}(undef, n, 3)
    for i in 1:n; s = split(L[k+i]); P[i, 1] = parse(Float64, s[1]); P[i, 2] = parse(Float64, s[2]); P[i, 3] = parse(Float64, s[3]); end
    S = Dict{String,Vector{Float64}}()
    for nm in names
        q = findfirst(==("SCALARS $nm float 1"), L); q === nothing && continue
        S[nm] = [parse(Float64, L[q+1+i]) for i in 1:n]
    end
    P, S
end
frames(dir) = sort(filter(f -> startswith(f, "frame_") && endswith(f, ".vtk"), readdir(dir)))

function mark!(sim::BitMatrix, M::Mask, x, y, r)
    i0 = max(1, ceil(Int, (x - r)/M.c + 0.5)); i1 = min(M.nx, floor(Int, (x + r)/M.c + 0.5))
    j0 = max(1, ceil(Int, (y - r)/M.c + 0.5)); j1 = min(M.ny, floor(Int, (y + r)/M.c + 0.5))
    for j in j0:j1, i in i0:i1; sim[i, j] = true; end
end

# maximum inundation of a run (all frames), in the mask frame; is3d: 3D output with offset
function max_extent(dir, M::Mask, dx; is3d = false, off = (0.0, 0.0), nmax = typemax(Int), hmin3d = 0.0)
    fr = frames(dir); fr = fr[1:min(end, nmax)]; parts = [falses(M.nx, M.ny) for _ in 1:Threads.maxthreadid()]
    @threads :static for f in fr
        sim = parts[threadid()]
        P, S = read_vtk(joinpath(dir, f), ("depth",)); haskey(S, "depth") || continue
        for i in axes(P, 1)
            ok = is3d ? (hmin3d < S["depth"][i] < 150) : S["depth"][i] > 0.2
            ok && mark!(sim, M, P[i, 1] + off[1], P[i, 2] + off[2], dx)
        end
    end
    reduce(.|, parts), length(fr)
end

function scores(sim, M::Mask, region)
    inter = 0; ns = 0; no = 0
    for j in 1:M.ny, i in 1:M.nx
        region((i - 0.5)*M.c, (j - 0.5)*M.c) || continue
        s = sim[i, j]; o = M.m[i, j]; ns += s; no += o; inter += s & o
    end
    uni = ns + no - inter
    (H = no > 0 ? inter/no : NaN, F = ns > 0 ? (ns - inter)/ns : NaN, CSI = uni > 0 ? inter/uni : NaN,
     Aobs = no*M.c^2/1e6, Asim = ns*M.c^2/1e6)
end

# classification map, 2x coarser (P5 PGM: 0 dry, 85 missed, 170 false alarm, 255 hit), north up
function write_map(path, sim, M::Mask; region = (x, y) -> true)
    nx = M.nx ÷ 2; ny = M.ny ÷ 2; img = zeros(UInt8, nx, ny)
    for j in 1:ny, i in 1:nx
        s = sim[2i-1, 2j-1] | sim[2i, 2j-1] | sim[2i-1, 2j] | sim[2i, 2j]; o = M.m[2i-1, 2j-1] | M.m[2i, 2j]
        region((2i - 1)*M.c, (2j - 1)*M.c) || continue
        img[i, j] = s & o ? 0xff : s ? 0xaa : o ? 0x55 : 0x00
    end
    open(path, "w") do io; write(io, "P5\n$nx $ny\n255\n"); for j in ny:-1:1; write(io, img[:, j]); end; end
end

function readcsv(path)
    isfile(path) || return String[], Vector{Vector{String}}()
    L = readlines(path); split(L[1], ","), [split(l, ",") for l in L[2:end] if !isempty(l)]
end

function arrival(dir, probe; rise = 2.0, mean60 = false)
    _, R = readcsv(joinpath(dir, "probes.csv")); R = filter(r -> r[2] == probe, R)
    isempty(R) && return NaN, NaN
    t = [parse(Float64, r[1]) for r in R]; h = [parse(Float64, r[3]) for r in R]
    if mean60
        h0 = any(t .< 60) ? sum(h[t .< 60])/count(t .< 60) : 0.0
        hm = [sum(h[(t .> ti - 60) .& (t .<= ti)])/count((t .> ti - 60) .& (t .<= ti)) for ti in t]
        k = findfirst(>(h0 + 3.0), hm)
    else
        # 60-s running mean of the depth rises 2 m above the initial value (single fast points are ignored);
        # reported at the centre of the averaging window
        hm = [sum(h[(t .> ti - 60) .& (t .<= ti)])/count((t .> ti - 60) .& (t .<= ti)) for ti in t]
        k = findfirst(>(h[1] + rise), hm); k === nothing || return t[k] - 30.0, maximum(h)
    end
    (k === nothing ? NaN : t[k]), maximum(h)
end

function window_flux(dir)
    _, R = readcsv(joinpath(dir, "xsec.csv")); R = filter(r -> r[2] == "window_N", R)
    isempty(R) && return (Qmax = NaN, Qmax3 = NaN, Vs = NaN, Vf = NaN)
    t = [parse(Float64, r[1]) for r in R]; Qs = [parse(Float64, r[3]) for r in R]; Qf = [parse(Float64, r[4]) for r in R]
    Q = Qs .+ Qf; Q3 = [sum(Q[max(1, k-1):min(end, k+1)])/length(max(1, k-1):min(length(Q), k+1)) for k in eachindex(Q)]
    dt = diff([0.0; t])
    (Qmax = maximum(Q), Qmax3 = maximum(Q3), Vs = sum(Qs .* dt), Vf = sum(Qf .* dt))
end

function deposit(dir, M::Mask, dx)
    fr = frames(dir); isempty(fr) && return NaN, NaN
    P, S = read_vtk(joinpath(dir, fr[end]), ("speed", "phase_solid", "volume"))
    haskey(S, "phase_solid") || return NaN, NaN
    dep = falses(M.nx, M.ny); Vd = 0.0; Vt = 0.0
    for i in axes(P, 1)
        S["phase_solid"][i] > 0.5 || continue
        Vt += S["volume"][i]
        if S["speed"][i] < 0.5; Vd += S["volume"][i]; mark!(dep, M, P[i, 1], P[i, 2], dx/2); end
    end
    count(dep)*M.c^2/1e6, Vt > 0 ? Vd/Vt : NaN
end

tend(dir, tout) = (length(frames(dir)) - 1)*tout
status(dir) = isfile(joinpath(dir, "DONE")) ? "done" : "INCOMPLETE"
function keep_small(dir, case)
    d = joinpath(RES, case); mkpath(d)
    for f in ("probes.csv", "xsec.csv", "arrival.csv", "log.csv", "nesting.txt")
        isfile(joinpath(dir, f)) && cp(joinpath(dir, f), joinpath(d, f); force = true)
    end
end

const CASEINFO = Dict(   # dx, alpha_in, rheology  (must match runs.jl)
    "res_swe_dx12" => (12.0, 0.3, "newt"), "res_swe_dx8" => (8.0, 0.3, "newt"), "res_swe_dx6" => (6.0, 0.3, "newt"),
    "nn_a03_pit1" => (12.0, 0.3, "pit1"), "nn_a03_weak" => (12.0, 0.3, "weak"), "nn_a03_strong" => (12.0, 0.3, "strong"),
    "nn_a04_newt" => (12.0, 0.4, "newt"), "nn_a04_pit1" => (12.0, 0.4, "pit1"),
    "nn_a05_newt" => (12.0, 0.5, "newt"), "nn_a05_pit1" => (12.0, 0.5, "pit1"),
    "res_3d_dx8" => (8.0, 0.3, "3D"), "res_3d_dx6" => (6.0, 0.3, "3D"), "res_3d_dx4" => (4.0, 0.3, "3D"),
    "corr_newt" => (12.0, 0.3, "newt"), "corr_pit1" => (12.0, 0.3, "pit1"),
    "corr3h_newt" => (12.0, 0.3, "newt"), "corr3h_pit1" => (12.0, 0.3, "pit1"), "corr3h_newt_dx8" => (8.0, 0.3, "newt"))
const CORR = ("corr_newt", "corr_pit1", "corr3h_newt", "corr3h_pit1", "corr3h_newt_dx8")

inwin(x, y) = 2416 <= x <= 4416 && 768 <= y <= 2768
# window without the Langtang Khola reach and the SW side valley (40-400 m above the junction, not reachable by the
# Bhote Koshi flood; the 'corridor' score of the paper)
inwinx(x, y) = inwin(x, y) && !(3816 <= x <= 4416 && 768 <= y <= 1768) && !(2716 <= x <= 3416 && 768 <= y <= 1218)
const REG = ((x, y) -> true, (x, y) -> y > 2768, (x, y) -> y <= 2768, inwinx, inwin)

rasuwa_rows = Dict{String,Any}()
Mr = read_mask(joinpath(ROOT, "..", "valid", "obs_rasuwa_4m.txt"))
for case in sort(collect(keys(CASEINFO)))
    dir = joinpath(RUNS, case); isdir(dir) || continue
    dx, a, rh = CASEINFO[case]; startswith(case, "corr") && continue
    println("evaluating $case ..."); keep_small(dir, case)
    if rh == "3D"
        sim, nf = max_extent(dir, Mr, dx; is3d = true, off = (2416.0, 768.0))
        w = scores(sim, Mr, inwinx); wf = scores(sim, Mr, inwin)
        # common time window for all 3D spacings (the 6 and 4 m runs ended at 362 and 274 s): t <= 270 s
        sim270, _ = max_extent(dir, Mr, dx; is3d = true, off = (2416.0, 768.0), nmax = 55); w270 = scores(sim270, Mr, inwinx)
        # fair comparison with the deposit map: only where the flow column is at least one point spacing (dx) deep;
        # a single layer of 3D points always has a column depth of order dx, so thinner flows cannot be represented
        simh, _ = max_extent(dir, Mr, dx; is3d = true, off = (2416.0, 768.0), hmin3d = dx); wh = scores(simh, Mr, inwinx)
        write_map(joinpath(RES, "maps", case * "_hdx.pgm"), simh, Mr; region = inwin)
        write_map(joinpath(RES, "maps", case * ".pgm"), sim, Mr; region = inwin)
        rasuwa_rows[case] = (dx = dx, a = a, rh = rh, st = status(dir), tend = tend(dir, 5.0), win = w, winf = wf, w270 = w270, wh = wh)
    else
        sim, nf = max_extent(dir, Mr, dx)
        s = [scores(sim, Mr, r) for r in REG]; write_map(joinpath(RES, "maps", case * ".pgm"), sim, Mr)
        ta, hmax = arrival(dir, "Syabrubesi"); fl = window_flux(dir); da, fd = deposit(dir, Mr, dx)
        rasuwa_rows[case] = (dx = dx, a = a, rh = rh, st = status(dir), tend = tend(dir, 20.0), s = s, ta = ta, hmax = hmax,
                             fl = fl, da = da, fd = fd)
    end
end

f2(x) = isnan(x) ? "--" : @sprintf("%.2f", x)
f0(x) = isnan(x) ? "--" : @sprintf("%.0f", x)
fm(t) = isnan(t) ? "--" : @sprintf("%.1f", (t - 120)/60)
open(joinpath(RES, "resolution.csv"), "w") do io
    println(io, "case,model,dx,status,t_end,arrival_s,arrival_min_after_peak,hmax_probe,Qwin_max,Qwin_max_smoothed,",
            "CSI_whole,CSI_upper,CSI_lower,CSI_window,H_window,F_window,CSI_window_incl_side_valleys,CSI_window_t270,H_window_t270,F_window_t270,CSI_window_hdx,H_window_hdx,F_window_hdx")
    for c in ("res_swe_dx12", "res_swe_dx8", "res_swe_dx6", "res_3d_dx8", "res_3d_dx6", "res_3d_dx4")
        haskey(rasuwa_rows, c) || continue; r = rasuwa_rows[c]
        if r.rh == "3D"
            println(io, join([c, "3D", r.dx, r.st, r.tend, "", "", "", "", "", "", "", "", f2(r.win.CSI), f2(r.win.H), f2(r.win.F), f2(r.winf.CSI),
                              f2(r.w270.CSI), f2(r.w270.H), f2(r.w270.F), f2(r.wh.CSI), f2(r.wh.H), f2(r.wh.F)], ","))
        else
            println(io, join([c, "SWE", r.dx, r.st, r.tend, f0(r.ta), fm(r.ta), f2(r.hmax), f0(r.fl.Qmax), f0(r.fl.Qmax3),
                              f2(r.s[1].CSI), f2(r.s[2].CSI), f2(r.s[3].CSI), f2(r.s[4].CSI), f2(r.s[4].H), f2(r.s[4].F), f2(r.s[5].CSI), "", "", "", "", "", ""], ","))
        end
    end
end
open(joinpath(RES, "nonnewtonian.csv"), "w") do io
    println(io, "case,alpha_in,rheology,status,t_end,arrival_s,arrival_min_after_peak,hmax_probe,Qwin_max_smoothed,",
            "Vs_through_window,Vf_through_window,CSI_whole,CSI_upper,CSI_lower,CSI_window,deposit_area_km2,deposit_solid_fraction")
    for c in ("res_swe_dx12", "nn_a03_pit1", "nn_a03_weak", "nn_a03_strong", "nn_a04_newt", "nn_a04_pit1", "nn_a05_newt", "nn_a05_pit1")
        haskey(rasuwa_rows, c) || continue; r = rasuwa_rows[c]
        println(io, join([c, r.a, r.rh, r.st, r.tend, f0(r.ta), fm(r.ta), f2(r.hmax), f0(r.fl.Qmax3), f0(r.fl.Vs), f0(r.fl.Vf),
                          f2(r.s[1].CSI), f2(r.s[2].CSI), f2(r.s[3].CSI), f2(r.s[4].CSI), @sprintf("%.3f", r.da), f2(r.fd)], ","))
    end
end

# corridor
Mc = isfile(joinpath(ROOT, "..", "valid", "obs_corridor_12m.txt")) ? read_mask(joinpath(ROOT, "..", "valid", "obs_corridor_12m.txt")) : nothing
corr_rows = Dict{String,Any}()
for c in CORR
    dir = joinpath(RUNS, c); (isdir(dir) && Mc !== nothing) || continue
    println("evaluating $c ..."); keep_small(dir, c)
    sim, _ = max_extent(dir, Mc, CASEINFO[c][1]); s = scores(sim, Mc, (x, y) -> true); write_map(joinpath(RES, "maps", c * ".pgm"), sim, Mc)
    arr = Dict(p => arrival(dir, p; mean60 = true) for p in ("Syabrubesi", "Betrawati", "TrishuliBazar", "Devighat"))
    da, fd = deposit(dir, Mc, CASEINFO[c][1])
    corr_rows[c] = (st = status(dir), tend = tend(dir, 30.0), s = s, arr = arr, da = da, fd = fd)
end
open(joinpath(RES, "corridor.csv"), "w") do io
    println(io, "case,status,t_end,arr_Syabrubesi_s,arr_Betrawati_s,arr_TrishuliBazar_s,arr_Devighat_s,",
            "hmax_Syabrubesi,hmax_Betrawati,hmax_TrishuliBazar,hmax_Devighat,H,F,CSI,deposit_area_km2,deposit_solid_fraction")
    for c in CORR
        haskey(corr_rows, c) || continue; r = corr_rows[c]; P = ("Syabrubesi", "Betrawati", "TrishuliBazar", "Devighat")
        println(io, join([c, r.st, r.tend, (f0(r.arr[p][1]) for p in P)..., (f2(r.arr[p][2]) for p in P)...,
                          f2(r.s.H), f2(r.s.F), f2(r.s.CSI), @sprintf("%.3f", r.da), f2(r.fd)], ","))
    end
end

# nested 3D windows along the corridor (Timure: reach frame; Betrawati, Trishuli-Devighat: corridor frame)
const W3D = (("w3d_timure", :reach, (2400.0, 2400.0)), ("w3d_betrawati", :corr, (2000.0, 2000.0)),
             ("w3d_trishuli_devighat", :corr, (3500.0, 5500.0)))
function offsets(dir)
    d = Dict{String,String}()
    isfile(joinpath(dir, "nesting.txt")) && for l in readlines(joinpath(dir, "nesting.txt")); k = split(l, "="; limit = 2); length(k) == 2 && (d[k[1]] = k[2]); end
    parse(Float64, get(d, "x_offset", "0")), parse(Float64, get(d, "y_offset", "0"))
end
open(joinpath(RES, "windows3d.csv"), "w") do io
    println(io, "case,status,t_end,points_end,H,F,CSI,observed_km2,simulated_km2,H_hdx,F_hdx,CSI_hdx,simulated_km2_hdx")
    for (c, frame, (Lx, Ly)) in W3D
        dir = joinpath(RUNS, c); isdir(dir) || continue
        M = frame === :reach ? Mr : Mc; M === nothing && continue
        println("evaluating $c ..."); keep_small(dir, c)
        ox, oy = offsets(dir); inbox(x, y) = ox + 8 <= x <= ox + Lx - 8 && oy + 8 <= y <= oy + Ly - 8
        tout = c == "w3d_timure" ? 5.0 : 10.0
        sim, nf = max_extent(dir, M, 8.0; is3d = true, off = (ox, oy)); sc = scores(sim, M, inbox)
        write_map(joinpath(RES, "maps", c * ".pgm"), sim, M; region = inbox)
        simh, _ = max_extent(dir, M, 8.0; is3d = true, off = (ox, oy), hmin3d = 8.0); sh = scores(simh, M, inbox)
        write_map(joinpath(RES, "maps", c * "_hdx.pgm"), simh, M; region = inbox)
        fr = frames(dir); np_ = isempty(fr) ? 0 : size(read_vtk(joinpath(dir, fr[end]), ())[1], 1)
        println(io, join([c, status(dir), tend(dir, tout), np_, f2(sc.H), f2(sc.F), f2(sc.CSI), @sprintf("%.3f", sc.Aobs), @sprintf("%.3f", sc.Asim),
                          f2(sh.H), f2(sh.F), f2(sh.CSI), @sprintf("%.3f", sh.Asim)], ","))
    end
end

# LaTeX rows for the paper
open(joinpath(RES, "tables.tex"), "w") do io
    println(io, "% resolution study: model & dx & arrival [min] & Q_win [m3/s] & CSI whole & CSI upper & CSI lower & CSI window")
    for c in ("res_swe_dx12", "res_swe_dx8", "res_swe_dx6", "res_3d_dx8", "res_3d_dx6", "res_3d_dx4")
        haskey(rasuwa_rows, c) || continue; r = rasuwa_rows[c]
        if r.rh == "3D"
            @printf(io, "3D FPM (nested) & %g & -- & -- & -- & -- & -- & %s \\\\  %% %s\n", r.dx, f2(r.win.CSI), r.st)
        else
            @printf(io, "FPM-SWE & %g & %s & %s & %s & %s & %s & %s \\\\  %% %s\n", r.dx, fm(r.ta), f0(r.fl.Qmax3),
                    f2(r.s[1].CSI), f2(r.s[2].CSI), f2(r.s[3].CSI), f2(r.s[4].CSI), r.st)
        end
    end
    println(io, "\n% non-Newtonian: alpha & fluid & arrival [min] & Q_win & CSI whole & CSI window & deposit [km2] & deposited solid fraction")
    for c in ("res_swe_dx12", "nn_a03_pit1", "nn_a03_weak", "nn_a03_strong", "nn_a04_newt", "nn_a04_pit1", "nn_a05_newt", "nn_a05_pit1")
        haskey(rasuwa_rows, c) || continue; r = rasuwa_rows[c]
        @printf(io, "%.1f & %s & %s & %s & %s & %s & %.3f & %s \\\\  %% %s\n", r.a, r.rh == "newt" ? "Newtonian" : "viscoplastic ($(r.rh))",
                fm(r.ta), f0(r.fl.Qmax3), f2(r.s[1].CSI), f2(r.s[4].CSI), r.da, f2(r.fd), r.st)
    end
end
println("\n", read(joinpath(RES, "resolution.csv"), String), "\n", read(joinpath(RES, "nonnewtonian.csv"), String),
        "\n", read(joinpath(RES, "corridor.csv"), String), "\n", read(joinpath(RES, "windows3d.csv"), String))
println("written: results/*.csv, results/tables.tex, results/maps/*.pgm -- send me the folder 'results' (zip it)")
