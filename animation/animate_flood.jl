# animate_flood.jl -- visualise the output of fpm_swe.jl (out_swe/) and fpm3d_flood.jl (out_flood/)
# Setup (once):  using Pkg; Pkg.add("Plots")
# Usage (REPL, in the folder with the results):
#     include("animate_flood.jl")
#     make_flood_gif()                                   # out_swe/, colour = speed -> out_swe/flood_speed.mp4 AND flood_speed.gif
#     make_flood_gif(color_by=:depth)                    # depth [m]
#     make_flood_gif(color_by=:Froude, cmax=2.0)         # Froude number (paper Fig. 5 scale 0-2)
#     make_flood_gif(dir="out_flood")                    # 3D run: free-surface points only (paper Fig. 4)
#     make_flood_gif(dir="out_flood", surface=false)     # 3D run: all points
#     view_frame(15)                                     # one frame -> PNG
#     view_frame(15, dir="out_flood", xlims=(500,1500), ylims=(700,1700))   # zoom on the junction
#     compare_frame(15)                                  # 3D (out_flood) and SWE (out_swe) side by side -> PNG
# tout must be the output interval of the run (Params3/ParamsSWE tout, default 5 s) for correct time labels.
# NOTE: restart Julia if Plots was already loaded (headless GR is set before loading).
ENV["GKSwstype"] = "100"
using Plots, Printf
gr()

# ------------------------------ readers (legacy ASCII VTK written by the FPM codes) -------------
function read_vtk_points(fn)
    L = readlines(fn); n = 0; k = 1
    while k <= length(L)
        startswith(L[k], "POINTS") && (n = parse(Int, split(L[k])[2]); break); k += 1
    end
    x = zeros(n); y = zeros(n); z = zeros(n)
    for i in 1:n
        t = split(L[k+i]); x[i] = parse(Float64, t[1]); y[i] = parse(Float64, t[2]); z[i] = parse(Float64, t[3])
    end
    vx = zeros(n); vy = zeros(n); vz = zeros(n); sc = Dict{Symbol,Vector{Float64}}()
    k += n + 1
    while k <= length(L)
        l = L[k]
        if startswith(l, "VECTORS velocity")
            for i in 1:n
                t = split(L[k+i]); vx[i] = parse(Float64, t[1]); vy[i] = parse(Float64, t[2]); vz[i] = parse(Float64, t[3])
            end
            k += n + 1
        elseif startswith(l, "SCALARS")
            name = Symbol(split(l)[2])
            sc[name] = [parse(Float64, L[k+1+i]) for i in 1:n]        # k+1 = LOOKUP_TABLE line
            k += n + 2
        else
            k += 1
        end
    end
    haskey(sc, :speed) || (sc[:speed] = sqrt.(vx.^2 .+ vy.^2 .+ vz.^2))
    return (x = x, y = y, z = z, vx = vx, vy = vy, vz = vz, s = sc, n = n)
end

function read_vtk_terrain(fn)
    L = readlines(fn); k = findfirst(l -> startswith(l, "DIMENSIONS"), L)
    nx, ny = parse.(Int, split(L[k])[2:3])
    xs = zeros(nx); ys = zeros(ny); Z = zeros(nx, ny)
    for j in 1:ny, i in 1:nx                                  # x runs fastest
        t = split(L[k + 1 + (j-1)*nx + i])
        xs[i] = parse(Float64, t[1]); ys[j] = parse(Float64, t[2]); Z[i, j] = parse(Float64, t[3])
    end
    return xs, ys, Z
end

# hillshade in [0,1] (sun from the north-west, 45 deg elevation)
function hillshade(xs, ys, Z; az = 315.0, alt = 45.0)
    nx, ny = size(Z); hx = xs[2] - xs[1]; hy = ys[2] - ys[1]; S = zeros(nx, ny)
    a = deg2rad(az); e = deg2rad(alt); lx = cos(e)*sin(a); ly = cos(e)*cos(a); lz = sin(e)
    for j in 1:ny, i in 1:nx
        zx = (Z[min(i+1, nx), j] - Z[max(i-1, 1), j])/((min(i+1, nx) - max(i-1, 1))*hx)
        zy = (Z[i, min(j+1, ny)] - Z[i, max(j-1, 1)])/((min(j+1, ny) - max(j-1, 1))*hy)
        S[i, j] = max(0.0, (-zx*lx - zy*ly + lz)/sqrt(1 + zx^2 + zy^2))
    end
    return S
end

function load_flood_frames(dir)
    files = sort(filter(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(dir)))
    isempty(files) && error("No frame_*.vtk in '$dir' (pwd = $(pwd())). Run run_swe()/run_flood() first or pass dir=...")
    print("reading $(length(files)) frames from $dir ... ")
    fr = [read_vtk_points(joinpath(dir, f)) for f in files]; println("done")
    return fr
end

const LABELS = Dict(:speed => "speed [m/s]", :depth => "depth [m]", :Froude => "Froude number",
                    :pressure => "pressure [Pa]", :eta => "viscosity [Pa s]", :vz => "vertical velocity [m/s]")
fieldof(d, s) = s === :vz ? d.vz : haskey(d.s, s) ? d.s[s] : error("field $s not in this output (have $(keys(d.s)))")

# which points to draw: SWE -> wet points; 3D -> free-surface points (surface=true) and no isolated spray artefacts
function pointmask(d; surface = true, hmin = 0.05, maxdepth = 150.0)
    if haskey(d.s, :free_surface)                               # 3D output
        m = trues(d.n)
        surface && (m .&= d.s[:free_surface] .> 0.5)
        haskey(d.s, :depth) && (m .&= d.s[:depth] .< maxdepth)
        return m
    else                                                        # SWE output
        return d.s[:depth] .> hmin
    end
end

function draw_flood(d, t, xs, ys, S, color_by, cmin, cmax; ms = 2.0, surface = true, title_extra = "",
                    xlims = (xs[1], xs[end]), ylims = (ys[1], ys[end]), size = (900, 820), colorbar = true)
    # terrain shading drawn in the colour range of the data so that it shares the colour limits
    # (one colour scale per subplot in GR) but uses its own grey colour map
    p = heatmap(xs, ys, (cmin .+ (cmax - cmin) .* (0.25 .+ 0.75 .* S))'; color = :grays, colorbar_entry = false,
                clims = (cmin, cmax), aspect_ratio = :equal, xlims = xlims, ylims = ylims, size = size,
                xlabel = "x [m] (east)", ylabel = "y [m] (north)", legend = false, colorbar = colorbar,
                title = @sprintf("%st = %5.1f s   N = %d", title_extra, t, d.n), titlefontsize = 11)
    m = pointmask(d; surface = surface)
    c = clamp.(fieldof(d, color_by)[m], cmin, cmax)
    scatter!(p, d.x[m], d.y[m]; zcolor = c, clims = (cmin, cmax), color = :turbo, ms = ms,
             markerstrokewidth = 0, label = false, colorbar_title = get(LABELS, color_by, string(color_by)))
    return p
end

default_cmax(s) = s === :speed ? 40.0 : s === :depth ? 50.0 : s === :Froude ? 2.0 : s === :vz ? 10.0 : nothing

function make_flood_gif(; dir = "out_swe", file = nothing, fps = 6, ms = 2.0, color_by = :speed,
                        tout = 5.0, cmin = nothing, cmax = nothing, surface = true,
                        xlims = nothing, ylims = nothing)
    frames = load_flood_frames(dir)
    xs, ys, Z = read_vtk_terrain(joinpath(dir, "terrain.vtk")); S = hillshade(xs, ys, Z)
    vals(d) = fieldof(d, color_by)[pointmask(d; surface = surface)]
    cmax === nothing && (cmax = something(default_cmax(color_by), maximum(maximum(vals(d); init = 0.0) for d in frames)))
    cmin === nothing && (cmin = color_by === :pressure || color_by === :vz ? minimum(minimum(vals(d); init = 0.0) for d in frames) : 0.0)
    xl = something(xlims, (xs[1], xs[end])); yl = something(ylims, (ys[1], ys[end]))
    tag = haskey(frames[1].s, :free_surface) ? "3D FPM  " : "FPM-SWE  "
    file === nothing && (file = "flood_$(color_by).gif")
    pngdir = joinpath(dir, "png_$(color_by)"); mkpath(pngdir)
    anim = Animation()
    for (k, d) in enumerate(frames)
        p = draw_flood(d, (k-1)*tout, xs, ys, S, color_by, cmin, cmax; ms = ms, surface = surface,
                       title_extra = tag, xlims = xl, ylims = yl)
        savefig(p, joinpath(pngdir, @sprintf("frame_%04d.png", k-1)))
        frame(anim, p)
    end
    @printf("PNG frames saved in %s\n", pngdir)
    mp4, gf = pngs_to_movies(pngdir, joinpath(dir, replace(file, r"\.gif$" => "")); fps = fps, anim = anim)
    return mp4, gf
end

# PNG frames -> BOTH an MP4 (H.264) and a GIF.  Tries the ffmpeg shipped with Plots, then a system ffmpeg;
# for the GIF also Plots.gif as a last resort.
function runffmpeg(args)
    try; Plots.FFMPEG.exe(args...); return true; catch; end
    try; run(`ffmpeg $args`); return true; catch; end
    return false
end
function pngs_to_movies(pngdir, base; fps = 6, anim = nothing)
    pngpat = joinpath(pngdir, "frame_%04d.png"); mp4 = base * ".mp4"; gf = base * ".gif"
    pal = joinpath(pngdir, "palette.png")
    # MP4
    runffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pngpat,
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4])
    isfile(mp4) || runffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pngpat,
                              "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", mp4])
    # GIF (two-pass palette for good colours, max 900 px wide)
    sc = "fps=$(fps),scale='min(900,iw)':-1:flags=lanczos"
    runffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pngpat, "-vf", "$sc,palettegen", pal]) &&
        runffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pngpat, "-i", pal,
                   "-lavfi", "$sc [x]; [x][1:v] paletteuse", gf])
    if !isfile(gf) && anim !== nothing
        try; gif(anim, gf, fps = fps); catch; end
    end
    isfile(mp4) ? println("Saved ", mp4) : println("MP4 failed. Manual: ffmpeg -framerate $fps -i $pngpat -pix_fmt yuv420p $mp4")
    isfile(gf)  ? println("Saved ", gf)  : println("GIF failed. Manual: ffmpeg -framerate $fps -i $pngpat $gf")
    return mp4, gf
end

# one frame (0-based number as in the file name) -> PNG
function view_frame(n; dir = "out_swe", color_by = :speed, tout = 5.0, ms = 2.5, cmin = 0.0, cmax = nothing,
                    surface = true, xlims = nothing, ylims = nothing)
    d = read_vtk_points(joinpath(dir, @sprintf("frame_%04d.vtk", n)))
    xs, ys, Z = read_vtk_terrain(joinpath(dir, "terrain.vtk")); S = hillshade(xs, ys, Z)
    cmax === nothing && (cmax = something(default_cmax(color_by), maximum(fieldof(d, color_by))))
    tag = haskey(d.s, :free_surface) ? "3D FPM  " : "FPM-SWE  "
    p = draw_flood(d, n*tout, xs, ys, S, color_by, cmin, cmax; ms = ms, surface = surface, title_extra = tag,
                   xlims = something(xlims, (xs[1], xs[end])), ylims = something(ylims, (ys[1], ys[end])))
    out = joinpath(dir, @sprintf("view_%s_%04d.png", color_by, n)); savefig(p, out); println("Saved ", out)
    return out
end

# 3D and SWE at the same output frame, side by side (both runs must use the same tout)
function compare_frame(n; dir3d = "out_flood", dirswe = "out_swe", color_by = :speed, tout = 5.0, ms = 2.0,
                       cmax = nothing, out = @sprintf("compare_%s_%04d.png", color_by, n))
    xs, ys, Z = read_vtk_terrain(joinpath(dirswe, "terrain.vtk")); S = hillshade(xs, ys, Z)
    a = read_vtk_points(joinpath(dir3d, @sprintf("frame_%04d.vtk", n)))
    b = read_vtk_points(joinpath(dirswe, @sprintf("frame_%04d.vtk", n)))
    cmax === nothing && (cmax = something(default_cmax(color_by), 1.0))
    p1 = draw_flood(a, n*tout, xs, ys, S, color_by, 0.0, cmax; ms = ms, title_extra = "3D FPM  ", size = (900, 820))
    p2 = draw_flood(b, n*tout, xs, ys, S, color_by, 0.0, cmax; ms = ms, title_extra = "FPM-SWE  ", size = (900, 820))
    p = plot(p1, p2; layout = (1, 2), size = (1700, 800))
    savefig(p, out); println("Saved ", out)
    return out
end

# time series from log.csv (max speed and max depth) for one or both runs
function plot_logs(; dirs = ["out_flood", "out_swe"], out = "flood_logs.png")
    p1 = plot(xlabel = "t [s]", ylabel = "max speed [m/s]", legend = :bottomright)
    p2 = plot(xlabel = "t [s]", ylabel = "max depth [m]", legend = :topleft, ylims = (0, 100))
    for d in dirs
        f = joinpath(d, "log.csv"); isfile(f) || continue
        L = readlines(f); hdr = split(L[1], ","); A = [parse.(Float64, split(l, ",")) for l in L[2:end]]
        col(name) = [r[findfirst(==(name), hdr)] for r in A]
        t = col("t"); hm = "max_depth" in hdr ? col("max_depth") : col("hmax")
        plot!(p1, t, col("vmax"); label = d); plot!(p2, t, hm; label = d)
    end
    p = plot(p1, p2; layout = (2, 1), size = (900, 700)); savefig(p, out); println("Saved ", out)
    return out
end
