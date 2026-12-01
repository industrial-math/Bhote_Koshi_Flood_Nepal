# animate_3d.jl -- MP4 (and GIF) of a 3D FPM run (fpm3d_flood.jl / nested3d.jl output: frame_XXXX.vtk + terrain.vtk)
# Self-contained (needs only Plots).  Setup once:  using Pkg; Pkg.add("Plots")
# Usage (REPL, in ~/Bhote_koshi/fpm_flood):
#     include("animate_3d.jl")
#     make_3d_movie()                                     # newest 3D output folder in the current directory, top view
#     make_3d_movie(view=:oblique)                        # same folder, perspective view
#     make_3d_movie("out_flood_paper_dx5")                # a given folder
#     make_3d_movie("out_nested3d_r2p_A90_dx12"; tout=5.0)                     # top view: speed | depth  -> <dir>/flood3d_top.mp4
#     make_3d_movie("out_nested3d_r2p_A90_dx12"; tout=5.0, view=:oblique)      # perspective view          -> <dir>/flood3d_oblique.mp4
#     make_3d_movie(dir; view=:oblique, camera=(200, 25), color_by=:depth)      # other camera / colour
#     make_3d_movie(dir; xlims=(600,1600), ylims=(700,1800), ms=2.5)            # zoom on the junction
#     make_3d_movie(dir; surface=false)                                         # all points, not only the free surface
# tout = output interval of the run (Params3 tout; default 5 s).  ms = :auto scales the dots with the number of points.
ENV["GKSwstype"] = "100"
using Plots, Printf
gr()

# ------------------------------ readers ----------------------------------------
function rd_points(fn)
    L = readlines(fn); k = findfirst(l -> startswith(l, "POINTS"), L); n = parse(Int, split(L[k])[2])
    P = zeros(n, 3)
    for i in 1:n, (c, v) in enumerate(split(L[k+i])); P[i, c] = parse(Float64, v); end
    V = zeros(n, 3); S = Dict{Symbol,Vector{Float64}}(); j = k + n + 1
    while j <= length(L)
        l = L[j]
        if startswith(l, "VECTORS")
            for i in 1:n, (c, v) in enumerate(split(L[j+i])); V[i, c] = parse(Float64, v); end
            j += n + 1
        elseif startswith(l, "SCALARS")
            S[Symbol(split(l)[2])] = [parse(Float64, L[j+1+i]) for i in 1:n]; j += n + 2
        else
            j += 1
        end
    end
    haskey(S, :speed) || (S[:speed] = sqrt.(sum(V.^2, dims = 2))[:])
    return P, V, S, n
end
function rd_terrain(fn)
    L = readlines(fn); k = findfirst(l -> startswith(l, "DIMENSIONS"), L); nx, ny = parse.(Int, split(L[k])[2:3])
    xs = zeros(nx); ys = zeros(ny); Z = zeros(nx, ny)
    for j in 1:ny, i in 1:nx
        t = split(L[k + 1 + (j-1)*nx + i]); xs[i] = parse(Float64, t[1]); ys[j] = parse(Float64, t[2]); Z[i, j] = parse(Float64, t[3])
    end
    return xs, ys, Z
end
function hillshade3(xs, ys, Z; az = 315.0, alt = 45.0)
    nx, ny = size(Z); hx = xs[2]-xs[1]; hy = ys[2]-ys[1]; Sh = zeros(nx, ny)
    a = deg2rad(az); e = deg2rad(alt); lx = cos(e)*sin(a); ly = cos(e)*cos(a); lz = sin(e)
    for j in 1:ny, i in 1:nx
        zx = (Z[min(i+1, nx), j] - Z[max(i-1, 1), j])/((min(i+1, nx) - max(i-1, 1))*hx)
        zy = (Z[i, min(j+1, ny)] - Z[i, max(j-1, 1)])/((min(j+1, ny) - max(j-1, 1))*hy)
        Sh[i, j] = max(0.0, (-zx*lx - zy*ly + lz)/sqrt(1 + zx^2 + zy^2))
    end
    return Sh
end

# ------------------------------ PNG -> MP4 / GIF ------------------------------
function _ff(args)
    try; Plots.FFMPEG.exe(args...); return true; catch; end
    try; run(`ffmpeg $args`); return true; catch; end
    return false
end
function frames_to_movie(pngdir, base; fps = 10, gif = true)
    pat = joinpath(pngdir, "frame_%04d.png"); mp4 = base * ".mp4"; gf = base * ".gif"; pal = joinpath(pngdir, "palette.png")
    _ff(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4]) ||
        _ff(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", mp4])
    if gif
        sc = "fps=$(fps),scale='min(1000,iw)':-1:flags=lanczos"
        _ff(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-vf", "$sc,palettegen", pal]) &&
            _ff(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-i", pal, "-lavfi", "$sc [x]; [x][1:v] paletteuse", gf])
    end
    isfile(mp4) ? println("Saved ", mp4) : println("MP4 failed. Manual:  ffmpeg -framerate $fps -i $pat -pix_fmt yuv420p $mp4")
    gif && isfile(gf) && println("Saved ", gf)
    return mp4
end

# ------------------------------ movie -----------------------------------------
# newest folder (in `root`) that contains 3D FPM output (frame_*.vtk with a free_surface field + terrain.vtk)
function latest_3d_dir(root = ".")
    c = [d for d in readdir(root; join = true) if isdir(d) && isfile(joinpath(d, "terrain.vtk")) &&
         any(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(d))]
    c = filter(c) do d
        f = first(sort(filter(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(d))))
        any(l -> startswith(l, "SCALARS free_surface"), eachline(joinpath(d, f)))   # 3D output only
    end
    isempty(c) && error("no 3D FPM output folder (frame_*.vtk + terrain.vtk) in $(abspath(root))")
    d = c[argmax([mtime(x) for x in c])]; println("using ", d); return d
end
const LAB3 = Dict(:speed => "speed [m/s]", :depth => "depth [m]", :Froude => "Froude number", :pressure => "pressure [Pa]",
                  :eta => "viscosity [Pa s]")
cmax_default(s) = s === :speed ? 40.0 : s === :depth ? 50.0 : s === :Froude ? 2.0 : nothing

function make_3d_movie(dir = latest_3d_dir(); tout = 5.0, view = :top, color_by = :speed, surface = true, every = 1, fps = 10, ms = :auto,
                       xlims = nothing, ylims = nothing, camera = (215, 30), zexag = 1.0, maxdepth = 150.0,
                       cmax = nothing, name = nothing, gif = true)
    files = sort(filter(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(dir)))[1:every:end]
    isempty(files) && error("No frame_*.vtk in '$dir' (pwd = $(pwd())).")
    xs, ys, Z = rd_terrain(joinpath(dir, "terrain.vtk"))
    xl = something(xlims, (xs[1], xs[end])); yl = something(ylims, (ys[1], ys[end]))
    name = something(name, "flood3d_$(view)")
    pngdir = joinpath(dir, "png_$(name)"); mkpath(pngdir)
    Sh = hillshade3(xs, ys, Z)
    # oblique view: coarse terrain wireframe inside the zoom window
    st = max(1, length(xs) ÷ 60)
    ix = [i for i in 1:st:length(xs) if xl[1] <= xs[i] <= xl[2]]; iy = [j for j in 1:st:length(ys) if yl[1] <= ys[j] <= yl[2]]
    function mask(S, n)
        m = trues(n)
        surface && haskey(S, :free_surface) && (m .&= S[:free_surface] .> 0.5)
        haskey(S, :depth) && (m .&= S[:depth] .< maxdepth)                  # drop isolated spray artefacts
        return m
    end
    zfl = Float64[]                                                          # z range of the flow (for the oblique view)
    for f in files[[1, end]]
        P, _, S, n = rd_points(joinpath(dir, f)); n > 0 && append!(zfl, P[mask(S, n), 3])
    end
    zlo = isempty(zfl) ? minimum(Z) : minimum(zfl) - 20; zhi = isempty(zfl) ? maximum(Z) : maximum(zfl) + 60
    if ms === :auto          # dot size from the number of drawn points in the last frame and the zoom
        Pl, _, Sl, nl = rd_points(joinpath(dir, files[end])); nlast = nl > 0 ? count(mask(Sl, nl)) : 1
        zoom = 2000/sqrt((xl[2]-xl[1])*(yl[2]-yl[1]))          # 1 for the full 2 km window, >1 when zoomed in
        ms = clamp(2.0*sqrt(3000/max(nlast, 1))*zoom, 0.6, 4.0); @printf("dot size ms = %.2f\n", ms)
    end
    for (k, f) in enumerate(files)
        P, V, S, n = rd_points(joinpath(dir, f)); m = mask(S, n); t = parse(Int, f[7:10])*tout
        ttl = @sprintf("3D FPM   t = %5.1f s   (%d points)", t, n)
        if view === :top
            panels = Any[]
            for (key, cm, cx) in ((:speed, :turbo, something(cmax, 40.0)), (:depth, :viridis, 50.0))
                c = haskey(S, key) ? clamp.(S[key][m], 0, cx) : zeros(count(m))
                p = heatmap(xs, ys, (cx .* (0.25 .+ 0.75 .* Sh))'; color = :grays, colorbar_entry = false, clims = (0, cx),
                            aspect_ratio = :equal, xlims = xl, ylims = yl, legend = false, title = LAB3[key], titlefontsize = 10,
                            xlabel = "x [m]", ylabel = "y [m]", tickfontsize = 7)
                any(m) && scatter!(p, P[m, 1], P[m, 2]; zcolor = c, clims = (0, cx), color = cm, ms = ms, markerstrokewidth = 0, label = false)
                push!(panels, p)
            end
            pl = plot(panels...; layout = (1, 2), size = (1500, 720), plot_title = ttl, plot_titlefontsize = 12)
        else
            cx = something(cmax, cmax_default(color_by), haskey(S, color_by) ? maximum(S[color_by][m]; init = 1.0) : 1.0)
            pl = wireframe(xs[ix], ys[iy], (zexag .* Z[ix, iy])'; color = :gray60, linewidth = 0.4, colorbar_entry = false,
                           camera = camera, xlims = xl, ylims = yl, zlims = (zexag*zlo, zexag*zhi), size = (1200, 850),
                           xlabel = "x [m]", ylabel = "y [m]", zlabel = "z [m]", legend = false, title = ttl, titlefontsize = 11)
            if any(m)
                c = haskey(S, color_by) ? clamp.(S[color_by][m], 0, cx) : zeros(count(m))
                scatter3d!(pl, P[m, 1], P[m, 2], zexag .* P[m, 3]; zcolor = c, clims = (0, cx), color = :turbo, ms = ms,
                           markerstrokewidth = 0, label = false, colorbar_title = get(LAB3, color_by, string(color_by)))
            end
        end
        savefig(pl, joinpath(pngdir, @sprintf("frame_%04d.png", k-1)))
        k % 10 == 0 && @printf("  frame %d / %d\n", k, length(files))
    end
    @printf("PNG frames in %s\n", pngdir)
    return frames_to_movie(pngdir, joinpath(dir, name); fps = fps, gif = gif)
end
