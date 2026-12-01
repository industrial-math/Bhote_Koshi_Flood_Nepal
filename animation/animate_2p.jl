# animate_2p.jl -- MP4 (and GIF) of a two-phase FPM-SWE run (fpm_swe2p.jl output), in Julia.
# Three panels over the hillshaded terrain: depth | speed | debris (brown) and water (blue) points.
# Setup (once):  using Pkg; Pkg.add("Plots")
# Usage (REPL, in ~/Bhote_koshi/fpm_flood):
#     include("animate_2p.jl")
#     make_2p_movie("r2p_A90_dx12"; tout=20.0)                       # -> r2p_A90_dx12/two_phase.mp4 (+ .gif)
#     make_2p_movie("r2p_A90_dx12"; tout=20.0, xlims=(2400,4500), ylims=(700,4200), ms=2.5, name="two_phase_syabrubesi")
#     make_2p_movie("r2p_A90_dx12"; every=2)                         # every 2nd frame (faster)
#     frames_to_mp4("r2p_A90_dx12/png_two_phase", "r2p_A90_dx12/two_phase")   # only re-join existing PNG frames
# tout = output interval of the run (ParamsSWE2P tout).  Needs animate_flood.jl in the same folder.
include(joinpath(@__DIR__, "animate_flood.jl"))       # Plots, VTK readers, hillshade

# PNG frames -> MP4 (H.264) and GIF with ffmpeg (the copy shipped with Plots, else a system ffmpeg).
# Self-contained here so that it works with any version of animate_flood.jl.
function _ffmpeg(args)
    try; Plots.FFMPEG.exe(args...); return true; catch; end
    try; run(`ffmpeg $args`); return true; catch; end
    return false
end
function frames_to_mp4(pngdir, base; fps = 8, gif = true)
    pat = joinpath(pngdir, "frame_%04d.png"); mp4 = base * ".mp4"; gf = base * ".gif"; pal = joinpath(pngdir, "palette.png")
    _ffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat,
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", mp4]) ||
        _ffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-pix_fmt", "yuv420p", mp4])
    if gif
        sc = "fps=$(fps),scale='min(1000,iw)':-1:flags=lanczos"
        _ffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-vf", "$sc,palettegen", pal]) &&
            _ffmpeg(["-y", "-loglevel", "error", "-framerate", string(fps), "-i", pat, "-i", pal, "-lavfi", "$sc [x]; [x][1:v] paletteuse", gf])
    end
    isfile(mp4) ? println("Saved ", mp4) : println("MP4 failed. Manual:  ffmpeg -framerate $fps -i $pat -pix_fmt yuv420p $mp4")
    gif && (isfile(gf) ? println("Saved ", gf) : println("GIF failed."))
    return mp4
end

function make_2p_movie(dir; tout = 20.0, fps = 8, every = 1, ms = 1.2, hmin = 0.2, name = "two_phase",
                       xlims = nothing, ylims = nothing, dmax = 50.0, vmax = 40.0, size = (1500, 900))
    files = sort(filter(f -> occursin(r"^frame_\d+\.vtk$", f), readdir(dir)))[1:every:end]
    isempty(files) && error("No frame_*.vtk in '$dir' (pwd = $(pwd())).")
    xs, ys, Z = read_vtk_terrain(joinpath(dir, "terrain.vtk")); S = hillshade(xs, ys, Z)
    xl = something(xlims, (xs[1], xs[end])); yl = something(ylims, (ys[1], ys[end]))
    pngdir = joinpath(dir, "png_$(name)"); mkpath(pngdir)
    # terrain background: grey image drawn in the colour range of the panel (one colour scale per subplot in GR)
    shade(cmax) = (0.0 .+ cmax .* (0.25 .+ 0.75 .* S))'
    function base(cmax; colorbar = true, title = "")
        heatmap(xs, ys, shade(cmax); color = :grays, colorbar_entry = false, clims = (0, cmax), colorbar = colorbar,
                aspect_ratio = :equal, xlims = xl, ylims = yl, legend = false, title = title, titlefontsize = 10,
                tickfontsize = 6, xlabel = "x [m]", ylabel = "y [m]", guidefontsize = 8)
    end
    for (k, f) in enumerate(files)
        d = read_vtk_points(joinpath(dir, f))
        t = parse(Int, f[7:10])*tout
        m = haskey(d.s, :depth) ? d.s[:depth] .> hmin : trues(d.n)
        sol = haskey(d.s, :phase_solid) ? d.s[:phase_solid] .> 0.5 : falses(d.n)
        # depth
        p1 = base(dmax; title = "depth [m]")
        any(m) && scatter!(p1, d.x[m], d.y[m]; zcolor = clamp.(d.s[:depth][m], 0, dmax), clims = (0, dmax), color = :viridis,
                           ms = ms, markerstrokewidth = 0, label = false)
        # speed
        sp = sqrt.(d.vx.^2 .+ d.vy.^2)
        p2 = base(vmax; title = "speed [m/s]")
        any(m) && scatter!(p2, d.x[m], d.y[m]; zcolor = clamp.(sp[m], 0, vmax), clims = (0, vmax), color = :turbo,
                           ms = ms, markerstrokewidth = 0, label = false)
        # phases: debris (brown) under water (blue)
        p3 = base(1.0; colorbar = false, title = "debris (brown) / water (blue)")
        ms_ = m .& sol; mf = m .& .!sol
        any(ms_) && scatter!(p3, d.x[ms_], d.y[ms_]; color = RGB(0.55, 0.35, 0.17), ms = ms, markerstrokewidth = 0, label = false)
        any(mf)  && scatter!(p3, d.x[mf], d.y[mf]; color = RGB(0.16, 0.44, 0.86), ms = 0.6ms, markerstrokewidth = 0,
                             markeralpha = 0.5, label = false)
        p = plot(p1, p2, p3; layout = (1, 3), size = size,
                 plot_title = @sprintf("Two-phase FPM-SWE   t = %6.0f s   (%d points)", t, d.n), plot_titlefontsize = 12)
        savefig(p, joinpath(pngdir, @sprintf("frame_%04d.png", k-1)))
        k % 10 == 0 && @printf("  frame %d / %d\n", k, length(files))
    end
    @printf("PNG frames in %s\n", pngdir)
    return frames_to_mp4(pngdir, joinpath(dir, name); fps = fps)       # -> <dir>/<name>.mp4 and .gif
end
