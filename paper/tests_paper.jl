# tests_paper.jl -- verification data for the paper (CSV files in paper/data/)
include("/home/claude/fpm_swe2p.jl")
const OUT = "/home/claude/paper/data"; mkpath(OUT)

# ---------- 1. 3D hydrostatic tank: p vs depth, max|v|(t) ----------
function t_hydro3d(; dx = 0.1, T = 3.0)
    P = Params3(dx = dx, rheology = :newtonian, nu = 1e-3, inlet = false, open_bc = false, manage = false, vcapfac = 0.0, etamax = 10.0)
    h = dx/2; xs = -0.3:h:1.3; n = length(xs)
    Z = [(-1e-9 <= xs[i] <= 1+1e-9 && -1e-9 <= xs[j] <= 1+1e-9) ? 0.0 : 1.2 for i in 1:n, j in 1:n]
    Tr = Terrain(xs[1], xs[1], h, n, n, Z, 0.0, 0.0); W = build_walls3(Tr, dx, P.nlay, Inf, P.radf*dx)
    F = Fluid3(); m = round(Int, 1/dx) - 1; nz = round(Int, 0.8/dx)
    for i in 1:m, j in 1:m, k in 1:nz; addpoint!(F, i*dx, j*dx, k*dx, 0.0, 0.0, 0.0, 0, P.rho*P.nu); end
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf); t = 0.0
    open("$OUT/hydro3d_vt.csv", "w") do io
        println(io, "t,vmax")
        while t < T
            S = step3!(F, W, Tr, I, P, 0.0); t += S.dt
            @printf(io, "%.4f,%.4e\n", t, maximum(sqrt.(F.vx.^2 .+ F.vy.^2 .+ F.vz.^2)))
        end
    end
    open("$OUT/hydro3d_p.csv", "w") do io
        println(io, "z,p,fs"); for i in eachindex(F.x); @printf(io, "%.4f,%.4f,%d\n", F.z[i], F.p[i], F.fs[i]); end
    end
    println("hydro3d done: ", length(F.x), " fluid, ", length(W.x), " wall points")
end

# ---------- 2. SWE dam break vs Ritter, convergence in dx ----------
ritter(x, t; x0 = 50.0, h0 = 10.0, g = 9.81) = (c = sqrt(g*h0); xi = (x - x0)/t;
    xi <= -c ? h0 : xi >= 2c ? 0.0 : (2c - xi)^2/(9g))
function t_dambreak(dx; t_end = 2.0)
    xs = -10.0:dx/2:160.0; ys = -10.0:dx/2:30.0
    Z = [(0.0 <= ys[j] <= 20.0 && xs[i] >= 0.0) ? 0.0 : 20.0 for i in eachindex(xs), j in eachindex(ys)]   # closed reservoir at x = 0
    Td = Terrain(xs[1], ys[1], dx/2, length(xs), length(ys), Z, 0.0, 0.0)
    C = Cloud(); h0 = 10.0
    for x in dx/2:dx:50-dx/2, y in dx/2:dx:20-dx/2; addpt!(C, x, y, 0.0, 0.0, h0*dx*dx, dx*dx, 0); end
    P = ParamsSWE(dx = dx, friction = :none, inlet = false, vcapfac = 0.0, depth_in = 0.0)
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf); t = 0.0
    while t < t_end - 1e-12
        t += step_swe!(C, Td, I, P, 0.0; dtmax = t_end - t + 1e-12); manage_swe!(C, P)
    end
    # error in the channel centre band, x in [0,140]
    m = (abs.(C.y .- 10) .< 7) .& (C.x .> 5) .& (C.x .< 140)
    err = sum(abs.(C.h[m] .- ritter.(C.x[m], t)))/count(m)/h0
    open("$OUT/dambreak_dx$(dx).csv", "w") do io
        println(io, "x,y,h,u"); for i in eachindex(C.x); @printf(io, "%.3f,%.3f,%.4f,%.4f\n", C.x[i], C.y[i], C.h[i], C.u[i]); end
    end
    @printf("dam break dx=%.2f: N=%d, mean |h-h_R|/h0 = %.4f\n", dx, length(C.x), err)
    return err
end

# ---------- 3. lake at rest (one- and two-phase): max|u|(t) ----------
function t_lake()
    hg = 0.5; xs = -30.0:hg:30.0; n = length(xs)
    Tb = Terrain(xs[1], xs[1], hg, n, n, [0.01*(xs[i]^2 + xs[j]^2) for i in 1:n, j in 1:n], 0.0, 0.0)
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf)
    C = Cloud()
    for x in -20:1.0:20, y in -20:1.0:20
        h = 2.0 - zb(Tb, Float64(x), Float64(y)); h > 1e-3 && addpt!(C, x, y, 0.0, 0.0, h, 1.0, 0)
    end
    P = ParamsSWE(dx = 1.0, friction = :none, inlet = false, vcapfac = 0.0)
    S = Cloud(); F = Cloud()
    for x in -20:1.0:20, y in -20:1.0:20
        h = 2.0 - zb(Tb, Float64(x), Float64(y)); h > 1e-3 || continue
        addpt!(S, x, y, 0.0, 0.0, 0.3*h, 1.0, 0); addpt!(F, x+0.5, y+0.5, 0.0, 0.0, 0.7*(2.0 - zb(Tb, x+0.5, y+0.5)), 1.0, 0)
    end
    P2 = ParamsSWE2P(dx = 1.0, delta_deg = 20.0, vcapfac = 0.0, manage = false)
    open("$OUT/lake.csv", "w") do io
        println(io, "t,umax_1p,umax_2p_s,umax_2p_f"); t = 0.0; t2 = 0.0
        while t < 10.0
            t += step_swe!(C, Tb, I, P, 0.0; dtmax = 0.02); t2 = 0.0
            @printf(io, "%.3f,%.4e,", t, maximum(hypot.(C.u, C.v)))
            step_2p!(S, F, Tb, I, P2, 0.0; dtmax = 0.02)
            @printf(io, "%.4e,%.4e\n", maximum(hypot.(S.u, S.v)), maximum(hypot.(F.u, F.v)))
        end
    end
    println("lake done")
end

# ---------- 4. two-phase dam break on a 2 % slope: phase profiles ----------
function t_2p_dambreak()
    xs = -10.0:0.5:300.0; ys = -10.0:0.5:30.0
    Td = Terrain(xs[1], ys[1], 0.5, length(xs), length(ys), [(0.0 <= ys[j] <= 20.0 ? -0.02*xs[i] : 30.0) for i in eachindex(xs), j in eachindex(ys)], 0.0, 0.0)
    S = Cloud(); F = Cloud(); h0 = 5.0
    for x in 0.5:1.0:29.5, y in 0.5:1.0:19.5
        addpt!(S, x, y, 0.0, 0.0, 0.4*h0, 1.0, 0); addpt!(F, x + 0.5, y + 0.5, 0.0, 0.0, 0.6*h0, 1.0, 0)
    end
    Vs0 = sum(S.V); Vf0 = sum(F.V)
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf)
    for (tag, delta) in (("d15", 15.0), ("d02", 2.0))
        Sc = deepcopy(S); Fc = deepcopy(F)
        P = ParamsSWE2P(dx = 1.0, delta_deg = delta, vcapfac = 0.0, depth_in = 0.0)
        t = 0.0; outs = [5.0, 10.0, 20.0]; k = 1
        open("$OUT/twophase_dambreak_$tag.csv", "w") do io
            println(io, "t,phase,x,y,h,u,V")
            while k <= length(outs)
                t += step_2p!(Sc, Fc, Td, I, P, 0.0; dtmax = outs[k] - t + 1e-9)
                if t >= outs[k] - 1e-9
                    for i in eachindex(Sc.x); @printf(io, "%.1f,s,%.3f,%.3f,%.4f,%.4f,%.5f\n", outs[k], Sc.x[i], Sc.y[i], Sc.h[i], Sc.u[i], Sc.V[i]); end
                    for i in eachindex(Fc.x); @printf(io, "%.1f,f,%.3f,%.3f,%.4f,%.4f,%.5f\n", outs[k], Fc.x[i], Fc.y[i], Fc.h[i], Fc.u[i], Fc.V[i]); end
                    k += 1
                end
            end
        end
        @printf("two-phase dam break %s: solid front %.1f m, fluid front %.1f m, vol err %.1e / %.1e\n", tag,
                maximum(Sc.x), maximum(Fc.x), sum(Sc.V)/Vs0 - 1, sum(Fc.V)/Vf0 - 1)
    end
end

t_hydro3d()
errs = [(dx, t_dambreak(dx)) for dx in (2.0, 1.0, 0.5)]
open("$OUT/dambreak_conv.csv", "w") do io; println(io, "dx,err"); for (d, e) in errs; println(io, d, ",", e); end; end
t_lake()
t_2p_dambreak()
