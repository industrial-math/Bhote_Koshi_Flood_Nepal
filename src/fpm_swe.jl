# =============================================================================
#  fpm_swe.jl  --  Meshfree Lagrangian FPM for the depth-averaged shallow-water (Saint-Venant)
#  equations with debris / flood friction.  Multithreaded (julia -t auto).
#
#  Companion of fpm3d_flood.jl (same terrain, same inflow set-up, same output format), for the
#  Syabrubesi case of Löhner & Antil, arXiv:2609.38351: a 2D model that is ~100-1000x cheaper than 3D.
#
#  Unknowns carried by every point i (moving with the depth-averaged velocity):
#     position (x,y), velocity (u,v), water volume V_i (CONSTANT -> exact mass conservation).
#  Depth from the volumes:  h_i = sum_j V_j W(|x_i - x_j|)  (Gaussian kernel, support radf*dx), which
#  is the Lagrangian continuity equation in integrated form (robust at fronts and in spreading flow).
#  Momentum (Lagrangian):
#     d u / dt = -g grad(h + z_b) + nu_a lap(u) - friction
#  All derivatives by weighted least squares (monomials x, y, x^2/2, xy, y^2/2; Tikhonov term on
#  the quadratic coefficients only -> exact for linear fields -> lake at rest stays at rest).
#  Wet/dry front: boundary points (angular gap + asymmetry) get one virtual point a distance dx
#  outward with h = 0 and surface level min(z_b(x_v), eta_i): water runs onto lower ground, but is
#  not pushed by dry terrain rising above its surface (shoreline at rest stays at rest).
#  Friction: :manning (water), :voellmy (debris: Coulomb mu + turbulent xi), :none.
#  Artificial viscosity nu_a = Cv dx (|u| + sqrt(g h)) for hydraulic jumps / fronts.
#  Cloud management splits / merges points with exact volume and momentum conservation.
#
#  Run:  julia -t auto fpm_swe.jl
#        julia -t auto -e 'include("fpm_swe.jl"); run_swe(ParamsSWE(dem="syabrubesi_utm45n_8m.asc"))'
#  Needs fpm3d_flood.jl in the same folder (terrain, DEM reader, inlet geometry, VTK terrain).
# =============================================================================
include(joinpath(@__DIR__, "fpm3d_flood.jl"))

Base.@kwdef struct ParamsSWE
    dx::Float64       = 4.0      # point spacing [m]
    g::Float64        = 9.81
    radf::Float64     = 2.5
    alpha::Float64    = 6.25
    Kmax::Int         = 48
    nmin::Int         = 6
    ridge::Float64    = 0.02
    gapmax::Float64   = 1.9      # boundary (wet/dry front): largest angular gap [rad] ...
    indfs::Float64    = 0.25     # ... and asymmetry indicator
    # friction
    friction::Symbol  = :manning # :manning | :voellmy | :none
    n_man::Float64    = 0.035    # Manning n [s m^-1/3]
    mu::Float64       = 0.1      # Voellmy Coulomb coefficient
    xi::Float64       = 500.0    # Voellmy turbulence coefficient [m/s^2]
    Cv::Float64       = 0.1      # artificial viscosity coefficient
    hmin::Float64     = 1e-3     # depth floor in the friction terms [m]
    # numerics
    cfl::Float64      = 0.3
    shiftA::Float64   = 1.0
    vcapfac::Float64  = 1.5      # |u| <= vcapfac sqrt(v_in^2 + 2g(z_in - z_b)) + 1   (0 = off)
    manage::Bool      = true
    nman::Int         = 5
    rm_fac::Float64   = 0.5
    add_lo::Float64   = 1.5
    add_hi::Float64   = 2.2
    add_clear::Float64 = 0.75
    add_nmin::Int     = 4
    add_gap::Float64  = 2.5
    maxpts::Int       = 5_000_000
    # terrain / inflow (same meaning as in Params3)
    dem::String       = ""
    dem_window::NTuple{4,Float64} = (NaN, NaN, NaN, NaN)
    inlet::Bool       = true
    inlet_side::Symbol = :north
    inlet_u::NTuple{2,Float64} = (-Inf, Inf)
    v_in::Float64     = 10.0
    hydrograph::Vector{NTuple{2,Float64}} = NTuple{2,Float64}[]   # optional inflow Q(t): [(t [s], Q [m^3/s]), ...];
                                 # the inlet level is then adjusted every step so that v_in * A(level) = Q(t)
    depth_in::Float64 = 40.0
    t_ramp::Float64   = 2.0
    nbuf::Int         = 3
    # run control
    T::Float64        = 180.0
    tout::Float64     = 5.0
    outdir::String    = "out_swe"
end

mutable struct Cloud
    x::Vector{Float64}; y::Vector{Float64}; u::Vector{Float64}; v::Vector{Float64}
    V::Vector{Float64}; a::Vector{Float64}; h::Vector{Float64}
    bnd::Vector{Bool}; kind::Vector{Int8}
end
Cloud() = Cloud(Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Float64[], Bool[], Int8[])
function addpt!(C::Cloud, x, y, u, v, V, a, kind)
    push!(C.x, x); push!(C.y, y); push!(C.u, u); push!(C.v, v); push!(C.V, V); push!(C.a, a)
    push!(C.h, V/a); push!(C.bnd, false); push!(C.kind, Int8(kind))
end
function keepc!(C::Cloud, m)
    for f in fieldnames(Cloud); setfield!(C, f, getfield(C, f)[m]); end
end

struct Grid2
    x0::Float64; y0::Float64; cs::Float64; nx::Int; ny::Int
    head::Vector{Int32}; nxt::Vector{Int32}
end
function build_grid2(px, py, cs)
    x0 = minimum(px) - 1.5cs; y0 = minimum(py) - 1.5cs
    nx = floor(Int, (maximum(px)-x0)/cs) + 4; ny = floor(Int, (maximum(py)-y0)/cs) + 4
    head = zeros(Int32, nx*ny); nxt = zeros(Int32, length(px))
    for i in eachindex(px)
        c = floor(Int, (px[i]-x0)/cs) + 1 + floor(Int, (py[i]-y0)/cs)*nx
        nxt[i] = head[c]; head[c] = i
    end
    return Grid2(x0, y0, cs, nx, ny, head, nxt)
end
@inline cell2(G::Grid2, x, y) = (floor(Int, (x-G.x0)/G.cs) + 1, floor(Int, (y-G.y0)/G.cs) + 1)

# ------------------------------ LSQ stencil (with optional virtual point) -----
# m = (sx, sy, sx^2/2, sx sy, sy^2/2);  returns coefficients for grad and Laplacian
@inline function swe_monos!(m, sx, sy)
    m[1] = sx; m[2] = sy; m[3] = 0.5*sx*sx; m[4] = sx*sy; m[5] = 0.5*sy*sy
end

# ------------------------------ one time step ---------------------------------
function step_swe!(C::Cloud, T::Terrain, I::Inlet, P::ParamsSWE, vin::Float64; dtmax = Inf)
    n = length(C.x); dx = P.dx; g = P.g; rad = P.radf*dx; rad2 = rad*rad; al = P.alpha; Kmax = P.Kmax
    G = build_grid2(C.x, C.y, rad)
    nb = zeros(Int32, Kmax, n); nn = zeros(Int, n)
    @threads for i in 1:n
        cx, cy = cell2(G, C.x[i], C.y[i]); k = 0
        for jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx]
            while j != 0
                if j != i && (C.x[j]-C.x[i])^2 + (C.y[j]-C.y[i])^2 < rad2 && k < Kmax
                    k += 1; nb[k, i] = j
                end
                j = G.nxt[j]
            end
        end
        nn[i] = k
    end
    # ---- boundary (front) detection and outward normal --------------------------
    C0 = 0.0; nl = floor(Int, P.radf) + 2
    for a in -nl:nl, b in -nl:nl
        (a == 0 && b == 0) && continue
        d2 = (a*a + b*b)/P.radf^2; d2 < 1 && (C0 += exp(-al*d2))
    end
    gC = zeros(2, n); bnd = zeros(Bool, n); onx = zeros(n); ony = zeros(n); hsum = zeros(n)
    Wn = al/(π*rad2)                                  # 2D normalisation of exp(-al r^2/rad^2)
    @threads for i in 1:n
        nk = nn[i]; ang = zeros(nk); sx = 0.0; sy = 0.0; hs = C.V[i]
        for k in 1:nk
            j = nb[k, i]; ddx = C.x[j]-C.x[i]; ddy = C.y[j]-C.y[i]
            w = exp(-al*(ddx^2 + ddy^2)/rad2); sx += w*ddx; sy += w*ddy; hs += w*C.V[j]; ang[k] = atan(ddy, ddx)
        end
        f = (2*al/rad2)*dx/C0
        hsum[i] = Wn*hs                                # depth by kernel summation (mass-conserving)
        gC[1, i] = f*sx; gC[2, i] = f*sy
        ind = hypot(gC[1, i], gC[2, i])
        if ind > 1e-12; onx[i] = -gC[1, i]/ind; ony[i] = -gC[2, i]/ind; end
        if nk < P.nmin
            bnd[i] = true
        else
            sort!(ang); mg = ang[1] + 2π - ang[nk]
            for k in 2:nk; mg = max(mg, ang[k] - ang[k-1]); end
            bnd[i] = mg > P.gapmax && ind > P.indfs
        end
        if bnd[i] && ind <= 1e-12; onx[i] = 1.0; ony[i] = 0.0; end
    end
    C.bnd .= bnd
    for i in 1:n
        C.kind[i] == 1 || (C.h[i] = hsum[i]; C.a[i] = C.V[i]/max(hsum[i], 1e-12))
    end
    # ---- LSQ stencils (virtual point at x_i + dx*o for boundary points, slot Kmax+1) ----
    K1 = Kmax + 1
    gx = zeros(K1, n); gy = zeros(K1, n); lp = zeros(K1, n); hasst = zeros(Bool, n)
    @threads for i in 1:n
        A = zeros(5, 5); m = zeros(5); nk = nn[i]
        npt = nk + (bnd[i] ? 1 : 0)
        npt < 4 && continue
        for k in 1:npt
            ddx, ddy = k <= nk ? (C.x[nb[k, i]]-C.x[i], C.y[nb[k, i]]-C.y[i]) : (dx*onx[i], dx*ony[i])
            sx = ddx/rad; sy = ddy/rad; w = exp(-al*(sx*sx + sy*sy)); swe_monos!(m, sx, sy)
            for b in 1:5, a in 1:5; A[a, b] += w*m[a]*m[b]; end
        end
        tr = sum(A[a, a] for a in 1:5)/5
        for a in 1:2; A[a, a] += 1e-12*tr; end
        for a in 3:5; A[a, a] += (1e-12 + P.ridge)*tr; end
        Ai = inv(A)
        all(isfinite, Ai) || continue                 # degenerate (e.g. collinear) neighbourhood: no stencil
        hasst[i] = nk >= P.nmin
        for k in 1:npt
            ddx, ddy = k <= nk ? (C.x[nb[k, i]]-C.x[i], C.y[nb[k, i]]-C.y[i]) : (dx*onx[i], dx*ony[i])
            sx = ddx/rad; sy = ddy/rad; w = exp(-al*(sx*sx + sy*sy)); swe_monos!(m, sx, sy)
            c1 = 0.0; c2 = 0.0; c3 = 0.0
            for s in 1:5
                ws = w*m[s]; c1 += Ai[1, s]*ws; c2 += Ai[2, s]*ws; c3 += (Ai[3, s] + Ai[5, s])*ws
            end
            kk = k <= nk ? k : K1
            gx[kk, i] = c1/rad; gy[kk, i] = c2/rad; lp[kk, i] = c3/rad2
        end
    end
    # ---- surface level, gradients, divergence ------------------------------------
    zbv = zeros(n); eta = zeros(n)
    @threads for i in 1:n
        zbv[i] = zb(T, C.x[i], C.y[i]); eta[i] = zbv[i] + C.h[i]
    end
    dudx = zeros(n); dudy = zeros(n); dvdx = zeros(n); dvdy = zeros(n)
    ax = zeros(n); ay = zeros(n); nua = zeros(n)
    @threads for i in 1:n
        ex = 0.0; ey = 0.0; lu = 0.0; lv = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
        for k in 1:nn[i]
            j = nb[k, i]; de = eta[j] - eta[i]; du = C.u[j] - C.u[i]; dv = C.v[j] - C.v[i]
            ex += gx[k, i]*de; ey += gy[k, i]*de
            a1 += gx[k, i]*du; a2 += gy[k, i]*du; a3 += gx[k, i]*dv; a4 += gy[k, i]*dv
            lu += lp[k, i]*du; lv += lp[k, i]*dv
        end
        if bnd[i]                                  # virtual dry point: h = 0, u_v = u_i
            ev = min(zb(T, C.x[i] + dx*onx[i], C.y[i] + dx*ony[i]), eta[i])
            ex += gx[K1, i]*(ev - eta[i]); ey += gy[K1, i]*(ev - eta[i])
        end
        dudx[i] = a1; dudy[i] = a2; dvdx[i] = a3; dvdy[i] = a4
        sp = hypot(C.u[i], C.v[i])
        nua[i] = P.Cv*dx*(sp + sqrt(g*max(C.h[i], 0.0)))
        ax[i] = -g*ex + nua[i]*lu; ay[i] = -g*ey + nua[i]*lv
        if !hasst[i]          # isolated point (no reliable stencil): thin sheet on the slope, gravity along the terrain
            _, zx, zy = zb_grad(T, C.x[i], C.y[i]); ax[i] = -g*zx; ay[i] = -g*zy
        end
    end
    # ---- time step ---------------------------------------------------------------
    cmax = vin + sqrt(g*max(P.depth_in, 0.0)); numax = 1e-12
    for i in 1:n
        cmax = max(cmax, hypot(C.u[i], C.v[i]) + sqrt(g*max(C.h[i], 0.0))); numax = max(numax, nua[i])
    end
    dt = min(P.cfl*dx/cmax, 0.2*dx^2/numax, dtmax)
    # ---- update velocity (friction implicit), area, position ------------------------
    @threads for i in 1:n
        if C.kind[i] == 1
            C.u[i] = vin*I.dirx; C.v[i] = vin*I.diry
        else
            u = C.u[i] + dt*ax[i]; v = C.v[i] + dt*ay[i]
            h = max(C.h[i], P.hmin); sp = hypot(u, v)
            if P.friction === :manning
                f = 1/(1 + dt*g*P.n_man^2*sp/h^(4/3)); u *= f; v *= f
            elseif P.friction === :voellmy
                f = 1/(1 + dt*g*sp/(P.xi*h)); u *= f; v *= f
                _, zx, zy = zb_grad(T, C.x[i], C.y[i]); ct = 1/sqrt(1 + zx^2 + zy^2)
                sp = hypot(u, v); red = dt*P.mu*g*ct
                f = sp > red ? (sp - red)/sp : 0.0; u *= f; v *= f
            end
            C.u[i] = u; C.v[i] = v
        end
    end
    @threads for i in 1:n
        C.kind[i] == 1 && (C.h[i] = max(I.zin - zb(T, C.x[i], C.y[i]), P.hmin); C.a[i] = C.V[i]/C.h[i])
    end
    xn = C.x .+ dt .* C.u; yn = C.y .+ dt .* C.v
    # ---- particle shifting (tangential at the front), with Taylor update of h and u --------
    if P.shiftA > 0
        lim = 0.2*dx
        @threads for i in 1:n
            C.kind[i] == 1 && continue
            sp = hypot(C.u[i], C.v[i])
            shx = -P.shiftA*sp*dt*gC[1, i]; shy = -P.shiftA*sp*dt*gC[2, i]
            if bnd[i]
                dn = shx*onx[i] + shy*ony[i]; shx -= dn*onx[i]; shy -= dn*ony[i]
            end
            mag = hypot(shx, shy); mag > lim && (shx *= lim/mag; shy *= lim/mag)
            xn[i] += shx; yn[i] += shy
            C.u[i] += dudx[i]*shx + dudy[i]*shy; C.v[i] += dvdx[i]*shx + dvdy[i]*shy
        end
    end
    C.x .= xn; C.y .= yn
    return dt
end

# ------------------------------ cloud management (volume conserving) ----------
function manage_swe!(C::Cloud, P::ParamsSWE)
    n = length(C.x); dx = P.dx; cs = max(2.0, P.add_hi)*dx
    G = build_grid2(C.x, C.y, cs); keepm = trues(n); rm2 = (P.rm_fac*dx)^2
    for i in 1:n
        (keepm[i] && C.kind[i] == 0) || continue
        cx, cy = cell2(G, C.x[i], C.y[i])
        for jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx]
            while j != 0
                if j > i && keepm[j] && C.kind[j] == 0 && (C.x[i]-C.x[j])^2 + (C.y[i]-C.y[j])^2 < rm2 &&
                   C.V[i] + C.V[j] <= 2.5*dx*dx*max(C.h[i], C.h[j], 0.05)     # no volume concentration (h spikes)
                    Vs = C.V[i] + C.V[j]                                   # merge: volume + momentum
                    C.u[i] = (C.V[i]*C.u[i] + C.V[j]*C.u[j])/Vs; C.v[i] = (C.V[i]*C.v[i] + C.V[j]*C.v[j])/Vs
                    C.x[i] = (C.V[i]*C.x[i] + C.V[j]*C.x[j])/Vs; C.y[i] = (C.V[i]*C.y[i] + C.V[j]*C.y[j])/Vs
                    C.V[i] = Vs; C.a[i] += C.a[j]; C.h[i] = C.V[i]/C.a[i]; keepm[j] = false
                end
                j = G.nxt[j]
            end
        end
    end
    nrem = n - count(keepm)
    lo2 = (P.add_lo*dx)^2; hi2 = (P.add_hi*dx)^2; cl2 = (P.add_clear*dx)^2; r16 = (1.6*dx)^2
    newp = NTuple{6,Float64}[]
    for i in 1:n
        (keepm[i] && C.kind[i] == 0) || continue
        length(newp) + n - nrem >= P.maxpts && break
        cx, cy = cell2(G, C.x[i], C.y[i])
        for jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx]
            while j != 0
                if j > i && keepm[j] && C.kind[j] == 0
                    d2 = (C.x[i]-C.x[j])^2 + (C.y[i]-C.y[j])^2
                    if d2 > lo2 && d2 < hi2
                        mx = 0.5*(C.x[i]+C.x[j]); my = 0.5*(C.y[i]+C.y[j]); ok = true; angs = Float64[]
                        ax_, ay_ = cell2(G, mx, my)
                        for ky in ay_-1:ay_+1, kx in ax_-1:ax_+1
                            q = G.head[kx + (ky-1)*G.nx]
                            while q != 0 && ok
                                if keepm[q]
                                    dd = (C.x[q]-mx)^2 + (C.y[q]-my)^2
                                    dd < cl2 && (ok = false)
                                    dd < r16 && push!(angs, atan(C.y[q]-my, C.x[q]-mx))
                                end
                                q = G.nxt[q]
                            end
                        end
                        if ok
                            for t in newp
                                if (t[1]-mx)^2 + (t[2]-my)^2 < cl2; ok = false; break; end
                            end
                        end
                        if ok && length(angs) >= P.add_nmin
                            sort!(angs); gmax = angs[1] + 2π - angs[end]
                            for k in 2:length(angs); gmax = max(gmax, angs[k]-angs[k-1]); end
                            if gmax < P.add_gap                     # new point takes 1/3 of i and j
                                Vn = (C.V[i] + C.V[j])/3; an = (C.a[i] + C.a[j])/3
                                un = 0.5*(C.u[i] + C.u[j]); vn = 0.5*(C.v[i] + C.v[j])
                                for q in (i, j); C.V[q] *= 2/3; C.a[q] *= 2/3; end
                                push!(newp, (mx, my, un, vn, Vn, an))
                            end
                        end
                    end
                end
                j = G.nxt[j]
            end
        end
    end
    keepc!(C, keepm)
    for t in newp; addpt!(C, t[1], t[2], t[3], t[4], t[5], t[6], 0); end
    return nrem, length(newp)
end

# ------------------------------ output ----------------------------------------
function write_vtk_swe(path, C::Cloud, T::Terrain, P::ParamsSWE)
    n = length(C.x)
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0\nFPM-SWE\nASCII\nDATASET POLYDATA\nPOINTS $n float")
        for i in 1:n; @printf(io, "%.3f %.3f %.3f\n", C.x[i], C.y[i], zb(T, C.x[i], C.y[i]) + C.h[i]); end
        println(io, "VERTICES $n $(2n)"); for i in 1:n; println(io, "1 ", i-1); end
        println(io, "POINT_DATA $n\nVECTORS velocity float")
        for i in 1:n; @printf(io, "%.4f %.4f 0\n", C.u[i], C.v[i]); end
        sc(name, f) = (println(io, "SCALARS $name float 1\nLOOKUP_TABLE default");
                       for i in 1:n; @printf(io, "%.5g\n", f(i)); end)
        sc("depth", i -> C.h[i]); sc("speed", i -> hypot(C.u[i], C.v[i]))
        sc("Froude", i -> hypot(C.u[i], C.v[i])/sqrt(P.g*max(C.h[i], 1e-3)))
        sc("volume", i -> C.V[i]); sc("front", i -> C.bnd[i] ? 1.0 : 0.0); sc("kind", i -> Float64(C.kind[i]))
    end
end

# ------------------------------ driver ----------------------------------------
function run_swe(P::ParamsSWE = ParamsSWE(); terrain::Union{Nothing,Terrain} = nothing, cloud::Union{Nothing,Cloud} = nothing)
    T = terrain !== nothing ? terrain : (P.dem == "" ? synthetic_confluence() : read_asc(P.dem; window = P.dem_window))
    dxa = P.dx
    P3 = Params3(dx = P.dx, inlet = P.inlet, inlet_side = P.inlet_side, inlet_u = P.inlet_u, depth_in = P.depth_in)
    I = make_inlet(T, P3); I0 = I
    # inlet cross-section area A(level) for the hydrograph option
    zbed_in = I.zin - P.depth_in
    function area_in(z)
        A = 0.0
        for u in (I.ua + 0.25dxa):(0.5dxa):I.ub
            x, y = edge_point(T, I.side, u, 0.0); A += max(z - zb(T, x, y), 0.0)*0.5dxa
        end
        return A
    end
    function level_for(Q, v)
        (Q <= 0 || v <= 0) && return zbed_in
        lo = zbed_in; hi = zbed_in + 300.0
        for _ in 1:50
            m = 0.5*(lo + hi); v*area_in(m) < Q ? (lo = m) : (hi = m)
        end
        return 0.5*(lo + hi)
    end
    function Qof(t)
        H = P.hydrograph; t <= H[1][1] && return H[1][2]; t >= H[end][1] && return H[end][2]
        k = findlast(r -> r[1] <= t, H); a = (t - H[k][1])/(H[k+1][1] - H[k][1])
        return (1 - a)*H[k][2] + a*H[k+1][2]
    end
    usehyd = I.on && !isempty(P.hydrograph)
    if usehyd
        I = Inlet(I.on, I.side, I.dirx, I.diry, I.ua, I.ub, level_for(Qof(0.0), P.v_in))
        @printf("inflow hydrograph: Q(0) = %.0f m3/s, peak %.0f m3/s -> level %.1f m (depth %.1f m)\n", Qof(0.0),
                maximum(r[2] for r in P.hydrograph), level_for(maximum(r[2] for r in P.hydrograph), P.v_in),
                level_for(maximum(r[2] for r in P.hydrograph), P.v_in) - zbed_in)
    end
    isdir(P.outdir) || mkpath(P.outdir)
    write_vtk_terrain(joinpath(P.outdir, "terrain.vtk"), T)
    C = cloud === nothing ? Cloud() : cloud
    Lbuf = P.nbuf*P.dx; slast = 0.5*P.dx; dx = P.dx
    function emit!(s, vin)
        k = 0
        for u in (I.ua + 0.5dx):dx:I.ub
            x, y = edge_point(T, I.side, u, s); h = I.zin - zb(T, x, y)
            h > 0.05*dx || continue
            addpt!(C, x, y, vin*I.dirx, vin*I.diry, h*dx*dx, dx*dx, 1); k += 1
        end
        return k
    end
    if I.on
        for k in 0:P.nbuf-1; emit!(slast + k*dx, 0.0); end
    end
    @printf("FPM-SWE: terrain %d x %d (h=%.1f m), dx=%.2f m, friction %s, inlet %s level %.1f m, threads %d\n",
            T.nx, T.ny, T.h, dx, P.friction, I.side, I.zin, nthreads())
    vinf(t) = P.t_ramp > 0 ? P.v_in*min(1.0, t/P.t_ramp) : P.v_in
    t = 0.0; nxt = 0.0; frame = 0; it = 0; t0 = time(); Vin = sum(C.V); Vout = 0.0; nadd = 0; nrm = 0
    tfirst = Dict{Symbol,Float64}()
    log = open(joinpath(P.outdir, "log.csv"), "w")
    println(log, "t,dt,N,vmax,hmax,V_in,V_out,V_now")
    X0 = T.x0; X1 = txmax(T); Y0 = T.y0; Y1 = tymax(T)
    while t < P.T - 1e-9
        if t >= nxt - 1e-9
            write_vtk_swe(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), C, T, P); frame += 1; nxt += P.tout
        end
        vin = I.on ? vinf(t) : 0.0
        if usehyd
            vin = P.v_in; I = Inlet(I.on, I.side, I.dirx, I.diry, I.ua, I.ub, level_for(Qof(t), P.v_in))
        end
        dt = step_swe!(C, T, I, P, vin; dtmax = nxt - t + 1e-9); t += dt; it += 1
        if I.on
            for i in eachindex(C.x)
                si = inward_s(T, I.side, C.x[i], C.y[i])
                (C.kind[i] == 1 && si > Lbuf) && (C.kind[i] = 0)
                (C.kind[i] != 1 && si < Lbuf - dx) && (C.kind[i] = 1)     # backflow into the inlet is re-injected
            end
            slast += vin*dt
            while slast >= dx
                slast -= dx; n0 = length(C.x); emit!(slast, vin); Vin += sum(@view C.V[n0+1:end])
            end
        end
        m = trues(length(C.x))
        for i in eachindex(C.x)
            C.kind[i] == 1 && continue
            x = C.x[i]; y = C.y[i]; side = x < X0 ? :west : x > X1 ? :east : y < Y0 ? :south : y > Y1 ? :north : :none
            if side !== :none
                m[i] = false; Vout += C.V[i]; haskey(tfirst, side) || (tfirst[side] = t)
            end
        end
        all(m) || keepc!(C, m)
        if P.vcapfac > 0 && I.on
            for i in eachindex(C.x)
                sp = hypot(C.u[i], C.v[i])
                cap = P.vcapfac*sqrt(P.v_in^2 + 2*P.g*max(max(I.zin, I0.zin) - zb(T, C.x[i], C.y[i]), 0.0)) + 1.0
                sp > cap && (C.u[i] *= cap/sp; C.v[i] *= cap/sp)
            end
        end
        if P.manage && it % P.nman == 0
            r, a = manage_swe!(C, P); nrm += r; nadd += a
        end
        if it % 20 == 0
            vmax = maximum(hypot.(C.u, C.v)); hmax = maximum(C.h)
            @printf(log, "%.4f,%.4e,%d,%.3f,%.3f,%.6e,%.6e,%.6e\n", t, dt, length(C.x), vmax, hmax, Vin, Vout, sum(C.V))
            if it % 200 == 0
                @printf("it=%6d t=%7.2f dt=%.2e N=%7d (+%d/-%d) vmax=%6.2f hmax=%6.2f  V: in %.3e out %.3e now %.3e (err %.1e)  %.0fs\n",
                        it, t, dt, length(C.x), nadd, nrm, vmax, hmax, Vin, Vout, sum(C.V), (Vin - Vout - sum(C.V))/max(Vin, 1e-30), time()-t0)
                flush(stdout)
            end
            flush(log)
            (!isfinite(vmax) || vmax > 300) && (@warn "blow-up at t=$t"; break)
        end
    end
    write_vtk_swe(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), C, T, P)
    close(log)
    for (s, tf) in tfirst; @printf("first outflow through the %s boundary at t = %.1f s\n", s, tf); end
    return C, T
end

# ------------------------------ tests -----------------------------------------
# (1) lake at rest in a parabolic bowl (wet/dry shoreline): velocities must stay ~0
# (2) frictionless dam break on a flat bed (channel bounded by high ground): Ritter front x0 + 2 sqrt(g h0) t
function test_swe()
    dx = 1.0
    hgrid = 0.5; xs = -30.0:hgrid:30.0; n = length(xs)
    Z = [0.01*(xs[i]^2 + xs[j]^2) for i in 1:n, j in 1:n]
    Tb = Terrain(xs[1], xs[1], hgrid, n, n, Z, 0.0, 0.0)
    P = ParamsSWE(dx = dx, friction = :none, inlet = false, vcapfac = 0.0, T = 5.0, tout = 5.0, outdir = joinpath(tempdir(), "swe_lake"))
    C = Cloud(); eta0 = 2.0
    for x in -20:dx:20, y in -20:dx:20
        h = eta0 - zb(Tb, Float64(x), Float64(y)); h > 1e-3 && addpt!(C, Float64(x), Float64(y), 0.0, 0.0, h*dx*dx, dx*dx, 0)
    end
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf); t = 0.0; V0 = sum(C.V)
    while t < 5.0; t += step_swe!(C, Tb, I, P, 0.0); end
    eta = [zb(Tb, C.x[i], C.y[i]) + C.h[i] for i in eachindex(C.x)]
    @printf("SWE lake at rest: %d pts, t=%.1f s, max|u|=%.2e m/s, eta range %.2e, volume error %.1e\n",
            length(C.x), t, maximum(hypot.(C.u, C.v)), maximum(eta) - minimum(eta), sum(C.V)/V0 - 1)
    # dam break
    xs = -10.0:0.5:160.0; ys = -10.0:0.5:30.0
    Z = [(0.0 <= ys[j] <= 20.0) ? 0.0 : 20.0 for i in eachindex(xs), j in eachindex(ys)]
    Td = Terrain(xs[1], ys[1], 0.5, length(xs), length(ys), Z, 0.0, 0.0)
    C = Cloud(); h0 = 10.0
    for x in 0.5:dx:49.5, y in 0.5:dx:19.5; addpt!(C, x, y, 0.0, 0.0, h0*dx*dx, dx*dx, 0); end
    P = ParamsSWE(dx = dx, friction = :none, inlet = false, vcapfac = 0.0, depth_in = 0.0)
    t = 0.0
    while t < 2.0; t += step_swe!(C, Td, I, P, 0.0; dtmax = 2.0 - t + 1e-12); (length(C.x) > 0 && P.manage) && manage_swe!(C, P); end
    xf = maximum(C.x[C.h .> 0.01])
    @printf("SWE dam break: front at t=%.2f s: x=%.1f m (Ritter %.1f m); depth at the dam x=50: %.2f m (Ritter 4h0/9 = %.2f m)\n",
            t, xf, 50 + 2*sqrt(9.81*h0)*t,
            sum(C.h[abs.(C.x .- 50) .< 1.0])/max(count(abs.(C.x .- 50) .< 1.0), 1), 4h0/9)
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_swe()
    run_swe()
end
