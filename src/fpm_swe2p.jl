# =============================================================================
#  fpm_swe2p.jl -- two-phase (solid + fluid) depth-averaged debris-flood model with the meshfree
#  Lagrangian Finite Pointset Method.  Multithreaded (julia -t auto).
#
#  Model: Pitman & Le (2005) / Pudasaini (2012)-type two-phase mass flow, reduced to the terms that
#  matter for an ice-rock-avalanche debris flood:
#     - two interpenetrating point clouds: SOLID points (rock, ice, sediment) and FLUID points (water),
#       every point carries the constant volume V of its phase  -> exact mass conservation per phase
#     - depths by kernel summation:  h_s = sum_{j solid} V_j W_ij ,  h_f = sum_{j fluid} V_j W_ij ,
#       h = h_s + h_f,  solid fraction  alpha_s = h_s/h
#     - momentum, gamma = rho_f/rho_s (buoyancy):
#         solid:  du_s/dt = -g grad z_b - gamma g grad h - (1-gamma) g grad(alpha_s h^2/2)/(alpha_s h)
#                           - mu_b (1-gamma) g cos(theta) u_s/|u_s|          (Coulomb, buoyancy-reduced)
#                           - g |u_s| u_s/(xi h)                              (optional turbulent part)
#                           + K_s (u_f - u_s)                                 (drag)
#         fluid:  du_f/dt = -g grad(z_b + h) - g n^2 |u_f| u_f / h^(4/3)      (Manning)
#                           + K_f (u_s - u_f)                                 (drag)
#       drag (Richardson-Zaki / terminal-velocity form used in r.avaflow):
#         beta = alpha_s alpha_f (rho_s - rho_f) g / U_T,  K_s = beta/(alpha_s rho_s),  K_f = beta/(alpha_f rho_f)
#       (u_f at a solid point / u_s at a fluid point: kernel averages of the other phase)
#     - for alpha_s -> 0 or 1 the equations reduce to the single-phase shallow-water equations.
#  Solids stop where the slope is below the (buoyancy-reduced) friction angle while the water runs on:
#  deposition and run-off are separated as in the real event.
#  Numerics as in fpm_swe.jl: LSQ gradients, virtual dry points at the front, artificial viscosity,
#  implicit friction/drag, per-phase volume-conserving split/merge.
#
#  Run:  julia -t auto -e 'include("fpm_swe2p.jl"); test_swe2p(); run_swe2p(ParamsSWE2P(dem="rasuwa_hma_carved_8m.asc"))'
# =============================================================================
include(joinpath(@__DIR__, "fpm_swe.jl"))

Base.@kwdef struct ParamsSWE2P
    dx::Float64       = 10.0
    g::Float64        = 9.81
    radf::Float64     = 2.5
    alpha::Float64    = 6.25
    Kmax::Int         = 64
    nmin::Int         = 6
    ridge::Float64    = 0.02
    gapmax::Float64   = 1.9
    indfs::Float64    = 0.25
    # two-phase material
    rho_s::Float64    = 2400.0   # rock-ice mixture of the grains [kg/m3]
    rho_f::Float64    = 1000.0
    delta_deg::Float64 = 15.0    # basal friction angle of the solid phase
    xi::Float64       = Inf      # optional Voellmy turbulence on the solid [m/s2] (Inf = off)
    n_man::Float64    = 0.04     # Manning n of the fluid phase (turbulent part)
    # non-Newtonian (viscoplastic) interstitial fluid, O'Brien & Julien (1988) quadratic rheology as in FLO-2D:
    #   S_f = tau_y/(rho_m g h) + K eta u/(8 rho_m g h^2) + n^2 u^2/h^(4/3),
    #   tau_y = a1 exp(b1 C_v),  eta = a2 exp(b2 C_v),  C_v = local solid fraction alpha_s (from the two-phase solution)
    fluid_rheology::Symbol = :newtonian   # :newtonian (Manning only) | :quadratic (yield + viscous + turbulent)
    tauy_a1::Float64  = 0.0181   # [Pa]   (0.181 dyn/cm^2, Aspen Pit 1 mudflow sample, O'Brien & Julien 1988)
    tauy_b1::Float64  = 25.7
    eta_a2::Float64   = 0.0036   # [Pa s] (0.036 poise)
    eta_b2::Float64   = 22.1
    K_lam::Float64    = 2285.0   # laminar resistance parameter
    Cv_max::Float64   = 0.55
    nn_lateral::Bool  = true     # apparent (yield + viscous) viscosity also in the lateral stresses of the fluid
    nu_nn_max::Float64 = 50.0    # cap of that apparent kinematic viscosity [m2/s]
    U_T::Float64      = 1.0      # terminal velocity in the drag law [m/s] (r.avaflow default)
    Cv::Float64       = 0.1
    hmin::Float64     = 1e-3
    cfl::Float64      = 0.3
    shiftA::Float64   = 1.0
    vcapfac::Float64  = 1.5
    manage::Bool      = true
    nman::Int         = 5
    # terrain / inflow
    dem::String       = ""
    inlet_side::Symbol = :north
    inlet_u::NTuple{2,Float64} = (-Inf, Inf)
    v_in::Float64     = 10.0
    depth_in::Float64 = 40.0     # only used for the inlet bed level (lowest point of the edge)
    alpha_in::Float64 = 0.3      # solid volume fraction of the inflow
    hydrograph::Vector{NTuple{2,Float64}} = [(0.0, 2000.0), (120.0, 45000.0), (1500.0, 2000.0)]
    nbuf::Int         = 3
    # base flow (river already flowing before the surge): water at Manning normal depth along the river path
    base_Q::Float64   = 0.0      # [m3/s], 0 = dry valley
    base_path::String = ""       # CSV x,y,zbed (local coordinates) of the river path, written by tools/make_dem_hma.py
    # probes / output
    probes::Vector{Tuple{String,Float64,Float64}} = Tuple{String,Float64,Float64}[]   # (name, x, y) local
    xsec::Vector{Tuple{String,Float64,Float64,Float64,Float64}} = Tuple{String,Float64,Float64,Float64,Float64}[]  # (name,x1,y1,x2,y2)
    T::Float64        = 1200.0
    tout::Float64     = 10.0
    outdir::String    = "out_swe2p"
end
swe_params(P::ParamsSWE2P) = ParamsSWE(dx = P.dx, g = P.g, radf = P.radf, alpha = P.alpha, Kmax = P.Kmax, nmin = P.nmin,
                                       ridge = P.ridge, manage = P.manage, nman = P.nman)

# ------------------------------ one time step ---------------------------------
function step_2p!(S::Cloud, F::Cloud, T::Terrain, I::Inlet, P::ParamsSWE2P, vin::Float64; dtmax = Inf)
    ns = length(S.x); nf = length(F.x); n = ns + nf
    dx = P.dx; g = P.g; rad = P.radf*dx; rad2 = rad*rad; al = P.alpha; Kmax = P.Kmax
    gam = P.rho_f/P.rho_s; mub = tand(P.delta_deg)
    X = vcat(S.x, F.x); Y = vcat(S.y, F.y); U = vcat(S.u, F.u); Vv = vcat(S.v, F.v); VOL = vcat(S.V, F.V)
    solid(i) = i <= ns
    G = build_grid2(X, Y, rad)
    nb = zeros(Int32, Kmax, n); nn = zeros(Int, n)
    @threads for i in 1:n
        cx, cy = cell2(G, X[i], Y[i]); k = 0
        for jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx]
            while j != 0
                if j != i && (X[j]-X[i])^2 + (Y[j]-Y[i])^2 < rad2 && k < Kmax
                    k += 1; nb[k, i] = j
                end
                j = G.nxt[j]
            end
        end
        nn[i] = k
    end
    # ---- kernel sums: depths, solid fraction, other-phase velocity; front detection ----
    C0 = 0.0; nl = floor(Int, P.radf) + 2
    for a in -nl:nl, b in -nl:nl
        (a == 0 && b == 0) && continue
        d2 = (a*a + b*b)/P.radf^2; d2 < 1 && (C0 += exp(-al*d2))
    end
    Wn = al/(π*rad2)
    hs = zeros(n); hf = zeros(n); uo = zeros(n); vo = zeros(n); gC = zeros(2, n)
    bnd = zeros(Bool, n); onx = zeros(n); ony = zeros(n)
    @threads for i in 1:n
        nk = nn[i]; ang = zeros(nk); sx = 0.0; sy = 0.0
        a_s = solid(i) ? VOL[i] : 0.0; a_f = solid(i) ? 0.0 : VOL[i]; su = 0.0; sv = 0.0; sw = 0.0
        for k in 1:nk
            j = nb[k, i]; ddx = X[j]-X[i]; ddy = Y[j]-Y[i]
            w = exp(-al*(ddx^2 + ddy^2)/rad2); sx += w*ddx; sy += w*ddy; ang[k] = atan(ddy, ddx)
            if solid(j); a_s += w*VOL[j]; else; a_f += w*VOL[j]; end
            if solid(j) != solid(i); su += w*VOL[j]*U[j]; sv += w*VOL[j]*Vv[j]; sw += w*VOL[j]; end
        end
        hs[i] = Wn*a_s; hf[i] = Wn*a_f
        if sw > 0; uo[i] = su/sw; vo[i] = sv/sw; else; uo[i] = U[i]; vo[i] = Vv[i]; end
        f = (2*al/rad2)*dx/C0; gC[1, i] = f*sx; gC[2, i] = f*sy
        ind = hypot(gC[1, i], gC[2, i])
        if ind > 1e-12; onx[i] = -gC[1, i]/ind; ony[i] = -gC[2, i]/ind; else; onx[i] = 1.0; end
        if nk < P.nmin
            bnd[i] = true
        else
            sort!(ang); mg = ang[1] + 2π - ang[nk]
            for k in 2:nk; mg = max(mg, ang[k] - ang[k-1]); end
            bnd[i] = mg > P.gapmax && ind > P.indfs
        end
    end
    # ---- LSQ stencils with a virtual dry point at the front ----
    K1 = Kmax + 1
    gx = zeros(K1, n); gy = zeros(K1, n); lp = zeros(K1, n); hasst = zeros(Bool, n)
    @threads for i in 1:n
        A = zeros(5, 5); m = zeros(5); nk = nn[i]; npt = nk + (bnd[i] ? 1 : 0)
        npt < 4 && continue
        for k in 1:npt
            ddx, ddy = k <= nk ? (X[nb[k, i]]-X[i], Y[nb[k, i]]-Y[i]) : (dx*onx[i], dx*ony[i])
            sx = ddx/rad; sy = ddy/rad; w = exp(-al*(sx*sx + sy*sy)); swe_monos!(m, sx, sy)
            for b in 1:5, a in 1:5; A[a, b] += w*m[a]*m[b]; end
        end
        tr = sum(A[a, a] for a in 1:5)/5
        for a in 1:2; A[a, a] += 1e-12*tr; end
        for a in 3:5; A[a, a] += (1e-12 + P.ridge)*tr; end
        Ai = inv(A); all(isfinite, Ai) || continue
        hasst[i] = nk >= P.nmin
        for k in 1:npt
            ddx, ddy = k <= nk ? (X[nb[k, i]]-X[i], Y[nb[k, i]]-Y[i]) : (dx*onx[i], dx*ony[i])
            sx = ddx/rad; sy = ddy/rad; w = exp(-al*(sx*sx + sy*sy)); swe_monos!(m, sx, sy)
            c1 = 0.0; c2 = 0.0; c3 = 0.0
            for s in 1:5
                ws = w*m[s]; c1 += Ai[1, s]*ws; c2 += Ai[2, s]*ws; c3 += (Ai[3, s] + Ai[5, s])*ws
            end
            kk = k <= nk ? k : K1
            gx[kk, i] = c1/rad; gy[kk, i] = c2/rad; lp[kk, i] = c3/rad2
        end
    end
    # ---- fields and accelerations ----
    zbv = zeros(n); zbx = zeros(n); zby = zeros(n)
    @threads for i in 1:n
        zbv[i], zbx[i], zby[i] = zb_grad(T, X[i], Y[i])
    end
    h = hs .+ hf; eta = zbv .+ h; q = 0.5 .* hs .* h                    # q = alpha_s h^2/2
    ax = zeros(n); ay = zeros(n); nua = zeros(n); dudx = zeros(n); dudy = zeros(n); dvdx = zeros(n); dvdy = zeros(n)
    @threads for i in 1:n
        ex = 0.0; ey = 0.0; qx = 0.0; qy = 0.0; lu = 0.0; lv = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0; a4 = 0.0
        for k in 1:nn[i]
            j = nb[k, i]; de = eta[j] - eta[i]; dq = q[j] - q[i]
            ex += gx[k, i]*de; ey += gy[k, i]*de; qx += gx[k, i]*dq; qy += gy[k, i]*dq
            if solid(j) == solid(i)                                   # velocity derivatives within the phase
                du = U[j] - U[i]; dv = Vv[j] - Vv[i]
                a1 += gx[k, i]*du; a2 += gy[k, i]*du; a3 += gx[k, i]*dv; a4 += gy[k, i]*dv
                lu += lp[k, i]*du; lv += lp[k, i]*dv
            end
        end
        if bnd[i]
            xv = X[i] + dx*onx[i]; yv = Y[i] + dx*ony[i]; zv = zb(T, xv, yv)
            ev = min(zv, eta[i]); hv = max(ev - zv, 0.0); qv = 0.5*(hs[i]/max(h[i], 1e-12))*hv^2
            ex += gx[K1, i]*(ev - eta[i]); ey += gy[K1, i]*(ev - eta[i])
            qx += gx[K1, i]*(qv - q[i]); qy += gy[K1, i]*(qv - q[i])
        end
        dudx[i] = a1; dudy[i] = a2; dvdx[i] = a3; dvdy[i] = a4
        nua[i] = P.Cv*dx*(hypot(U[i], Vv[i]) + sqrt(g*max(h[i], 0.0)))
        if P.fluid_rheology === :quadratic && P.nn_lateral && !solid(i) && h[i] > P.hmin
            Cv = clamp(hs[i]/h[i], 0.0, P.Cv_max); rm = Cv*P.rho_s + (1 - Cv)*P.rho_f
            ty = P.tauy_a1*exp(P.tauy_b1*Cv); et = P.eta_a2*exp(P.eta_b2*Cv)
            gdot = 3*hypot(U[i], Vv[i])/h[i] + 1e-2                     # depth-averaged shear rate estimate
            nua[i] += min((et + ty/gdot)/rm, P.nu_nn_max)
        end
        if !hasst[i]                                                   # isolated: sheet flow along the terrain
            ax[i] = -g*zbx[i]; ay[i] = -g*zby[i]
        elseif solid(i)
            hx = ex - zbx[i]; hy = ey - zby[i]; hsi = max(hs[i], P.hmin)
            ax[i] = -g*zbx[i] - gam*g*hx - (1 - gam)*g*qx/hsi + nua[i]*lu
            ay[i] = -g*zby[i] - gam*g*hy - (1 - gam)*g*qy/hsi + nua[i]*lv
        else
            ax[i] = -g*ex + nua[i]*lu; ay[i] = -g*ey + nua[i]*lv
        end
    end
    # ---- time step ----
    cmax = vin + sqrt(g*max(P.depth_in, 1.0)); numax = 1e-12
    for i in 1:n
        cmax = max(cmax, hypot(U[i], Vv[i]) + sqrt(g*max(h[i], 0.0))); numax = max(numax, nua[i])
    end
    dt = min(P.cfl*dx/cmax, 0.2*dx^2/numax, dtmax)
    # ---- velocity update: explicit forces, then implicit drag and friction ----
    C = (S, F)
    @threads for i in 1:n
        isS = solid(i); c = isS ? S : F; ii = isS ? i : i - ns
        if c.kind[ii] == 1
            c.u[ii] = vin*I.dirx; c.v[ii] = vin*I.diry; continue
        end
        u = U[i] + dt*ax[i]; v = Vv[i] + dt*ay[i]
        hh = max(h[i], P.hmin); as = clamp(hs[i]/hh, 0.0, 1.0); af = 1 - as
        if isS
            Kd = af*(1 - gam)*g/P.U_T                                  # beta/(alpha_s rho_s)
            u = (u + dt*Kd*uo[i])/(1 + dt*Kd); v = (v + dt*Kd*vo[i])/(1 + dt*Kd)
            if isfinite(P.xi)
                sp = hypot(u, v); fct = 1/(1 + dt*g*sp/(P.xi*hh)); u *= fct; v *= fct
            end
            ct = 1/sqrt(1 + zbx[i]^2 + zby[i]^2); sp = hypot(u, v); red = dt*mub*(1 - gam)*g*ct
            fct = sp > red ? (sp - red)/sp : 0.0; u *= fct; v *= fct
        else
            Kd = as*(1/gam - 1)*g/P.U_T                                # beta/(alpha_f rho_f)
            u = (u + dt*Kd*uo[i])/(1 + dt*Kd); v = (v + dt*Kd*vo[i])/(1 + dt*Kd)
            sp = hypot(u, v); fct = 1/(1 + dt*g*P.n_man^2*sp/hh^(4/3)); u *= fct; v *= fct
            if P.fluid_rheology === :quadratic                         # viscoplastic slurry (O'Brien-Julien)
                Cv = clamp(as, 0.0, P.Cv_max); rm = Cv*P.rho_s + (1 - Cv)*P.rho_f
                ty = P.tauy_a1*exp(P.tauy_b1*Cv); et = P.eta_a2*exp(P.eta_b2*Cv)
                fct = 1/(1 + dt*P.K_lam*et/(8*rm*hh^2)); u *= fct; v *= fct          # viscous (laminar) part, implicit
                sp = hypot(u, v); red = dt*ty/(rm*hh)                                  # yield stress: Coulomb-like stop
                fct = sp > red ? (sp - red)/sp : 0.0; u *= fct; v *= fct
            end
        end
        c.u[ii] = u; c.v[ii] = v; c.h[ii] = h[i]; c.a[ii] = c.V[ii]/max(h[i], 1e-12); c.bnd[ii] = bnd[i]
    end
    # ---- move (+ tangential shifting at the front) ----
    @threads for i in 1:n
        isS = solid(i); c = isS ? S : F; ii = isS ? i : i - ns
        dxp = dt*c.u[ii]; dyp = dt*c.v[ii]
        if P.shiftA > 0 && c.kind[ii] != 1
            sp = hypot(c.u[ii], c.v[ii])
            shx = -P.shiftA*sp*dt*gC[1, i]; shy = -P.shiftA*sp*dt*gC[2, i]
            if bnd[i]; dn = shx*onx[i] + shy*ony[i]; shx -= dn*onx[i]; shy -= dn*ony[i]; end
            mag = hypot(shx, shy); lim = 0.2*dx; mag > lim && (shx *= lim/mag; shy *= lim/mag)
            dxp += shx; dyp += shy
            c.u[ii] += dudx[i]*shx + dudy[i]*shy; c.v[ii] += dvdx[i]*shx + dvdy[i]*shy
        end
        c.x[ii] += dxp; c.y[ii] += dyp
    end
    return dt
end

# ------------------------------ base flow initial condition ---------------------
# Water (fluid phase only) at the Manning normal depth for discharge Q along the river path: for every path vertex
# the cross-section is sampled from the DEM perpendicular to the path, the depth h_n solves
# Q = A R^(2/3) S^(1/2) / n (S = local bed slope over +-300 m, at least 0.3 %), and the velocity Q/A points
# along the path.  Points are placed on a dx lattice wherever the terrain is below the local water level.
function init_base_flow!(F::Cloud, T::Terrain, pathcsv::String, Q::Float64, dx::Float64, n_man::Float64)
    L = readlines(pathcsv)[2:end]; m = length(L)
    px = [parse(Float64, split(l, ",")[1]) for l in L]; py = [parse(Float64, split(l, ",")[2]) for l in L]
    pz = [parse(Float64, split(l, ",")[3]) for l in L]
    s = zeros(m); for k in 2:m; s[k] = s[k-1] + hypot(px[k]-px[k-1], py[k]-py[k-1]); end
    eta = zeros(m); ux = zeros(m); uy = zeros(m); halfw = zeros(m)
    offs = -400.0:2.0:400.0
    @threads for k in 1:m
        ka = findfirst(>=(s[k] - 300), s); kb = findlast(<=(s[k] + 300), s)
        S = max((pz[ka] - pz[kb])/max(s[kb] - s[ka], 1.0), 0.003)
        k1 = max(k-2, 1); k2 = min(k+2, m); tx = px[k2]-px[k1]; ty = py[k2]-py[k1]; tn = hypot(tx, ty); tx /= tn; ty /= tn
        nx_ = -ty; ny_ = tx
        z = [zb(T, px[k] + d*nx_, py[k] + d*ny_) for d in offs]; c = (length(offs) + 1) ÷ 2
        zmin = minimum(z[c-5:c+5])
        function section(h)                     # connected wet section around the path, area and wetted perimeter
            lev = zmin + h; A = 0.0; Pw = 0.0; i = c
            while i >= 1 && z[i] < lev; A += (lev - z[i])*2.0; Pw += 2.0; i -= 1; end
            j = c + 1; while j <= length(z) && z[j] < lev; A += (lev - z[j])*2.0; Pw += 2.0; j += 1; end
            return A, Pw, (j - i)*1.0
        end
        lo = 0.0; hi = 40.0
        for _ in 1:40
            h = 0.5*(lo + hi); A, Pw, _ = section(h)
            Qh = A > 0 ? A*(A/Pw)^(2/3)*sqrt(S)/n_man : 0.0
            Qh < Q ? (lo = h) : (hi = h)
        end
        hn = 0.5*(lo + hi); A, _, w = section(hn)
        eta[k] = zmin + hn; v = Q/max(A, 1e-6); ux[k] = v*tx; uy[k] = v*ty; halfw[k] = 0.5*w
    end
    # lattice points under the water level (nearest path vertex decides)
    seen = Set{Tuple{Int,Int}}(); n0 = length(F.x)
    for k in 1:m
        r = halfw[k] + 2dx
        for i in floor(Int, (px[k] - r)/dx):ceil(Int, (px[k] + r)/dx), j in floor(Int, (py[k] - r)/dx):ceil(Int, (py[k] + r)/dx)
            (i, j) in seen && continue
            x = (i + 0.5)*dx; y = (j + 0.5)*dx
            (T.x0 <= x <= txmax(T) && T.y0 <= y <= tymax(T)) || continue
            kn = k; dmin = Inf
            for kk in max(1, k-20):min(m, k+20)
                d2 = (px[kk]-x)^2 + (py[kk]-y)^2; d2 < dmin && (dmin = d2; kn = kk)
            end
            kn == k || continue                # only the nearest vertex places a point
            push!(seen, (i, j))
            h = eta[k] - zb(T, x, y)
            h > 0.05 && sqrt(dmin) <= halfw[k] + dx && addpt!(F, x, y, ux[k], uy[k], h*dx*dx, dx*dx, 0)
        end
    end
    return length(F.x) - n0
end

# ------------------------------ output ----------------------------------------
function write_vtk_2p(path, S::Cloud, F::Cloud, T::Terrain)
    ns = length(S.x); nf = length(F.x); n = ns + nf
    get(c, f, i) = i <= ns ? getfield(S, f)[i] : getfield(F, f)[i-ns]
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0\nFPM-SWE two-phase\nASCII\nDATASET POLYDATA\nPOINTS $n float")
        for i in 1:n
            x = get(nothing, :x, i); y = get(nothing, :y, i)
            @printf(io, "%.2f %.2f %.2f\n", x, y, zb(T, x, y) + get(nothing, :h, i))
        end
        println(io, "VERTICES $n $(2n)"); for i in 1:n; println(io, "1 ", i-1); end
        println(io, "POINT_DATA $n\nVECTORS velocity float")
        for i in 1:n; @printf(io, "%.3f %.3f 0\n", get(nothing, :u, i), get(nothing, :v, i)); end
        sc(name, f) = (println(io, "SCALARS $name float 1\nLOOKUP_TABLE default"); for i in 1:n; @printf(io, "%.5g\n", f(i)); end)
        sc("depth", i -> get(nothing, :h, i)); sc("speed", i -> hypot(get(nothing, :u, i), get(nothing, :v, i)))
        sc("Froude", i -> hypot(get(nothing, :u, i), get(nothing, :v, i))/sqrt(9.81*max(get(nothing, :h, i), 1e-3)))
        sc("phase_solid", i -> i <= ns ? 1.0 : 0.0); sc("volume", i -> get(nothing, :V, i))
        sc("front", i -> get(nothing, :bnd, i) ? 1.0 : 0.0)
    end
end

# ------------------------------ driver ----------------------------------------
function run_swe2p(P::ParamsSWE2P = ParamsSWE2P(); terrain::Union{Nothing,Terrain} = nothing)
    T = terrain !== nothing ? terrain : read_asc(P.dem)
    PS = swe_params(P)
    I0 = make_inlet(T, Params3(dx = P.dx, inlet = true, inlet_side = P.inlet_side, inlet_u = P.inlet_u, depth_in = P.depth_in))
    zbed = I0.zin - P.depth_in; dx = P.dx
    area_in(z) = sum(max(z - zb(T, edge_point(T, I0.side, u, 0.0)...), 0.0)*0.5dx for u in (I0.ua + 0.25dx):(0.5dx):I0.ub)
    function level_for(Q)
        Q <= 0 && return zbed
        lo = zbed; hi = zbed + 300.0
        for _ in 1:50; m = 0.5*(lo + hi); P.v_in*area_in(m) < Q ? (lo = m) : (hi = m); end
        return 0.5*(lo + hi)
    end
    H = P.hydrograph
    Qof(t) = t <= H[1][1] ? H[1][2] : t >= H[end][1] ? H[end][2] :
             (k = findlast(r -> r[1] <= t, H); a = (t - H[k][1])/(H[k+1][1] - H[k][1]); (1 - a)*H[k][2] + a*H[k+1][2])
    I = Inlet(true, I0.side, I0.dirx, I0.diry, I0.ua, I0.ub, level_for(Qof(0.0)))
    S = Cloud(); F = Cloud()
    function emit!(s, vin)
        for u in (I.ua + 0.5dx):dx:I.ub
            x, y = edge_point(T, I.side, u, s); hh = I.zin - zb(T, x, y)
            hh > 0.05*dx || continue
            addpt!(S, x, y, vin*I.dirx, vin*I.diry, P.alpha_in*hh*dx*dx, dx*dx, 1)
            # fluid points staggered by half a spacing (along the edge and inwards)
            xf, yf = edge_point(T, I.side, u + 0.5dx, s + 0.5dx); hf = I.zin - zb(T, xf, yf)
            hf > 0.05*dx && addpt!(F, xf, yf, vin*I.dirx, vin*I.diry, (1 - P.alpha_in)*hf*dx*dx, dx*dx, 1)
        end
    end
    Lbuf = P.nbuf*dx; slast = 0.5dx
    for k in 0:P.nbuf-1; emit!(slast + k*dx, 0.0); end
    if P.base_Q > 0
        P.base_path == "" && error("base_Q > 0 needs base_path (river path CSV from tools/make_dem_hma.py)")
        nb = init_base_flow!(F, T, P.base_path, P.base_Q, dx, P.n_man)
        @printf("base flow %.0f m3/s: %d water points, %.3e m3 initially in the channel\n", P.base_Q, nb, sum(F.V[F.kind .== 0]))
    end
    isdir(P.outdir) || mkpath(P.outdir)
    write_vtk_terrain(joinpath(P.outdir, "terrain.vtk"), T)
    P.fluid_rheology === :quadratic &&
        @printf("non-Newtonian fluid phase (O'Brien-Julien): at C_v = 0.3 tau_y = %.0f Pa, eta = %.2f Pa s\n",
                P.tauy_a1*exp(P.tauy_b1*0.3), P.eta_a2*exp(P.eta_b2*0.3))
    @printf("FPM-SWE two-phase: terrain %d x %d (h=%.1f m), dx=%.1f m, rho_s=%.0f, delta=%.1f deg, n=%.3f, U_T=%.2f, alpha_in=%.2f, threads %d\n",
            T.nx, T.ny, T.h, dx, P.rho_s, P.delta_deg, P.n_man, P.U_T, P.alpha_in, nthreads())
    @printf("inlet %s, bed %.1f m, peak Q %.0f m3/s -> level %.1f m (depth %.1f m)\n", I.side, zbed,
            maximum(r[2] for r in H), level_for(maximum(r[2] for r in H)), level_for(maximum(r[2] for r in H)) - zbed)
    lg = open(joinpath(P.outdir, "log.csv"), "w")
    println(lg, "t,dt,Ns,Nf,vmax_s,vmax_f,hmax,Vin_s,Vin_f,Vout_s,Vout_f,Vnow_s,Vnow_f,xfront_min_y")
    pr = open(joinpath(P.outdir, "probes.csv"), "w"); println(pr, "t,probe,h,alpha_s,u_s,u_f")
    xs = open(joinpath(P.outdir, "xsec.csv"), "w"); println(xs, "t,section,Q_s,Q_f,u_mean")
    arrival = Dict{String,Float64}(); h0probe = Dict{String,Float64}()
    Vin_s = sum(S.V); Vin_f = sum(F.V); Vout_s = 0.0; Vout_f = 0.0
    X0 = T.x0; X1 = txmax(T); Y0 = T.y0; Y1 = tymax(T)
    t = 0.0; nxt = 0.0; frame = 0; it = 0; t0 = time(); xacc = Dict(s[1] => [0.0, 0.0, 0.0, 0.0] for s in P.xsec); tx = 0.0
    while t < P.T - 1e-9
        if t >= nxt - 1e-9
            write_vtk_2p(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), S, F, T); frame += 1; nxt += P.tout
        end
        I = Inlet(true, I.side, I.dirx, I.diry, I.ua, I.ub, level_for(Qof(t)))
        xo = (copy(S.x), copy(S.y), copy(F.x), copy(F.y))
        dt = step_2p!(S, F, T, I, P, P.v_in; dtmax = nxt - t + 1e-9); t += dt; it += 1
        # cross-section fluxes (volume of points crossing each section, signed)
        for (name, x1, y1, x2, y2) in P.xsec
            acc = xacc[name]
            for (c, xo_, yo_, k) in ((S, xo[1], xo[2], 1), (F, xo[3], xo[4], 2))
                for i in eachindex(xo_)
                    s0 = (x2-x1)*(yo_[i]-y1) - (y2-y1)*(xo_[i]-x1); s1 = (x2-x1)*(c.y[i]-y1) - (y2-y1)*(c.x[i]-x1)
                    if sign(s0) != sign(s1)
                        tt = s0/(s0 - s1); xi_ = xo_[i] + tt*(c.x[i]-xo_[i]); yi_ = yo_[i] + tt*(c.y[i]-yo_[i])
                        lam = ((xi_-x1)*(x2-x1) + (yi_-y1)*(y2-y1))/((x2-x1)^2 + (y2-y1)^2)
                        if 0 <= lam <= 1
                            sg = s1 < s0 ? 1.0 : -1.0; acc[k] += sg*c.V[i]; acc[3] += sg*c.V[i]*hypot(c.u[i], c.v[i]); acc[4] += c.V[i]
                        end
                    end
                end
            end
        end
        tx += dt
        if tx >= 5.0
            for (name, _...) in P.xsec
                acc = xacc[name]; @printf(xs, "%.2f,%s,%.1f,%.1f,%.2f\n", t, name, acc[1]/tx, acc[2]/tx, acc[4] > 0 ? acc[3]/acc[4] : 0.0)
                fill!(acc, 0.0)
            end
            tx = 0.0
        end
        # inflow buffer -> free, new layers, keep free material out of the inflow section
        for c in (S, F), i in eachindex(c.x)
            si = inward_s(T, I.side, c.x[i], c.y[i])
            (c.kind[i] == 1 && si > Lbuf) && (c.kind[i] = 0)
            (c.kind[i] != 1 && si < Lbuf - dx) && (c.kind[i] = 1)
        end
        slast += P.v_in*dt
        while slast >= dx
            slast -= dx; ns0 = length(S.x); nf0 = length(F.x); emit!(slast, P.v_in)
            Vin_s += sum(@view S.V[ns0+1:end]); Vin_f += sum(@view F.V[nf0+1:end])
        end
        # buffer: depth from the inlet level (volume follows the hydrograph)
        for c in (S, F), i in eachindex(c.x)
            c.kind[i] == 1 && (c.h[i] = max(I.zin - zb(T, c.x[i], c.y[i]), P.hmin))
        end
        # outflow
        for (c, k) in ((S, 1), (F, 2))
            m = trues(length(c.x))
            for i in eachindex(c.x)
                c.kind[i] == 1 && continue
                if !(X0 <= c.x[i] <= X1 && Y0 <= c.y[i] <= Y1)
                    m[i] = false; k == 1 ? (Vout_s += c.V[i]) : (Vout_f += c.V[i])
                end
            end
            all(m) || keepc!(c, m)
        end
        if P.vcapfac > 0
            for c in (S, F), i in eachindex(c.x)
                sp = hypot(c.u[i], c.v[i]); cap = P.vcapfac*sqrt(P.v_in^2 + 2*P.g*max(I0.zin + 100.0 - zb(T, c.x[i], c.y[i]), 0.0)) + 1.0
                sp > cap && (c.u[i] *= cap/sp; c.v[i] *= cap/sp)
            end
        end
        if P.manage && it % P.nman == 0
            manage_swe!(S, PS); manage_swe!(F, PS)
        end
        # probes: arrival (first time mixture depth > 0.5 m within 1.5 dx) and time series
        if it % 10 == 0
            for (name, px, py) in P.probes
                hsum = 0.0; hsol = 0.0; us = 0.0; uf = 0.0; ws = 0.0; wf = 0.0
                for (c, isS) in ((S, true), (F, false)), i in eachindex(c.x)
                    d2 = (c.x[i]-px)^2 + (c.y[i]-py)^2; d2 > (P.radf*dx)^2 && continue
                    w = (P.alpha/(π*(P.radf*dx)^2))*exp(-P.alpha*d2/(P.radf*dx)^2)
                    hsum += w*c.V[i]; isS ? (hsol += w*c.V[i]; us += w*c.V[i]*hypot(c.u[i], c.v[i]); ws += w*c.V[i]) :
                                           (uf += w*c.V[i]*hypot(c.u[i], c.v[i]); wf += w*c.V[i])
                end
                @printf(pr, "%.2f,%s,%.3f,%.3f,%.3f,%.3f\n", t, name, hsum, hsum > 0 ? hsol/hsum : 0.0, ws > 0 ? us/ws : 0.0, wf > 0 ? uf/wf : 0.0)
                haskey(h0probe, name) || (h0probe[name] = hsum)            # depth of the base flow at the probe
                (hsum > h0probe[name] + 2.0 && !haskey(arrival, name)) &&       # arrival = rise by 2 m
                    (arrival[name] = t; @printf("  >> flood arrives at probe %s at t = %.1f s\n", name, t))
            end
            vs = isempty(S.u) ? 0.0 : maximum(hypot.(S.u, S.v)); vf = isempty(F.u) ? 0.0 : maximum(hypot.(F.u, F.v))
            ymin = min(minimum(S.y; init = Inf), minimum(F.y; init = Inf))
            @printf(lg, "%.3f,%.3e,%d,%d,%.2f,%.2f,%.2f,%.5e,%.5e,%.5e,%.5e,%.5e,%.5e,%.1f\n", t, dt, length(S.x), length(F.x), vs, vf,
                    max(maximum(S.h; init = 0.0), maximum(F.h; init = 0.0)), Vin_s, Vin_f, Vout_s, Vout_f, sum(S.V), sum(F.V), ymin)
            flush(lg); flush(pr); flush(xs)
            if it % 200 == 0
                @printf("it=%6d t=%7.1f dt=%.2e Ns=%6d Nf=%6d vmax s/f %5.1f/%5.1f  V_s err %.1e V_f err %.1e  front y=%.0f  %.0fs\n",
                        it, t, dt, length(S.x), length(F.x), vs, vf, (Vin_s - Vout_s - sum(S.V))/Vin_s, (Vin_f - Vout_f - sum(F.V))/Vin_f,
                        ymin, time() - t0); flush(stdout)
            end
            (!isfinite(vs) || !isfinite(vf)) && (@warn "blow-up at t=$t"; break)
        end
    end
    write_vtk_2p(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), S, F, T)
    close(lg); close(pr); close(xs)
    open(joinpath(P.outdir, "arrival.csv"), "w") do io
        println(io, "probe,arrival_s"); for (k, v) in arrival; println(io, k, ",", v); end
    end
    return S, F, T
end

# ------------------------------ tests -----------------------------------------
# (1) two-phase lake at rest in a bowl (solid at the bottom of a fluid layer): stays at rest
# (2) two-phase dam break on a gentle slope: solids stop (Coulomb), water runs out; masses exact
function test_swe2p()
    P = ParamsSWE2P(dx = 1.0, delta_deg = 20.0, T = 5.0, vcapfac = 0.0, manage = false)
    hg = 0.5; xs = -30.0:hg:30.0; n = length(xs)
    Tb = Terrain(xs[1], xs[1], hg, n, n, [0.01*(xs[i]^2 + xs[j]^2) for i in 1:n, j in 1:n], 0.0, 0.0)
    S = Cloud(); F = Cloud(); I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf)
    for x in -20:1.0:20, y in -20:1.0:20
        h = 2.0 - zb(Tb, Float64(x), Float64(y)); h > 1e-3 || continue
        addpt!(S, x, y, 0.0, 0.0, 0.3*h, 1.0, 0); addpt!(F, x + 0.5, y + 0.5, 0.0, 0.0, 0.7*(2.0 - zb(Tb, x + 0.5, y + 0.5)), 1.0, 0)
    end
    t = 0.0; while t < 5.0; t += step_2p!(S, F, Tb, I, P, 0.0); end
    @printf("2-phase lake at rest: t=%.1f s, max|u_s|=%.2e, max|u_f|=%.2e m/s\n", t, maximum(hypot.(S.u, S.v)), maximum(hypot.(F.u, F.v)))
    # dam break on a 2 % slope, channel 20 m wide
    xs = -10.0:0.5:300.0; ys = -10.0:0.5:30.0
    Td = Terrain(xs[1], ys[1], 0.5, length(xs), length(ys), [(0.0 <= ys[j] <= 20.0 ? -0.02*xs[i] : 30.0) for i in eachindex(xs), j in eachindex(ys)], 0.0, 0.0)
    S = Cloud(); F = Cloud(); h0 = 5.0
    for x in 0.5:1.0:29.5, y in 0.5:1.0:19.5
        addpt!(S, x, y, 0.0, 0.0, 0.4*h0, 1.0, 0); addpt!(F, x + 0.5, y + 0.5, 0.0, 0.0, 0.6*h0, 1.0, 0)
    end
    Vs0 = sum(S.V); Vf0 = sum(F.V); P = ParamsSWE2P(dx = 1.0, delta_deg = 15.0, vcapfac = 0.0, depth_in = 0.0)
    t = 0.0; while t < 20.0; t += step_2p!(S, F, Td, I, P, 0.0); end
    @printf("2-phase dam break, 2 %% slope, t=%.0f s: solid front x=%.1f m (max |u_s| %.2f m/s), fluid front x=%.1f m (max |u_f| %.2f m/s); volume errors %.1e / %.1e\n",
            t, maximum(S.x), maximum(hypot.(S.u, S.v)), maximum(F.x), maximum(hypot.(F.u, F.v)), sum(S.V)/Vs0 - 1, sum(F.V)/Vf0 - 1)
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_swe2p()
end
