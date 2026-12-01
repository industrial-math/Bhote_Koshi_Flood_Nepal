# =============================================================================
#  fpm3d_flood.jl  --  3D Finite Pointset Method (FPM / generalized finite differences,
#  Tiwari & Kuhnert style) for incompressible free-surface flood / debris flow over terrain.
#
#  3D extension of fpm_debris.jl (2D).  Target application:
#     R. Löhner, H. Antil, "Three-Dimensional Simulation of Flood Propagation at Syabrubesi,
#     Nepal", arXiv:2609.38351 (2026).
#  Paper set-up reproduced here (meshfree instead of FEFLO tetrahedra + VOF):
#     2 km x 2 km window around the Bhote Koshi / Langtang Khola junction, pre-event terrain on
#     an 8 m grid (fixed, no bathymetry), rho = 1000 kg/m^3, incompressible Navier-Stokes,
#     imposed inflow v_in = 10 m/s with water depth ~40 m through the NORTHERN boundary,
#     outflow through the WESTERN boundary (here: all lateral boundaries are open), 180 s.
#     The initial (pre-flood) river flow is neglected, so the domain starts dry.
#
#  Method per time step (Chorin projection, all operators from weighted least squares):
#    1. neighbours within radf*dx (fluid + active terrain points); weights exp(-alpha r^2/h^2);
#       LSQ with the 9 monomials x,y,z,x^2/2,y^2/2,z^2/2,xy,xz,yz -> grad and Laplacian stencils
#    2. strain rate -> viscosity: :smagorinsky (water + LES eddy viscosity, default),
#       :newtonian, or :herschel_bulkley (Papanastasiou, as in fpm_debris.jl);  explicit viscous force
#    3. predictor v* = v + dt (g + f_visc/rho)
#    4. FREE SURFACE: Dirichlet p = 0 (asymmetry indicator + empty-cone test + thin films).
#       TERRAIN: 3 layers of wall points generated from the DEM (cliff faces filled);
#       wall pressure extrapolated from the fluid with dp/dn = rho v*_n/dt and the hydrostatic
#       tangential gradient, eliminated from the system (same as the 2D code).
#       INFLOW: buffer layers with prescribed velocity and hydrostatic pressure.
#       OUTFLOW: points near any lateral boundary get hydrostatic Dirichlet pressure; points that
#       leave the DEM window are deleted.
#    5. Poisson  L p = rho/dt div(v*)  (BiCGSTAB + Jacobi, warm start; sparse direct fallback),
#       corrector v = v* - dt/rho grad p
#    6. move points, particle shifting (tangential at the free surface), terrain safeguard,
#       cloud management (fill gaps / merge close points)
#
#  Run:   julia -t auto -O3 fpm3d_flood.jl                       (synthetic confluence terrain)
#         julia -t auto -e 'include("fpm3d_flood.jl"); test_hydrostatic3d();
#                          run_flood(Params3(dem="syabrubesi.asc", dx=5.0))'
#  Output: out_flood/frame_XXXX.vtk (ParaView: points with velocity, p, depth, Froude, fs),
#          out_flood/terrain.vtk, out_flood/log.csv
# =============================================================================
using LinearAlgebra, SparseArrays, Printf
using Base.Threads

Base.@kwdef struct Params3
    dx::Float64       = 8.0      # point spacing [m]   (paper: ~1.25 m near the bed; 4-8 m is workstation size)
    rho::Float64      = 1000.0
    g::Float64        = 9.81
    radf::Float64     = 2.3      # support radius = radf*dx  (~50 neighbours in 3D)
    alpha::Float64    = 6.25
    Kmax::Int         = 110
    nmin::Int         = 12       # fewer neighbours -> no stencil (point treated as free surface)
    # free surface
    indfs::Float64    = 0.20     # asymmetry indicator above this ...
    conedeg::Float64  = 45.0     # ... and no neighbour inside the cone of this half-angle around the outward normal
    thinfs::Int       = 10       # fewer interior fluid neighbours -> free surface (thin films, spray)
    nlay::Int         = 3        # wall layers
    # rheology
    rheology::Symbol  = :smagorinsky   # :smagorinsky | :newtonian | :herschel_bulkley
    nu::Float64       = 1e-3     # molecular / base kinematic viscosity [m^2/s]
    Cs::Float64       = 0.15     # Smagorinsky constant, nu_t = (Cs dx)^2 |S|
    tauy::Float64     = 2500.0   # Herschel-Bulkley (only for :herschel_bulkley)
    K::Float64        = 100.0
    n::Float64        = 1.0
    etamax::Float64   = 5.0e4    # viscosity cap [Pa s]
    wall_slip::Bool   = true     # free slip at the terrain (coarse resolution); false = no slip
    cf::Float64       = 0.0      # optional quadratic bed friction a = -cf |v| v / dx on points within 1.5 dx of the bed
    # numerics
    cfl::Float64      = 0.25
    dtvisc::Float64   = 0.15
    shiftA::Float64   = 3.0
    dcorr::Float64    = 0.05     # density-error (compression) correction in the Poisson source, 0 = off
    ridge::Float64    = 0.02     # relative Tikhonov term on the quadratic LSQ coefficients
    vcapfac::Float64  = 1.5      # |v| <= vcapfac*sqrt(v_in^2 + 2g(z_in - z)) + 1   (0 = off)
    solver::Symbol    = :bicgstab   # :bicgstab | :direct
    tol::Float64      = 1e-8
    maxit::Int        = 2000
    # cloud management
    manage::Bool      = false    # cloud management (merge/fill); off by default: merging loses volume in thin coarse flows
    nman::Int         = 5
    rm_fac::Float64   = 0.4      # merge two points closer than rm_fac*dx
    add::Bool         = false    # gap filling; OFF by default: at coarse dx (thin, mostly free-surface flow) it can create volume
    add_lo::Float64   = 1.8      # > sqrt(3): cube centres of a cubic lattice are NOT gaps
    add_hi::Float64   = 2.3
    add_clear::Float64 = 0.9     # > 0.866 (half the cube diagonal)
    add_nmin::Int     = 10
    add_asym::Float64 = 0.40
    add_dens::Float64 = 1.0      # ... and kernel number density at the new point below this (lattice = 1)
    add_wall::Float64 = 0.6
    maxpts::Int       = 2_000_000
    # terrain
    dem::String       = ""       # ESRI ASCII grid (.asc, metric projection e.g. UTM 45N); "" -> synthetic confluence
    dem_window::NTuple{4,Float64} = (NaN, NaN, NaN, NaN)   # optional crop (xmin, ymin, xmax, ymax) in DEM coordinates
    zcut_margin::Float64 = 40.0  # no terrain points higher than z_in + zcut_margin (water can't get there)
    # inflow
    inlet::Bool       = true
    inlet_side::Symbol = :north  # :north | :south | :east | :west
    inlet_u::NTuple{2,Float64} = (-Inf, Inf)   # window along the inlet edge (local coordinate, x for N/S, y for E/W)
    v_in::Float64     = 10.0
    hydrograph::Vector{NTuple{2,Float64}} = NTuple{2,Float64}[]   # optional inflow Q(t) [(t, Q m3/s)...]: inlet level
                                 # adjusted each step so that v_in * A(level) = Q(t)  (e.g. from the FPM-SWE run upstream)
    depth_in::Float64 = 40.0     # water level at the inlet = lowest terrain on the inlet edge + depth_in
    t_ramp::Float64   = 2.0      # linear ramp of v_in [s]  (0 = impulsive)
    nbuf::Int         = 3        # inflow buffer layers
    open_bc::Bool     = true
    obuf::Float64     = 2.0      # outflow Dirichlet band width [dx]
    # run control
    T::Float64        = 180.0
    tout::Float64     = 5.0
    outdir::String    = "out_flood"
    spray_cut::Float64 = 150.0   # points more than this height above the terrain are spray and removed [m] (0 = off)
    csv::Bool         = false    # also write CSV frames
end

# ============================== terrain ======================================
struct Terrain
    x0::Float64; y0::Float64; h::Float64
    nx::Int; ny::Int
    z::Matrix{Float64}            # z[i,j] at (x0+(i-1)h, y0+(j-1)h)
    gx0::Float64; gy0::Float64    # DEM (projected) coordinates of local (0,0)
end
txmax(T::Terrain) = T.x0 + (T.nx-1)*T.h
tymax(T::Terrain) = T.y0 + (T.ny-1)*T.h

@inline function zb_grad(T::Terrain, x::Float64, y::Float64)
    fx = (x - T.x0)/T.h; fy = (y - T.y0)/T.h
    i = clamp(floor(Int, fx), 0, T.nx-2); j = clamp(floor(Int, fy), 0, T.ny-2)
    a = clamp(fx - i, 0.0, 1.0); b = clamp(fy - j, 0.0, 1.0)
    @inbounds begin
        z00 = T.z[i+1, j+1]; z10 = T.z[i+2, j+1]; z01 = T.z[i+1, j+2]; z11 = T.z[i+2, j+2]
    end
    z  = (1-a)*(1-b)*z00 + a*(1-b)*z10 + (1-a)*b*z01 + a*b*z11
    zx = ((1-b)*(z10-z00) + b*(z11-z01))/T.h
    zy = ((1-a)*(z01-z00) + a*(z11-z10))/T.h
    return z, zx, zy
end
@inline zb(T::Terrain, x, y) = zb_grad(T, x, y)[1]
@inline function tnormal(zx, zy)
    s = 1/sqrt(1 + zx*zx + zy*zy)
    return -zx*s, -zy*s, s
end

# ESRI ASCII grid reader (QGIS/GDAL: gdal_translate -of AAIGrid dem.tif dem.asc)
function read_asc(path::String; window = (NaN, NaN, NaN, NaN))
    lines = readlines(path); k = 1; hdr = Dict{String,Float64}()
    while k <= length(lines) && occursin(r"^\s*[A-Za-z]", lines[k])
        t = split(lines[k]); hdr[lowercase(t[1])] = parse(Float64, t[2]); k += 1
    end
    nc = round(Int, hdr["ncols"]); nr = round(Int, hdr["nrows"]); cs = hdr["cellsize"]
    xc = haskey(hdr, "xllcenter") ? hdr["xllcenter"] : hdr["xllcorner"] + cs/2
    yc = haskey(hdr, "yllcenter") ? hdr["yllcenter"] : hdr["yllcorner"] + cs/2
    nod = get(hdr, "nodata_value", -9999.0)
    vals = Float64[]; sizehint!(vals, nc*nr)
    for l in k:length(lines), t in split(lines[l]); push!(vals, parse(Float64, t)); end
    length(vals) == nc*nr || error("read_asc: expected $(nc*nr) values, got $(length(vals))")
    Z = Matrix{Float64}(undef, nc, nr)
    for r in 1:nr, c in 1:nc
        v = vals[(r-1)*nc + c]
        Z[c, nr-r+1] = v == nod ? NaN : v            # first row of the file is the northern one
    end
    zfin = maximum(filter(isfinite, Z)); replace!(v -> isfinite(v) ? v : zfin, Z)
    i0, i1, j0, j1 = 1, nc, 1, nr
    if all(isfinite, window)
        i0 = max(1, floor(Int, (window[1]-xc)/cs) + 1); i1 = min(nc, ceil(Int, (window[3]-xc)/cs) + 1)
        j0 = max(1, floor(Int, (window[2]-yc)/cs) + 1); j1 = min(nr, ceil(Int, (window[4]-yc)/cs) + 1)
    end
    Zc = Z[i0:i1, j0:j1]
    return Terrain(0.0, 0.0, cs, size(Zc, 1), size(Zc, 2), Zc, xc + (i0-1)*cs, yc + (j0-1)*cs)
end

# distance to a polyline and arclength (from the first point) of the projection
function poly_dist(pl, x, y)
    best = Inf; sbest = 0.0; s0 = 0.0
    for k in 1:length(pl)-1
        ax, ay = pl[k]; bx, by = pl[k+1]
        tx = bx-ax; ty = by-ay; L = hypot(tx, ty)
        u = clamp(((x-ax)*tx + (y-ay)*ty)/(L*L), 0.0, 1.0)
        d = hypot(x - ax - u*tx, y - ay - u*ty)
        if d < best; best = d; sbest = s0 + u*L; end
        s0 += L
    end
    return best, sbest, s0
end

# Synthetic stand-in for Syabrubesi (no DEM given): steep main valley from the north (Bhote Koshi)
# bending west after the junction, tributary from the east (Langtang Khola).  Same 2 km window.
function synthetic_confluence(; h = 8.0, L = 2000.0, zout = 1440.0, S_main = 0.035, S_trib = 0.05,
                                halfbed = 20.0, bank = 1.3, Hbank = 150.0, terrace = 0.25)
    main = [(1150.0, L), (1100.0, 1500.0), (1000.0, 1100.0), (850.0, 950.0), (500.0, 880.0), (0.0, 850.0)]
    trib = [(L, 1250.0), (1500.0, 1180.0), (1000.0, 1100.0)]
    _, sj, Lm = poly_dist(main, 1000.0, 1100.0)
    zj = zout + S_main*(Lm - sj)
    section(d) = d <= halfbed ? 0.0 :
                 (d - halfbed)*bank <= Hbank ? (d - halfbed)*bank : Hbank + (d - halfbed - Hbank/bank)*terrace
    n = round(Int, L/h) + 1
    Z = zeros(n, n)
    for i in 1:n, j in 1:n
        x = (i-1)*h; y = (j-1)*h
        d1, s1, _  = poly_dist(main, x, y); z1 = zout + S_main*(Lm - s1) + section(d1)
        d2, s2, Lt = poly_dist(trib, x, y); z2 = zj + S_trib*(Lt - s2) + section(d2)
        Z[i, j] = min(z1, z2)
    end
    return Terrain(0.0, 0.0, h, n, n, Z, 0.0, 0.0)
end

# ============================== terrain points ===============================
struct Walls3
    x::Vector{Float64}; y::Vector{Float64}; z::Vector{Float64}
    nx::Vector{Float64}; ny::Vector{Float64}; nz::Vector{Float64}   # inward (into the fluid) normal
    cs::Float64; cx0::Float64; cy0::Float64; ncx::Int; ncy::Int
    cstart::Vector{Int}                                             # CSR over 2D columns of size cs
end

function build_walls3(T::Terrain, dx::Float64, nlay::Int, zcut::Float64, cs::Float64)
    X = Float64[]; Y = Float64[]; Z = Float64[]; NX = Float64[]; NY = Float64[]; NZ = Float64[]
    function addpt(x, y, z, zx, zy)
        nx, ny, nz = tnormal(zx, zy)
        for l in 0:nlay-1
            push!(X, x - l*dx*nx); push!(Y, y - l*dx*ny); push!(Z, z - l*dx*nz)
            push!(NX, nx); push!(NY, ny); push!(NZ, nz)
        end
    end
    i0 = ceil(Int, T.x0/dx - 1e-9); i1 = floor(Int, txmax(T)/dx + 1e-9)
    j0 = ceil(Int, T.y0/dx - 1e-9); j1 = floor(Int, tymax(T)/dx + 1e-9)
    for i in i0:i1, j in j0:j1
        x = i*dx; y = j*dx
        zs, zx, zy = zb_grad(T, x, y)
        zs <= zcut && addpt(x, y, zs, zx, zy)
        # cliff faces: put points ON the surface between this column and a much lower neighbour
        for (di, dj) in ((1, 0), (-1, 0), (0, 1), (0, -1))
            (i+di < i0 || i+di > i1 || j+dj < j0 || j+dj > j1) && continue
            zn = zb(T, x + di*dx, y + dj*dx)
            zs - zn > 1.2*dx || continue
            k = 1
            while zs - k*dx > zn + 0.5*dx
                tg = zs - k*dx; a = 0.0; b = 1.0
                for _ in 1:30
                    m = 0.5*(a + b)
                    zb(T, x + m*di*dx, y + m*dj*dx) > tg ? (a = m) : (b = m)
                end
                xf = x + 0.5*(a+b)*di*dx; yf = y + 0.5*(a+b)*dj*dx
                _, fx, fy = zb_grad(T, xf, yf)
                tg <= zcut && addpt(xf, yf, tg, fx, fy)
                k += 1
            end
        end
    end
    # remove duplicates closer than 0.3 dx (keep the first = surface points before ghosts of others)
    c3 = 0.3*dx; r2 = c3*c3
    cells = Dict{NTuple{3,Int},Vector{Int}}(); keep = Int[]
    for i in eachindex(X)
        cx = floor(Int, X[i]/c3); cy = floor(Int, Y[i]/c3); cz = floor(Int, Z[i]/c3); dup = false
        for ix in cx-1:cx+1, iy in cy-1:cy+1, iz in cz-1:cz+1
            lst = get(cells, (ix, iy, iz), nothing); lst === nothing && continue
            for j in lst
                if (X[i]-X[j])^2 + (Y[i]-Y[j])^2 + (Z[i]-Z[j])^2 < r2; dup = true; break; end
            end
            dup && break
        end
        dup || (push!(keep, i); push!(get!(cells, (cx, cy, cz), Int[]), i))
    end
    # sort into 2D columns
    cx0 = T.x0 - cs; cy0 = T.y0 - cs
    ncx = floor(Int, (txmax(T) - cx0)/cs) + 3; ncy = floor(Int, (tymax(T) - cy0)/cs) + 3
    col = [clamp(floor(Int, (X[i]-cx0)/cs) + 1, 1, ncx) + (clamp(floor(Int, (Y[i]-cy0)/cs) + 1, 1, ncy) - 1)*ncx for i in keep]
    perm = sortperm(col); kp = keep[perm]; cl = col[perm]
    # points of column c: cs2[c] .. cs2[c+1]-1
    cs2 = zeros(Int, ncx*ncy + 1); cs2[1] = 1
    cnt = zeros(Int, ncx*ncy); for c in cl; cnt[c] += 1; end
    for c in 1:ncx*ncy; cs2[c+1] = cs2[c] + cnt[c]; end
    return Walls3(X[kp], Y[kp], Z[kp], NX[kp], NY[kp], NZ[kp], cs, cx0, cy0, ncx, ncy, cs2)
end

# ============================== fluid container ===============================
mutable struct Fluid3
    x::Vector{Float64}; y::Vector{Float64}; z::Vector{Float64}
    vx::Vector{Float64}; vy::Vector{Float64}; vz::Vector{Float64}
    p::Vector{Float64}; eta::Vector{Float64}; gam::Vector{Float64}
    fs::Vector{Bool}
    kind::Vector{Int8}            # 0 free, 1 inflow buffer, 2 outflow band (set every step)
end
Fluid3() = Fluid3(Float64[], Float64[], Float64[], Float64[], Float64[], Float64[],
                  Float64[], Float64[], Float64[], Bool[], Int8[])
function addpoint!(F::Fluid3, x, y, z, vx, vy, vz, kind, eta0)
    push!(F.x, x); push!(F.y, y); push!(F.z, z); push!(F.vx, vx); push!(F.vy, vy); push!(F.vz, vz)
    push!(F.p, 0.0); push!(F.eta, eta0); push!(F.gam, 0.0); push!(F.fs, false); push!(F.kind, Int8(kind))
end
function keep!(F::Fluid3, m)
    for f in (:x, :y, :z, :vx, :vy, :vz, :p, :eta, :gam, :fs, :kind)
        setfield!(F, f, getfield(F, f)[m])
    end
end

# ============================== helpers =======================================
function lattice_C0(radf, al)
    C0 = 0.0; nl = floor(Int, radf) + 1
    for a in -nl:nl, b in -nl:nl, c in -nl:nl
        (a == 0 && b == 0 && c == 0) && continue
        d2 = (a*a + b*b + c*c)/radf^2; d2 < 1 && (C0 += exp(-al*d2))
    end
    return C0
end
tchunks(n) = (nt = nthreads(); [(1 + div((k-1)*n, nt)):div(k*n, nt) for k in 1:nt])

struct Grid3
    x0::Float64; y0::Float64; z0::Float64; cs::Float64
    nx::Int; ny::Int; nz::Int
    head::Vector{Int32}; nxt::Vector{Int32}
end
function build_grid3(px, py, pz, cs)
    N = length(px)
    x0 = minimum(px) - 1.5cs; y0 = minimum(py) - 1.5cs; z0 = minimum(pz) - 1.5cs
    nx = floor(Int, (maximum(px)-x0)/cs) + 4; ny = floor(Int, (maximum(py)-y0)/cs) + 4
    nz = floor(Int, (maximum(pz)-z0)/cs) + 4
    head = zeros(Int32, nx*ny*nz); nxt = zeros(Int32, N)
    for i in 1:N
        c = cell3(px[i], py[i], pz[i], x0, y0, z0, cs, nx, ny)
        nxt[i] = head[c]; head[c] = i
    end
    return Grid3(x0, y0, z0, cs, nx, ny, nz, head, nxt)
end
@inline cell3(x, y, z, x0, y0, z0, cs, nx, ny) =
    (floor(Int, (x-x0)/cs) + 1) + (floor(Int, (y-y0)/cs))*nx + (floor(Int, (z-z0)/cs))*nx*ny
@inline function cellidx(G::Grid3, x, y, z)
    return floor(Int, (x-G.x0)/G.cs) + 1, floor(Int, (y-G.y0)/G.cs) + 1, floor(Int, (z-G.z0)/G.cs) + 1
end

# CSR sparse matrix (rows) -- used for E (wall <- fluid) and for the Poisson matrix
struct CSR
    n::Int; m::Int
    rp::Vector{Int}; ci::Vector{Int32}; va::Vector{Float64}
end
function csr_from_rows(cols::Vector{Vector{Int32}}, vals::Vector{Vector{Float64}}, m::Int)
    n = length(cols); rp = ones(Int, n+1)
    for i in 1:n; rp[i+1] = rp[i] + length(cols[i]); end
    ci = Vector{Int32}(undef, rp[end]-1); va = Vector{Float64}(undef, rp[end]-1)
    @threads for i in 1:n
        o = rp[i] - 1
        for k in eachindex(cols[i]); ci[o+k] = cols[i][k]; va[o+k] = vals[i][k]; end
    end
    return CSR(n, m, rp, ci, va)
end
function mul!(y::Vector{Float64}, A::CSR, x::Vector{Float64})
    @threads for i in 1:A.n
        s = 0.0
        @inbounds for k in A.rp[i]:A.rp[i+1]-1; s += A.va[k]*x[A.ci[k]]; end
        y[i] = s
    end
    return y
end
Base.:*(A::CSR, x::Vector{Float64}) = mul!(zeros(A.n), A, x)
function to_sparse(A::CSR)
    I = Vector{Int}(undef, length(A.ci))
    for i in 1:A.n, k in A.rp[i]:A.rp[i+1]-1; I[k] = i; end
    return sparse(I, Int.(A.ci), A.va, A.n, A.m)
end

# right-preconditioned BiCGSTAB with Jacobi; x is the initial guess on input
function bicgstab!(x, A::CSR, b, dinv; tol = 1e-8, maxit = 2000)
    n = length(b); bn = norm(b)
    bn == 0 && (fill!(x, 0.0); return 0)
    r = b .- A*x; rh = copy(r); p = zeros(n); v = zeros(n); s = zeros(n); t = zeros(n)
    y = zeros(n); zz = zeros(n)
    rho0 = 1.0; al = 1.0; om = 1.0
    norm(r) < tol*bn && return 0
    for it in 1:maxit
        rho1 = dot(rh, r)
        abs(rho1) < 1e-300 && return -it
        if it == 1
            p .= r
        else
            be = (rho1/rho0)*(al/om); p .= r .+ be .* (p .- om .* v)
        end
        y .= dinv .* p; mul!(v, A, y)
        al = rho1/dot(rh, v)
        s .= r .- al .* v
        if norm(s) < tol*bn
            x .+= al .* y; return it
        end
        zz .= dinv .* s; mul!(t, A, zz)
        om = dot(t, s)/dot(t, t)
        x .+= al .* y .+ om .* zz
        r .= s .- om .* t
        norm(r) < tol*bn && return it
        rho0 = rho1
    end
    return -maxit
end

# ============================== boundaries ====================================
struct Inlet
    on::Bool; side::Symbol
    dirx::Float64; diry::Float64     # inward horizontal direction
    ua::Float64; ub::Float64          # window along the edge
    zin::Float64                      # water level at the inlet
end
function edge_point(T::Terrain, side::Symbol, u, s)
    side === :north && return u, tymax(T) - s
    side === :south && return u, T.y0 + s
    side === :east  && return txmax(T) - s, u
    return T.x0 + s, u
end
function inward_s(T::Terrain, side::Symbol, x, y)
    side === :north && return tymax(T) - y
    side === :south && return y - T.y0
    side === :east  && return txmax(T) - x
    return x - T.x0
end
function make_inlet(T::Terrain, P::Params3)
    P.inlet || return Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf)
    s = P.inlet_side
    dirx, diry = s === :north ? (0.0, -1.0) : s === :south ? (0.0, 1.0) : s === :east ? (-1.0, 0.0) : (1.0, 0.0)
    umin, umax = s in (:north, :south) ? (T.x0, txmax(T)) : (T.y0, tymax(T))
    ua = max(umin, P.inlet_u[1]); ub = min(umax, P.inlet_u[2])
    zmin = Inf
    for u in ua:P.dx/4:ub
        x, y = edge_point(T, s, u, 0.0); zmin = min(zmin, zb(T, x, y))
    end
    return Inlet(true, s, dirx, diry, ua, ub, zmin + P.depth_in)
end
function emit_layer!(F::Fluid3, T::Terrain, I::Inlet, s, vin, P::Params3)
    dx = P.dx; n = 0
    for u in (I.ua + 0.5*dx):dx:I.ub
        x, y = edge_point(T, I.side, u, s); zs = zb(T, x, y)
        z = I.zin - 0.5*dx
        while z > zs + 0.5*dx
            addpoint!(F, x, y, z, vin*I.dirx, vin*I.diry, 0.0, 1, P.rho*P.nu); z -= dx; n += 1
        end
    end
    return n
end

# column tops of the fluid on a 2D grid (for hydrostatic outflow pressure, depth, Froude number)
struct ColTop
    x0::Float64; y0::Float64; cs::Float64; nx::Int; ny::Int; ztop::Vector{Float64}
end
function column_tops(F::Fluid3, T::Terrain, cs)
    x0 = T.x0 - cs; y0 = T.y0 - cs
    nx = floor(Int, (txmax(T)-x0)/cs) + 3; ny = floor(Int, (tymax(T)-y0)/cs) + 3
    zt = fill(-Inf, nx*ny)
    for i in eachindex(F.x)
        cx = clamp(floor(Int, (F.x[i]-x0)/cs) + 1, 1, nx); cy = clamp(floor(Int, (F.y[i]-y0)/cs) + 1, 1, ny)
        c = cx + (cy-1)*nx; zt[c] = max(zt[c], F.z[i])
    end
    zs = copy(zt)                                # 3x3 max filter
    for cy in 2:ny-1, cx in 2:nx-1
        m = -Inf
        for jy in cy-1:cy+1, jx in cx-1:cx+1; m = max(m, zt[jx + (jy-1)*nx]); end
        zs[cx + (cy-1)*nx] = m
    end
    return ColTop(x0, y0, cs, nx, ny, zs)
end
@inline function ztop_at(C::ColTop, x, y)
    cx = clamp(floor(Int, (x-C.x0)/C.cs) + 1, 1, C.nx); cy = clamp(floor(Int, (y-C.y0)/C.cs) + 1, 1, C.ny)
    return C.ztop[cx + (cy-1)*C.nx]
end

# terrain points within reach of the fluid
function active_walls(W::Walls3, F::Fluid3, rad)
    nc = W.ncx*W.ncy; zlo = fill(Inf, nc); zhi = fill(-Inf, nc)
    for i in eachindex(F.x)
        cx = clamp(floor(Int, (F.x[i]-W.cx0)/W.cs) + 1, 2, W.ncx-1)
        cy = clamp(floor(Int, (F.y[i]-W.cy0)/W.cs) + 1, 2, W.ncy-1)
        for jy in cy-1:cy+1, jx in cx-1:cx+1
            c = jx + (jy-1)*W.ncx
            zlo[c] = min(zlo[c], F.z[i]); zhi[c] = max(zhi[c], F.z[i])
        end
    end
    act = Int[]
    for c in 1:nc
        zhi[c] == -Inf && continue
        for k in W.cstart[c]:W.cstart[c+1]-1
            (W.z[k] >= zlo[c] - rad && W.z[k] <= zhi[c] + rad) && push!(act, k)
        end
    end
    return act
end

# ============================== one time step =================================
mutable struct StepInfo
    dt::Float64; iters::Int; nfs::Int; nact::Int
end

function step3!(F::Fluid3, W::Walls3, T::Terrain, I::Inlet, P::Params3, vin::Float64; dtmax = Inf)
    nf = length(F.x); dx = P.dx; rho = P.rho; rad = P.radf*dx; rad2 = rad*rad; al = P.alpha
    Kmax = P.Kmax; g = P.g
    act = active_walls(W, F, rad); nw = length(act)
    px = vcat(F.x, W.x[act]); py = vcat(F.y, W.y[act]); pz = vcat(F.z, W.z[act])
    wnx = W.nx[act]; wny = W.ny[act]; wnz = W.nz[act]
    G = build_grid3(px, py, pz, rad)
    buf = F.kind .== 1

    # ---- neighbour lists of the fluid points ---------------------------------
    nb = zeros(Int32, Kmax, nf); nn = zeros(Int, nf)
    @threads for i in 1:nf
        cx, cy, cz = cellidx(G, px[i], py[i], pz[i]); k = 0
        for jz in cz-1:cz+1, jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx + (jz-1)*G.nx*G.ny]
            while j != 0
                if j != i
                    d2 = (px[j]-px[i])^2 + (py[j]-py[i])^2 + (pz[j]-pz[i])^2
                    if d2 < rad2 && k < Kmax
                        k += 1; nb[k, i] = j
                    end
                end
                j = G.nxt[j]
            end
        end
        nn[i] = k
    end

    # ---- LSQ stencils (9 monomials) --------------------------------------------
    gx = zeros(Kmax, nf); gy = zeros(Kmax, nf); gz = zeros(Kmax, nf); lp = zeros(Kmax, nf)
    # first-order (linear LSQ) gradient: exact for linear fields on one-sided stencils,
    # used for the pressure gradient at free-surface points (keeps a resting surface at rest)
    hx = zeros(Kmax, nf); hy = zeros(Kmax, nf); hz = zeros(Kmax, nf)
    bad = zeros(Bool, nf)
    @threads for i in 1:nf
        nk = nn[i]
        if nk < P.nmin
            bad[i] = true; continue
        end
        A = zeros(9, 9); m = zeros(9)
        for k in 1:nk
            j = nb[k, i]
            sx = (px[j]-px[i])/rad; sy = (py[j]-py[i])/rad; sz = (pz[j]-pz[i])/rad
            w = exp(-al*(sx*sx + sy*sy + sz*sz))
            m[1] = sx; m[2] = sy; m[3] = sz; m[4] = 0.5*sx*sx; m[5] = 0.5*sy*sy; m[6] = 0.5*sz*sz
            m[7] = sx*sy; m[8] = sx*sz; m[9] = sy*sz
            for b in 1:9, a in 1:9; A[a, b] += w*m[a]*m[b]; end
        end
        B = zeros(3, 3)
        for k in 1:nk
            j = nb[k, i]
            d1 = px[j]-px[i]; d2 = py[j]-py[i]; d3 = pz[j]-pz[i]
            w = exp(-al*(d1*d1 + d2*d2 + d3*d3)/rad2)
            B[1,1] += w*d1*d1; B[1,2] += w*d1*d2; B[1,3] += w*d1*d3
            B[2,2] += w*d2*d2; B[2,3] += w*d2*d3; B[3,3] += w*d3*d3
        end
        B[2,1] = B[1,2]; B[3,1] = B[1,3]; B[3,2] = B[2,3]
        tb = (B[1,1] + B[2,2] + B[3,3])/3
        for a in 1:3; B[a, a] += 1e-10*tb; end
        Bi = inv(B)
        for k in 1:nk
            j = nb[k, i]
            d1 = px[j]-px[i]; d2 = py[j]-py[i]; d3 = pz[j]-pz[i]
            w = exp(-al*(d1*d1 + d2*d2 + d3*d3)/rad2)
            hx[k, i] = w*(Bi[1,1]*d1 + Bi[1,2]*d2 + Bi[1,3]*d3)
            hy[k, i] = w*(Bi[2,1]*d1 + Bi[2,2]*d2 + Bi[2,3]*d3)
            hz[k, i] = w*(Bi[3,1]*d1 + Bi[3,2]*d2 + Bi[3,3]*d3)
        end
        tr = sum(A[a, a] for a in 1:9)/9
        # Tikhonov term on the 2nd-order coefficients only: tames one-sided stencils (front, spray)
        # while the operators stay EXACT for linear fields (so hydrostatic pressure is preserved)
        for a in 1:3; A[a, a] += 1e-12*tr; end
        for a in 4:9; A[a, a] += 1e-12*tr + P.ridge*tr; end
        Ai = inv(A)
        for k in 1:nk
            j = nb[k, i]
            sx = (px[j]-px[i])/rad; sy = (py[j]-py[i])/rad; sz = (pz[j]-pz[i])/rad
            w = exp(-al*(sx*sx + sy*sy + sz*sz))
            m[1] = sx; m[2] = sy; m[3] = sz; m[4] = 0.5*sx*sx; m[5] = 0.5*sy*sy; m[6] = 0.5*sz*sz
            m[7] = sx*sy; m[8] = sx*sz; m[9] = sy*sz
            c1 = 0.0; c2 = 0.0; c3 = 0.0; cl = 0.0
            for s in 1:9
                ws = w*m[s]
                c1 += Ai[1, s]*ws; c2 += Ai[2, s]*ws; c3 += Ai[3, s]*ws
                cl += (Ai[4, s] + Ai[5, s] + Ai[6, s])*ws
            end
            gx[k, i] = c1/rad; gy[k, i] = c2/rad; gz[k, i] = c3/rad; lp[k, i] = cl/rad2
        end
    end

    # ---- wall extrapolation operator E (wall <- fluid), dbar, tbar --------------
    ecols = Vector{Vector{Int32}}(undef, nw); evals = Vector{Vector{Float64}}(undef, nw)
    dbar = zeros(nw); tbar = zeros(nw)
    @threads for wi in 1:nw
        i = nf + wi; cx, cy, cz = cellidx(G, px[i], py[i], pz[i])
        cc = Int32[]; vv = Float64[]; sw = 0.0
        for jz in cz-1:cz+1, jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx + (jz-1)*G.nx*G.ny]
            while j != 0
                if j <= nf
                    d2 = (px[j]-px[i])^2 + (py[j]-py[i])^2 + (pz[j]-pz[i])^2
                    if d2 < rad2
                        om = exp(-al*d2/rad2); push!(cc, j); push!(vv, om); sw += om
                    end
                end
                j = G.nxt[j]
            end
        end
        if sw > 0
            nx_ = wnx[wi]; ny_ = wny[wi]; nz_ = wnz[wi]
            for e in eachindex(cc)
                vv[e] /= sw; j = cc[e]
                ddx = px[j]-px[i]; ddy = py[j]-py[i]; ddz = pz[j]-pz[i]
                dn = ddx*nx_ + ddy*ny_ + ddz*nz_
                dbar[wi] += vv[e]*dn
                tbar[wi] += vv[e]*rho*(-g)*(ddz - dn*nz_)       # rho g . (tangential part of d)
            end
        end
        ecols[wi] = cc; evals[wi] = vv
    end
    E = csr_from_rows(ecols, evals, nf)

    # ---- velocity gradient, rheology, viscous force ----------------------------
    vwx = E*F.vx; vwy = E*F.vy; vwz = E*F.vz
    if P.wall_slip
        for wi in 1:nw
            vn = vwx[wi]*wnx[wi] + vwy[wi]*wny[wi] + vwz[wi]*wnz[wi]
            vwx[wi] -= vn*wnx[wi]; vwy[wi] -= vn*wny[wi]; vwz[wi] -= vn*wnz[wi]
        end
    else
        fill!(vwx, 0.0); fill!(vwy, 0.0); fill!(vwz, 0.0)
    end
    vxa = vcat(F.vx, vwx); vya = vcat(F.vy, vwy); vza = vcat(F.vz, vwz)
    Gv = zeros(9, nf)                         # Gv[3(a-1)+b, i] = d v_a / d x_b
    @threads for i in 1:nf
        for k in 1:nn[i]
            j = nb[k, i]
            du = (vxa[j]-vxa[i], vya[j]-vya[i], vza[j]-vza[i])
            for a in 1:3
                Gv[3a-2, i] += gx[k, i]*du[a]; Gv[3a-1, i] += gy[k, i]*du[a]; Gv[3a, i] += gz[k, i]*du[a]
            end
        end
    end
    etaf = zeros(nf); mreg = P.etamax/max(P.tauy, 1e-12); rh = P.rheology
    @threads for i in 1:nf
        ux, uy, uz, vx_, vy_, vz_, wx, wy, wz = Gv[1, i], Gv[2, i], Gv[3, i], Gv[4, i], Gv[5, i], Gv[6, i], Gv[7, i], Gv[8, i], Gv[9, i]
        gam = sqrt(2*(ux^2 + vy_^2 + wz^2) + (uy + vx_)^2 + (uz + wx)^2 + (vz_ + wy)^2)
        F.gam[i] = gam
        e = if rh === :smagorinsky
            rho*(P.nu + (P.Cs*dx)^2*gam)
        elseif rh === :newtonian
            rho*P.nu
        else
            gg = max(gam, 1e-6); P.tauy*(1 - exp(-mreg*gg))/gg + P.K*gg^(P.n - 1)
        end
        etaf[i] = min(e, P.etamax)
    end
    etaw = E*etaf
    avx = zeros(nf); avy = zeros(nf); avz = zeros(nf)
    @threads for i in 1:nf
        bad[i] && continue
        l1 = 0.0; l2 = 0.0; l3 = 0.0; ex = 0.0; ey = 0.0; ez = 0.0
        for k in 1:nn[i]
            j = nb[k, i]
            l1 += lp[k, i]*(vxa[j]-vxa[i]); l2 += lp[k, i]*(vya[j]-vya[i]); l3 += lp[k, i]*(vza[j]-vza[i])
            de = (j <= nf ? etaf[j] : etaw[j-nf]) - etaf[i]
            ex += gx[k, i]*de; ey += gy[k, i]*de; ez += gz[k, i]*de
        end
        S(a, b) = Gv[3a-3+b, i] + Gv[3b-3+a, i]
        avx[i] = (etaf[i]*l1 + S(1, 1)*ex + S(1, 2)*ey + S(1, 3)*ez)/rho
        avy[i] = (etaf[i]*l2 + S(2, 1)*ex + S(2, 2)*ey + S(2, 3)*ez)/rho
        avz[i] = (etaf[i]*l3 + S(3, 1)*ex + S(3, 2)*ey + S(3, 3)*ez)/rho
    end

    # ---- time step ------------------------------------------------------------
    vmax = vin
    for i in 1:nf; vmax = max(vmax, sqrt(F.vx[i]^2 + F.vy[i]^2 + F.vz[i]^2)); end
    emx = nf > 0 ? max(maximum(etaf), 1e-12) : 1e-12
    dt = min(P.cfl*dx/max(vmax, 1e-3), P.dtvisc*rho*dx^2/emx, 0.25*sqrt(dx/g), dtmax)
    vsx = F.vx .+ dt .* avx; vsy = F.vy .+ dt .* avy; vsz = F.vz .+ dt .* (avz .- g)
    if P.cf > 0                                 # optional quadratic bed friction (semi-implicit)
        @threads for i in 1:nf
            zs, zx, zy = zb_grad(T, F.x[i], F.y[i]); _, _, nz_ = tnormal(zx, zy)
            if (F.z[i] - zs)*nz_ < 1.5*dx
                sp = sqrt(vsx[i]^2 + vsy[i]^2 + vsz[i]^2); f = 1/(1 + dt*P.cf*sp/dx)
                vsx[i] *= f; vsy[i] *= f; vsz[i] *= f
            end
        end
    end
    for i in 1:nf
        if buf[i]; vsx[i] = vin*I.dirx; vsy[i] = vin*I.diry; vsz[i] = 0.0; end
    end

    # ---- free-surface detection ----------------------------------------------
    C0 = lattice_C0(P.radf, al)
    cosc = cosd(P.conedeg)
    # gC   : centroid-shift vector over fluid + terrain points (used for shifting)
    # fluid-only shift, with components pointing INTO the terrain removed, gives the free-surface
    # normal; terrain that rises above the water (valley sides) must not hide the free surface.
    gC = zeros(3, nf); fs = zeros(Bool, nf); rw2 = (1.5*dx)^2; rhoN = zeros(nf)
    @threads for i in 1:nf
        sx = 0.0; sy = 0.0; sz = 0.0; fx = 0.0; fy = 0.0; fz = 0.0; sw = 0.0
        for k in 1:nn[i]
            j = nb[k, i]
            dxk = px[j]-px[i]; dyk = py[j]-py[i]; dzk = pz[j]-pz[i]
            w = exp(-al*(dxk^2 + dyk^2 + dzk^2)/rad2)
            sx += w*dxk; sy += w*dyk; sz += w*dzk; sw += w
            j <= nf && (fx += w*dxk; fy += w*dyk; fz += w*dzk)
        end
        f = (2*al/rad2)*dx/C0; rhoN[i] = sw/C0
        gC[1, i] = f*sx; gC[2, i] = f*sy; gC[3, i] = f*sz
        buf[i] && continue
        if bad[i]; fs[i] = true; continue; end
        ox = -f*fx; oy = -f*fy; oz = -f*fz                     # outward (unnormalised)
        for k in 1:nn[i]
            j = nb[k, i]; j <= nf && continue
            wi = j - nf
            (px[j]-px[i])^2 + (py[j]-py[i])^2 + (pz[j]-pz[i])^2 < rw2 || continue
            dn = ox*wnx[wi] + oy*wny[wi] + oz*wnz[wi]           # wall normal points into the fluid
            if dn < 0; ox -= dn*wnx[wi]; oy -= dn*wny[wi]; oz -= dn*wnz[wi]; end
        end
        ind = sqrt(ox^2 + oy^2 + oz^2)
        ind > P.indfs || continue
        ox /= ind; oy /= ind; oz /= ind
        empty = true
        for k in 1:nn[i]                      # cone test with FLUID neighbours only
            j = nb[k, i]; j > nf && continue
            dxk = px[j]-px[i]; dyk = py[j]-py[i]; dzk = pz[j]-pz[i]
            if dxk*ox + dyk*oy + dzk*oz > cosc*sqrt(dxk^2 + dyk^2 + dzk^2); empty = false; break; end
        end
        fs[i] = empty
    end
    if P.thinfs > 0
        fs0 = copy(fs)
        @threads for i in 1:nf
            buf[i] && continue
            nint = 0
            for k in 1:nn[i]
                j = nb[k, i]; (j <= nf && !fs0[j]) && (nint += 1)
            end
            nint < P.thinfs && (fs[i] = true)
        end
    end
    F.fs .= fs

    # ---- Dirichlet data: free surface, inflow buffer, outflow band ------------
    dirm = zeros(Bool, nf); pD = zeros(nf)
    CT = column_tops(F, T, dx)
    X0 = T.x0; X1 = txmax(T); Y0 = T.y0; Y1 = tymax(T); ob = P.obuf*dx
    for i in 1:nf
        if buf[i]
            dirm[i] = true; pD[i] = rho*g*max(I.zin - F.z[i], 0.0)
        elseif fs[i] || bad[i]
            dirm[i] = true; pD[i] = 0.0; F.kind[i] = 0
        elseif P.open_bc && min(F.x[i]-X0, X1-F.x[i], F.y[i]-Y0, Y1-F.y[i]) < ob
            dirm[i] = true; F.kind[i] = 2; pD[i] = rho*g*max(ztop_at(CT, F.x[i], F.y[i]) - F.z[i], 0.0)
        else
            F.kind[i] = 0
        end
    end

    # ---- wall data: predicted wall velocity, Neumann datum, p_w = E p + bw ------
    vswx = E*vsx; vswy = E*vsy; vswz = E*vsz
    bw = zeros(nw)
    for wi in 1:nw
        Gn = rho/dt*(wnx[wi]*vswx[wi] + wny[wi]*vswy[wi] + wnz[wi]*vswz[wi])
        bw[wi] = -dbar[wi]*Gn - tbar[wi]
    end

    # ---- Poisson system --------------------------------------------------------
    rcols = Vector{Vector{Int32}}(undef, nf); rvals = Vector{Vector{Float64}}(undef, nf); rhs = zeros(nf)
    @sync for rng in tchunks(nf)
        @spawn begin
            acc = zeros(nf); mark = zeros(Bool, nf); touched = Int32[]
            for i in rng
                if dirm[i]
                    rcols[i] = Int32[i]; rvals[i] = [1.0]; rhs[i] = pD[i]; continue
                end
                empty!(touched); dv = 0.0; dg = 0.0; r = 0.0
                for k in 1:nn[i]
                    j = nb[k, i]; l = lp[k, i]
                    if j <= nf
                        mark[j] || (mark[j] = true; push!(touched, j)); acc[j] += l
                        dvx = vsx[j]-vsx[i]; dvy = vsy[j]-vsy[i]; dvz = vsz[j]-vsz[i]
                    else
                        wi = j - nf
                        for e in E.rp[wi]:E.rp[wi+1]-1
                            c = E.ci[e]; mark[c] || (mark[c] = true; push!(touched, c)); acc[c] += l*E.va[e]
                        end
                        r -= l*bw[wi]
                        dvx = vswx[wi]-vsx[i]; dvy = vswy[wi]-vsy[i]; dvz = vswz[wi]-vsz[i]
                    end
                    dv += gx[k, i]*dvx + gy[k, i]*dvy + gz[k, i]*dvz
                    dg -= l
                end
                mark[i] || (mark[i] = true; push!(touched, i)); acc[i] += dg
                rcols[i] = copy(touched); rvals[i] = acc[touched]
                for c in touched; acc[c] = 0.0; mark[c] = false; end
                # compressed point clouds (number density > lattice) are pushed apart
                rhs[i] = r + rho/dt*dv - P.dcorr*rho/dt^2*max(rhoN[i] - 1.0, 0.0)
            end
        end
    end
    Pm = csr_from_rows(rcols, rvals, nf)
    dinv = zeros(nf)
    for i in 1:nf, k in Pm.rp[i]:Pm.rp[i+1]-1
        Pm.ci[k] == i && (dinv[i] = 1/Pm.va[k])
    end
    p = copy(F.p); for i in 1:nf; dirm[i] && (p[i] = pD[i]); end
    its = 0
    if P.solver === :bicgstab
        its = bicgstab!(p, Pm, rhs, dinv; tol = P.tol, maxit = P.maxit)
        if its < 0 || !all(isfinite, p)
            p = to_sparse(Pm) \ rhs; its = -1
        end
    else
        p = to_sparse(Pm) \ rhs
    end
    F.p .= p
    pw = E*p .+ bw

    # ---- corrector -------------------------------------------------------------
    vnx = copy(vsx); vny = copy(vsy); vnz = copy(vsz)
    @threads for i in 1:nf
        (buf[i] || bad[i]) && continue
        gpx = 0.0; gpy = 0.0; gpz = 0.0
        if fs[i]
            for k in 1:nn[i]
                j = nb[k, i]
                dp = (j <= nf ? p[j] : pw[j-nf]) - p[i]
                gpx += hx[k, i]*dp; gpy += hy[k, i]*dp; gpz += hz[k, i]*dp
            end
        else
            for k in 1:nn[i]
                j = nb[k, i]
                dp = (j <= nf ? p[j] : pw[j-nf]) - p[i]
                gpx += gx[k, i]*dp; gpy += gy[k, i]*dp; gpz += gz[k, i]*dp
            end
        end
        vnx[i] -= dt/rho*gpx; vny[i] -= dt/rho*gpy; vnz[i] -= dt/rho*gpz
    end
    xn = F.x .+ dt .* vnx; yn = F.y .+ dt .* vny; zn = F.z .+ dt .* vnz

    # ---- particle shifting (tangential at the free surface) -------------------
    if P.shiftA > 0
        lim = 0.2*dx
        @threads for i in 1:nf
            (buf[i] || bad[i]) && continue
            gm = sqrt(gC[1, i]^2 + gC[2, i]^2 + gC[3, i]^2) + 1e-12
            sp = sqrt(vnx[i]^2 + vny[i]^2 + vnz[i]^2)
            sh = (-P.shiftA*sp*dt*gC[1, i], -P.shiftA*sp*dt*gC[2, i], -P.shiftA*sp*dt*gC[3, i])
            shx, shy, shz = sh
            if fs[i]
                ox = -gC[1, i]/gm; oy = -gC[2, i]/gm; oz = -gC[3, i]/gm
                dn = shx*ox + shy*oy + shz*oz
                shx -= dn*ox; shy -= dn*oy; shz -= dn*oz
            end
            mag = sqrt(shx^2 + shy^2 + shz^2)
            if mag > lim; shx *= lim/mag; shy *= lim/mag; shz *= lim/mag; end
            xn[i] += shx; yn[i] += shy; zn[i] += shz
            vnx[i] += Gv[1, i]*shx + Gv[2, i]*shy + Gv[3, i]*shz
            vny[i] += Gv[4, i]*shx + Gv[5, i]*shy + Gv[6, i]*shz
            vnz[i] += Gv[7, i]*shx + Gv[8, i]*shy + Gv[9, i]*shz
        end
    end

    # ---- terrain safeguard ------------------------------------------------------
    dmin = 0.35*dx
    @threads for i in 1:nf
        zs, zx, zy = zb_grad(T, xn[i], yn[i]); nx_, ny_, nz_ = tnormal(zx, zy)
        sd = (zn[i] - zs)*nz_                   # distance to the local tangent plane
        if sd < dmin
            xn[i] += (dmin-sd)*nx_; yn[i] += (dmin-sd)*ny_; zn[i] += (dmin-sd)*nz_
            vn = vnx[i]*nx_ + vny[i]*ny_ + vnz[i]*nz_
            if vn < 0; vnx[i] -= vn*nx_; vny[i] -= vn*ny_; vnz[i] -= vn*nz_; end
        end
    end
    F.x .= xn; F.y .= yn; F.z .= zn; F.vx .= vnx; F.vy .= vny; F.vz .= vnz; F.eta .= etaf
    return StepInfo(dt, its, count(fs), nw)
end

# ============================== cloud management ==============================
function manage3!(F::Fluid3, T::Terrain, P::Params3)
    n = length(F.x); n == 0 && return 0, 0
    dx = P.dx; rad = P.radf*dx; cs = max(P.radf, P.add_hi)*dx
    G = build_grid3(F.x, F.y, F.z, cs); C0 = lattice_C0(P.radf, P.alpha); rad2 = rad*rad
    movable(i) = F.kind[i] != 1
    keepm = trues(n); rm2 = (P.rm_fac*dx)^2
    for i in 1:n
        (keepm[i] && movable(i)) || continue
        cx, cy, cz = cellidx(G, F.x[i], F.y[i], F.z[i])
        for jz in cz-1:cz+1, jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx + (jz-1)*G.nx*G.ny]
            while j != 0
                if j > i && keepm[j] && movable(j) &&
                   (F.x[i]-F.x[j])^2 + (F.y[i]-F.y[j])^2 + (F.z[i]-F.z[j])^2 < rm2
                    F.vx[i] = 0.5*(F.vx[i]+F.vx[j]); F.vy[i] = 0.5*(F.vy[i]+F.vy[j]); F.vz[i] = 0.5*(F.vz[i]+F.vz[j])
                    keepm[j] = false
                end
                j = G.nxt[j]
            end
        end
    end
    nrem = n - count(keepm)
    lo2 = (P.add_lo*dx)^2; hi2 = (P.add_hi*dx)^2; cl2 = (P.add_clear*dx)^2; r16 = (1.6*dx)^2
    new = NTuple{6,Float64}[]; nmaxadd = P.maxpts - (n - nrem)
    for i in 1:n
        P.add || break
        (keepm[i] && F.kind[i] == 0 && !F.fs[i]) || continue
        length(new) >= nmaxadd && break
        cx, cy, cz = cellidx(G, F.x[i], F.y[i], F.z[i])
        for jz in cz-1:cz+1, jy in cy-1:cy+1, jx in cx-1:cx+1
            j = G.head[jx + (jy-1)*G.nx + (jz-1)*G.nx*G.ny]
            while j != 0
                if j > i && keepm[j] && F.kind[j] == 0 && !F.fs[j]
                    d2 = (F.x[i]-F.x[j])^2 + (F.y[i]-F.y[j])^2 + (F.z[i]-F.z[j])^2
                    if d2 > lo2 && d2 < hi2
                        mx = 0.5*(F.x[i]+F.x[j]); my = 0.5*(F.y[i]+F.y[j]); mz = 0.5*(F.z[i]+F.z[j])
                        ok = true; cnt = 0; ux = 0.0; uy = 0.0; uz = 0.0; sw = 0.0
                        ax, ay, az = cellidx(G, mx, my, mz)
                        for kz in az-1:az+1, ky in ay-1:ay+1, kx in ax-1:ax+1
                            q = G.head[kx + (ky-1)*G.nx + (kz-1)*G.nx*G.ny]
                            while q != 0 && ok
                                if keepm[q]
                                    ddx = F.x[q]-mx; ddy = F.y[q]-my; ddz = F.z[q]-mz; dd = ddx^2 + ddy^2 + ddz^2
                                    dd < rad2 && (sw += exp(-P.alpha*dd/rad2))
                                    if dd < cl2; ok = false
                                    elseif dd < r16
                                        cnt += 1; s = 1/sqrt(dd); ux += ddx*s; uy += ddy*s; uz += ddz*s
                                    end
                                end
                                q = G.nxt[q]
                            end
                            ok || break
                        end
                        if ok
                            for t in new
                                if (t[1]-mx)^2 + (t[2]-my)^2 + (t[3]-mz)^2 < cl2; ok = false; break; end
                            end
                        end
                        if ok && cnt >= P.add_nmin && sqrt(ux^2 + uy^2 + uz^2)/cnt < P.add_asym && sw/C0 < P.add_dens
                            zs, zx, zy = zb_grad(T, mx, my); _, _, nz_ = tnormal(zx, zy)
                            if (mz - zs)*nz_ >= P.add_wall*dx
                                push!(new, (mx, my, mz, 0.5*(F.vx[i]+F.vx[j]), 0.5*(F.vy[i]+F.vy[j]), 0.5*(F.vz[i]+F.vz[j])))
                            end
                        end
                    end
                end
                j = G.nxt[j]
            end
        end
    end
    keep!(F, keepm)
    eta0 = P.rheology === :herschel_bulkley ? P.K : P.rho*P.nu
    for t in new; addpoint!(F, t[1], t[2], t[3], t[4], t[5], t[6], 0, eta0); end
    return nrem, length(new)
end

# ============================== output ========================================
function write_vtk_points(path, F::Fluid3, T::Terrain, P::Params3)
    n = length(F.x); CT = column_tops(F, T, P.dx)
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0\nFPM flood t\nASCII\nDATASET POLYDATA")
        println(io, "POINTS $n float")
        for i in 1:n; @printf(io, "%.3f %.3f %.3f\n", F.x[i], F.y[i], F.z[i]); end
        println(io, "VERTICES $n $(2n)")
        for i in 1:n; println(io, "1 ", i-1); end
        println(io, "POINT_DATA $n\nVECTORS velocity float")
        for i in 1:n; @printf(io, "%.4f %.4f %.4f\n", F.vx[i], F.vy[i], F.vz[i]); end
        sc(name, f) = (println(io, "SCALARS $name float 1\nLOOKUP_TABLE default");
                       for i in 1:n; @printf(io, "%.5g\n", f(i)); end)
        sc("speed", i -> sqrt(F.vx[i]^2 + F.vy[i]^2 + F.vz[i]^2))
        sc("pressure", i -> F.p[i])
        sc("eta", i -> F.eta[i])
        sc("free_surface", i -> F.fs[i] ? 1.0 : 0.0)
        sc("kind", i -> Float64(F.kind[i]))
        dep(i) = max(ztop_at(CT, F.x[i], F.y[i]) - zb(T, F.x[i], F.y[i]), 0.0)
        sc("depth", dep)
        sc("Froude", i -> sqrt(F.vx[i]^2 + F.vy[i]^2 + F.vz[i]^2)/sqrt(P.g*max(dep(i), 1e-3)))
    end
end
function write_csv(path, F::Fluid3)
    open(path, "w") do io
        println(io, "X,Y,Z,vX,vY,vZ,p,eta,fs,kind")
        for i in eachindex(F.x)
            @printf(io, "%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.2f,%.3g,%d,%d\n", F.x[i], F.y[i], F.z[i],
                    F.vx[i], F.vy[i], F.vz[i], F.p[i], F.eta[i], F.fs[i], F.kind[i])
        end
    end
end
function write_vtk_terrain(path, T::Terrain; maxn = 500)
    st = max(1, ceil(Int, max(T.nx, T.ny)/maxn))
    is = 1:st:T.nx; js = 1:st:T.ny
    open(path, "w") do io
        println(io, "# vtk DataFile Version 3.0\nterrain\nASCII\nDATASET STRUCTURED_GRID")
        println(io, "DIMENSIONS $(length(is)) $(length(js)) 1\nPOINTS $(length(is)*length(js)) float")
        for j in js, i in is; @printf(io, "%.2f %.2f %.2f\n", T.x0+(i-1)*T.h, T.y0+(j-1)*T.h, T.z[i, j]); end
        println(io, "POINT_DATA $(length(is)*length(js))\nSCALARS elevation float 1\nLOOKUP_TABLE default")
        for j in js, i in is; @printf(io, "%.2f\n", T.z[i, j]); end
    end
end

# ============================== driver ========================================
function run_flood(P::Params3 = Params3(); terrain::Union{Nothing,Terrain} = nothing)
    T = terrain !== nothing ? terrain : (P.dem == "" ? synthetic_confluence() : read_asc(P.dem; window = P.dem_window))
    I = make_inlet(T, P); I0 = I
    zbed_in = I.zin - P.depth_in
    area_in(z) = sum(max(z - zb(T, edge_point(T, I0.side, u, 0.0)...), 0.0)*0.25P.dx for u in (I0.ua + 0.125P.dx):(0.25P.dx):I0.ub)
    function level_for(Q)
        Q <= 0 && return zbed_in
        lo = zbed_in; hi = zbed_in + 300.0
        for _ in 1:50; m = 0.5*(lo + hi); P.v_in*area_in(m) < Q ? (lo = m) : (hi = m); end
        return 0.5*(lo + hi)
    end
    Hy = P.hydrograph; usehyd = I.on && !isempty(Hy)
    Qof(t) = t <= Hy[1][1] ? Hy[1][2] : t >= Hy[end][1] ? Hy[end][2] :
             (k = findlast(r -> r[1] <= t, Hy); a = (t - Hy[k][1])/(Hy[k+1][1] - Hy[k][1]); (1 - a)*Hy[k][2] + a*Hy[k+1][2])
    if usehyd
        zmaxlev = level_for(maximum(r[2] for r in Hy))
        I0 = Inlet(true, I.side, I.dirx, I.diry, I.ua, I.ub, zmaxlev)       # for the terrain cut-off and the speed cap
        I = Inlet(true, I.side, I.dirx, I.diry, I.ua, I.ub, level_for(Qof(0.0)))
        @printf("inflow hydrograph: peak %.0f m3/s -> inlet level %.1f m (depth %.1f m)\n", maximum(r[2] for r in Hy), zmaxlev, zmaxlev - zbed_in)
    end
    zcut = I.on ? I0.zin + P.zcut_margin : Inf
    W = build_walls3(T, P.dx, P.nlay, zcut, P.radf*P.dx)
    isdir(P.outdir) || mkpath(P.outdir)
    write_vtk_terrain(joinpath(P.outdir, "terrain.vtk"), T)
    @printf("terrain %d x %d nodes, h=%.2f m, extent %.0f x %.0f m, z %.1f..%.1f m (DEM origin %.2f, %.2f)\n",
            T.nx, T.ny, T.h, txmax(T)-T.x0, tymax(T)-T.y0, minimum(T.z), maximum(T.z), T.gx0, T.gy0)
    @printf("terrain points %d (z <= %.1f), inlet %s water level %.1f m, v_in=%.1f m/s, dx=%.2f m, threads %d\n",
            length(W.x), zcut, I.side, I.zin, P.v_in, P.dx, nthreads())
    F = Fluid3()
    Lbuf = P.nbuf*P.dx; slast = 0.5*P.dx
    if I.on
        for k in 0:P.nbuf-1; emit_layer!(F, T, I, slast + k*P.dx, 0.0, P); end
    end
    length(F.x) > 0 || error("no fluid: check the inlet window / water level")
    vinf(t) = P.t_ramp > 0 ? P.v_in*min(1.0, t/P.t_ramp) : P.v_in
    t = 0.0; nxt = 0.0; frame = 0; it = 0; t0 = time()
    nout = Dict(:west => 0, :east => 0, :south => 0, :north => 0); tfirst = Dict{Symbol,Float64}()
    nadd = 0; nrm = 0; ncap = 0; nin = length(F.x); nspray = 0
    log = open(joinpath(P.outdir, "log.csv"), "w")
    println(log, "t,dt,N,vmax,vmax_surface,max_depth,iters,out_west,out_east,out_south,out_north")
    X0 = T.x0; X1 = txmax(T); Y0 = T.y0; Y1 = tymax(T)
    while t < P.T - 1e-9
        if t >= nxt - 1e-9
            write_vtk_points(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), F, T, P)
            P.csv && write_csv(joinpath(P.outdir, @sprintf("frame_%04d.csv", frame)), F)
            frame += 1; nxt += P.tout
        end
        vin = vinf(t)
        if usehyd
            vin = P.v_in; I = Inlet(true, I.side, I.dirx, I.diry, I.ua, I.ub, level_for(Qof(t)))
        end
        S = step3!(F, W, T, I, P, vin; dtmax = nxt - t + 1e-9)
        dt = S.dt
        if !(isfinite(dt) && dt > 0)
            @printf("STOP: invalid time step dt = %s at t = %.3f s (it = %d)\n", string(dt), t, it); flush(stdout); break
        end
        t += dt; it += 1
        # inflow: buffer points become free, emit new layers
        if I.on
            for i in eachindex(F.x)
                si = inward_s(T, I.side, F.x[i], F.y[i])
                (F.kind[i] == 1 && si > Lbuf) && (F.kind[i] = 0)
                # the inlet is not an outlet: free water is kept out of the inflow section (no backflow)
                if F.kind[i] != 1 && si < Lbuf
                    F.x[i] += (Lbuf - si)*I.dirx; F.y[i] += (Lbuf - si)*I.diry
                    vd = F.vx[i]*I.dirx + F.vy[i]*I.diry
                    vd < 0 && (F.vx[i] -= vd*I.dirx; F.vy[i] -= vd*I.diry)
                end
            end
            slast += vin*dt
            while slast >= P.dx
                slast -= P.dx; nin += emit_layer!(F, T, I, slast, vin, P)
            end
        end
        # outflow: delete points that left the window
        m = trues(length(F.x))
        for i in eachindex(F.x)
            F.kind[i] == 1 && continue
            x = F.x[i]; y = F.y[i]; side = x < X0 ? :west : x > X1 ? :east : y < Y0 ? :south : y > Y1 ? :north : :none
            if side === :none && P.spray_cut > 0 && F.z[i] > zb(T, x, y) + P.spray_cut
                m[i] = false; nspray += 1; continue
            end
            if side !== :none
                m[i] = false; nout[side] += 1; haskey(tfirst, side) || (tfirst[side] = t)
            end
        end
        all(m) || keep!(F, m)
        # energy bound on the speed
        if P.vcapfac > 0 && I.on
            for i in eachindex(F.x)
                F.kind[i] == 1 && continue
                sp = sqrt(F.vx[i]^2 + F.vy[i]^2 + F.vz[i]^2)
                cap = P.vcapfac*sqrt(P.v_in^2 + 2*P.g*max(I0.zin - F.z[i], 0.0)) + 1.0
                if sp > cap; f = cap/sp; F.vx[i] *= f; F.vy[i] *= f; F.vz[i] *= f; ncap += 1; end
            end
        end
        if P.manage && it % P.nman == 0
            r, a = manage3!(F, T, P); nrm += r; nadd += a
        end
        sp = sqrt.(F.vx.^2 .+ F.vy.^2 .+ F.vz.^2)
        vmax = maximum(sp); vfs = any(F.fs) ? maximum(sp[F.fs]) : 0.0
        if it % 10 == 0
            CT = column_tops(F, T, P.dx)
            hmax = maximum(ztop_at(CT, F.x[i], F.y[i]) - zb(T, F.x[i], F.y[i]) for i in eachindex(F.x))
            @printf(log, "%.4f,%.4e,%d,%.3f,%.3f,%.2f,%d,%d,%d,%d,%d\n", t, dt, length(F.x), vmax, vfs, hmax,
                    S.iters, nout[:west], nout[:east], nout[:south], nout[:north])
            flush(log)
        end
        if it % 50 == 0
            @printf("it=%6d t=%7.2f dt=%.2e N=%7d (in %d, +%d/-%d, out W%d E%d S%d) vmax=%6.2f vsurf=%6.2f it_p=%4d fs=%d walls=%d cap=%d  %.0fs\n",
                    it, t, dt, length(F.x), nin, nadd, nrm, nout[:west], nout[:east], nout[:south], vmax, vfs,
                    S.iters, S.nfs, S.nact, ncap, time()-t0)
            flush(stdout)
        end
        if !isfinite(vmax) || vmax > 200
            @printf("STOP: numerical blow-up at t = %.3f s (vmax = %.1f m/s)\n", t, vmax); flush(stdout); break
        end
    end
    @printf("3D loop ended at t = %.3f s of T = %.1f s after %d steps, %d points (%d spray points removed)\n", t, P.T, it, length(F.x), nspray); flush(stdout)
    write_vtk_points(joinpath(P.outdir, @sprintf("frame_%04d.vtk", frame)), F, T, P)
    close(log)
    for (s, tf) in tfirst; @printf("first outflow through the %s boundary at t = %.1f s\n", s, tf); end
    return F, T, W
end

# ============================== self test =====================================
# Water tank at rest (1 x 1 m, 0.8 m deep) whose walls are generated from a "terrain" with
# vertical cliffs: speeds must stay small and p = rho g h.
function test_hydrostatic3d(; T::Float64 = 2.0, dx::Float64 = 0.1)
    P = Params3(dx = dx, rheology = :newtonian, nu = 1e-3, inlet = false, open_bc = false, manage = false,
                vcapfac = 0.0, etamax = 10.0)
    h = dx/2; xs = -0.3:h:1.3; n = length(xs)
    Z = [(-1e-9 <= xs[i] <= 1+1e-9 && -1e-9 <= xs[j] <= 1+1e-9) ? 0.0 : 1.2 for i in 1:n, j in 1:n]
    Tr = Terrain(xs[1], xs[1], h, n, n, Z, 0.0, 0.0)
    W = build_walls3(Tr, dx, P.nlay, Inf, P.radf*dx)
    F = Fluid3(); m = round(Int, 1/dx) - 1; nz = round(Int, 0.8/dx)
    for i in 1:m, j in 1:m, k in 1:nz; addpoint!(F, i*dx, j*dx, k*dx, 0.0, 0.0, 0.0, 0, P.rho*P.nu); end
    I = Inlet(false, :north, 0.0, 0.0, 0.0, 0.0, -Inf)
    t = 0.0; nst = 0; S = nothing
    while t < T
        S = step3!(F, W, Tr, I, P, 0.0); t += S.dt; nst += 1
        maximum(abs.(F.vz)) > 10 && (@warn "tank test blew up at t=$t"; break)
    end
    ztop = nz*dx
    ref = P.rho*P.g .* (ztop .- F.z); msk = .!F.fs
    err = sum(abs.(F.p[msk] .- ref[msk]))/count(msk)/(P.rho*P.g*ztop)
    vm = maximum(sqrt.(F.vx.^2 .+ F.vy.^2 .+ F.vz.^2))
    @printf("3D hydrostatic test: %d pts, %d wall pts, %d steps, t=%.2f s  max|v|=%.2e m/s  mean|p-rho g h|/(rho g H)=%.2e  fs pts %d  (p-solver its %d)\n",
            length(F.x), length(W.x), nst, t, vm, err, count(F.fs), S.iters)
    return vm, err
end

if abspath(PROGRAM_FILE) == @__FILE__
    test_hydrostatic3d()
    run_flood()
end
