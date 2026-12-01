# tests/runtests.jl -- quick verification tests (a few minutes):  julia -t 4 tests/runtests.jl
using Printf
const SRC = joinpath(@__DIR__, "..", "src")
include(joinpath(SRC, "fpm_swe2p.jl"))          # also loads fpm_swe.jl and fpm3d_flood.jl
println("== 3D hydrostatic tank (pressure = rho g (H - z), |v| ~ 0)");  test_hydrostatic3d()
println("== single-phase FPM-SWE: lake at rest / dam break");          test_swe()
println("== two-phase FPM-SWE: dam break on a slope, volume conservation per phase"); test_swe2p()
println("all tests run; check the printed errors and volume errors (about 1e-15)")
