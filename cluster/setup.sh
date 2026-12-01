#!/bin/bash
# setup.sh -- run ONCE on the login node:  ./setup.sh
# 1) finds or installs Julia (juliaup, in your home directory; no root needed), 2) runs a 1-minute smoke test.
set -e
cd "$(dirname "$0")"
source ./env.sh 2>/dev/null || true
if ! command -v julia >/dev/null 2>&1; then
    echo "Installing Julia with juliaup into \$HOME/.juliaup ..."
    curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel release
    export PATH="$HOME/.juliaup/bin:$PATH"
fi
julia --version
julia runs.jl list
echo "Smoke test (15 s of simulated time, dx = 12 m, viscoplastic fluid) ..."
FPM_TEST_T=15 julia -t 4 runs.jl nn_a03_pit1 | tail -3
rm -rf runs/test_nn_a03_pit1
echo "OK. Now check the partitions (sinfo -o '%P %l %c %m') and edit PARTITION / ACCOUNT in submit_all.sh, then: ./submit_all.sh all"
