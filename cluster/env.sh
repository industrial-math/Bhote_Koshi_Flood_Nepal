# env.sh -- makes Julia available in the batch jobs (sourced by jobs/run_case.sbatch). Edit if your set-up differs.
if command -v module >/dev/null 2>&1; then
    module load julia >/dev/null 2>&1 || true          # RHRK module, if one exists (check: module avail julia)
fi
export PATH="$HOME/.juliaup/bin:$PATH"                  # Julia installed with ./setup.sh (juliaup)
command -v julia >/dev/null 2>&1 || { echo "ERROR: julia not found - run ./setup.sh on the login node first"; exit 1; }
