#!/bin/bash
# one case of runs.jl; submitted by submit_all.sh with:  sbatch -J <case> --export=ALL,CASE=<case> ...
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=logs/%x_%j.log
cd "$SLURM_SUBMIT_DIR"
source ./env.sh
echo "case $CASE on $(hostname), $SLURM_CPUS_PER_TASK threads, start $(date)"
julia -t "$SLURM_CPUS_PER_TASK" -O3 runs.jl "$CASE" 2>&1   # errors and warnings into the same log
rc=$?
echo "end $(date), exit code $rc"
exit $rc
