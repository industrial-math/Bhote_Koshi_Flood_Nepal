#!/bin/bash
#SBATCH -J post
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
cd "$SLURM_SUBMIT_DIR"
source ./env.sh
julia -t "$SLURM_CPUS_PER_TASK" post.jl
stamp=$(date +%Y%m%d_%H%M)
if command -v zip >/dev/null; then zip -qr results_$stamp.zip results logs; else tar czf results_$stamp.tar.gz results logs; fi
echo "packed results_$stamp -- send it to Claude"
