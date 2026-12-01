#!/bin/bash
# submit_all.sh -- submit the batch jobs on RHRK Elwetritsch (Slurm)
#   ./submit_all.sh all          resolution study + non-Newtonian study + corridor pair + post-processing
#   ./submit_all.sh resolution   only the resolution study (SWE dx 12/8/6, then nested 3D dx 8/6/4)
#   ./submit_all.sh nn           only the non-Newtonian runs on the Rasuwa reach (needs res_swe_dx12 as reference)
#   ./submit_all.sh corridor     only corr_newt + corr_pit1
#   ./submit_all.sh <case> ...   single cases (see: julia runs.jl list)
# Partition / account: check with  sinfo -o "%P %l %c %m"  and  sacctmgr show assoc user=$USER  and edit here.
PARTITION=""                 # Slurm partition (empty = cluster default); check with: sinfo -o "%P %l %c %m"
ACCOUNT=""          # only if RHRK requires one
THREADS=16
# requested wall times (generous; reduce if the queue limit is lower: sinfo shows the limit per partition)
declare -A TIME=( [res_swe_dx12]=12:00:00 [res_swe_dx8]=24:00:00 [res_swe_dx6]=48:00:00
                  [res_3d_dx8]=12:00:00   [res_3d_dx6]=24:00:00  [res_3d_dx4]=48:00:00
                  [nn_a03_pit1]=12:00:00  [nn_a03_weak]=12:00:00 [nn_a03_strong]=12:00:00
                  [nn_a04_newt]=12:00:00  [nn_a04_pit1]=12:00:00 [nn_a05_newt]=12:00:00 [nn_a05_pit1]=12:00:00
                  [corr_newt]=48:00:00    [corr_pit1]=48:00:00
                  [corr3h_newt]=48:00:00  [corr3h_pit1]=48:00:00 [corr3h_newt_dx8]=120:00:00
                  [w3d_timure]=24:00:00 [w3d_betrawati]=72:00:00 [w3d_trishuli_devighat]=96:00:00 )
cd "$(dirname "$0")"; mkdir -p logs
RUNS=${FPM_RUNS:-runs}          # where runs.jl writes (export FPM_RUNS=/scratch/$USER/fpm_runs for a scratch file system)
mkdir -p "$RUNS"; echo "output of the runs -> $RUNS"
OPT=(); [ -n "$PARTITION" ] && OPT+=(-p "$PARTITION"); [ -n "$ACCOUNT" ] && OPT+=(-A "$ACCOUNT")
IDS=()
sub() {   # sub <case> [dependency]
    local c=$1 dep=$2 extra=()
    [ -n "$dep" ] && extra+=(--dependency=afterok:$dep)
    [ -f "$RUNS/$c/DONE" ] && { echo "skip $c (already done)"; LAST=""; return; }
    local id=$(sbatch --parsable -J "$c" --cpus-per-task=$THREADS --time="${TIME[$c]}" "${OPT[@]}" "${extra[@]}" \
               --export=ALL,CASE="$c" jobs/run_case.sbatch)
    echo "submitted $c -> job $id ${dep:+(after $dep)}"; IDS+=($id); LAST=$id
}
what=${1:-all}; shift || true
case $what in
  all|resolution|nn|corridor|corridor3h|windows3d) ;;
  *) for c in "$what" "$@"; do sub "$c"; done; exit 0 ;;
esac
REF=""
if [ "$what" = all ] || [ "$what" = resolution ] || [ "$what" = nn ]; then
    sub res_swe_dx12; REF=$LAST
fi
if [ "$what" = all ] || [ "$what" = resolution ]; then
    sub res_swe_dx8; sub res_swe_dx6
    for d in 8 6 4; do sub res_3d_dx$d "$REF"; done
fi
if [ "$what" = all ] || [ "$what" = nn ]; then
    for c in nn_a03_pit1 nn_a03_weak nn_a03_strong nn_a04_newt nn_a04_pit1 nn_a05_newt nn_a05_pit1; do sub $c; done
fi
if [ "$what" = all ] || [ "$what" = corridor ]; then sub corr_newt; sub corr_pit1; fi
if [ "$what" = corridor3h ]; then sub corr3h_newt; sub corr3h_pit1; sub corr3h_newt_dx8; fi
if [ "$what" = windows3d ]; then sub w3d_timure; sub w3d_betrawati; sub w3d_trishuli_devighat; fi
if [ ${#IDS[@]} -gt 0 ]; then
    dep=$(IFS=:; echo "${IDS[*]}")
    pid=$(sbatch --parsable "${OPT[@]}" --dependency=afterany:$dep jobs/post.sbatch)
    echo "submitted post-processing -> job $pid (runs when all jobs above have ended)"
fi
echo "monitor: squeue -u \$USER     logs: logs/<case>_<jobid>.log     results: results/ (or results_*.zip)"
