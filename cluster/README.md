# Batch runs (Slurm) and evaluation

`runs.jl` defines every simulation of the paper as a named case; `submit_all.sh` submits them as Slurm jobs and
`post.jl` evaluates the finished runs. Only the Julia standard library is needed.

```bash
cd cluster
julia runs.jl list                              # all cases
FPM_TEST_T=15 julia -t 4 runs.jl nn_a03_pit1    # 15-s smoke test of one case
./submit_all.sh resolution                      # or: nn | corridor | corridor3h | windows3d | all | <case> ...
julia -t 8 post.jl                              # -> results/*.csv, results/tables.tex, results/maps/*.pgm
```
Edit `PARTITION` and `THREADS` at the top of `submit_all.sh` for your cluster. Output goes to `cluster/runs/<case>`,
or to `$FPM_RUNS/<case>` if set (recommended on a scratch file system: fine runs write 1–3 GB of frames).
The runs need the terrain files in `../terrain` and the observation masks in `../valid` (see the READMEs there).

| group | cases | content |
|---|---|---|
| resolution | `res_swe_dx12/8/6`, `res_3d_dx8/6/4` | reach border–Syabrubesi, two-phase SWE and nested 3D |
| nn | `nn_a03_pit1/weak/strong`, `nn_a04_*`, `nn_a05_*` | viscoplastic fluid phase and solid fraction |
| corridor3h | `corr3h_newt`, `corr3h_pit1`, `corr3h_newt_dx8` | 64 km corridor to Devighat, 3 h |
| windows3d | `w3d_timure`, `w3d_betrawati`, `w3d_trishuli_devighat` | nested 3D windows along the corridor |

Environment variables: `FPM_RUNS` (output directory), `FPM_TEST_T` (short test runs), `FPM_CFL3D` (CFL number of the
3D runs, default 0.2; 0.1 or less at 6 and 4 m).

Approximate cost on 16 cores (AMD EPYC): two-phase reach at 12 m about 1 h, at 6 m about 1 day; 3D window at 8 m
1–2 h; corridor 3 h at 12 m about 20 h, at 8 m about 100 h.
