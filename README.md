# SmogCast: a 48-hour smog forecast for Lahore

CC425 Parallel and Distributed Computing, Fall 2026, CCP-1

Student: Raza Ul Mustafa, F2023266154

| Folder | Contents | Report |
|---|---|---|
| [Phase-1](Phase-1) | Analysis, serial baseline, reference check, baseline timings | [PDF](Phase-1/report/SmogCast_Phase1_Analyze_and_Baseline.pdf) |
| [Phase-2](Phase-2) | OpenMP, MPI and CUDA versions, 83-test suite, GPU notebook | [PDF](Phase-2/report/SmogCast_Phase2_Construct_and_Verify.pdf) |
| [Phase-3](Phase-3) | Optimization study, figures, forecast results, decision memo | [PDF](Phase-3/report/SmogCast_Phase3_Optimize_Decide_Defend.pdf), [advisory brief](Phase-3/report/SmogCast_Advisory_Brief.pdf) |

Each folder builds on its own, so shared files such as `smog.h` appear in all three.

## Build

Windows: MSYS2 UCRT64 `g++` and Python 3 with numpy and matplotlib. For Phases 2 and 3, also Intel MPI:

    pip install --target tools/mpi impi-devel impi-rt
    $env:MPI_ROOT = "$PWD\tools\mpi\Library"

Linux: `g++`, `openmpi-bin` and `libopenmpi-dev`; `nvcc` is used if it is on PATH.

    cd Phase-2
    python build.py            # builds bin/ and generates data/ (fixed seed)
    python tests/verify.py     # all tests, about 1 minute

## Programs

| Program | Example |
|---|---|
| `bin/serial` | `bin/serial --tier M --members 1 --out results/run` |
| `bin/openmp` | `bin/openmp --tier L --members 16 --mode ensemble --tb 32 --out results/run` (threads: `OMP_NUM_THREADS`) |
| `bin/mpi` | `mpiexec -n 6 bin/mpi --tier L --members 12 --groups 1 --halo overlap` |
| `bin/cuda` | `bin/cuda --tier L --members 16` (GPU machine) |
| `bin/cuda_emu` | CPU emulation of the kernels, for logic tests only |

Options: `--tier S|M|L|XL`, `--members 1..32`, `--hours 1..48`, `--tb k` (time levels per cache block), `--mode domain|ensemble`,
`--groups G` (MPI: G=1 domain decomposition, G=P ensemble), `--halo sync|overlap|ssend`, `--dump` (save final fields).

## Reproducing the report

| Result | Folder | Command |
|---|---|---|
| Reference check | Phase-1 | `bin/serial --tier M --members 1 --out results/r --dump`, then `python tests/reference.py M 48 0 results/r.bin` |
| Baseline timings | Phase-1 | `python bench.py` |
| Test matrix | Phase-2 | `python tests/verify.py` |
| CUDA kernels compile | Phase-2 | `pip install nvidia-cuda-nvrtc-cu12`, then `python tests/check_kernels_nvrtc.py` |
| CUDA on a GPU | Phase-2 | `colab_gpu.ipynb` in Google Colab |
| Optimization and scaling timings | Phase-3 | `python bench.py` |
| Full forecast | Phase-3 | `bin/openmp --tier L --members 32 --mode ensemble --tb 32 --out results/prod/L32` (6 threads) |
| Figures | Phase-3 | `python figures.py`, after the full forecast |

## Status

- The CUDA version has not been run on a GPU yet. Its kernels compile with NVIDIA's NVRTC and pass a CPU emulation. GPU speeds in the reports are predictions.
- ThreadSanitizer has not been run yet; it is part of the notebook.
- `src/gen.cpp` (seed 425) stands in for the instructor's generator. To use the official data, write it in the layout described at the top of `src/smog.h` as `data/S.bin`, `data/M.bin` and so on, then rerun the tests and benchmarks.

## Sources and AI disclosure

No third-party source code is included. Tools: GCC, Intel MPI, NVIDIA NVRTC, NumPy, Matplotlib.

AI assistant: Claude (Anthropic) was given the CCP handout and asked to solve all phases. It wrote the code, tests,
benchmarks and report drafts, and ran the measurements.
