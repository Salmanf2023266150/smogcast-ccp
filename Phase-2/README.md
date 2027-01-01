# Phase 2: Construct and verify

- `report/`: Phase 2 report (Word, PDF)
- `src/openmp.cpp`, `src/mpi.cpp`: OpenMP and MPI versions
- `src/smog_cuda.cu`, `src/kernels.cuh`: CUDA version, not yet run on a GPU; `src/cuda_emu.h`: CPU emulation for logic tests
- `tests/verify.py`: 83-test suite; `results/verify.csv`: its output
- `colab_gpu.ipynb`: GPU run and ThreadSanitizer

Build with `python build.py`. Commands are in the [main README](../README.md).
