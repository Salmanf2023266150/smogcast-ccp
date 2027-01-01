"""One-command build: python build.py   (programs go to bin/, inputs to data/)

Needs g++ with OpenMP. MPI: set MPI_ROOT to a folder holding include/mpi.h and lib/impi.lib
(Intel MPI on Windows), or have mpicxx on PATH (Linux). CUDA: built with nvcc when present;
otherwise only the CPU emulation build used by the tests is made (Windows)."""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
os.chdir(os.path.dirname(os.path.abspath(__file__)))
WIN = os.name == "nt"; X = ".exe" if WIN else ""
GXX = os.environ.get("CXX") or shutil.which("g++") or r"C:\msys64\ucrt64\bin\g++.exe"
if os.path.dirname(GXX): os.environ["PATH"] = os.path.dirname(GXX) + os.pathsep + os.environ["PATH"]
# -ffp-contract=off: no fused multiply-add, so every build rounds identically
FLAGS = ["-std=c++17", "-O3", "-march=native", "-ffp-contract=off", "-Wall", "-Wextra"] + (["-static"] if WIN else [])
os.makedirs("bin", exist_ok=True); os.makedirs("data", exist_ok=True); os.makedirs("results", exist_ok=True)
def gxx(out, src, *extra): return [GXX, *FLAGS, *extra[:1], "-o", f"bin/{out}{X}", f"src/{src}", *extra[1:]]
jobs = [gxx("gen", "gen.cpp"), gxx("serial", "serial.cpp"), gxx("openmp", "openmp.cpp", "-fopenmp"),
        gxx("openmp_own", "openmp.cpp", "-fopenmp", "-DOWNERCHECK"), gxx("serial_f32", "serial.cpp", "-DREAL=float"),
        gxx("stream", "stream.cpp", "-fopenmp"),
        gxx("openmp_f32", "openmp.cpp", "-fopenmp", "-DREAL=float")]
root = os.environ.get("MPI_ROOT")
if root: jobs.append([GXX, *FLAGS, "-I", f"{root}/include", "-o", f"bin/mpi{X}", "src/mpi.cpp", f"{root}/lib/impi.lib"])
elif shutil.which("mpicxx"): jobs.append(["mpicxx", *FLAGS, "-o", "bin/mpi", "src/mpi.cpp"])
elif os.path.exists("src/mpi.cpp"): print("MPI not found: skipping bin/mpi (set MPI_ROOT)")
if shutil.which("nvcc"): jobs.append(["nvcc", "-O3", "-std=c++17", "-fmad=false", "-Xcompiler", "-ffp-contract=off", "-o", f"bin/cuda{X}", "src/smog_cuda.cu"])
if WIN: jobs.append([GXX, *FLAGS, "-Wno-misleading-indentation", "-DCUDA_EMU", "-o", "bin/cuda_emu.exe", "-x", "c++", "src/smog_cuda.cu"])
# each phase folder holds only the sources it needs: skip programs whose source is absent
jobs = [j for j in jobs if all(os.path.exists(a) for a in j if a.startswith("src/"))]
def run(j):
    return j, subprocess.run(j, capture_output=True, text=True)
bad = 0
with ThreadPoolExecutor(4) as ex:
    for j, r in ex.map(run, jobs):
        name = j[j.index("-o") + 1]; print("ok  " if r.returncode == 0 else "FAIL", name); bad += r.returncode != 0
        if r.stderr.strip(): print(r.stderr)
if bad: sys.exit(1)
todo = [[os.path.abspath(f"bin/gen{X}"), t, str(n)] for t, n in (("S", 120), ("M", 480), ("L", 1200), ("XL", 2400))
        if not os.path.exists(f"data/{t}.bin")]
with ThreadPoolExecutor(4) as ex:
    for _, r in ex.map(run, todo):
        print(r.stdout.strip() or r.stderr)
        if r.returncode: sys.exit(1)
