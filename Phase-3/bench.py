"""Timing experiments. python bench.py [section ...]   Appends to results/bench.csv.
Runs strictly one at a time; each configuration is repeated and every repetition is stored."""
import csv, json, os, shutil, subprocess, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
X = ".exe" if os.name == "nt" else ""; B = os.path.join(ROOT, "bin") + os.sep
MR = os.environ.get("MPI_ROOT"); MX = os.path.join(MR, "bin", "mpiexec.exe") if MR else shutil.which("mpiexec")
E = dict(os.environ)
if MR: E["PATH"] = os.path.join(MR, "bin") + os.pathsep + E["PATH"]; E["I_MPI_ROOT"] = MR; E["I_MPI_PIN"] = "0"
OUT = "results/bench.csv"; F = ["section", "label", "rep", "version", "tier", "N", "members", "hours", "workers", "mode", "tb", "proc_wall", "wall", "input", "compute", "output", "stencil", "source", "reduce", "halo", "updates", "gups"]
def run(sec, label, cmd, threads=1, reps=3):
    e = dict(E, OMP_NUM_THREADS=str(threads)); best = 9e9; g = 0
    for r in range(reps):
        t = time.perf_counter(); p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=e); w = time.perf_counter() - t
        if p.returncode: sys.exit(f"{cmd}\n{p.stdout}{p.stderr}")
        j = json.loads(p.stdout.strip().splitlines()[-1]) if "{" in p.stdout else {"gups": float(p.stdout)}
        j.update(section=sec, label=label, rep=r, proc_wall=round(w, 5)); j.setdefault("workers", threads); new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            d = csv.DictWriter(f, F); d.writeheader() if new else None; d.writerow(j)
        best = min(best, j.get("compute", w)); g = max(g, j["gups"])
    print(f"{sec:9s} {label:32s} min {best:8.3f} s  {g:7.3f}", flush=True)
ser = lambda *a: [B + "serial" + X, *a]; omp = lambda m, *a: [B + "openmp" + X, "--mode", m, *a]; mpi = lambda p, g, *a: [MX, "-n", p, B + "mpi" + X, "--groups", g, *a]
def grid(n):
    if not os.path.exists(f"data/n{n}.bin"): subprocess.run([B + "gen" + X, f"n{n}", str(n)], check=True, stdout=subprocess.DEVNULL)
    return f"n{n}"
TH = (1, 2, 3, 4, 6, 8, 12)
def base():
    run("base", "S 48h", ser("--tier", "S", "--out", "results/b"), reps=7); run("base", "M 48h", ser("--tier", "M", "--out", "results/b"), reps=5)
    run("base", "L 4h", ser("--tier", "L", "--hours", 4)); run("base", "XL 1h", ser("--tier", "XL", "--hours", 1))
def stream():
    for t in (1, 2, 4, 6, 12): run("stream", f"64MB T={t}", [B + "stream" + X, 64], t, 2)
    run("stream", "1MB T=1", [B + "stream" + X, 1], 1, 2); run("stream", "0.1MB T=1", [B + "stream" + X, 0.1], 1, 2)
def size():
    for n, h in ((120, 48), (240, 24), (480, 8), (720, 4), (960, 3), (1200, 2), (1800, 1), (2400, 1)):
        for b in (1, 8): run("size", f"N={n} tb={b}", ser("--tier", grid(n), "--hours", h, "--tb", b), reps=2)
def tb():
    for b in (1, 2, 4, 8, 16, 32, 64): run("tb", f"L serial tb={b}", ser("--tier", "L", "--hours", 2, "--tb", b))
    for b in (1, 2, 4, 8, 16, 32, 64): run("tb", f"L ens T=6 tb={b}", omp("ensemble", "--tier", "L", "--hours", 1, "--members", 12, "--tb", b), 6, 2)
def ompstrong():
    for t in TH: run("omp", f"L domain T={t}", omp("domain", "--tier", "L", "--hours", 3), t)
    for t in TH: run("omp", f"M domain T={t}", omp("domain", "--tier", "M", "--hours", 16), t)
    for t in TH: run("omp", f"S domain T={t}", omp("domain", "--tier", "S"), t, 5)
def region():
    for tier, h in (("S", 48), ("M", 16), ("L", 2)):
        for r in (0, 1): run("region", f"{tier} T=6 region={r}", omp("domain", "--tier", tier, "--hours", h, "--region", r), 6, 5)
def ens():
    for b in (1, 8):
        for t in TH: run("ens", f"L ensemble T={t} tb={b}", omp("ensemble", "--tier", "L", "--hours", 1, "--members", 24, "--tb", b), t, 2)
def mpis():
    for h in ("sync", "overlap"):
        for p in (1, 2, 4, 6): run("mpi", f"L G=1 P={p} {h}", mpi(p, 1, "--tier", "L", "--hours", 2, "--halo", h))
        for p in (1, 2, 4, 6): run("mpi", f"M G=1 P={p} {h}", mpi(p, 1, "--tier", "M", "--hours", 12, "--halo", h))
    for b in (1, 8):
        for p in (1, 2, 4, 6): run("mpi", f"L G=P P={p} tb={b}", mpi(p, p, "--tier", "L", "--hours", 1, "--members", 12, "--tb", b), reps=2)
def weak():
    for p, n in ((1, 600), (2, 840), (4, 1200), (6, 1440)):
        run("weak", f"omp domain P={p} N={n}", omp("domain", "--tier", grid(n), "--hours", 2), p); run("weak", f"mpi domain P={p} N={n}", mpi(p, 1, "--tier", grid(n), "--hours", 2))
    for b in (1, 8):
        for p in (1, 2, 4, 6): run("weak", f"ensemble P={p} tb={b}", omp("ensemble", "--tier", "L", "--hours", 1, "--members", 3 * p, "--tb", b), p)
def f32():
    for v in ("serial", "serial_f32"):
        for b in (1, 8): run("f32", f"L {v} tb={b}", [B + v + X, "--tier", "L", "--hours", 2, "--tb", b])
    for v in ("openmp", "openmp_f32"): run("f32", f"L {v} ens T=6 tb=8", [B + v + X, "--mode", "ensemble", "--tier", "L", "--hours", 1, "--members", 12, "--tb", 8], 6)
def quick():
    a = ("--tier", "S", "--out", "results/b"); run("quick", "S serial", ser(*a), reps=9)
    for t in (2, 6, 12): run("quick", f"S omp domain T={t}", omp("domain", *a), t, 9)
    for p in (2, 6): run("quick", f"S mpi G=1 P={p}", mpi(p, 1, *a), reps=5)
def cores():   # everything fits in L2, so memory bandwidth cannot be the limit
    for t in TH: run("cores", f"S x32 in-cache T={t}", omp("ensemble", "--tier", "S", "--members", 32), t, 7)
def xl():
    for b in (1, 32): run("xl", f"XL ens T=6 tb={b}", omp("ensemble", "--tier", "XL", "--hours", 1, "--members", 6, "--tb", b), 6, 1)
S = dict(cores=cores, xl=xl, base=base, stream=stream, size=size, tb=tb, omp=ompstrong, region=region, ens=ens, mpi=mpis, weak=weak, f32=f32, quick=quick)
if __name__ == "__main__":
    default = S if os.path.exists("src/openmp.cpp") else ("base", "stream", "size")   # Phase 1 is serial only
    for s in sys.argv[1:] or default: S[s]()
