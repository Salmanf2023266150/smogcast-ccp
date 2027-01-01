"""Verification suite. python tests/verify.py  -> results/verify.csv, exit code 0 only if every test passes.

Tolerance policy (see Phase 2 report)
  field, maxima, threshold counts, hotspots : exactly equal (bitwise)
  district sums, exposure, 1 km map         : relative error <= cells * 2^-52, because additions are reordered
Any command that runs longer than its timeout is reported as a deadlock."""
import csv, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "tests")
from common import load_input, save_input, load_result
WIN = os.name == "nt"; X = ".exe" if WIN else ""; B = os.path.join(ROOT, "bin") + os.sep; T = os.path.join(ROOT, "results", "verify"); os.makedirs(T, exist_ok=True)
MR = os.environ.get("MPI_ROOT"); MPIEXEC = os.path.join(MR, "bin", "mpiexec.exe") if MR else shutil.which("mpiexec")
ENV = dict(os.environ)
if MR: ENV["PATH"] = os.path.join(MR, "bin") + os.pathsep + ENV["PATH"]; ENV["I_MPI_ROOT"] = MR; ENV["FI_PROVIDER_PATH"] = os.path.join(MR, "bin"); ENV["I_MPI_PIN"] = "0"
rows = []
def go(cmd, threads=None, timeout=120):
    e = dict(ENV); e["OMP_NUM_THREADS"] = str(threads or 1)
    try: p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=e, timeout=timeout)
    except subprocess.TimeoutExpired: return 99, "TIMEOUT (possible deadlock)"
    return p.returncode, p.stdout + p.stderr
def compare(ref, path):
    a, b = ref, load_result(path); msg = []; tol = a["N"]**2 * 2.0**-52
    if not np.array_equal(a["fin"], b["fin"]): msg.append(f"field differs by {np.abs(a['fin']-b['fin']).max():.1e}")
    for k in ("cnt", "near", "mx", "topv", "topi"):
        if not np.array_equal(a["st"][k], b["st"][k]): msg.append(k + " differs")
    rel = max(float(np.max(np.abs(a["st"][k] - b["st"][k]) / np.maximum(np.abs(a["st"][k]), 1e-300))) for k in ("sum", "expo"))
    rel = max(rel, float(np.max(np.abs(a["map"] - b["map"]) / a["map"])))
    if rel > tol: msg.append(f"sums rel err {rel:.1e} > {tol:.1e}")
    return msg, rel
def case(group, name, tier, members, hours, cmd, ref, threads=None, data="data", expect_fail=False):
    out = os.path.join(T, name.replace(" ", "_").replace("=", "")); t = time.time()
    rc, log = go(cmd + ["--tier", tier, "--members", members, "--hours", hours, "--data", data, "--out", out, "--dump"], threads)
    if rc: ok, note, rel = False, log.strip()[-200:], float("nan")
    else:
        msg, rel = compare(ref, out + ".bin"); ok = not msg; note = "; ".join(msg) or "field bitwise equal"
        if os.path.exists(out + ".bin"): os.remove(out + ".bin")
    return dict(group=group, test=name, tier=tier, members=members, hours=hours, result="PASS" if ok else "FAIL", sum_rel_err=f"{rel:.1e}", note=note, seconds=f"{time.time()-t:.1f}")
def mpi(p, *a): return [MPIEXEC, "-n", p, B + "mpi" + X, *a]
def omp(mode, *a): return [B + "openmp" + X, "--mode", mode, *a]
def reference(tier, members, hours, data="data", tag=""):
    out = os.path.join(T, f"ref_{tag}{tier}_{members}_{hours}"); rc, log = go([B + "serial" + X, "--tier", tier, "--members", members, "--hours", hours, "--data", data, "--out", out, "--dump"])
    assert rc == 0, log
    r = load_result(out + ".bin"); os.remove(out + ".bin"); return r
def edge_inputs():                       # analytic edge cases on a 120 x 120 grid
    d = os.path.join(T, "edge"); os.makedirs(d, exist_ok=True)
    def base(c0, lam):
        I = load_input("data/S.bin"); I["lambda"] = lam; I["wind"] = np.zeros_like(I["wind"]); I["c0"] = np.full((120, 120), c0)
        for g in ("traffic", "kiln", "crop"): I[g] = np.zeros((120, 120))
        return I
    save_input(f"{d}/still.bin", base(150.0, 0.0))        # exactly on the threshold: nothing may count as above
    save_input(f"{d}/decay.bin", base(200.0, 1e-5))       # C = 200 (1 - lambda dt)^n
    I = base(70.0, 0.0); I["wind"] = I["wind"] + np.array([3.0, -3.0]); save_input(f"{d}/wind3.bin", I)  # background stays background at maximum wind
    I = load_input("data/S.bin"); I["wind"] = I["wind"] * 0 + np.array([-3.0, 3.0]); save_input(f"{d}/cfl.bin", I)   # stability limit, all sources on
    return d
def main():
    if not MPIEXEC: sys.exit("mpiexec not found: set MPI_ROOT")
    d = edge_inputs(); R = {}
    with ThreadPoolExecutor(4) as ex:
        keys = [("S", 3, 48), ("M", 2, 6), ("L", 1, 1)]; refs = list(ex.map(lambda k: reference(*k), keys)); R = dict(zip(("S", "M", "L"), refs)); SZ = dict(zip("SML", keys))
        for e in ("still", "decay", "wind3", "cfl"): R[e] = reference(e, 1, 48, d, "edge_")
    chk = lambda n, ok, note: rows.append(dict(group="analytic", test=n, tier="120x120", members=1, hours=48, result="PASS" if ok else "FAIL", sum_rel_err="", note=note, seconds=""))
    s = R["still"]; chk("still air at 150.0", s["st"]["cnt"][..., 0, :].sum() == 0 and (s["st"]["near"][..., 0] == 14400).all() and np.abs(s["fin"] - 150).max() < 1e-9, f"0 cells above, all 14400 flagged as ties; rounding drift {np.abs(s['fin'] - 150).max():.1e}")
    ex_ = 200 * (1 - 1e-5 * 144.0) ** 1200; e = np.abs(R["decay"]["fin"] / ex_ - 1).max(); chk("pure decay", e < 1e-12, f"rel err vs 200(1-lambda dt)^n = {e:.1e}")
    e = np.abs(R["wind3"]["fin"] - 70).max(); chk("uniform field, max wind", e < 1e-10, f"max drift {e:.1e}")
    c = R["cfl"]; chk("stability limit", np.isfinite(c["fin"]).all() and c["fin"].min() > 0 and c["st"]["mx"].max() < 1000, f"field stays in [{c['fin'].min():.1f}, {c['st']['mx'].max():.1f}]")
    J = []; add = lambda g, n, t, cmd, th=None, data="data", key=None: J.append((g, n, t, *(SZ[t][1:] if key is None else (1, 48)), cmd, R[key or t], th, data))
    for t in "SM":
        for k in (1, 2, 4, 7, 12): add("OpenMP", f"omp domain {t} T={k}", t, omp("domain"), k)
        for k in (2, 5, 12): add("OpenMP", f"omp ensemble {t} T={k}", t, omp("ensemble"), k)
        for p, g in ((1, 1), (2, 1), (4, 1), (6, 1), (7, 1), (2, 2), (4, 2), (5, 2)): add("MPI", f"mpi {t} P={p} G={g}", t, mpi(p, "--groups", g))
        add("MPI", f"mpi overlap {t} P=6", t, mpi(6, "--groups", 1, "--halo", "overlap")); add("deadlock", f"mpi Issend {t} P=6", t, mpi(6, "--groups", 1, "--halo", "ssend"))
        for b in (2, 5, 8, 32): add("blocking", f"serial tb={b} {t}", t, [B + "serial" + X, "--tb", b])
        add("blocking", f"omp ensemble tb=32 {t} T=6", t, omp("ensemble", "--tb", 32), 6)
    add("OpenMP", "omp domain S T=12 fork-join", "S", omp("domain", "--region", 0), 12)
    add("MPI", "mpi more ranks than members P=5 M=3", "S", mpi(5))
    for k in (6, 12): add("OpenMP", f"omp domain L T={k}", "L", omp("domain"), k)
    for p in (4, 7): add("MPI", f"mpi L P={p} G=1", "L", mpi(p, "--groups", 1))
    if WIN: add("CUDA (emulated)", "cuda emu S", "S", [B + "cuda_emu.exe"]); add("CUDA (emulated)", "cuda emu S naive", "S", [B + "cuda_emu.exe", "--naive", 1]); add("CUDA (emulated)", "cuda emu M", "M", [B + "cuda_emu.exe"]); add("CUDA (emulated)", "cuda emu L", "L", [B + "cuda_emu.exe"])
    if os.path.exists(B + "cuda" + X): [add("CUDA", f"cuda {t}", t, [B + "cuda" + X]) for t in "SML"]
    for e in ("still", "decay", "wind3", "cfl"):
        add("edge", f"omp {e}", e, omp("domain"), 5, d, e); add("edge", f"mpi {e}", e, mpi(6, "--groups", 1), None, d, e)
        if WIN: add("edge", f"cuda emu {e}", e, [B + "cuda_emu.exe"], None, d, e)
    add("race", "row ownership S T=12", "S", [B + "openmp_own" + X, "--mode", "domain"], 12); add("race", "row ownership M T=7", "M", [B + "openmp_own" + X, "--mode", "domain"], 7)
    for r in range(5): add("determinism", f"omp domain S T=7 repeat {r+1}", "S", omp("domain"), 7)
    for r in range(3): add("determinism", f"mpi S P=6 repeat {r+1}", "S", mpi(6, "--groups", 1))
    with ThreadPoolExecutor(3) as ex: rows.extend(ex.map(lambda j: case(j[0], j[1], j[2], j[3], j[4], j[5], j[6], j[7], j[8]), J))
    # negative control: an in-place update must be caught, otherwise the suite proves nothing
    I = load_input("data/S.bin"); from reference import solve
    good, _ = solve(I, 0, 1); C = np.pad(I["c0"], 1, mode="edge").tolist(); dt = 144.0; u, v = I["wind"][0, 0]; S = I["aT"][0]*I["traffic"]+I["aK"]*I["kiln"]+I["aC"][0]*I["crop"]
    for _ in range(25):
        for j in range(1, 121):
            C[j][0] = 70.0 if u > 0 else C[j][1]; C[j][121] = I["inflow"][0, j-1] if u < 0 else C[j][120]
            if j == 1: C[0][1:121] = [70.0]*120 if v > 0 else C[1][1:121]
            if j == 120: C[121][1:121] = [70.0]*120 if v < 0 else C[120][1:121]
            for i in range(1, 121):
                c = C[j][i]; A = (u*(c-C[j][i-1]) if u > 0 else u*(C[j][i+1]-c))/1e3 + (v*(c-C[j-1][i]) if v > 0 else v*(C[j+1][i]-c))/1e3
                C[j][i] = c + dt*(50*(C[j][i+1]+C[j][i-1]+C[j+1][i]+C[j-1][i]-4*c)/1e6 - A - 1e-5*c + S[j-1, i-1])
    e = np.abs(np.array(C)[1:-1, 1:-1] - good).max()
    rows.append(dict(group="negative control", test="in-place update is rejected", tier="S", members=1, hours=1, result="PASS" if e > 1e-3 else "FAIL", sum_rel_err="", note=f"in-place error {e:.2g} ug/m3 after 1 h", seconds=""))
    with open("results/verify.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if r["result"] != "PASS"]; groups = {}
    for r in rows: g = groups.setdefault(r["group"], [0, 0]); g[0] += 1; g[1] += r["result"] == "PASS"
    for g, (n, k) in groups.items(): print(f"{g:18s} {k}/{n} passed")
    for r in bad: print("FAIL", r["test"], "->", r["note"])
    print(f"TOTAL {len(rows)-len(bad)}/{len(rows)}; largest sum rel err {max(float(r['sum_rel_err']) for r in rows if r['sum_rel_err'] not in ('', 'nan')):.1e}"); sys.exit(bool(bad))
if __name__ == "__main__": main()
