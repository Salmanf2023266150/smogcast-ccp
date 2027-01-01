"""Independent reference solver: the update exactly as printed in the assignment, in NumPy.
Shares no code with src/. Usage: python tests/reference.py <tier> <hours> <member> <serial result .bin>"""
import sys, numpy as np
from common import load_input, load_result, steps_per_hour, THR
def solve(I, member, hours):
    N, dx = I["N"], 120000.0 / I["N"]; K, lam, bg = I["K"], I["lambda"], I["bg"]
    nst = steps_per_hour(dx, K); dt = 3600.0 / nst
    C = np.empty((N + 2, N + 2)); C[1:-1, 1:-1] = I["c0"]; new = np.empty((N, N)); out = []
    c, w, e, s, n = C[1:-1, 1:-1], C[1:-1, :-2], C[1:-1, 2:], C[:-2, 1:-1], C[2:, 1:-1]
    for h in range(hours):
        u, v = I["wind"][member, h]
        S = I["aT"][h] * I["traffic"] + I["aK"] * I["kiln"] + I["aC"][h] * I["crop"]
        for _ in range(nst):
            C[1:-1, 0] = bg if u > 0 else c[:, 0]
            C[1:-1, -1] = I["inflow"][h] if u < 0 else c[:, -1]
            C[0, 1:-1] = bg if v > 0 else c[0]
            C[-1, 1:-1] = bg if v < 0 else c[-1]
            A = (u * (c - w) if u > 0 else u * (e - c)) / dx          # first-order upwind
            A += (v * (c - s) if v > 0 else v * (n - c)) / dx
            new[:] = c + dt * (K * (e + w + n + s - 4 * c) / dx**2 - A - lam * c + S)
            c[:] = new
        m = I["mask"].ravel(); f = c.ravel()
        out.append(dict(sum=np.bincount(m, f, 9), expo=np.bincount(m, f * I["pop"].ravel(), 9),
            cnt=np.array([np.bincount(m, f > t + 1e-6, 9) for t in THR]), mx=np.array([f[m == d].max() for d in range(9)]),
            topi=np.lexsort((np.arange(f.size), -f))[:20]))
    return c.copy(), out
if __name__ == "__main__":
    tier, hours, member, res = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    I = load_input(f"data/{tier}.bin"); R = load_result(res); C, st = solve(I, member, hours)
    err = np.abs(C - R["fin"][member]).max(); rel = 0.0; flips = 0; top = True
    for h in range(hours):
        r = R["st"][member, h]
        for k in ("sum", "expo", "mx"): rel = max(rel, np.max(np.abs(r[k] - st[h][k]) / np.abs(st[h][k])))
        flips += int(np.abs(r["cnt"] - st[h]["cnt"]).sum()); top &= bool((r["topi"] == st[h]["topi"]).all())
    ok = err < 1e-9 and rel < 1e-11 and flips == 0 and top
    print(f"{'PASS' if ok else 'FAIL'} reference tier={tier} member={member} hours={hours}: max|dC|={err:.2e} ug/m3, "
          f"stats rel err={rel:.1e}, threshold flips={flips}, top-20 cells identical={top}")
    sys.exit(not ok)
