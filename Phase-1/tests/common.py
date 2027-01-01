import math, numpy as np
THR = (150.0, 250.0)
HEAD = np.dtype([("magic", "<i8"), ("N", "<i8"), ("members", "<i8"), ("hours", "<i8"), ("K", "<f8"), ("lambda", "<f8"),
    ("bg", "<f8"), ("aK", "<f8"), ("aT", "<f8", 48), ("aC", "<f8", 48), ("wind", "<f8", (32, 48, 2)), ("ncell", "<f8", 9), ("popd", "<f8", 9)])
STAT = np.dtype([("sum", "<f8", 9), ("expo", "<f8", 9), ("cnt", "<f8", (2, 9)), ("near", "<f8", 2), ("mx", "<f8", 9), ("topv", "<f8", 20), ("topi", "<f8", 20)])
GRIDS = ("traffic", "kiln", "crop", "pop", "c0")
def steps_per_hour(dx, K): return math.ceil(3600 / (0.9 / (6 / dx + 4 * K / dx**2)) - 1e-9)
def load_input(path):
    with open(path, "rb") as f:
        h = np.fromfile(f, HEAD, 1)[0]; I = {k: h[k] for k in HEAD.names}; N = I["N"] = int(h["N"])
        I["inflow"] = np.fromfile(f, "<f8", 48 * N).reshape(48, N)
        for g in GRIDS: I[g] = np.fromfile(f, "<f8", N * N).reshape(N, N)
        I["mask"] = np.fromfile(f, "u1", N * N).reshape(N, N)
    return I
def save_input(path, I):
    h = np.zeros(1, HEAD)
    for k in HEAD.names: h[k] = I[k]
    with open(path, "wb") as f:
        h.tofile(f); I["inflow"].astype("<f8").tofile(f)
        for g in GRIDS: I[g].astype("<f8").tofile(f)
        I["mask"].astype("u1").tofile(f)
def load_result(path):
    with open(path, "rb") as f:
        N, M, H, d = map(int, np.fromfile(f, "<i8", 4))
        R = dict(N=N, M=M, H=H, st=np.fromfile(f, STAT, M * H).reshape(M, H), map=np.fromfile(f, "<f8", M * 14400).reshape(M, 120, 120))
        R["fin"] = np.fromfile(f, "<f8", M * N * N).reshape(M, N, N) if d else None
    return R
