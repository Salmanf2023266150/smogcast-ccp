"""python figures.py -> results/fig_*.png from results/bench.csv, results/freq.csv and results/prod"""
import csv, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "tests"); from common import load_result, HEAD
plt.rcParams.update({"font.family": "Calibri", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E7EC", "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 200})
BL, OR, GR, AQ = "#2A6FBB", "#D9622B", "#8A93A0", "#1E9A78"; best = {}
for r in csv.DictReader(open("results/bench.csv")): k = (r["section"], r["label"]); best[k] = max(best.get(k, 0), float(r["gups"]))
g = lambda s, f, xs: [best[(s, f.format(x))] for x in xs]; T = (1, 2, 3, 4, 6, 8, 12); P = (1, 2, 4, 6)
def done(f, n): f.tight_layout(); f.savefig(f"results/fig_{n}.png"); plt.close(f)
N = (120, 240, 480, 720, 960, 1200, 1800, 2400); mb = [3 * n * n * 8 / 1e6 for n in N]
f, a = plt.subplots(figsize=(6.6, 3.1)); a.semilogx(mb, g("size", "N={} tb=1", N), "o-", color=OR, label="plain sweep"); a.semilogx(mb, g("size", "N={} tb=8", N), "s-", color=BL, label="temporal blocking, 8 levels")
a.axvline(16.8, color=GR, ls="--", lw=1); a.text(17.8, 1.47, "16 MB L3", color="#555"); a.set(xlabel="Working set: two fields + source (MB, log scale)", ylabel="Billion updates/s", ylim=(0, 1.6)); a.legend(loc="lower left"); done(f, "size")
f, ax = plt.subplots(1, 2, figsize=(6.6, 3), sharey=True)
for a, sec, fm, ttl in ((ax[0], "omp", "{} domain T={}", "One member, rows shared"), (ax[1], "ens", "L ensemble T={} tb={}", "Whole members per thread (tier L)")):
    a.plot(T, T, ls=":", color=GR); a.text(4.3, 5.3, "ideal", color="#555", ha="right"); a.set(title=ttl, xlabel="Threads", xticks=T, ylim=(0, 6)); a.title.set_fontsize(10.5)
for t, c, m in (("S", GR, "^"), ("M", AQ, "s"), ("L", OR, "o")): y = [best[("omp", f"{t} domain T={x}")] for x in T]; ax[0].plot(T, np.array(y) / y[0], m + "-", color=c, label=f"tier {t}")
for b, c, m in ((1, OR, "o"), (8, BL, "s")): y = [best[("ens", f"L ensemble T={x} tb={b}")] for x in T]; ax[1].plot(T, np.array(y) / y[0], m + "-", color=c, label="plain sweep" if b == 1 else "temporal blocking")
ax[0].set_ylabel("Speedup over 1 thread"); ax[0].legend(loc="upper right"); ax[1].legend(loc="upper right"); done(f, "strong")
B = (1, 2, 4, 8, 16, 32, 64); f, a = plt.subplots(figsize=(6.6, 2.9)); a.plot(range(7), g("tb", "L serial tb={}", B), "o-", color=GR, label="1 thread"); a.plot(range(7), g("tb", "L ens T=6 tb={}", B), "s-", color=BL, label="6 threads, ensemble")
a.set(xticks=range(7), xticklabels=B, xlabel="Time levels per block", ylabel="Billion updates/s", ylim=(0, 3)); a.legend(loc="upper left"); done(f, "tb")
q = list(csv.DictReader(open("results/freq.csv"))); f, a = plt.subplots(1, 2, figsize=(6.6, 2.7)); x = range(len(q)); lab = [r["threads"] for r in q]
a[0].bar(x, [float(r["mhz"]) / 1000 for r in q], color=BL, width=.6); a[0].set(title="Mean core clock (GHz)", xlabel="Threads", xticks=x, xticklabels=lab); a[1].bar(x, [float(r["gups"]) for r in q], color=AQ, width=.6); a[1].set(title="Billion updates/s, tier M blocked", xlabel="Threads", xticks=x, xticklabels=lab); [z.title.set_fontsize(10.5) for z in a]; done(f, "freq")
W = dict(omp=[1 / 1] * 0); n = {1: 600, 2: 840, 4: 1200, 6: 1440}; f, a = plt.subplots(figsize=(6.6, 2.9))
for s, fm, c, m in (("OpenMP domain", "omp domain P={p} N={n}", OR, "o"), ("MPI domain", "mpi domain P={p} N={n}", AQ, "^"), ("ensemble, plain", "ensemble P={p} tb=1", GR, "D"), ("ensemble, blocked", "ensemble P={p} tb=8", BL, "s")):
    y = [best[("weak", fm.format(p=p, n=n[p]))] for p in P]; a.plot(P, [v / (p * y[0]) for v, p in zip(y, P)], m + "-", color=c, label=s)
a.set(xlabel="Threads or ranks (work per worker held constant)", ylabel="Weak-scaling efficiency", xticks=P, ylim=(0, 1.1)); a.legend(loc="upper right"); done(f, "weak")
R = load_result("results/prod/L32.bin"); h = np.fromfile("data/L.bin", HEAD, 1)[0]; mk = np.fromfile("data/S.bin", "u1", offset=0)[-14400:].reshape(120, 120); p = (R["map"] > 150 - 1e-6).mean(0)
f, a = plt.subplots(figsize=(4.9, 4.1)); im = a.imshow(p, origin="lower", extent=(0, 120, 0, 120), cmap="Blues", vmin=0, vmax=1); a.contour(np.arange(.5, 120), np.arange(.5, 120), mk, levels=np.arange(.5, 8.6), colors="#777", linewidths=.5); a.grid(False)
for d in range(9): yy, xx = np.where(mk == d); a.text(xx.mean(), yy.mean(), f"D{d+1}", ha="center", va="center", color="#111", bbox=dict(fc="white", ec="none", alpha=.75, pad=1.2))
a.set(xlabel="km east", ylabel="km north"); f.colorbar(im, label="Chance of 24-hour mean above 150 µg/m³", shrink=.85); done(f, "prob")
m = R["st"]["sum"] / h["ncell"]; f, ax = plt.subplots(1, 3, figsize=(6.8, 2.6), sharey=True); t = np.arange(1, 49)
for a, d in zip(ax, (4, 5, 8)):
    lo, md, hi = np.quantile(m[:, :, d], (.1, .5, .9), axis=0); a.fill_between(t, lo, hi, color=BL, alpha=.22, lw=0, label="80% of members"); a.plot(t, md, color=BL, label="median"); a.axhline(150, color=OR, lw=1, ls="--"); a.set(title=f"District {d+1}", xlabel="Clock time", xticks=(6, 18, 30, 42), xticklabels=("00", "12", "00", "12")); a.title.set_fontsize(10.5)
ax[0].set_ylabel("District mean PM2.5 (µg/m³)"); ax[0].legend(loc="upper left", fontsize=8.5); done(f, "district")
