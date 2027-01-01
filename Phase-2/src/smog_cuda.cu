// CUDA version: one member at a time, all fields stay on the device.
// --naive 1 copies the whole field to the host every hour instead (the transfer experiment).
// Build on a GPU machine: nvcc -O3 -std=c++17 -fmad=false smog_cuda.cu -o smog_cuda
#include "smog.h"
#ifdef CUDA_EMU
#include "cuda_emu.h"
#else
#include <cuda_runtime.h>
#define LAUNCH(k, g, b, ...) k<<<g, b>>>(__VA_ARGS__)
#define LAUNCH_SYNC(k, g, b, ...) k<<<g, b>>>(__VA_ARGS__)
#endif
#include "kernels.cuh"
static_assert(sizeof(real) == 8, "the CUDA version is double precision");
#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) \
  die(std::string(#e) + " failed: " + cudaGetErrorString(r_)); } while (0)
template <class T> struct Dev {          // owning device buffer
  T* p = nullptr; size_t n;
  explicit Dev(size_t n_) : n(n_) { CK(cudaMalloc((void**)&p, n * sizeof(T))); }
  ~Dev() { cudaFree(p); } Dev(const Dev&) = delete; Dev& operator=(const Dev&) = delete;
  void up(const T* h) { CK(cudaMemcpy(p, h, n * sizeof(T), cudaMemcpyHostToDevice)); }
  void down(T* h, size_t k) const { CK(cudaMemcpy(h, p, k * sizeof(T), cudaMemcpyDeviceToHost)); }
};
int main(int argc, char** argv) {
  double t0 = now(); Opt o = parse(argc, argv); o.mode = o.naive ? "naive-transfer" : "device-resident"; Head h; Grid g;
  load_full(o.data + "/" + o.tier + ".bin", h, g); double t1 = now();
  const int N = g.N, n = N * N; const double dx = DOMAIN_M / N; const int nst = steps_per_hour(dx, h.K); const double dt = 3600.0 / nst;
  Result R(o.members, o.hours, N, o.dump); Times tm; constexpr unsigned CAP = 65536;
  Dev<double> A(n), B(n), S(n), tr(n), ki(n), cr(n), pop(n), c0(n), inflow((size_t)MAXH * N), acc(NB * NB), pv(CAP);
  Dev<unsigned char> mask(n); Dev<int> pid(CAP); Dev<unsigned> cnt(1);
  tr.up(g.traffic.data()); ki.up(g.kiln.data()); cr.up(g.crop.data()); pop.up(g.pop.data()); c0.up(g.c0.data());
  inflow.up(g.inflow.data()); mask.up(g.mask.data());
  const dim3 sb(64, 4), sg((N + 63) / 64, (N + 3) / 4), lb(256), lg((n + 255) / 256), mb(120), mg(120);
  const dim3 rb(K_TX, K_TY), rg((N + K_TX * K_SEG - 1) / (K_TX * K_SEG), (N + K_TY - 1) / K_TY);
  const size_t nbk = (size_t)rg.x * rg.y; Dev<double> part(nbk * K_OUT), tmax(nbk);
  std::vector<double> hp(nbk * K_OUT), hm(nbk), hv(CAP); std::vector<int> hi(CAP); Field hostf(N, N);
  for (int m = 0; m < o.members; m++) {
    LAUNCH(k_source, lg, lb, A.p, c0.p, c0.p, c0.p, n, 1.0, 1.0, 0.0, 0.0);      // A <- initial field
    CK(cudaMemset(acc.p, 0, acc.n * 8)); CK(cudaGetLastError());
    for (int hr = 0; hr < o.hours; hr++) {
      Coef k; BC b; hour_coef(h, m, hr, dx, dt, k, b); KCoef kc{k.c, k.w, k.e, k.s, k.n, h.bg, b.inW, b.inE, b.inS, b.inN};
      double a = now();
      LAUNCH(k_source, lg, lb, S.p, tr.p, ki.p, cr.p, n, dt, h.aT[hr], h.aK, h.aC[hr]);
      const double* inf = inflow.p + (size_t)hr * N;
      for (int s = 0; s < nst; s++) { LAUNCH(k_stencil, sg, sb, A.p, B.p, S.p, inf, N, kc); std::swap(A.p, B.p); }
      CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); double c = now(); tm.stencil += c - a;
      HourStats& s = R.st[(size_t)m * o.hours + hr]; double ac[NSUM] = {0}; Top top; for (double& q : s.mx) q = -1e300;
      const bool day = in_day(hr, o.hours);
      if (o.naive) {
        A.down(hv.size() < (size_t)n ? (hv.resize(n), hv.data()) : hv.data(), n);
        for (int r = 0; r < N; r++) memcpy(&hostf.A[hostf.at(r, 0)], &hv[(size_t)r * N], 8 * (size_t)N);
        for (int r = 0; r < N; r++) stats_row(hostf.A.data(), hostf, g, r, ac, s.mx, top);
      } else {
        LAUNCH_SYNC(k_stats, rg, rb, A.p, pop.p, mask.p, N, THR[0], THR[1], GUARD, part.p, tmax.p); CK(cudaGetLastError());
        part.down(hp.data(), nbk * K_OUT); tmax.down(hm.data(), nbk);
        for (size_t q = 0; q < nbk; q++) {
          for (int z = 0; z < NSUM; z++) ac[z] += hp[q * K_OUT + z];
          for (int d = 0; d < ND; d++) s.mx[d] = std::max(s.mx[d], hp[q * K_OUT + NSUM + d]);
        }
        size_t kth = std::min<size_t>(TOPK, nbk) - 1; double cut = -1e300;
        if (nbk >= TOPK) { std::nth_element(hm.begin(), hm.begin() + kth, hm.end(), [](double x, double y) { return x > y; }); cut = hm[kth]; }
        CK(cudaMemset(cnt.p, 0, 4)); LAUNCH(k_pick, lg, lb, A.p, n, cut, pv.p, pid.p, CAP, cnt.p); CK(cudaGetLastError());
        unsigned got; cnt.down(&got, 1);
        if (got <= CAP) { pv.down(hv.data(), got); pid.down(hi.data(), got); for (unsigned q = 0; q < got; q++) top.put(hv[q], hi[q]); }
        else { std::vector<double> all(n); A.down(all.data(), n); for (int q = 0; q < n; q++) top.put(all[q], q); }   // flat field
      }
      if (day) { LAUNCH(k_map, mg, mb, A.p, N, NB, acc.p); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); }
      memcpy(&s, ac, sizeof ac); memcpy(s.topv, top.v, sizeof top.v); memcpy(s.topi, top.id, sizeof top.id); tm.reduce += now() - c;
    }
    double* mp = &R.map[(size_t)m * NB * NB]; acc.down(mp, NB * NB); for (int q = 0; q < NB * NB; q++) mp[q] /= day_len(o.hours);
    if (o.dump) A.down(&R.fin[(size_t)m * n], n);
  }
  double t2 = now(); write_products(o, h, R); double t3 = now(); report("cuda", o, h, 1, t3 - t0, t1 - t0, t2 - t1, t3 - t2, tm);
}
