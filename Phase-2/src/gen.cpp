// Synthetic input generator with a fixed seed. Usage: gen <name> <N> [outdir]
// It stands in for the instructor's generator: write the same file layout to replace it.
#include "smog.h"
static uint64_t sm = 425;
static double rnd() { uint64_t z = (sm += 0x9E3779B97F4A7C15ULL); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL; return ((z ^ (z >> 31)) >> 11) * (1.0 / 9007199254740992.0); }
static double gauss() { double a = 1.0 - rnd(), b = rnd(); return std::sqrt(-2 * std::log(a)) * std::cos(6.283185307179586 * b); }
static double g2(double x, double y, double cx, double cy, double s) { return std::exp(-((x-cx)*(x-cx)+(y-cy)*(y-cy)) / (2*s*s)); }
// mean over a cell of width w (km) of a Gaussian road profile with sigma 0.15 km
static double road(double x, double c, double w) { const double q = 0.15 * 1.4142135623730951;
  return 0.15 * 2.5066282746310002 * 0.5 * (std::erf((x + w/2 - c)/q) - std::erf((x - w/2 - c)/q)) / w; }
int main(int argc, char** argv) {
  if (argc < 3) die("usage: gen <name> <N> [outdir]");
  const int N = atoi(argv[2]); if (N < NB || N % NB) die("N must be a multiple of 120");
  std::string path = std::string(argc > 3 ? argv[3] : "data") + "/" + argv[1] + ".bin";
  Head h{}; h.magic = MAGIC; h.N = N; h.members = MAXM; h.hours = MAXH;
  h.K = 50; h.lambda = 1e-5; h.bg = 70; h.aK = 1.0;
  for (int t = 0; t < MAXH; t++) {
    double c = std::fmod(18.0 + t, 24.0);              // clock hour
    auto bump = [&](double m, double s) { double d = std::fabs(c - m); d = std::min(d, 24 - d); return std::exp(-d*d/(2*s*s)); };
    h.aT[t] = 0.25 + 0.75 * bump(8.5, 1.5) + 0.85 * bump(18.5, 2.0);
    h.aC[t] = (t < 24 ? 1.0 : 1.25) * (0.15 + 0.85 * bump(17, 3.5));
  }
  for (int m = 0; m < MAXM; m++) {                     // AR(1) perturbations around one base wind
    double pu = 0, pv = 0, bu = m ? 0.35 * gauss() : 0, bv = m ? 0.35 * gauss() : 0;
    for (int t = 0; t < MAXH; t++) {
      double u = -1.5 + 0.7 * std::sin(6.283185307179586 * (t - 3) / 24), v = 0.5 * std::cos(6.283185307179586 * (t + 2) / 30);
      if (m) { pu = 0.85 * pu + 0.25 * gauss(); pv = 0.85 * pv + 0.25 * gauss(); }
      h.wind[m][t][0] = std::min(3.0, std::max(-3.0, u + bu + pu));
      h.wind[m][t][1] = std::min(3.0, std::max(-3.0, v + bv + pv));
    }
  }
  const size_t n = (size_t)N * N; const double w = 120.0 / N;
  std::vector<double> inflow((size_t)MAXH * N), tr(n), ki(n, 0.0), cr(n), po(n), c0(n); std::vector<uint8_t> mk(n);
  for (int t = 0; t < MAXH; t++) for (int j = 0; j < N; j++) {
    double y = (j + .5) * w;
    inflow[(size_t)t * N + j] = h.bg + 190 * h.aC[t] * (std::exp(-(y-70)*(y-70)/(2*18*18.)) + 0.5 * std::exp(-(y-25)*(y-25)/(2*8*8.)));
  }
  const double sx[9] = {18, 57, 101, 22, 60, 99, 17, 63, 103}, sy[9] = {20, 16, 23, 58, 61, 57, 99, 103, 98};
  for (int j = 0; j < N; j++) for (int i = 0; i < N; i++) {
    double x = (i + .5) * w, y = (j + .5) * w; size_t c = (size_t)j * N + i;
    double city = g2(x, y, 60, 62, 9) + 0.45 * g2(x, y, 70, 50, 6) + 0.25 * g2(x, y, 45, 75, 5);
    tr[c] = 0.0060 * city + 0.020 * (road(x, 58, w) + road(x, 84, w) + road(y, 60, w) + road(y, 33, w)) * (0.3 + city);
    cr[c] = 0.0035 * std::exp(-(120 - x) / 4.0) * (0.4 + std::exp(-(y-70)*(y-70)/(2*18*18.)));
    po[c] = (150 + 14000 * city) * w * w;
    c0[c] = h.bg + 15 + 55 * city + 25 * std::exp(-(120 - x) / 25.0);
    int b = 0; double best = 1e9;
    for (int d = 0; d < 9; d++) { double q = (x-sx[d])*(x-sx[d]) + (y-sy[d])*(y-sy[d]); if (q < best) { best = q; b = d; } }
    mk[c] = (uint8_t)b; h.ncell[b] += 1; h.popd[b] += po[c];
  }
  for (int k = 0; k < 60; k++) {                       // 60 kilns: each puts a fixed rate into one cell
    double x = 30 + 60 * rnd(), y = 30 + 65 * rnd(), q = 0.002 + 0.006 * rnd();   // ug/m3/s x km2
    ki[(size_t)(int)(y / w) * N + (int)(x / w)] += q / (w * w);
  }
  FILE* f = fopen(path.c_str(), "wb"); if (!f) die("cannot write " + path);
  fwrite(&h, sizeof h, 1, f); fwrite(inflow.data(), 8, inflow.size(), f);
  for (auto* v : {&tr, &ki, &cr, &po, &c0}) fwrite(v->data(), 8, n, f);
  fwrite(mk.data(), 1, n, f); fclose(f);
  printf("%s: N=%d dx=%.1f m, %d steps/h, %d steps for 48 h, %.3g updates/member\n", path.c_str(), N, 1000*w,
         steps_per_hour(1000*w, h.K), 48*steps_per_hour(1000*w, h.K), 48.0*steps_per_hour(1000*w, h.K)*N*N);
}
