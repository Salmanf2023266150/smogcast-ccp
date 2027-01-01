// SmogCast shared core: input format, one stencil row, hourly reductions, products.
// Every version (serial, OpenMP, MPI) calls the SAME row kernel, so for the same
// inputs the concentration field is bitwise identical however the work is divided.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifndef REAL
#define REAL double              // -DREAL=float builds the single-precision experiment
#endif
typedef REAL real;

constexpr int ND = 9;            // districts
constexpr int NB = 120;          // public map is 120 x 120 cells of 1 km
constexpr int TOPK = 20;         // hotspots
constexpr int MAXM = 32, MAXH = 48;
constexpr double DOMAIN_M = 120000.0;
constexpr double THR[2] = {150.0, 250.0};   // ug/m3
constexpr double GUARD = 1e-6;   // ug/m3: a cell is above T if C > T + GUARD, "too close to call" if |C - T| <= GUARD
constexpr int DAY0 = 6, DAY1 = 30; // hours 7..30 after 18:00 = the next calendar day

static inline double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
[[noreturn]] static inline void die(const std::string& m) {
  fprintf(stderr, "ERROR: %s\n", m.c_str()); exit(2);
}

// ---------------------------------------------------------------- input file
struct Head {                    // fixed-size header of data/<tier>.bin
  int64_t magic, N, members, hours;
  double K, lambda, bg, aK;      // diffusivity, decay, background, kiln factor
  double aT[MAXH], aC[MAXH];     // hourly traffic and crop-burning factors
  double wind[MAXM][MAXH][2];    // u, v per member and hour (uniform in space)
  double ncell[ND], popd[ND];    // cells and people per district
};
constexpr int64_t MAGIC = 0x534D4F4743415354LL;
// After Head: inflow[48][N], then N*N doubles each of traffic, kiln, crop, pop, C0,
// then N*N bytes of district mask. Row-major, row 0 = south, column 0 = west.
static inline int64_t off_inflow() { return sizeof(Head); }
static inline int64_t off_grid(int64_t N, int k) { return off_inflow() + 8 * (MAXH * N + k * N * N); }

struct Grid {                    // the tile of the domain that one worker owns
  int N = 0, i0 = 0, j0 = 0, nx = 0, ny = 0;
  std::vector<double> inflow;    // 48 x ny, for the rows of this tile
  std::vector<double> traffic, kiln, crop, pop, c0;
  std::vector<uint8_t> mask;
  void resize() {
    size_t n = (size_t)nx * ny;
    inflow.resize((size_t)MAXH * ny);
    traffic.resize(n); kiln.resize(n); crop.resize(n); pop.resize(n); c0.resize(n); mask.resize(n);
  }
};

static inline void load_full(const std::string& path, Head& h, Grid& g) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) die("cannot open " + path);
  if (fread(&h, sizeof h, 1, f) != 1 || h.magic != MAGIC) die("bad header in " + path);
  g.N = g.nx = g.ny = (int)h.N; g.resize();
  size_t n = (size_t)h.N * h.N; bool ok = true;
  auto rd = [&](std::vector<double>& v) { ok = ok && fread(v.data(), 8, v.size(), f) == v.size(); };
  rd(g.inflow); rd(g.traffic); rd(g.kiln); rd(g.crop); rd(g.pop); rd(g.c0);
  ok = ok && fread(g.mask.data(), 1, n, f) == n;
  fclose(f);
  if (!ok) die("short read in " + path);
}

// ---------------------------------------------------------------- numerics
static inline int steps_per_hour(double dx, double K) {
  double lim = 0.9 / (6.0 / dx + 4.0 * K / (dx * dx));   // |u|max + |v|max = 6 m/s
  return (int)std::ceil(3600.0 / lim - 1e-9);
}
struct Coef { real c, w, e, s, n; };      // stencil weights, constant within one hour
struct BC { bool inW, inE, inS, inN; real bg; };
static inline void hour_coef(const Head& h, int m, int hr, double dx, double dt, Coef& k, BC& b) {
  double u = h.wind[m][hr][0], v = h.wind[m][hr][1];
  double d = dt * h.K / (dx * dx), a = dt / dx;
  double up = std::max(u, 0.0) * a, um = std::max(-u, 0.0) * a;
  double vp = std::max(v, 0.0) * a, vm = std::max(-v, 0.0) * a;
  k.w = (real)(d + up); k.e = (real)(d + um); k.s = (real)(d + vp); k.n = (real)(d + vm);
  k.c = (real)(1.0 - 4.0 * d - up - um - vp - vm - h.lambda * dt);
  b = {u > 0, u < 0, v > 0, v < 0, (real)h.bg};
}
// b <- stencil(a) for cells [0,n) of one row; P is the row pitch
static inline void row_kernel(const real* __restrict a, real* __restrict b, const real* __restrict src,
                              ptrdiff_t P, int n, const Coef& k) {
  const real c = k.c, w = k.w, e = k.e, s = k.s, nn = k.n;
#pragma GCC ivdep
  for (int i = 0; i < n; i++)
    b[i] = c * a[i] + w * a[i - 1] + e * a[i + 1] + s * a[i - P] + nn * a[i + P] + src[i];
}

struct Field {                   // two padded buffers plus the per-step source
  int nx, ny; ptrdiff_t P;
  std::vector<real> A, B, S;
  Field(int nx_, int ny_) : nx(nx_), ny(ny_), P(nx_ + 2),
    A((size_t)P * (ny_ + 2)), B((size_t)P * (ny_ + 2)), S((size_t)P * (ny_ + 2)) {}
  size_t at(int r, int i) const { return (size_t)((r + 1) * P + i + 1); }
};
struct Sides { bool W, E, S, N; };   // which tile edges lie on the physical boundary

// Ghost cells of row r: background or crop-smoke inflow if the wind enters, else zero gradient.
static inline void row_ghosts(real* A, const Field& f, int r, const BC& b, const double* inflow, Sides sd) {
  real* a = A + f.at(r, 0);
  if (sd.W) a[-1] = b.inW ? b.bg : a[0];
  if (sd.E) a[f.nx] = b.inE ? (real)inflow[r] : a[f.nx - 1];
  if (sd.S && r == 0)
    for (int i = 0; i < f.nx; i++) a[i - f.P] = b.inS ? b.bg : a[i];
  if (sd.N && r == f.ny - 1)
    for (int i = 0; i < f.nx; i++) a[i + f.P] = b.inN ? b.bg : a[i];
}
static inline void source_row(Field& f, const Grid& g, const Head& h, int hr, double dt, int r) {
  const size_t o = (size_t)r * g.nx; real* s = &f.S[f.at(r, 0)];
  const double t = h.aT[hr], k = h.aK, c = h.aC[hr];
  for (int i = 0; i < g.nx; i++) s[i] = (real)(dt * (t * g.traffic[o + i] + k * g.kiln[o + i] + c * g.crop[o + i]));
}
static inline void init_row(Field& f, const Grid& g, int r) {
  for (int i = 0; i < g.nx; i++) f.A[f.at(r, i)] = (real)g.c0[(size_t)r * g.nx + i];
}

// One thread advances a whole tile nst steps. tb > 1 runs tb time levels as a skewed
// wavefront: row r at level t+1 is computed as soon as rows r-1..r+1 at level t exist.
static inline void advance(Field& f, const Coef& k, const BC& b, const double* inflow, int nst, int tb) {
  const Sides all{true, true, true, true};
  while (nst > 0) {
    int q = std::min(tb, nst);
    for (int fr = 0; fr < f.ny + q - 1; fr++)
      for (int t = std::max(0, fr - f.ny + 1); t < q && t <= fr; t++) {
        int r = fr - t;
        real* a = (t & 1) ? f.B.data() : f.A.data();
        real* d = (t & 1) ? f.A.data() : f.B.data();
        row_ghosts(a, f, r, b, inflow, all);
        row_kernel(a + f.at(r, 0), d + f.at(r, 0), &f.S[f.at(r, 0)], f.P, f.nx, k);
      }
    if (q & 1) std::swap(f.A, f.B);
    nst -= q;
  }
}

// ---------------------------------------------------------------- reductions
constexpr int NSUM = ND + ND + 2 * ND + 2;
struct HourStats {
  double sum[ND];                // sum of C per district
  double expo[ND];               // sum of C x population per district
  double cnt[2][ND];             // cells clearly above each threshold
  double near_[2];               // cells within GUARD of each threshold
  double mx[ND];                 // maximum per district
  double topv[TOPK], topi[TOPK]; // hotspot value and global cell index
};
struct Top {                     // best 20 cells; ties go to the lower global index
  double v[TOPK]; double id[TOPK];
  Top() { for (int k = 0; k < TOPK; k++) { v[k] = -1e300; id[k] = 9e15; } }
  void put(double x, double i) {
    if (x < v[TOPK - 1] || (x == v[TOPK - 1] && i > id[TOPK - 1])) return;
    int k = TOPK - 1;
    while (k > 0 && (x > v[k - 1] || (x == v[k - 1] && i < id[k - 1]))) { v[k] = v[k - 1]; id[k] = id[k - 1]; k--; }
    v[k] = x; id[k] = i;
  }
  void merge(const double* ov, const double* oi) { for (int k = 0; k < TOPK; k++) put(ov[k], oi[k]); }
};
static inline void stats_row(const real* A, const Field& f, const Grid& g, int r, double* s, double* mx, Top& top) {
  const real* a = A + f.at(r, 0); const size_t o = (size_t)r * g.nx;
  const double base = (double)(g.j0 + r) * g.N + g.i0;
  for (int i = 0; i < g.nx; i++) {
    const double c = a[i]; const int d = g.mask[o + i];
    s[d] += c; s[ND + d] += c * g.pop[o + i];
    for (int t = 0; t < 2; t++) {
      if (c > THR[t] + GUARD) s[(2 + t) * ND + d] += 1;
      if (std::fabs(c - THR[t]) <= GUARD) s[4 * ND + t] += 1;
    }
    if (c > mx[d]) mx[d] = c;
    if (c >= top.v[TOPK - 1]) top.put(c, base + i);
  }
}
// Add one hour to the 1 km map for the rows of this tile inside map row bj.
static inline void map_blockrow(const real* A, const Field& f, const Grid& g, int bj, double* acc) {
  const int bs = g.N / NB; const double w = 1.0 / ((double)bs * bs);
  int ra = std::max(bj * bs, g.j0) - g.j0, rb = std::min((bj + 1) * bs, g.j0 + g.ny) - g.j0;
  for (int r = ra; r < rb; r++) {
    const real* a = A + f.at(r, 0);
    for (int i = 0; i < g.nx;) {
      int bi = (g.i0 + i) / bs, e = std::min((bi + 1) * bs - g.i0, g.nx); double s = 0;
      for (; i < e; i++) s += a[i];
      acc[bj * NB + bi] += s * w;
    }
  }
}
static inline bool in_day(int hr, int hours) { return hours >= DAY1 ? (hr >= DAY0 && hr < DAY1) : true; }
static inline int day_len(int hours) { return hours >= DAY1 ? DAY1 - DAY0 : hours; }

// ---------------------------------------------------------------- options and results
struct Opt {
  std::string tier = "S", data = "data", out = "";
  int members = 1, hours = 48, tb = 1, groups = 0, region = 1, naive = 0;
  std::string mode = "ensemble", halo = "sync"; bool dump = false;
};
static inline Opt parse(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--dump") { o.dump = true; continue; }
    if (i + 1 >= argc) die("missing value for " + a);
    std::string v = argv[++i];
    if (a == "--tier") o.tier = v; else if (a == "--data") o.data = v; else if (a == "--out") o.out = v;
    else if (a == "--members") o.members = atoi(v.c_str()); else if (a == "--hours") o.hours = atoi(v.c_str());
    else if (a == "--tb") o.tb = atoi(v.c_str()); else if (a == "--groups") o.groups = atoi(v.c_str());
    else if (a == "--region") o.region = atoi(v.c_str()); else if (a == "--naive") o.naive = atoi(v.c_str());
    else if (a == "--mode") o.mode = v; else if (a == "--halo") o.halo = v; else die("unknown option " + a);
  }
  if (o.members < 1 || o.members > MAXM || o.hours < 1 || o.hours > MAXH || o.tb < 1) die("option out of range");
  return o;
}
struct Result {
  int M, H; std::vector<HourStats> st; std::vector<double> map; std::vector<double> fin;
  Result(int m, int h, int N, bool dump) : M(m), H(h), st((size_t)m * h), map((size_t)m * NB * NB),
    fin(dump ? (size_t)m * N * N : 0) {}
};
struct Times { double stencil = 0, source = 0, reduce = 0, halo = 0; };

// Serial driver for one member on one full-domain tile; also the body of every ensemble worker.
static inline void run_member(const Head& h, const Grid& g, int m, const Opt& o, Field& f,
                              HourStats* st, double* map, double* fin, Times& tm) {
  const double dx = DOMAIN_M / g.N; const int nst = steps_per_hour(dx, h.K); const double dt = 3600.0 / nst;
  for (int r = 0; r < g.ny; r++) init_row(f, g, r);
  std::fill(map, map + NB * NB, 0.0);
  for (int hr = 0; hr < o.hours; hr++) {
    Coef k; BC b; hour_coef(h, m, hr, dx, dt, k, b);
    double t0 = now();
    for (int r = 0; r < g.ny; r++) source_row(f, g, h, hr, dt, r);
    double t1 = now();
    advance(f, k, b, &g.inflow[(size_t)hr * g.ny], nst, o.tb);
    double t2 = now();
    HourStats& s = st[hr]; double acc[NSUM] = {0}; Top top;
    for (double& x : s.mx) x = -1e300;
    for (int r = 0; r < g.ny; r++) stats_row(f.A.data(), f, g, r, acc, s.mx, top);
    memcpy(&s, acc, sizeof acc); memcpy(s.topv, top.v, sizeof top.v); memcpy(s.topi, top.id, sizeof top.id);
    if (in_day(hr, o.hours)) for (int bj = 0; bj < NB; bj++) map_blockrow(f.A.data(), f, g, bj, map);
    double t3 = now();
    tm.source += t1 - t0; tm.stencil += t2 - t1; tm.reduce += t3 - t2;
  }
  for (int i = 0; i < NB * NB; i++) map[i] /= day_len(o.hours);
  if (fin) for (int r = 0; r < g.ny; r++) for (int i = 0; i < g.nx; i++) fin[(size_t)r * g.nx + i] = f.A[f.at(r, i)];
}

// ---------------------------------------------------------------- products (requirement R5)
static inline void write_products(const Opt& o, const Head& h, const Result& R) {
  if (o.out.empty()) return;
  auto open = [&](const char* suffix, const char* mode) {
    FILE* f = fopen((o.out + suffix).c_str(), mode);
    if (!f) die("cannot write " + o.out + suffix);
    return f;
  };
  FILE* f = open(".bin", "wb");
  int64_t hd[4] = {h.N, R.M, R.H, R.fin.empty() ? 0 : 1};
  fwrite(hd, 8, 4, f); fwrite(R.st.data(), sizeof(HourStats), R.st.size(), f);
  fwrite(R.map.data(), 8, R.map.size(), f); fwrite(R.fin.data(), 8, R.fin.size(), f); fclose(f);
  f = open("_district.csv", "w");
  fprintf(f, "member,hour,district,mean,max,pop_weighted,cells_gt150,cells_gt250\n");
  for (int m = 0; m < R.M; m++) for (int hr = 0; hr < R.H; hr++) for (int d = 0; d < ND; d++) {
    const HourStats& s = R.st[(size_t)m * R.H + hr];
    fprintf(f, "%d,%d,%d,%.3f,%.3f,%.3f,%.0f,%.0f\n", m, hr + 1, d + 1, s.sum[d] / h.ncell[d], s.mx[d],
            s.expo[d] / h.popd[d], s.cnt[0][d], s.cnt[1][d]);
  }
  fclose(f);
  f = open("_ties.csv", "w"); fprintf(f, "member,hour,near150,near250\n");   // cells too close to call
  for (int m = 0; m < R.M; m++) for (int hr = 0; hr < R.H; hr++) { const HourStats& s = R.st[(size_t)m * R.H + hr];
    fprintf(f, "%d,%d,%.0f,%.0f\n", m, hr + 1, s.near_[0], s.near_[1]); }
  fclose(f);
  f = open("_hotspots.csv", "w"); fprintf(f, "member,hour,rank,x_km,y_km,conc\n");
  for (int m = 0; m < R.M; m++) for (int hr = 0; hr < R.H; hr++) for (int k = 0; k < TOPK; k++) {
    const HourStats& s = R.st[(size_t)m * R.H + hr]; int64_t id = (int64_t)s.topi[k];
    fprintf(f, "%d,%d,%d,%.3f,%.3f,%.3f\n", m, hr + 1, k + 1, (id % h.N + .5) * 120. / h.N, (id / h.N + .5) * 120. / h.N, s.topv[k]);
  }
  fclose(f);
  f = open("_probmap.csv", "w"); fprintf(f, "x_km,y_km,p_gt150,p_gt250\n");
  for (int b = 0; b < NB * NB; b++) {
    int c[2] = {0, 0};
    for (int m = 0; m < R.M; m++) for (int t = 0; t < 2; t++) c[t] += R.map[(size_t)m * NB * NB + b] > THR[t] - GUARD;  // a tie counts as exceeding
    fprintf(f, "%.1f,%.1f,%.4f,%.4f\n", b % NB + .5, b / NB + .5, (double)c[0] / R.M, (double)c[1] / R.M);
  }
  fclose(f);
}
static inline void report(const char* ver, const Opt& o, const Head& h, int workers, double wall, double tin,
                          double tcomp, double tout, const Times& t) {
  double dx = DOMAIN_M / h.N;
  double upd = (double)h.N * h.N * steps_per_hour(dx, h.K) * o.hours * o.members;
  printf("{\"version\":\"%s\",\"tier\":\"%s\",\"N\":%d,\"members\":%d,\"hours\":%d,\"workers\":%d,\"mode\":\"%s\",\"tb\":%d,"
         "\"wall\":%.6f,\"input\":%.6f,\"compute\":%.6f,\"output\":%.6f,\"stencil\":%.6f,\"source\":%.6f,\"reduce\":%.6f,"
         "\"halo\":%.6f,\"updates\":%.0f,\"gups\":%.4f}\n", ver, o.tier.c_str(), (int)h.N, o.members, o.hours, workers,
         o.mode.c_str(), o.tb, wall, tin, tcomp, tout, t.stencil, t.source, t.reduce, t.halo, upd, upd / tcomp / 1e9);
}
