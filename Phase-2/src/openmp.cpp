// OpenMP version. --mode domain: rows of one member shared by the team.
//                 --mode ensemble: whole members shared by the team.
// --region 0 opens a parallel region every time step (the first design, kept for the study).
#include "smog.h"
#include <omp.h>
#ifdef OWNERCHECK                 // debug build: every row must be written exactly once per step
#include <atomic>
static std::vector<std::atomic<int>> stamp(1 << 16); static std::atomic<long> dup{0}, writes{0};
#define OWN(r, t) do { if (stamp[r].exchange(t) == (t)) dup++; writes++; } while (0)
#else
#define OWN(r, t) ((void)0)
#endif

static void run_domain(const Head& h, const Grid& g, int m, const Opt& o, Field& f, HourStats* st, double* map,
                       double* fin, Times& tm) {
  const double dx = DOMAIN_M / g.N; const int nst = steps_per_hour(dx, h.K); const double dt = 3600.0 / nst;
  const int ny = g.ny; const Sides all{true, true, true, true}; int tick = 0; (void)tick;
#pragma omp parallel for schedule(static) default(none) shared(f, g) firstprivate(ny)
  for (int r = 0; r < ny; r++) init_row(f, g, r);
  std::fill(map, map + NB * NB, 0.0);
  for (int hr = 0; hr < o.hours; hr++) {
    Coef k; BC b; hour_coef(h, m, hr, dx, dt, k, b); const double* inflow = &g.inflow[(size_t)hr * ny];
    double t0 = now();
#pragma omp parallel for schedule(static) default(none) shared(f, g, h) firstprivate(ny, hr, dt)
    for (int r = 0; r < ny; r++) source_row(f, g, h, hr, dt, r);
    double t1 = now();
    auto row = [&](real* A, real* B, int r) {
      row_ghosts(A, f, r, b, inflow, all);
      row_kernel(A + f.at(r, 0), B + f.at(r, 0), &f.S[f.at(r, 0)], f.P, f.nx, k);
    };
    if (o.region) {               // one region per hour; the implicit barrier of "for" separates steps
#pragma omp parallel default(shared)
      {
        real *A = f.A.data(), *B = f.B.data();   // private: each thread swaps its own pointers
        for (int s = 0; s < nst; s++) {
#pragma omp for schedule(static)
          for (int r = 0; r < ny; r++) { OWN(r, tick + s + 1); row(A, B, r); }
          std::swap(A, B);
        }
      }
    } else {
      real *A = f.A.data(), *B = f.B.data();
      for (int s = 0; s < nst; s++) {
#pragma omp parallel for schedule(static) default(shared)
        for (int r = 0; r < ny; r++) { OWN(r, tick + s + 1); row(A, B, r); }
        std::swap(A, B);
      }
    }
    tick += nst; if (nst & 1) std::swap(f.A, f.B);
    double t2 = now();
    HourStats& s = st[hr]; double acc[NSUM] = {0}, mx[ND]; Top top; for (double& x : mx) x = -1e300;
    const bool day = in_day(hr, o.hours);
#pragma omp parallel default(shared)
    {
      Top mine;                   // private top-20, merged once per thread
#pragma omp for schedule(static) reduction(+ : acc[:NSUM]) reduction(max : mx[:ND]) nowait
      for (int r = 0; r < ny; r++) stats_row(f.A.data(), f, g, r, acc, mx, mine);
#pragma omp critical(top20)
      top.merge(mine.v, mine.id);
      if (day) {
#pragma omp for schedule(static)
        for (int bj = 0; bj < NB; bj++) map_blockrow(f.A.data(), f, g, bj, map);  // map rows are disjoint
      }
    }
    memcpy(&s, acc, sizeof acc); memcpy(s.mx, mx, sizeof mx);
    memcpy(s.topv, top.v, sizeof top.v); memcpy(s.topi, top.id, sizeof top.id);
    double t3 = now(); tm.source += t1 - t0; tm.stencil += t2 - t1; tm.reduce += t3 - t2;
  }
  for (int i = 0; i < NB * NB; i++) map[i] /= day_len(o.hours);
  if (fin) for (int r = 0; r < ny; r++) for (int i = 0; i < g.nx; i++) fin[(size_t)r * g.nx + i] = f.A[f.at(r, i)];
}

int main(int argc, char** argv) {
  double t0 = now(); Opt o = parse(argc, argv); Head h; Grid g;
  load_full(o.data + "/" + o.tier + ".bin", h, g);
  double t1 = now(); Result R(o.members, o.hours, g.N, o.dump); Times tm;
  auto fin = [&](int m) { return o.dump ? &R.fin[(size_t)m * g.N * g.N] : nullptr; };
  if (o.mode == "domain") {
    Field f(g.nx, g.ny);
    for (int m = 0; m < o.members; m++)
      run_domain(h, g, m, o, f, &R.st[(size_t)m * o.hours], &R.map[(size_t)m * NB * NB], fin(m), tm);
  } else if (o.mode == "ensemble") {
    double ts = 0, tc = 0, tr = 0;
#pragma omp parallel default(shared) reduction(max : ts, tc, tr)
    {
      Field f(g.nx, g.ny); Times t;     // each thread owns its buffers; inputs are shared read-only
#pragma omp for schedule(dynamic, 1)
      for (int m = 0; m < o.members; m++)
        run_member(h, g, m, o, f, &R.st[(size_t)m * o.hours], &R.map[(size_t)m * NB * NB], fin(m), t);
      ts = t.stencil; tc = t.source; tr = t.reduce;
    }
    tm.stencil = ts; tm.source = tc; tm.reduce = tr;
  } else die("mode must be domain or ensemble");
  double t2 = now(); write_products(o, h, R); double t3 = now();
  report("openmp", o, h, omp_get_max_threads(), t3 - t0, t1 - t0, t2 - t1, t3 - t2, tm);
#ifdef OWNERCHECK
  fprintf(stderr, "ownercheck: %ld row writes, %ld duplicates\n", writes.load(), dup.load());
  return dup.load() ? 3 : 0;
#endif
}
