// Serial baseline. --tb k enables temporal blocking (Phase 3); the default tb=1 is the plain sweep.
#include "smog.h"
int main(int argc, char** argv) {
  double t0 = now(); Opt o = parse(argc, argv); o.mode = "serial"; Head h; Grid g;
  load_full(o.data + "/" + o.tier + ".bin", h, g);
  double t1 = now(); Result R(o.members, o.hours, g.N, o.dump); Field f(g.nx, g.ny); Times tm;
  for (int m = 0; m < o.members; m++)
    run_member(h, g, m, o, f, &R.st[(size_t)m * o.hours], &R.map[(size_t)m * NB * NB],
               o.dump ? &R.fin[(size_t)m * g.N * g.N] : nullptr, tm);
  double t2 = now(); write_products(o, h, R); double t3 = now();
  report("serial", o, h, 1, t3 - t0, t1 - t0, t2 - t1, t3 - t2, tm);
}
