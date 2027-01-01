// MPI version. The P ranks are split into G groups (--groups). Groups share out the
// members; the ranks inside a group split the grid into 2D blocks with halo exchange.
//   G = P  pure ensemble distribution (default)     G = 1  pure domain decomposition
// --halo sync | overlap | ssend  (ssend = synchronous sends, the deadlock test)
#include <mpi.h>
#include "smog.h"

static void read_tile(const std::string& path, MPI_Comm c, Grid& g) {   // collective MPI-IO
  MPI_File f;
  if (MPI_File_open(c, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &f) != MPI_SUCCESS) {
    fprintf(stderr, "MPI_File_open failed\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
  auto get = [&](void* buf, MPI_Datatype et, int rows, int64_t off, int nx, int i0, int j0, int nr) {
    int gs[2] = {rows, g.N}, ls[2] = {nr, nx}, st[2] = {j0, i0}; MPI_Datatype t;
    MPI_Type_create_subarray(2, gs, ls, st, MPI_ORDER_C, et, &t); MPI_Type_commit(&t);
    MPI_File_set_view(f, off, et, t, "native", MPI_INFO_NULL);
    MPI_File_read_all(f, buf, nx * nr, et, MPI_STATUS_IGNORE); MPI_Type_free(&t);
  };
  get(g.inflow.data(), MPI_DOUBLE, MAXH, off_inflow(), g.ny, g.j0, 0, MAXH);
  std::vector<double>* v[5] = {&g.traffic, &g.kiln, &g.crop, &g.pop, &g.c0};
  for (int k = 0; k < 5; k++) get(v[k]->data(), MPI_DOUBLE, g.N, off_grid(g.N, k), g.nx, g.i0, g.j0, g.ny);
  get(g.mask.data(), MPI_UNSIGNED_CHAR, g.N, off_grid(g.N, 5), g.nx, g.i0, g.j0, g.ny);
  MPI_File_close(&f);
}

struct Halo {                       // one-cell faces; the 5-point stencil needs no corners
  MPI_Comm c; int W, E, S, N; MPI_Datatype row, col; MPI_Request rq[8]; bool ssend;
  void post(real* A, const Field& f) {
    real* p[4] = {&A[f.at(0, 0)], &A[f.at(0, f.nx - 1)], &A[f.at(0, 0)], &A[f.at(f.ny - 1, 0)]};
    real* q[4] = {&A[f.at(0, -1)], &A[f.at(0, f.nx)], &A[f.at(-1, 0)], &A[f.at(f.ny, 0)]};
    int nb[4] = {W, E, S, N}; MPI_Datatype ty[4] = {col, col, row, row};
    for (int k = 0; k < 4; k++) MPI_Irecv(q[k], 1, ty[k], nb[k], k ^ 1, c, &rq[k]);   // receives first
    for (int k = 0; k < 4; k++) (ssend ? MPI_Issend : MPI_Isend)(p[k], 1, ty[k], nb[k], k, c, &rq[4 + k]);
  }
  void wait() { MPI_Waitall(8, rq, MPI_STATUSES_IGNORE); }
};

static void run_tiled(const Head& h, const Grid& g, int m, const Opt& o, Field& f, Halo& x, HourStats* st,
                      double* map, double* fin, Times& tm) {
  int rk, sz; MPI_Comm_rank(x.c, &rk); MPI_Comm_size(x.c, &sz);
  const double dx = DOMAIN_M / g.N; const int nst = steps_per_hour(dx, h.K); const double dt = 3600.0 / nst;
  const Sides sd{x.W == MPI_PROC_NULL, x.E == MPI_PROC_NULL, x.S == MPI_PROC_NULL, x.N == MPI_PROC_NULL};
  const int nx = g.nx, ny = g.ny; const bool overlap = o.halo == "overlap";
  for (int r = 0; r < ny; r++) init_row(f, g, r);
  std::vector<double> acc1(NB * NB, 0.0), tv(rk ? 0 : sz * TOPK), ti(rk ? 0 : sz * TOPK);
  for (int hr = 0; hr < o.hours; hr++) {
    Coef k; BC b; hour_coef(h, m, hr, dx, dt, k, b); const double* inflow = &g.inflow[(size_t)hr * ny];
    double t0 = now(); for (int r = 0; r < ny; r++) source_row(f, g, h, hr, dt, r); tm.source += now() - t0;
    auto seg = [&](int r, int i, int n) {
      if (n > 0) row_kernel(&f.A[f.at(r, i)], &f.B[f.at(r, i)], &f.S[f.at(r, i)], f.P, n, k); };
    t0 = now(); double th = 0;
    for (int s = 0; s < nst; s++) {
      double a = MPI_Wtime(); x.post(f.A.data(), f);
      if (!overlap) x.wait();
      th += MPI_Wtime() - a;
      for (int r = 0; r < ny; r++) row_ghosts(f.A.data(), f, r, b, inflow, sd);
      if (overlap) {                // interior while messages travel, then the four edges
        for (int r = 1; r < ny - 1; r++) seg(r, 1, nx - 2);
        a = MPI_Wtime(); x.wait(); th += MPI_Wtime() - a;
        seg(0, 0, nx); if (ny > 1) seg(ny - 1, 0, nx);
        for (int r = 1; r < ny - 1; r++) { seg(r, 0, 1); if (nx > 1) seg(r, nx - 1, 1); }
      } else for (int r = 0; r < ny; r++) seg(r, 0, nx);
      std::swap(f.A, f.B);
    }
    tm.stencil += now() - t0 - th; tm.halo += th;
    t0 = now(); HourStats s{}; double acc[NSUM] = {0}, mx[ND]; Top top; for (double& q : mx) q = -1e300;
    for (int r = 0; r < ny; r++) stats_row(f.A.data(), f, g, r, acc, mx, top);
    if (in_day(hr, o.hours))
      for (int bj = g.j0 / (g.N / NB); bj <= (g.j0 + ny - 1) / (g.N / NB); bj++) map_blockrow(f.A.data(), f, g, bj, acc1.data());
    MPI_Reduce(acc, &s, NSUM, MPI_DOUBLE, MPI_SUM, 0, x.c);      // Head of HourStats is the summed part
    MPI_Reduce(mx, s.mx, ND, MPI_DOUBLE, MPI_MAX, 0, x.c);
    MPI_Gather(top.v, TOPK, MPI_DOUBLE, tv.data(), TOPK, MPI_DOUBLE, 0, x.c);
    MPI_Gather(top.id, TOPK, MPI_DOUBLE, ti.data(), TOPK, MPI_DOUBLE, 0, x.c);
    if (!rk) {
      Top all; for (int q = 0; q < sz; q++) all.merge(&tv[q * TOPK], &ti[q * TOPK]);
      memcpy(s.topv, all.v, sizeof all.v); memcpy(s.topi, all.id, sizeof all.id); st[hr] = s;
    }
    tm.reduce += now() - t0;
  }
  MPI_Reduce(acc1.data(), map, NB * NB, MPI_DOUBLE, MPI_SUM, 0, x.c);
  if (!rk) for (int i = 0; i < NB * NB; i++) map[i] /= day_len(o.hours);
  if (o.dump) {                     // tests only: collect the final field on the group root
    std::vector<double> mine((size_t)nx * ny);
    for (int r = 0; r < ny; r++) for (int i = 0; i < nx; i++) mine[(size_t)r * nx + i] = f.A[f.at(r, i)];
    int box[4] = {g.i0, g.j0, nx, ny};
    if (rk) { MPI_Send(box, 4, MPI_INT, 0, 90, x.c); MPI_Send(mine.data(), nx * ny, MPI_DOUBLE, 0, 91, x.c); }
    else for (int q = 0; q < sz; q++) {
      if (q) { MPI_Recv(box, 4, MPI_INT, q, 90, x.c, MPI_STATUS_IGNORE); mine.resize((size_t)box[2] * box[3]);
               MPI_Recv(mine.data(), box[2] * box[3], MPI_DOUBLE, q, 91, x.c, MPI_STATUS_IGNORE); }
      for (int r = 0; r < box[3]; r++)
        memcpy(&fin[(size_t)(box[1] + r) * g.N + box[0]], &mine[(size_t)r * box[2]], 8 * (size_t)box[2]);
    }
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv); int wr, P; MPI_Comm_rank(MPI_COMM_WORLD, &wr); MPI_Comm_size(MPI_COMM_WORLD, &P);
  MPI_Barrier(MPI_COMM_WORLD); double t0 = now(); Opt o = parse(argc, argv); Head h;
  const int G = o.groups ? o.groups : P, M = o.members;
  if (G < 1 || G > P) { if (!wr) fprintf(stderr, "ERROR: need 1 <= groups <= ranks\n"); MPI_Abort(MPI_COMM_WORLD, 2); }
  const std::string path = o.data + "/" + o.tier + ".bin";
  if (!wr) { FILE* f = fopen(path.c_str(), "rb");
    if (!f || fread(&h, sizeof h, 1, f) != 1 || h.magic != MAGIC) { fprintf(stderr, "ERROR: bad input %s\n", path.c_str()); MPI_Abort(MPI_COMM_WORLD, 2); }
    fclose(f); }
  MPI_Bcast(&h, sizeof h, MPI_BYTE, 0, MPI_COMM_WORLD);
  const int gid = (int)((int64_t)wr * G / P); MPI_Comm gc; MPI_Comm_split(MPI_COMM_WORLD, gid, wr, &gc);
  int gs; MPI_Comm_size(gc, &gs); int dims[2] = {0, 0}, per[2] = {0, 0}, co[2], gr; MPI_Dims_create(gs, 2, dims);
  Halo x; MPI_Cart_create(gc, 2, dims, per, 0, &x.c); MPI_Comm_rank(x.c, &gr); MPI_Cart_coords(x.c, gr, 2, co);
  MPI_Cart_shift(x.c, 0, 1, &x.S, &x.N); MPI_Cart_shift(x.c, 1, 1, &x.W, &x.E); x.ssend = o.halo == "ssend";
  Grid g; g.N = (int)h.N;
  auto cut = [&](int k, int n) { return (int)((int64_t)k * g.N / n); };     // uneven splits differ by one row
  g.j0 = cut(co[0], dims[0]); g.ny = cut(co[0] + 1, dims[0]) - g.j0;
  g.i0 = cut(co[1], dims[1]); g.nx = cut(co[1] + 1, dims[1]) - g.i0;
  g.resize(); read_tile(path, x.c, g); double t1 = now();
  Field f(g.nx, g.ny); const MPI_Datatype mr = sizeof(real) == 8 ? MPI_DOUBLE : MPI_FLOAT;
  MPI_Type_contiguous(g.nx, mr, &x.row); MPI_Type_commit(&x.row);
  MPI_Type_vector(g.ny, 1, (int)f.P, mr, &x.col); MPI_Type_commit(&x.col);
  const int m0 = (int)((int64_t)gid * M / G), m1 = (int)((int64_t)(gid + 1) * M / G), mine = m1 - m0;
  const bool lead = gr == 0; Result L(lead ? mine : 0, o.hours, g.N, o.dump); Times tm;
  for (int q = 0; q < mine; q++) {
    HourStats* st = lead ? &L.st[(size_t)q * o.hours] : nullptr; double* mp = lead ? &L.map[(size_t)q * NB * NB] : nullptr;
    double* fi = lead && o.dump ? &L.fin[(size_t)q * g.N * g.N] : nullptr;
    if (gs == 1) run_member(h, g, m0 + q, o, f, st, mp, fi, tm); else run_tiled(h, g, m0 + q, o, f, x, st, mp, fi, tm);
  }
  // group leaders send whole members to world rank 0, in member order
  MPI_Comm lc; MPI_Comm_split(MPI_COMM_WORLD, lead ? 0 : MPI_UNDEFINED, wr, &lc); Result R(wr ? 0 : M, o.hours, g.N, o.dump);
  if (lead) {
    auto coll = [&](const double* s, double* r, int64_t per_m) {
      MPI_Datatype t; MPI_Type_contiguous((int)per_m, MPI_DOUBLE, &t); MPI_Type_commit(&t);
      std::vector<int> n(G), d(G); for (int q = 0; q < G; q++) { d[q] = (int)((int64_t)q * M / G); n[q] = (int)((int64_t)(q + 1) * M / G) - d[q]; }
      MPI_Gatherv(s, mine, t, r, n.data(), d.data(), t, 0, lc); MPI_Type_free(&t); };
    coll((double*)L.st.data(), (double*)R.st.data(), o.hours * (int64_t)(sizeof(HourStats) / 8));
    coll(L.map.data(), R.map.data(), NB * NB);
    if (o.dump) coll(L.fin.data(), R.fin.data(), (int64_t)g.N * g.N);
    MPI_Comm_free(&lc);
  }
  MPI_Barrier(MPI_COMM_WORLD); double t2 = now(); if (!wr) write_products(o, h, R); double t3 = now();
  double a[4] = {tm.stencil, tm.source, tm.reduce, tm.halo}, b[4]; MPI_Reduce(a, b, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  tm.stencil = b[0]; tm.source = b[1]; tm.reduce = b[2]; tm.halo = b[3];
  o.mode = "g" + std::to_string(G) + "-" + o.halo; if (!wr) report("mpi", o, h, P, t3 - t0, t1 - t0, t2 - t1, t3 - t2, tm);
  MPI_Type_free(&x.row); MPI_Type_free(&x.col); MPI_Comm_free(&x.c); MPI_Comm_free(&gc); MPI_Finalize();
}
