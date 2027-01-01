// Memory bandwidth probe (triad, counting the write-allocate read): stream <MB per array>
#include "smog.h"
#include <omp.h>
int main(int c, char** v) { size_t n = (size_t)(c > 1 ? atof(v[1]) * 1048576 / 8 : 8388608); std::vector<double> a(n, 1), b(n, 2), d(n, 3); double best = 1e9;
  int inner = (int)std::max<size_t>(1, 33554432 / n); double *A = a.data(), *B = b.data(), *D = d.data();
  for (int r = 0; r < 8; r++) { double t = now();
#pragma omp parallel
    for (int q = 0; q < inner; q++) {
#pragma omp for schedule(static)
      for (long long i = 0; i < (long long)n; i++) A[i] = B[i] + 3.0 * D[i];
    }
    best = std::min(best, (now() - t) / inner); }
  printf("%.2f\n", 32.0 * n / best / 1e9); return A[n / 2] < 0; }
