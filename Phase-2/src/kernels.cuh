// CUDA device code. No includes, so NVRTC can compile this file on its own.
#pragma once
struct KCoef { double c, w, e, s, n, bg; int inW, inE, inS, inN; };
#define K_ND 9
#define K_SEG 16          // cells handled by one thread of the reduction kernel
#define K_TX 8            // threads across a reduction block  -> 128 cells wide
#define K_TY 8            // threads down a reduction block    -> 8 rows high

// b <- stencil(a). One thread per cell; only the boundary cells take the branches.
__global__ void k_stencil(const double* __restrict__ a, double* __restrict__ b, const double* __restrict__ src,
                          const double* __restrict__ inflow, int N, KCoef k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
  if (i >= N || j >= N) return;
  long long q = (long long)j * N + i; double c = a[q];
  double w = i > 0     ? a[q - 1] : (k.inW ? k.bg : c);
  double e = i < N - 1 ? a[q + 1] : (k.inE ? inflow[j] : c);
  double s = j > 0     ? a[q - N] : (k.inS ? k.bg : c);
  double n = j < N - 1 ? a[q + N] : (k.inN ? k.bg : c);
  b[q] = k.c * c + k.w * w + k.e * e + k.s * s + k.n * n + src[q];
}
__global__ void k_source(double* __restrict__ src, const double* __restrict__ tr, const double* __restrict__ ki,
                         const double* __restrict__ cr, int n, double dt, double aT, double aK, double aC) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  src[i] = dt * (aT * tr[i] + aK * ki[i] + aC * cr[i]);
}
// Block-level reduction. Layout of each block's output: sum, expo, cnt150, cnt250 (9 each), near150, near250, max(9)
#define K_OUT (4 * K_ND + 2 + K_ND)
__global__ void k_stats(const double* __restrict__ a, const double* __restrict__ pop, const unsigned char* __restrict__ mask,
                        int N, double t0, double t1, double guard, double* __restrict__ out, double* __restrict__ tilemax) {
  __shared__ double p[K_TX * K_TY][K_OUT];
  int me = threadIdx.y * K_TX + threadIdx.x, nt = K_TX * K_TY;
  for (int m = 0; m < K_OUT; m++) p[me][m] = m < 4 * K_ND + 2 ? 0.0 : -1e300;
  int j = blockIdx.y * K_TY + threadIdx.y, i0 = (blockIdx.x * K_TX + threadIdx.x) * K_SEG;
  if (j < N) for (int i = i0; i < i0 + K_SEG && i < N; i++) {
    long long q = (long long)j * N + i; double c = a[q]; int d = mask[q];
    p[me][d] += c; p[me][K_ND + d] += c * pop[q];
    if (c > t0 + guard) p[me][2 * K_ND + d] += 1; if (c > t1 + guard) p[me][3 * K_ND + d] += 1;
    if (fabs(c - t0) <= guard) p[me][4 * K_ND] += 1; if (fabs(c - t1) <= guard) p[me][4 * K_ND + 1] += 1;
    if (c > p[me][4 * K_ND + 2 + d]) p[me][4 * K_ND + 2 + d] = c;
  }
  __syncthreads();               // all partials are complete before anyone combines them
  int b = blockIdx.y * gridDim.x + blockIdx.x;
  for (int m = me; m < K_OUT; m += nt) {       // each thread folds its own columns
    double v = p[0][m];
    for (int t = 1; t < nt; t++) v = m < 4 * K_ND + 2 ? v + p[t][m] : (p[t][m] > v ? p[t][m] : v);
    out[(long long)b * K_OUT + m] = v;
  }
  __syncthreads();
  if (me == 0) { double v = -1e300;
    for (int d = 0; d < K_ND; d++) { double x = out[(long long)b * K_OUT + 4 * K_ND + 2 + d]; if (x > v) v = x; }
    tilemax[b] = v; }
}
// Copy every cell >= cut. The cut is the 20th largest tile maximum, so the true top 20 always pass.
__global__ void k_pick(const double* __restrict__ a, int n, double cut, double* __restrict__ v, int* __restrict__ id,
                       unsigned cap, unsigned* count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n || a[i] < cut) return;
  unsigned k = atomicAdd(count, 1u); if (k < cap) { v[k] = a[i]; id[k] = i; }
}
__global__ void k_map(const double* __restrict__ a, int N, int nb, double* __restrict__ acc) {   // one thread per 1 km cell
  int b = blockIdx.x * blockDim.x + threadIdx.x; if (b >= nb * nb) return;
  int bs = N / nb, bi = b % nb, bj = b / nb; double w = 1.0 / ((double)bs * bs);
  for (int r = bj * bs; r < (bj + 1) * bs; r++) { double s = 0;
    for (int i = bi * bs; i < (bi + 1) * bs; i++) s += a[(long long)r * N + i];
    acc[b] += s * w; }
}
