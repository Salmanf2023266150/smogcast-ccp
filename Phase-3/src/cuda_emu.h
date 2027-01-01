// Host stand-in for the small part of CUDA this project uses, so kernel LOGIC can be
// tested on a PC without an NVIDIA GPU. It is a correctness tool only: its timings mean nothing.
// __syncthreads() is real here: each thread of a block is a Windows fiber.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <cmath>
#define __global__ static
#define __shared__ static
#define __restrict__ __restrict
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
static dim3 blockIdx, threadIdx, blockDim, gridDim;
typedef int cudaError_t; enum { cudaSuccess = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
static inline const char* cudaGetErrorString(cudaError_t) { return "emulated error"; }
static inline cudaError_t cudaGetLastError() { return 0; }
static inline cudaError_t cudaMalloc(void** p, size_t n) { *p = malloc(n); if (*p) memset(*p, 0xA5, n); return *p ? 0 : 2; }
static inline cudaError_t cudaFree(void* p) { free(p); return 0; }
static inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, int) { memcpy(d, s, n); return 0; }
static inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return 0; }
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
static inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
namespace emu {
static void* mainf; static std::vector<void*> fib; static std::vector<char> done; static std::function<void()> body;
static void CALLBACK proc(void* p) { size_t i = (size_t)p; for (;;) { body(); done[i] = 1; SwitchToFiber(mainf); } }
template <class F> void launch(dim3 g, dim3 b, bool sync, F k) {
  gridDim = g; blockDim = b; const size_t nt = (size_t)b.x * b.y;
  if (sync) { if (!mainf) mainf = ConvertThreadToFiber(nullptr); body = k; done.resize(std::max(done.size(), nt));
    while (fib.size() < nt) fib.push_back(CreateFiber(64 << 10, proc, (void*)fib.size())); }
  for (unsigned y = 0; y < g.y; y++) for (unsigned x = 0; x < g.x; x++) {
    blockIdx = dim3(x, y);
    if (!sync) { for (unsigned v = 0; v < b.y; v++) for (unsigned u = 0; u < b.x; u++) { threadIdx = dim3(u, v); k(); } continue; }
    std::fill(done.begin(), done.end(), 0); size_t left = nt;
    while (left) for (size_t t = 0; t < nt; t++) if (!done[t]) { threadIdx = dim3(t % b.x, t / b.x); SwitchToFiber(fib[t]); left -= done[t]; }
  }
}
}
static inline void __syncthreads() { SwitchToFiber(emu::mainf); }
#define LAUNCH(k, g, b, ...) emu::launch(g, b, false, [&] { k(__VA_ARGS__); })
#define LAUNCH_SYNC(k, g, b, ...) emu::launch(g, b, true, [&] { k(__VA_ARGS__); })
