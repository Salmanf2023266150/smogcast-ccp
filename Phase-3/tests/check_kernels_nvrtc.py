"""Compile src/kernels.cuh with NVIDIA's real device compiler (NVRTC). Needs no GPU.
pip install nvidia-cuda-nvrtc-cu12 ; python tests/check_kernels_nvrtc.py [folder containing nvrtc64_120_0.dll]"""
import ctypes as C, glob, os, site, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dirs = [sys.argv[1]] if len(sys.argv) > 1 else site.getsitepackages()
hits = [p for d in dirs for p in glob.glob(d + "/**/nvrtc64_*_0.dll", recursive=True) + glob.glob(d + "/**/libnvrtc.so*", recursive=True)]
if not hits: sys.exit("NVRTC library not found")
if os.name == "nt":
    d = os.path.dirname(os.path.abspath(hits[0])); os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
L = C.CDLL(os.path.abspath(hits[0])); src = open(root + "/src/kernels.cuh").read().replace("#pragma once", ""); p = C.c_void_p()
assert L.nvrtcCreateProgram(C.byref(p), src.encode(), b"kernels.cuh", 0, None, None) == 0
names = [b"k_stencil", b"k_source", b"k_stats", b"k_pick", b"k_map"]
for n in names: L.nvrtcAddNameExpression(p, n)
opt = (C.c_char_p * 3)(b"--std=c++17", b"--fmad=false", b"--gpu-architecture=compute_60"); rc = L.nvrtcCompileProgram(p, 3, opt)
n = C.c_size_t(); L.nvrtcGetProgramLogSize(p, C.byref(n)); log = C.create_string_buffer(n.value); L.nvrtcGetProgramLog(p, log)
v = (C.c_int(), C.c_int()); L.nvrtcVersion(C.byref(v[0]), C.byref(v[1])); print(f"NVRTC {v[0].value}.{v[1].value}: return code {rc}"); print(log.value.decode().strip())
if rc: sys.exit(1)
L.nvrtcGetPTXSize(p, C.byref(n)); ptx = C.create_string_buffer(n.value); L.nvrtcGetPTX(p, ptx); t = ptx.value.decode()
print("PASS: PTX has", t.count(".visible .entry"), "kernels,", t.count("fma.rn.f64") + t.count("fma.rn"), "fused multiply-adds")
