#!/usr/bin/env python3
"""strata-nemochonk (ncx) を gfx1200 (RDNA4 RX 9060 XT) 向けにネイティブ ROCm 10.1 で増分ビルドする。"""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROCM = Path("/models/xestrata-amd-custom/rocm10.1/opt/rocm/core-10.1")
DEV_INC = Path("/models/strata-ncx-opt/rocm-dev/usr/include")
CLANGXX = str(ROCM / "lib/llvm/bin/amdclang++")
CLANG = str(ROCM / "lib/llvm/bin/amdclang")

REPO = Path("/models/strata-ncx-0196-opt/src/Strata")
ENG = REPO / "engine"
NC = ENG / "src/nemochonk"
NCX = NC / "ncx"
HC = ENG / "include/strata/hip_compat"
ZSTD = ENG / "third_party/zstd-dec"
BUILD = Path("/models/strata-ncx-0196-opt/build")
OBJ = BUILD / "obj"
OBJ.mkdir(parents=True, exist_ok=True)
OUT = BUILD / "strata-nemochonk"

COMMON_DEFS = [
    "-DSTRATA_USE_HIP=1",
    "-D__HIP_PLATFORM_AMD__=1",
    "-DSTRATA_WMMA_GFX11=1",
    "-DNOMINMAX",
    "-DNCX_VERSION=\"0.1.96-gfx1200-opt\"",
    "-DNCX_CPUX_HAVE_X86=1",
    "-DNC_HAVE_AVX2_TU=1",
    "-DSTRATA_SK_X86_TIERS=1",
]
COMMON_INCS = [
    f"-I{HC}", f"-I{NCX}", f"-I{NC}",
    f"-I{ENG}/include", f"-I{ENG}", f"-I{ENG}/src/quant", f"-I{ENG}/third_party/stb",
    f"-I{ZSTD}", f"-I{ZSTD}/common", f"-I{ZSTD}/decompress",
    f"-I{DEV_INC}", f"-I{ROCM}/include",
]
HIP_FLAGS = [
    "-x", "hip", "-std=c++20", "-O3", "-w",
    "--offload-arch=gfx1200",
    f"--rocm-path={ROCM}",
    f"--rocm-device-lib-path={ROCM}/lib/llvm/amdgcn/bitcode",
    "-include", "/models/strata-ncx-opt/ocml_shim.h",
    "-include", str(HC / "cuda_runtime.h"),
    "-freciprocal-math", "-ffp-contract=fast", "-fno-math-errno", "-fgpu-flush-denormals-to-zero",
]
CXX_FLAGS = [
    "-std=c++20", "-O3", "-w",
    "-include", "/models/strata-ncx-opt/ocml_shim.h",
    "-include", str(HC / "cuda_runtime.h"),
]
CPUEXP_FLAGS = [
    "-std=c++20", "-O3", "-w",
    "-DNCX_CPUX_HAVE_X86=1",
    f"-I{NCX}", f"-I{ENG}/include",
]

jobs = []
for src in [
    ZSTD / "common/debug.c", ZSTD / "common/entropy_common.c", ZSTD / "common/error_private.c",
    ZSTD / "common/fse_decompress.c", ZSTD / "common/xxhash.c", ZSTD / "common/zstd_common.c",
    ZSTD / "decompress/huf_decompress.c", ZSTD / "decompress/zstd_ddict.c",
    ZSTD / "decompress/zstd_decompress.c", ZSTD / "decompress/zstd_decompress_block.c",
]:
    jobs.append((src, [CLANG, "-O3", "-DZSTD_DISABLE_ASM=1", f"-I{ZSTD}", f"-I{ZSTD}/common", f"-I{ZSTD}/decompress", "-c", str(src)]))

for src in [
    NC / "nc_kernels.cu", NC / "nc_kquant_kernels.cu", NC / "nc_engine.cu",
    NCX / "ncx_main.cu", NCX / "ncx_kernels.cu", NCX / "ncx_vision.cu",
]:
    jobs.append((src, [CLANGXX, *HIP_FLAGS, *COMMON_DEFS, *COMMON_INCS, "-c", str(src)]))

for src in [
    NC / "nc_cpu_mxfp4.cpp", ENG / "src/spec/suffix_drafter.cpp", NC / "nc_sk_dispatch.cpp",
    NCX / "ncx_pack.cpp", NCX / "ncx_peer_hip_stub.cpp", NCX / "ncx_vision_cpu.cpp", NCX / "ncx_vision_img.cpp",
]:
    jobs.append((src, [CLANGXX, *CXX_FLAGS, *COMMON_DEFS, *COMMON_INCS, "-c", str(src)]))

jobs.append((ENG / "src/quant/sk_codecs_base.cpp", [CLANGXX, *CXX_FLAGS, "-ffp-contract=off", "-mno-avx", "-mno-avx2", "-mno-fma", "-mno-f16c", *COMMON_DEFS, *COMMON_INCS, "-c", str(ENG / "src/quant/sk_codecs_base.cpp")]))
jobs.append((NC / "nc_cpu_mxfp4_avx2.cpp", [CLANGXX, *CXX_FLAGS, "-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mtune=znver3", *COMMON_DEFS, *COMMON_INCS, "-c", str(NC / "nc_cpu_mxfp4_avx2.cpp")]))
jobs.append((ENG / "src/quant/x86/sk_codecs_avx2.cpp", [CLANGXX, *CXX_FLAGS, "-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mtune=znver3", "-ffp-contract=off", *COMMON_DEFS, *COMMON_INCS, "-c", str(ENG / "src/quant/x86/sk_codecs_avx2.cpp")]))

# ncx_cpuexp: pure C++ target without HIP headers
for src, extra in [
    (NCX / "ncx_cpu_expert.cpp", []),
    (NCX / "ncx_cpu_expert_avx2.cpp", ["-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mtune=znver3"]),
    (NCX / "ncx_cpu_expert_avx2q.cpp", ["-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mtune=znver3"]),
    (NCX / "ncx_cpu_expert_iq_avx2.cpp", ["-mavx2", "-mfma", "-mf16c", "-mbmi", "-mbmi2", "-mlzcnt", "-mtune=znver3"]),
    (NCX / "ncx_cpu_expert_avx512.cpp", ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx2", "-mfma", "-mf16c", "-mbmi2"]),
    (NCX / "ncx_cpu_expert_iq_avx512.cpp", ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx2", "-mfma", "-mf16c", "-mbmi2"]),
    (NCX / "ncx_cpu_expert_avx512vnni.cpp", ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx512vnni", "-mavx512vbmi", "-mavx2", "-mfma", "-mf16c", "-mbmi2"]),
]:
    jobs.append((src, [CLANGXX, *CPUEXP_FLAGS, *extra, "-c", str(src)]))

force = "--force" in sys.argv
hdr_mtime = max(p.stat().st_mtime for p in list(NCX.glob("*.h*")) + list(NCX.glob("*.cuh")) + list(NCX.glob("*.inc")))

def compile_one(item):
    src, cmd = item
    rel = str(src.relative_to(ENG)).replace("/", "__")
    out_o = OBJ / (rel + ".o")
    need = force or not out_o.exists() or src.stat().st_mtime > out_o.stat().st_mtime
    if not need and src.parent == NCX and hdr_mtime > out_o.stat().st_mtime:
        need = True
    if not need:
        return out_o, False
    t0 = time.monotonic()
    r = subprocess.run([*cmd, "-o", str(out_o)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"FAILED {src.name}:\n{r.stderr[-3000:]}")
    print(f"  [CC] {src.name:36s} ({time.monotonic()-t0:4.1f}s)", flush=True)
    return out_o, True

t_all = time.monotonic()
with ThreadPoolExecutor(max_workers=4) as ex:
    results = list(ex.map(compile_one, jobs))

# Mirror CMakeLists.txt: archive nemochonk_core, ncx_zstd, ncx_cpuexp as static libs so unreferenced TUs (nc_engine.cu) do not collide!
rebuilt = sum(1 for _, c in results if c)
if rebuilt or not OUT.exists() or force:
    ncx_direct, core_objs = [], []
    for (src, _), (o, _) in zip(jobs, results):
        if src.name in ("ncx_main.cu", "ncx_kernels.cu", "ncx_vision.cu", "ncx_pack.cpp", "ncx_peer_hip_stub.cpp", "ncx_vision_cpu.cpp", "ncx_vision_img.cpp"):
            ncx_direct.append(str(o))
        else:
            core_objs.append(str(o))
    libcore = BUILD / "libcore_all.a"
    if libcore.exists(): libcore.unlink()
    subprocess.run(["ar", "rcs", str(libcore), *core_objs], check=True)
    print(f"Linking {OUT} ({rebuilt} TUs compiled)...", flush=True)
    t_l = time.monotonic()
    link_cmd = [
        CLANGXX, "--hip-link", "--offload-arch=gfx1200",
        f"--rocm-path={ROCM}",
        *ncx_direct, str(libcore),
        f"-L{ROCM}/lib",
        f"-Wl,-rpath,{ROCM}/lib:/models/strata-0.1.94-bench/nemochonk",
        "-lamdhip64", "-lhipblas", "-lpthread", "-ldl", "-lm",
        "-o", str(OUT),
    ]
    r = subprocess.run(link_cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"LINK FAILED:\n{r.stderr[-3000:]}")
    print(f"Linked {OUT} in {time.monotonic()-t_l:.1f}s (total {time.monotonic()-t_all:.1f}s)", flush=True)
else:
    print("Up to date!", flush=True)
