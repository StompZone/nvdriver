#!/usr/bin/env python3
"""Self-contained PTX JIT Tensor Core FP16->FP32 vs FP16->FP16 accumulate benchmark (#173).

Uses only Python ctypes + libcuda.so.1 (no nvcc/PyTorch/cuBLAS required) so it runs
directly inside lightweight VFIO KVM guests and bare-metal hosts to measure whether
SM Speed-Select FP32-accumulate Tensor Core throughput is half-rate (~0.5x FP16-acc)
or full-rate (~1.0x FP16-acc).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from ctypes import byref, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_void_p

CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
CU_JIT_ERROR_LOG_BUFFER = 5
CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6


def load_cuda() -> ctypes.CDLL:
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("libcuda.so.1 not found")


def ck(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUDA error {rc}")


def ptx_version_for_sm(sm: int) -> str:
    if sm >= 90:
        return "8.0"
    if sm >= 89:
        return "7.8"
    if sm >= 80:
        return "7.5"
    raise RuntimeError(f"mma.sync.aligned.m16n8k16 requires sm_80+ (got sm_{sm})")


def build_mma_ptx(sm: int, fp32_acc: bool, inner_unroll: int = 16) -> bytes:
    ptx_ver = ptx_version_for_sm(sm)
    target = f"sm_{sm}"
    if fp32_acc:
        # 4 independent accumulators per warp to hide MMA pipeline latency.
        mma_lines = []
        for _ in range(inner_unroll):
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f0, %f1, %f2, %f3}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f0, %f1, %f2, %f3};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f4, %f5, %f6, %f7}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f4, %f5, %f6, %f7};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f8, %f9, %f10, %f11}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f8, %f9, %f10, %f11};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%f12, %f13, %f14, %f15}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%f12, %f13, %f14, %f15};"
            )
        body = "\n".join(mma_lines)
        ptx = f"""\
.version {ptx_ver}
.target {target}
.address_size 64

.visible .entry mma_bench(
    .param .u64 out_ptr,
    .param .u32 iters
)
{{
    .reg .pred %p<2>;
    .reg .b32 %a<6>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r6, [iters];
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    // Non-zero packed FP16 inputs (0.25h, 0.25h = 0x34003400) so MMA cannot short-circuit.
    mov.b32 %a0, 0x34003400;
    mov.b32 %a1, 0x34003400;
    mov.b32 %a2, 0x34003400;
    mov.b32 %a3, 0x34003400;
    mov.b32 %a4, 0x34003400;
    mov.b32 %a5, 0x34003400;

    mov.f32 %f0, 0f3f800000; mov.f32 %f1, 0f3f800000; mov.f32 %f2, 0f3f800000; mov.f32 %f3, 0f3f800000;
    mov.f32 %f4, 0f3f800000; mov.f32 %f5, 0f3f800000; mov.f32 %f6, 0f3f800000; mov.f32 %f7, 0f3f800000;
    mov.f32 %f8, 0f3f800000; mov.f32 %f9, 0f3f800000; mov.f32 %f10, 0f3f800000; mov.f32 %f11, 0f3f800000;
    mov.f32 %f12, 0f3f800000; mov.f32 %f13, 0f3f800000; mov.f32 %f14, 0f3f800000; mov.f32 %f15, 0f3f800000;

    mov.u32 %r11, 0;
LOOP:
    setp.ge.u32 %p0, %r11, %r6;
    @%p0 bra DONE;
{body}
    add.u32 %r11, %r11, 1;
    bra LOOP;
DONE:
    add.f32 %f16, %f0, %f4;
    add.f32 %f17, %f8, %f12;
    add.f32 %f16, %f16, %f17;
    mul.wide.u32 %rd1, %r10, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.f32 [%rd2], %f16;
    ret;
}}
"""
    else:
        mma_lines = []
        for _ in range(inner_unroll):
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c0, %c1}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c0, %c1};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c2, %c3}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c2, %c3};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c4, %c5}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c4, %c5};"
            )
            mma_lines.append(
                "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%c6, %c7}, {%a0, %a1, %a2, %a3}, {%a4, %a5}, {%c6, %c7};"
            )
        body = "\n".join(mma_lines)
        ptx = f"""\
.version {ptx_ver}
.target {target}
.address_size 64

.visible .entry mma_bench(
    .param .u64 out_ptr,
    .param .u32 iters
)
{{
    .reg .pred %p<2>;
    .reg .b32 %a<6>;
    .reg .b32 %c<10>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r6, [iters];
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mov.b32 %a0, 0x34003400;
    mov.b32 %a1, 0x34003400;
    mov.b32 %a2, 0x34003400;
    mov.b32 %a3, 0x34003400;
    mov.b32 %a4, 0x34003400;
    mov.b32 %a5, 0x34003400;

    mov.b32 %c0, 0x3c003c00; mov.b32 %c1, 0x3c003c00;
    mov.b32 %c2, 0x3c003c00; mov.b32 %c3, 0x3c003c00;
    mov.b32 %c4, 0x3c003c00; mov.b32 %c5, 0x3c003c00;
    mov.b32 %c6, 0x3c003c00; mov.b32 %c7, 0x3c003c00;

    mov.u32 %r11, 0;
LOOP:
    setp.ge.u32 %p0, %r11, %r6;
    @%p0 bra DONE;
{body}
    add.u32 %r11, %r11, 1;
    bra LOOP;
DONE:
    xor.b32 %c8, %c0, %c2;
    xor.b32 %c9, %c4, %c6;
    xor.b32 %c8, %c8, %c9;
    mul.wide.u32 %rd1, %r10, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.b32 [%rd2], %c8;
    ret;
}}
"""
    return ptx.encode("ascii") + b"\x00"


def run_kernel(
    cu: ctypes.CDLL,
    ptx: bytes,
    d_out: c_uint64,
    grid_x: int,
    block_x: int,
    iters: int,
    inner_unroll: int,
    repeats: int,
) -> dict[str, float]:
    mod = c_void_p()
    err_buf = ctypes.create_string_buffer(4096)
    opts = (c_int * 2)(CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
    vals = (c_void_p * 2)(ctypes.cast(err_buf, c_void_p), c_void_p(len(err_buf)))
    rc = cu.cuModuleLoadDataEx(byref(mod), c_char_p(ptx), 2, opts, vals)
    if rc != 0:
        msg = err_buf.value.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"cuModuleLoadDataEx failed with CUDA error {rc}: {msg}")
    fn = c_void_p()
    try:
        ck(cu.cuModuleGetFunction(byref(fn), mod, b"mma_bench"), "cuModuleGetFunction")

        p_out = c_uint64(d_out.value)
        p_iters = c_uint(iters)
        params = (c_void_p * 2)(ctypes.addressof(p_out), ctypes.addressof(p_iters))

        # Warmup launch
        ck(
            cu.cuLaunchKernel(
                fn, grid_x, 1, 1, block_x, 1, 1, 0, c_void_p(0), params, c_void_p(0)
            ),
            "cuLaunchKernel(warmup)",
        )
        ck(cu.cuCtxSynchronize(), "cuCtxSynchronize(warmup)")

        warps = grid_x * (block_x // 32)
        # 4 independent mma instructions per unroll step, each 2 * 16 * 8 * 16 = 4096 FLOPs per warp
        flops_per_run = warps * iters * inner_unroll * 4 * 4096

        times_s: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            ck(
                cu.cuLaunchKernel(
                    fn, grid_x, 1, 1, block_x, 1, 1, 0, c_void_p(0), params, c_void_p(0)
                ),
                "cuLaunchKernel",
            )
            ck(cu.cuCtxSynchronize(), "cuCtxSynchronize")
            times_s.append(time.perf_counter() - t0)
    finally:
        ck(cu.cuModuleUnload(mod), "cuModuleUnload")
    times_s.sort()
    median_s = times_s[len(times_s) // 2]
    best_s = times_s[0]
    return {
        "median_ms": round(median_s * 1e3, 3),
        "best_ms": round(best_s * 1e3, 3),
        "median_tflops": round((flops_per_run / median_s) / 1e12, 3),
        "best_tflops": round((flops_per_run / best_s) / 1e12, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--iters", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if args.iters < 1 or args.repeats < 1:
        raise ValueError("--iters and --repeats must be >= 1")

    cu = load_cuda()
    cu.cuInit.argtypes = [c_uint]
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
    cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, c_int, c_int]
    cu.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(c_int), c_int, c_int]
    cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(c_void_p), c_uint, c_int]
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_uint64), c_size_t]
    cu.cuMemFree_v2.argtypes = [c_uint64]
    cu.cuModuleLoadDataEx.argtypes = [
        ctypes.POINTER(c_void_p),
        c_char_p,
        c_uint,
        ctypes.POINTER(c_int),
        ctypes.POINTER(c_void_p),
    ]
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_void_p), c_void_p, c_char_p]
    cu.cuLaunchKernel.argtypes = [
        c_void_p,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, c_void_p, ctypes.POINTER(c_void_p), c_void_p,
    ]
    cu.cuModuleUnload.argtypes = [c_void_p]
    cu.cuCtxDestroy_v2.argtypes = [c_void_p]

    ck(cu.cuInit(0), "cuInit")
    dev = c_int()
    ck(cu.cuDeviceGet(byref(dev), args.device), "cuDeviceGet")
    name_buf = ctypes.create_string_buffer(256)
    ck(cu.cuDeviceGetName(name_buf, len(name_buf), dev), "cuDeviceGetName")

    sm_count = c_int()
    cc_maj = c_int()
    cc_min = c_int()
    ck(cu.cuDeviceGetAttribute(byref(sm_count), CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "attr(sm)")
    ck(cu.cuDeviceGetAttribute(byref(cc_maj), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "attr(maj)")
    ck(cu.cuDeviceGetAttribute(byref(cc_min), CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "attr(min)")
    sm = cc_maj.value * 10 + cc_min.value

    ctx = c_void_p()
    ck(cu.cuCtxCreate_v2(byref(ctx), 0, dev), "cuCtxCreate_v2")
    try:
        grid_x = max(sm_count.value * 16, 64)
        block_x = 256
        out_bytes = grid_x * block_x * 4
        d_out = c_uint64()
        ck(cu.cuMemAlloc_v2(byref(d_out), out_bytes), "cuMemAlloc_v2")
        try:
            inner_unroll = 16
            fp32 = run_kernel(
                cu, build_mma_ptx(sm, True, inner_unroll), d_out, grid_x, block_x,
                args.iters, inner_unroll, args.repeats,
            )
            fp16 = run_kernel(
                cu, build_mma_ptx(sm, False, inner_unroll), d_out, grid_x, block_x,
                args.iters, inner_unroll, args.repeats,
            )
        finally:
            cu.cuMemFree_v2(d_out)
    finally:
        cu.cuCtxDestroy_v2(ctx)

    ratio = fp32["median_tflops"] / fp16["median_tflops"] if fp16["median_tflops"] > 0 else 0.0
    if not math.isfinite(ratio):
        ratio = 0.0
    report = {
        "device": name_buf.value.decode("utf-8", errors="replace"),
        "sm": f"sm_{sm}",
        "sm_count": sm_count.value,
        "fp16_to_fp32_acc": fp32,
        "fp16_to_fp16_acc": fp16,
        "fp32_to_fp16_ratio": round(ratio, 3),
        "inferred_rate": "full" if ratio >= 0.78 else "half",
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
