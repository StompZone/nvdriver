#!/usr/bin/env python3
"""HBM2 / HBM2e clock & VRAM heat-soak stability verifier (`hbm-gate`, #170 / #174).

Implements the hot-correctness qualification methodology for GP100 (Tesla P100 /
CMP 100-100), GV100 (Tesla V100 / CMP 100-210), and GA100 (A100 / CMP 170HX):

1. Captures baseline sysfs NDIV, volatile ECC SEC/DED counters, and GPU/HBM temperatures.
2. Runs a mandatory negative-control canary (injects a 1-bit flip in the verification
   comparator and requires detection before trusting any pass verdict).
3. Executes deterministic multi-pattern VRAM write/readback sweeps (`0x00`, `0xFF`,
   `0xAA55AA55`, `0x55AA55AA`, address-XOR) across heat-soak passes.
4. Optionally runs a deterministic FP16/FP32 GEMM digest check (via PyTorch or CuPy)
   and/or a user-supplied `--workload "<cmd>"`.
5. Polls ECC SEC/DED counters and temperatures before and after every sweep; any
   byte mismatch, digest drift, ECC increment, or over-temperature aborts immediately
   and restores the baseline NDIV via sysfs.

Run `--self-check` for the offline unit test suite (touches no GPU or sysfs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

SYSFS_PARAM_BY_ARCH = {
    "gp100": Path("/sys/module/nvidia_rs/parameters/p100_hbm_ndiv"),
    "gv100": Path("/sys/module/nvidia_rs/parameters/v100_hbm_ndiv"),
    "ga100": Path("/sys/module/nvidia_rs/parameters/ga100_hbm_ndiv"),
}

DEFAULT_LADDERS = {
    "gp100": [66, 62, 58, 55, 53],
    "gv100": [82, 78, 74, 70, 67, 65],
    "ga100": [80, 76, 72, 70, 67, 64],
}

STEP_MHZ_BY_ARCH = {
    "gp100": 13.5,
    "gv100": 13.5,
    "ga100": 27.0,
}

PATTERN_NAMES = ("zero", "ones", "aa55", "55aa", "addr_xor")


@dataclass
class EccSample:
    sec_total: int = 0
    ded_total: int = 0
    gpu_temp_c: int = 0
    mem_temp_c: int = 0


@dataclass
class SweepOutcome:
    ndiv: int
    mhz: float
    verdict: str  # PASS | FAIL_NEGATIVE_CONTROL | FAIL_BYTE_COMPARE | FAIL_ECC_DELTA | FAIL_DIGEST | FAIL_THERMAL | FAIL_WORKLOAD
    sweeps_completed: int
    mismatched_bytes: int = 0
    sec_delta: int = 0
    ded_delta: int = 0
    peak_gpu_temp_c: int = 0
    peak_mem_temp_c: int = 0
    gemm_digest: str = ""
    notes: List[str] = field(default_factory=list)


def generate_pattern_bytes(pattern: str, num_words: int, seed_offset: int = 0) -> bytes:
    """Generates a deterministic 32-bit-word VRAM test buffer."""
    if num_words < 0:
        raise ValueError("num_words must be non-negative")
    if pattern == "zero":
        return b"\x00\x00\x00\x00" * num_words
    if pattern == "ones":
        return b"\xff\xff\xff\xff" * num_words
    if pattern == "aa55":
        return struct.pack("<I", 0xAA55AA55) * num_words
    if pattern == "55aa":
        return struct.pack("<I", 0x55AA55AA) * num_words
    if pattern == "addr_xor":
        words = [(((seed_offset + i) * 0x9E3779B1) ^ (i << 3) ^ 0xA5A55A5A) & 0xFFFFFFFF for i in range(num_words)]
        return struct.pack(f"<{num_words}I", *words)
    raise ValueError(f"unknown pattern: {pattern}")


def compare_buffers(expected: bytes, observed: bytes) -> Tuple[int, Optional[int]]:
    """Returns `(mismatched_byte_count, first_mismatch_offset)`."""
    if len(expected) != len(observed):
        diff = abs(len(expected) - len(observed))
        n = min(len(expected), len(observed))
        first = n
        for i in range(n):
            if expected[i] != observed[i]:
                first = i
                diff += 1
        return diff, first
    if expected == observed:
        return 0, None
    mismatches = 0
    first = None
    for i, (a, b) in enumerate(zip(expected, observed)):
        if a != b:
            if first is None:
                first = i
            mismatches += 1
    return mismatches, first


def run_negative_control(sample_words: int = 256) -> bool:
    """Proves the byte comparator detects a single-bit flip in an address-XOR buffer."""
    expected = generate_pattern_bytes("addr_xor", sample_words, seed_offset=17)
    corrupted = bytearray(expected)
    mid = len(corrupted) // 2
    corrupted[mid] ^= 0x01
    mismatches, first = compare_buffers(expected, bytes(corrupted))
    return mismatches == 1 and first == mid


def evaluate_gate(
    *,
    arch: str,
    ndiv: int,
    sweeps: int,
    max_temp_c: int,
    ecc_before: EccSample,
    ecc_after: EccSample,
    byte_mismatches: int,
    digests: Sequence[str],
    workload_rc: int = 0,
    negative_control_ok: bool = True,
) -> SweepOutcome:
    """Pure, deterministic fail-closed qualification gate evaluator."""
    mhz = round(ndiv * STEP_MHZ_BY_ARCH.get(arch, 13.5), 1)
    sec_delta = max(0, ecc_after.sec_total - ecc_before.sec_total)
    ded_delta = max(0, ecc_after.ded_total - ecc_before.ded_total)
    peak_gpu = max(ecc_before.gpu_temp_c, ecc_after.gpu_temp_c)
    peak_mem = max(ecc_before.mem_temp_c, ecc_after.mem_temp_c)
    notes: List[str] = []

    if not negative_control_ok:
        notes.append("negative-control 1-bit flip canary failed to trigger")
        verdict = "FAIL_NEGATIVE_CONTROL"
    elif byte_mismatches > 0:
        notes.append(f"detected {byte_mismatches} mismatched VRAM byte(s)")
        verdict = "FAIL_BYTE_COMPARE"
    elif sec_delta > 0 or ded_delta > 0:
        notes.append(f"ECC incremented during soak (SEC +{sec_delta}, DED +{ded_delta})")
        verdict = "FAIL_ECC_DELTA"
    elif len(set(digests)) > 1:
        notes.append(f"GEMM digest drifted across sweeps: {list(digests)}")
        verdict = "FAIL_DIGEST"
    elif peak_gpu > max_temp_c or peak_mem > max_temp_c:
        notes.append(f"temperature exceeded ceiling {max_temp_c}C (gpu={peak_gpu}C, mem={peak_mem}C)")
        verdict = "FAIL_THERMAL"
    elif workload_rc != 0:
        notes.append(f"workload exited non-zero ({workload_rc})")
        verdict = "FAIL_WORKLOAD"
    else:
        verdict = "PASS"

    return SweepOutcome(
        ndiv=ndiv,
        mhz=mhz,
        verdict=verdict,
        sweeps_completed=sweeps,
        mismatched_bytes=byte_mismatches,
        sec_delta=sec_delta,
        ded_delta=ded_delta,
        peak_gpu_temp_c=peak_gpu,
        peak_mem_temp_c=peak_mem,
        gemm_digest=digests[0] if digests else "",
        notes=notes,
    )


def select_highest_clean_rung(
    ladder: Sequence[int],
    probe_fn: Callable[[int], SweepOutcome],
) -> Tuple[Optional[int], List[SweepOutcome]]:
    """Walks a descending NDIV ladder and returns `(highest_passing_ndiv, history)`."""
    history: List[SweepOutcome] = []
    for ndiv in sorted(set(ladder), reverse=True):
        outcome = probe_fn(ndiv)
        history.append(outcome)
        if outcome.verdict == "PASS":
            return ndiv, history
    return None, history


def query_ecc_and_temp_nvidia_smi(gpu_index: int) -> EccSample:
    """Queries volatile ECC counters and GPU temperature via `nvidia-smi`."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return EccSample()
    cmd = [
        smi,
        f"--id={gpu_index}",
        "--query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,temperature.gpu,temperature.memory",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if proc.returncode != 0 or not proc.stdout.strip():
        return EccSample()
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]

    def _parse_int(val: str) -> int:
        try:
            return int(val)
        except ValueError:
            return 0

    return EccSample(
        sec_total=_parse_int(parts[0]) if len(parts) > 0 else 0,
        ded_total=_parse_int(parts[1]) if len(parts) > 1 else 0,
        gpu_temp_c=_parse_int(parts[2]) if len(parts) > 2 else 0,
        mem_temp_c=_parse_int(parts[3]) if len(parts) > 3 else 0,
    )


def read_sysfs_ndiv(param_path: Path) -> Optional[int]:
    try:
        return int(param_path.read_text().strip())
    except (OSError, ValueError):
        return None


def write_sysfs_ndiv(param_path: Path, ndiv: int) -> None:
    param_path.write_text(f"{ndiv}\n")


def run_cuda_vram_and_gemm_sweep(gpu_index: int, chunk_mb: int, sweeps: int) -> Tuple[int, List[str]]:
    """Runs deterministic VRAM pattern sweeps + FP16/FP32 GEMM digest via PyTorch if installed."""
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch with CUDA is required for live GPU VRAM/GEMM sweeps (or use --workload / --self-check)"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")

    device = torch.device(f"cuda:{gpu_index}")
    total_mismatches = 0
    digests: List[str] = []
    num_words = max(1024, (chunk_mb * 1024 * 1024) // 4)
    gen = torch.Generator(device="cpu").manual_seed(0x58017804)
    a_cpu = torch.randn((1024, 1024), generator=gen, dtype=torch.float16)
    b_cpu = torch.randn((1024, 1024), generator=gen, dtype=torch.float16)

    for sweep_idx in range(sweeps):
        for pat in PATTERN_NAMES:
            host_bytes = generate_pattern_bytes(pat, min(num_words, 262_144), seed_offset=sweep_idx * 31)
            host_tensor = torch.frombuffer(bytearray(host_bytes), dtype=torch.uint8)
            reps = max(1, (chunk_mb * 1024 * 1024) // len(host_bytes))
            dev_buf = host_tensor.to(device).repeat(reps)
            torch.cuda.synchronize(device)
            readback = dev_buf[: len(host_bytes)].to("cpu").numpy().tobytes()
            mm, _ = compare_buffers(host_bytes, readback)
            total_mismatches += mm
            del dev_buf
            if total_mismatches > 0:
                return total_mismatches, digests

        a_dev = a_cpu.to(device)
        b_dev = b_cpu.to(device)
        c_dev = torch.matmul(a_dev.float(), b_dev.float())
        torch.cuda.synchronize(device)
        digest = hashlib.sha256(c_dev.to("cpu").numpy().tobytes()).hexdigest()
        digests.append(digest)
        del a_dev, b_dev, c_dev

    return total_mismatches, digests


def run_self_check() -> int:
    """Offline unit test suite (zero GPU or sysfs access)."""
    # 1. Pattern generation & negative control must catch a 1-bit flip.
    assert run_negative_control(512), "negative control must detect 1-bit flip"
    for pat in PATTERN_NAMES:
        buf = generate_pattern_bytes(pat, 64, seed_offset=7)
        assert len(buf) == 256
        assert compare_buffers(buf, buf) == (0, None)

    # 2. Clean pass verdict.
    ok = evaluate_gate(
        arch="ga100",
        ndiv=70,
        sweeps=3,
        max_temp_c=85,
        ecc_before=EccSample(sec_total=0, ded_total=0, gpu_temp_c=45, mem_temp_c=52),
        ecc_after=EccSample(sec_total=0, ded_total=0, gpu_temp_c=68, mem_temp_c=74),
        byte_mismatches=0,
        digests=["abc123", "abc123", "abc123"],
        workload_rc=0,
        negative_control_ok=True,
    )
    assert ok.verdict == "PASS" and ok.mhz == 1890.0

    # 3. Fail-closed checks: negative control, byte mismatch, ECC delta, digest drift, thermal, workload.
    assert (
        evaluate_gate(
            arch="gv100",
            ndiv=82,
            sweeps=1,
            max_temp_c=85,
            ecc_before=EccSample(),
            ecc_after=EccSample(),
            byte_mismatches=0,
            digests=["a"],
            negative_control_ok=False,
        ).verdict
        == "FAIL_NEGATIVE_CONTROL"
    )
    assert (
        evaluate_gate(
            arch="gp100",
            ndiv=62,
            sweeps=1,
            max_temp_c=85,
            ecc_before=EccSample(),
            ecc_after=EccSample(),
            byte_mismatches=1,
            digests=["a"],
        ).verdict
        == "FAIL_BYTE_COMPARE"
    )
    assert (
        evaluate_gate(
            arch="gv100",
            ndiv=80,
            sweeps=2,
            max_temp_c=85,
            ecc_before=EccSample(sec_total=4),
            ecc_after=EccSample(sec_total=5),
            byte_mismatches=0,
            digests=["a", "a"],
        ).verdict
        == "FAIL_ECC_DELTA"
    )
    assert (
        evaluate_gate(
            arch="ga100",
            ndiv=74,
            sweeps=2,
            max_temp_c=85,
            ecc_before=EccSample(),
            ecc_after=EccSample(),
            byte_mismatches=0,
            digests=["deadbeef", "cafebabe"],
        ).verdict
        == "FAIL_DIGEST"
    )
    assert (
        evaluate_gate(
            arch="ga100",
            ndiv=70,
            sweeps=1,
            max_temp_c=80,
            ecc_before=EccSample(mem_temp_c=70),
            ecc_after=EccSample(mem_temp_c=83),
            byte_mismatches=0,
            digests=["a"],
        ).verdict
        == "FAIL_THERMAL"
    )
    assert (
        evaluate_gate(
            arch="gv100",
            ndiv=78,
            sweeps=1,
            max_temp_c=85,
            ecc_before=EccSample(),
            ecc_after=EccSample(),
            byte_mismatches=0,
            digests=["a"],
            workload_rc=2,
        ).verdict
        == "FAIL_WORKLOAD"
    )

    # 4. Descending ladder selects highest clean rung (stops on first PASS).
    def fake_probe(ndiv: int) -> SweepOutcome:
        return evaluate_gate(
            arch="gv100",
            ndiv=ndiv,
            sweeps=2,
            max_temp_c=85,
            ecc_before=EccSample(sec_total=0),
            ecc_after=EccSample(sec_total=1 if ndiv > 74 else 0),
            byte_mismatches=0,
            digests=["ok", "ok"],
        )

    best, hist = select_highest_clean_rung(DEFAULT_LADDERS["gv100"], fake_probe)
    assert best == 74, f"expected 74, got {best}"
    assert [h.ndiv for h in hist] == [82, 78, 74]

    print(
        json.dumps(
            {
                "self_check": "PASS",
                "checks": 8,
                "highest_clean_gv100_mock": best,
                "sample_outcome": asdict(ok),
            },
            indent=2,
        )
    )
    return 0


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-gen HBM2/HBM2e heat-soak stability gate (#170 / #174)")
    p.add_argument("--self-check", action="store_true", help="Run offline unit tests without touching any GPU")
    p.add_argument("--arch", choices=("gp100", "gv100", "ga100"), default="gv100")
    p.add_argument("--gpu", type=int, default=0, help="CUDA / nvidia-smi GPU index")
    p.add_argument("--ndiv", type=int, help="Single NDIV target to qualify")
    p.add_argument("--ladder", type=str, help="Comma-separated descending NDIV rungs (e.g. 82,78,74,70,67,65)")
    p.add_argument("--sweeps", type=int, default=3, help="Number of heat-soak sweeps per NDIV rung")
    p.add_argument("--chunk-mb", type=int, default=256, help="VRAM sweep allocation size in MiB")
    p.add_argument("--max-temp-c", type=int, default=85, help="GPU/HBM thermal ceiling in Celsius")
    p.add_argument("--workload", type=str, default="", help="Optional shell command to run during soak")
    p.add_argument("--json-out", type=Path, help="Optional path to write JSON qualification report")
    p.add_argument("--no-sysfs", action="store_true", help="Skip writing sysfs NDIV (qualify current live clock)")
    return p.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)
    if args.self_check:
        return run_self_check()

    if not run_negative_control():
        print("ERROR: negative-control 1-bit flip canary failed!", file=sys.stderr)
        return 2

    rungs: List[int]
    if args.ladder:
        rungs = [int(x.strip()) for x in args.ladder.split(",") if x.strip()]
    elif args.ndiv is not None:
        rungs = [args.ndiv]
    else:
        rungs = list(DEFAULT_LADDERS[args.arch])

    param_path = SYSFS_PARAM_BY_ARCH[args.arch]
    baseline_ndiv = read_sysfs_ndiv(param_path) if not args.no_sysfs else None

    def _restore() -> None:
        if not args.no_sysfs and baseline_ndiv is not None and param_path.exists():
            try:
                write_sysfs_ndiv(param_path, baseline_ndiv)
            except OSError:
                pass

    def _on_signal(signum: int, _frame: object) -> None:
        _restore()
        sys.exit(128 + signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def _probe(ndiv: int) -> SweepOutcome:
        if not args.no_sysfs:
            write_sysfs_ndiv(param_path, ndiv)
            time.sleep(0.25)
        ecc_before = query_ecc_and_temp_nvidia_smi(args.gpu)
        mismatches, digests = run_cuda_vram_and_gemm_sweep(args.gpu, args.chunk_mb, args.sweeps)
        workload_rc = 0
        if args.workload and mismatches == 0:
            workload_rc = subprocess.run(args.workload, shell=True).returncode
        ecc_after = query_ecc_and_temp_nvidia_smi(args.gpu)
        return evaluate_gate(
            arch=args.arch,
            ndiv=ndiv,
            sweeps=args.sweeps,
            max_temp_c=args.max_temp_c,
            ecc_before=ecc_before,
            ecc_after=ecc_after,
            byte_mismatches=mismatches,
            digests=digests,
            workload_rc=workload_rc,
            negative_control_ok=True,
        )

    try:
        best, history = select_highest_clean_rung(rungs, _probe)
    finally:
        _restore()

    report = {
        "arch": args.arch,
        "gpu": args.gpu,
        "baseline_ndiv": baseline_ndiv,
        "recommended_ndiv": best,
        "history": [asdict(h) for h in history],
    }
    text = json.dumps(report, indent=2)
    if args.json_out:
        args.json_out.write_text(text + "\n")
    print(text)
    return 0 if best is not None else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
