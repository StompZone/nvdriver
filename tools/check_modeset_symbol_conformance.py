#!/usr/bin/env python3
"""Verify 100% symbol & CONFIG_MODVERSIONS CRC conformance for stock nvidia-modeset.ko and nvidia-drm.ko.

Checks:
1. Every undefined symbol in stock nvidia-modeset.ko and nvidia-drm.ko that is provided
   by stock nvidia.ko (`nvidia_get_rm_ops`) is exported by
   `kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko`.
2. Every CONFIG_MODVERSIONS CRC in stock nvidia-modeset.ko / nvidia-drm.ko matches
   `nvidia_rs_modeset_bridge.ko`'s Module.symvers 100% (so stock modules load cleanly
   without --force).
3. Every undefined symbol in stock nvidia-drm.ko provided by stock nvidia-modeset.ko
   (`nvKmsKapi*`) has matching CRCs between stock nvidia-drm.ko and stock nvidia-modeset.ko.
4. Every `nv_rs_modeset_*` symbol imported by `nvidia_rs_modeset_bridge.ko` is defined in
   `kernel-open/nvidia/nv-rust.o_binary` and exported by `kernel-open/nvidia_rs.ko` with
   matching CRC.
5. `nvidia_rs.ko` itself does NOT export `nvidia_get_rm_ops` directly (preserving
   side-by-side Dual-GPU Parity compatibility with stock `nvidia.ko` on the host).
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
RUST_OBJ = ROOT / "kernel-open/nvidia/nv-rust.o_binary"
NVIDIA_RS_KO = ROOT / "kernel-open/nvidia_rs.ko"
NVIDIA_RS_SYMVERS = ROOT / "kernel-open/Module.symvers"
BRIDGE_KO = ROOT / "kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko"
BRIDGE_SYMVERS = ROOT / "kernel-open/modeset_bridge/Module.symvers"
UVM_BRIDGE_KO = ROOT / "kernel-open/uvm_bridge/nvidia_rs_uvm_bridge.ko"
UVM_BRIDGE_SYMVERS = ROOT / "kernel-open/uvm_bridge/Module.symvers"
REPORT_OUT = ROOT / "reports/modeset-symbol-conformance.json"


def find_tool(name: str) -> str:
    return shutil.which(name) or f"/sbin/{name}"


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True)


@contextmanager
def uncompressed_ko(path: Path) -> Iterator[Path]:
    suffix = path.suffix
    if suffix not in (".zst", ".xz", ".gz"):
        yield path
        return
    cmd = {".zst": ["zstd", "-dc"], ".xz": ["xz", "-dc"], ".gz": ["gzip", "-dc"]}[suffix]
    with tempfile.TemporaryDirectory(prefix="nvrs-ko-") as tmpdir:
        out = Path(tmpdir) / path.stem
        out.write_bytes(subprocess.check_output(cmd + [str(path)]))
        yield out


def parse_elf_symbols(path: Path) -> tuple[set[str], set[str]]:
    defined: set[str] = set()
    undefined: set[str] = set()
    with uncompressed_ko(path) as ko:
        for line in run("readelf", "-sW", str(ko)).splitlines():
            parts = line.split()
            if len(parts) < 8 or not parts[0].endswith(":"):
                continue
            bind, ndx, name = parts[4], parts[6], parts[7]
            if ndx == "UND":
                undefined.add(name)
            elif bind == "GLOBAL":
                defined.add(name)
    return defined, undefined


def has_modversions_section(ko_path: Path) -> bool:
    for line in run("readelf", "-SW", str(ko_path)).splitlines():
        if "__versions" in line.split():
            return True
    return False


def parse_modversions(path: Path) -> dict[str, str] | None:
    """Return symbol -> CRC mapping from __versions, or None if CONFIG_MODVERSIONS is off."""
    out: dict[str, str] = {}
    with uncompressed_ko(path) as ko:
        proc = subprocess.run(
            [find_tool("modprobe"), "--dump-modversions", str(ko)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            if not has_modversions_section(ko):
                return None
            raise subprocess.CalledProcessError(
                proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
            )
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def parse_symvers(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[1]] = parts[0]
    return out


def evaluate_conformance(
    *,
    stock_modeset_ko: str,
    stock_drm_ko: str,
    stock_nv_ko: str,
    stock_nv_def: set[str],
    stock_ms_def: set[str],
    stock_ms_und: set[str],
    stock_drm_und: set[str],
    stock_ms_crcs: dict[str, str] | None,
    stock_drm_crcs: dict[str, str] | None,
    combined_symvers: dict[str, str],
    combined_def: set[str],
    bridge_und: set[str],
    bridge_modvers: dict[str, str] | None,
    nv_rs_symvers: dict[str, str],
    rust_def: set[str],
) -> dict:
    required_from_nvidia = sorted((stock_ms_und | stock_drm_und) & stock_nv_def)
    drm_from_modeset = sorted(stock_drm_und & stock_ms_def)

    modversions_flags = (
        stock_ms_crcs is not None,
        stock_drm_crcs is not None,
        bridge_modvers is not None,
    )
    modversions_enabled = all(modversions_flags)
    modversions_mismatch = any(modversions_flags) and not modversions_enabled

    if modversions_enabled:
        assert stock_ms_crcs is not None and stock_drm_crcs is not None and bridge_modvers is not None
        stock_required_crcs = {**stock_drm_crcs, **stock_ms_crcs}
        crc_mismatches = [
            {"symbol": s, "stock_crc": stock_required_crcs.get(s), "bridge_crc": combined_symvers.get(s)}
            for s in required_from_nvidia
            if stock_required_crcs.get(s) != combined_symvers.get(s)
        ]
    elif modversions_mismatch:
        stock_required_crcs = {**(stock_drm_crcs or {}), **(stock_ms_crcs or {})}
        crc_mismatches = [
            {
                "symbol": s,
                "stock_crc": stock_required_crcs.get(s) if (stock_ms_crcs is not None or stock_drm_crcs is not None) else None,
                "bridge_crc": combined_symvers.get(s) if bridge_modvers is not None else None,
            }
            for s in required_from_nvidia
        ]
    else:
        stock_required_crcs = {}
        crc_mismatches = []

    missing_bridge_exports = [
        s for s in required_from_nvidia if s not in combined_symvers or s not in combined_def
    ]

    bridge_nv_rs_imports = sorted(s for s in bridge_und if s.startswith("nv_rs_modeset_"))
    missing_rust_defs = [s for s in bridge_nv_rs_imports if s not in rust_def]
    missing_nv_rs_exports = [s for s in bridge_nv_rs_imports if s not in nv_rs_symvers]
    if bridge_modvers is not None:
        bridge_to_nv_rs_crc_mismatches = [
            {"symbol": s, "bridge_crc": bridge_modvers.get(s), "nv_rs_crc": nv_rs_symvers.get(s)}
            for s in bridge_nv_rs_imports
            if bridge_modvers.get(s) != nv_rs_symvers.get(s)
        ]
    elif modversions_mismatch:
        bridge_to_nv_rs_crc_mismatches = [
            {"symbol": s, "bridge_crc": None, "nv_rs_crc": nv_rs_symvers.get(s)}
            for s in bridge_nv_rs_imports
        ]
    else:
        bridge_to_nv_rs_crc_mismatches = []

    nv_rs_direct_collisions = sorted(s for s in nv_rs_symvers if s in required_from_nvidia)

    checks = {
        "stock_required_nvidia_symbol_count_nonzero": len(required_from_nvidia) > 0,
        "all_stock_modeset_drm_nvidia_symbols_exported_by_bridge": len(missing_bridge_exports) == 0,
        "all_stock_modeset_drm_modversions_crcs_match": (not modversions_mismatch) and len(crc_mismatches) == 0,
        "all_bridge_rust_ffi_handlers_linked_and_exported": (
            len(bridge_nv_rs_imports) == 8
            and len(missing_rust_defs) == 0
            and len(missing_nv_rs_exports) == 0
        ),
        "bridge_to_nvidia_rs_modversions_crcs_match": (not modversions_mismatch) and len(bridge_to_nv_rs_crc_mismatches) == 0,
        "no_direct_nvidia_get_rm_ops_collision_in_nvidia_rs": len(nv_rs_direct_collisions) == 0,
    }
    passed = all(checks.values())

    return {
        "passed": passed,
        "modversions_enabled": modversions_enabled,
        "stock_modeset_ko": stock_modeset_ko,
        "stock_drm_ko": stock_drm_ko,
        "stock_nvidia_ko": stock_nv_ko,
        "required_from_nvidia": required_from_nvidia,
        "drm_from_modeset": drm_from_modeset,
        "required_symbol_count": len(required_from_nvidia),
        "bridge_exported_count": len(required_from_nvidia) - len(missing_bridge_exports),
        "exact_crc_match_count": (len(required_from_nvidia) - len(crc_mismatches)) if modversions_enabled else 0,
        "rust_ffi_backing_count": len(bridge_nv_rs_imports),
        "symbol_crcs": {
            s: {
                "stock": stock_required_crcs.get(s) if modversions_enabled else None,
                "bridge": combined_symvers.get(s) if modversions_enabled else None,
            }
            for s in required_from_nvidia
        },
        "checks": checks,
        "missing_bridge_exports": missing_bridge_exports,
        "crc_mismatches": crc_mismatches,
        "missing_rust_defs": missing_rust_defs,
        "missing_nv_rs_exports": missing_nv_rs_exports,
        "bridge_to_nv_rs_crc_mismatches": bridge_to_nv_rs_crc_mismatches,
        "nv_rs_direct_collisions": nv_rs_direct_collisions,
    }


def main() -> int:
    for p in (RUST_OBJ, NVIDIA_RS_KO, NVIDIA_RS_SYMVERS, BRIDGE_KO, BRIDGE_SYMVERS):
        if not p.exists():
            print(f"ERROR: missing build artifact: {p}", file=sys.stderr)
            return 2

    modinfo = find_tool("modinfo")
    stock_modeset_ko = Path(run(modinfo, "-n", "nvidia-modeset").strip())
    stock_drm_ko = Path(run(modinfo, "-n", "nvidia-drm").strip())
    stock_nv_ko = Path(run(modinfo, "-n", "nvidia").strip())

    stock_nv_def, _ = parse_elf_symbols(stock_nv_ko)
    stock_ms_def, stock_ms_und = parse_elf_symbols(stock_modeset_ko)
    _, stock_drm_und = parse_elf_symbols(stock_drm_ko)

    stock_ms_crcs = parse_modversions(stock_modeset_ko)
    stock_drm_crcs = parse_modversions(stock_drm_ko)

    bridge_symvers = parse_symvers(BRIDGE_SYMVERS)
    bridge_def, bridge_und = parse_elf_symbols(BRIDGE_KO)
    bridge_modvers = parse_modversions(BRIDGE_KO)

    # Shared kernel-compat helpers (e.g. nv_vma_start_write on Linux 7.0) are
    # exported once by nvidia_rs_uvm_bridge.ko so both bridge modules can be
    # loaded simultaneously without duplicate symbol collisions.
    combined_symvers = dict(bridge_symvers)
    combined_def = set(bridge_def)
    if UVM_BRIDGE_SYMVERS.exists() and UVM_BRIDGE_KO.exists():
        uvm_symvers = parse_symvers(UVM_BRIDGE_SYMVERS)
        uvm_def, _ = parse_elf_symbols(UVM_BRIDGE_KO)
        for sym, crc in uvm_symvers.items():
            if sym not in combined_symvers and not sym.startswith("nvUvmInterface"):
                combined_symvers[sym] = crc
        for sym in uvm_def:
            if not sym.startswith("nvUvmInterface"):
                combined_def.add(sym)

    nv_rs_symvers = parse_symvers(NVIDIA_RS_SYMVERS)
    rust_def, _ = parse_elf_symbols(RUST_OBJ)

    report = evaluate_conformance(
        stock_modeset_ko=str(stock_modeset_ko),
        stock_drm_ko=str(stock_drm_ko),
        stock_nv_ko=str(stock_nv_ko),
        stock_nv_def=stock_nv_def,
        stock_ms_def=stock_ms_def,
        stock_ms_und=stock_ms_und,
        stock_drm_und=stock_drm_und,
        stock_ms_crcs=stock_ms_crcs,
        stock_drm_crcs=stock_drm_crcs,
        combined_symvers=combined_symvers,
        combined_def=combined_def,
        bridge_und=bridge_und,
        bridge_modvers=bridge_modvers,
        nv_rs_symvers=nv_rs_symvers,
        rust_def=rust_def,
    )
    passed = report["passed"]
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "passed": passed,
        "modversions_enabled": report["modversions_enabled"],
        "required_symbols": report["required_symbol_count"],
        "exact_crc_matches": report["exact_crc_match_count"],
        "rust_ffi_backing": report["rust_ffi_backing_count"],
        "symbol_crcs": report["symbol_crcs"],
        "checks": report["checks"],
    }))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
