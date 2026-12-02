# Field report: single V100-SXM2-32GB, Ubuntu 26.04, kernel 7.0.0-44 — install, tuning, and A/B against stock 580.178.04

Status: **installed and working**, boot-persistent. Written 2026-12-01 against `master`
`cbaa0fe` (v0.2.0 era). Everything below was measured on the machine described; nothing
is extrapolated from another host.

Host identifiers are redacted (hostname, GPU UUID, paths under `/home/<user>`).

## Environment

- **GPU:** 1× Tesla V100-SXM2-32GB (`10de:1db5`), bare metal, on a Supermicro SYS-6028R-T
  dual-Xeon board. No NVLink peers. Single IOMMU group.
- **OS:** Ubuntu 26.04, kernel `7.0.0-44-generic`, gcc 15.2.0, Secure Boot **disabled**.
- **nvdriver:** `master` `cbaa0fe`, built with pinned `rustc 1.100.0`.
  `make modules` + `uvm-bridge` + `modeset-bridge`; `check_kernel_module.py` green
  (`largest_stack: 1000`, 0 GOT, 0 SIMD, 0 memcpy).
- **Firmware:** `gv100.fw` extracted with `tools/extract_gv100_firmware.py`
  (85 records, sha256 `681b0cee…`), installed to `/lib/firmware/nvidia-rs/580.178.04/`.
- **Userspace:** stock `580.178.04` (`libcuda`, `libnvidia-ml`, `nvidia-smi`), unmodified.
- **Workload:** Strata engine (`strata` CLI, custom CUDA engine) serving a 251B-class MoE
  (`IQ3_S`, 84 GiB on NVMe, ~45 GiB of experts streamed), 256k context, `--kv k8v4`,
  `--spec 4`, 4k-token prompt, greedy-ish sampling, fixed seed.

## Result: prefill doubles, decode is at parity

Warm cache, three runs per arm, same model, same flags, same machine:

| Driver | decode tok/s | prefill tok/s | clocks during run |
|---|---:|---:|---|
| stock 580.178.04 | 21.22 / 21.22 / 21.22 | 131.6 / 131.6 / 131.6 | **SM 135 MHz**, HBM 877.5 |
| nvdriver `v100_hbm_ndiv=82` | 21.93 / 22.67 / 22.50 | **266.6 / 274.0 / 275.2** | **SM 1290 MHz**, HBM 1107 |

`+7%` decode, `+108%` prefill. The stock numbers are byte-identical across runs, which is
the interesting part: the stock driver leaves this workload at **135 MHz SM** and never
ramps, while `nvidia_rs` holds P0 at 1290 MHz with HBM at 1107. Most of the gain is the
clock hold, not the bandwidth, which is why prefill (bandwidth- and clock-bound) moves and
decode (expert-streaming-bound) does not.

`v100_p0_gpc_ndiv=190` (1425 MHz) measured slightly **worse** than the `172` default
(1290 MHz) on this card — the higher bin needs VOLT scaling that costs more than it
returns. GPC caps at 1290 here; `204` is accepted by sysfs and ignored.

Smaller-model sanity check (Qwen3-4B Q2_K, llama-bench, 512/128) showed the same shape:
stock 3535 pp / 249 tg vs nvdriver 4120 pp / 252 tg at 812 MHz — the prefill delta scales
with how bandwidth-bound the workload is.

## Installation notes (what the documented path needed here)

`install.sh` could not complete as shipped, for two reasons:

1. **Stock modules cannot be unloaded.** `rmmod nvidia_drm` fails with `in use` while
   nothing holds `/dev/nvidia*` and `lsof`/`fuser` show no holders — the refcount is
   internal DRM/fbdev registration, and unbinding the vtconsole does not clear it. The
   installer's unload loop aborted under `set -e`. Patch: tolerate the failure and
   **unbind the device from stock** instead, then let the blacklist keep stock out at the
   next boot.
2. **The udev rule only published `/dev/nvidiactl`.** NVML resolves the device through
   `/dev/char/<major>:<minor>`, so `nvidia-smi` failed with *"GPU access blocked by the
   operating system"* even though `/dev/nvidiactl` existed and pointed at the right node.
   Patch: `SYMLINK+="nvidiactl char/195:255"` (and `char/195:%n`, `char/504:0`,
   `char/195:254` for the GPU/UVM/modeset nodes).

The live-swap also leaves stale stock device nodes at `/dev/nvidia*` which shadow the udev
symlinks; delete them and re-trigger udev. A clean boot avoids both problems entirely.

Working configuration (persisted in `/etc/modprobe.d/nvdriver.conf`):

```
options nvidia_rs runtime_engines=1 pci_target=* v100_hbm_ndiv=82 \
        v100_p0_gpc_ndiv=172 nvlink=0 enable_resizable_bar=0
```

`nvlink=0` and `enable_resizable_bar=0` are from the #160 workaround set; on a single GPU
without NVLink peers they are the conservative choice.

## Operational behaviour

- **Live clock writes work.** `echo 78 > /sys/module/nvidia_rs/parameters/v100_hbm_ndiv`
  moved the memory clock to 1053 MHz within a second, no reload.
- **Do not write clocks while a model is loading.** Two consecutive engine starts died
  (`native head upload: out of memory`) when the divider was changed mid-load. Set clocks
  while the GPU is idle.
- **First start after boot is flaky.** Twice the engine failed at bring-up
  (`cublasCreate: cuBLAS status 3`, once `native head upload: out of memory`) with the GPU
  otherwise idle and 0 MiB in use; the immediate retry succeeded and served normally at
  12 GiB VRAM free. A `Restart=on-failure` / `RestartSec=15` drop-in papers over it.
- **`power.draw` is `N/A`** and the power limit cannot be set (#136). The card enforces
  300 W on its own. Do not tune against the power reading.
- **`nvidia-smi` process table is empty** while VRAM is demonstrably in use.
- **Going back to stock needs a reboot** — the module refcount does not reach zero, so
  `rmmod` refuses after a workload has run.

## Verification performed

- `nvidia-smi` native, no namespace launcher: `1107 MHz` mem, `1290 MHz` SM, `P0`,
  41–44 °C, 0 volatile ECC errors.
- Survived a **reboot**: udev recreated `/dev/nvidiactl` and `/dev/char/195:255`, the module
  autoloaded with the tuned options, X (VNC) started, engine served, chat completed.
- Concurrency: 4 simultaneous CUDA processes at 30.6 / 31.4 / 33.9 / 34.2 tok/s, no `0x65`,
  no back-off. (Not the target workload — single-stream is — but it did not fall over.)
- Clean `rmmod` after a single-process run in the VFIO harness: `clean_unload: true`.

## Harness changes carried in this branch

`tools/vm/run_vfio_guest.py` gained, for large-model work in the guest:

- zstd-compressed host modules (`.ko.zst`) are decompressed into the initramfs — this
  kernel ships them compressed and the runner only looked for `.ko`;
- `NV_RS_VM_RAM_MB` / `NV_RS_VM_CPUS` overrides, `-mem-prealloc`;
- a read-only raw `virtio-blk` passthrough of the model partition instead of 9p. 9p is
  single-threaded: an 84 GiB model took **>20 min** to load over 9p and ~90 s over
  `virtio-blk` with `cache=writeback`. `cache=none` (O_DIRECT) is ~10% slower again.
- the subprocess timeout exceeds the QEMU wall clock, so a timeout still lets the guest
  power down and the report get written.

Guest results were consistently ~14% slower on decode than bare metal; prefill still beat
bare-metal stock by 26%. If the guest is only a safety harness, that is the price.

## Reproduction

```sh
git checkout field-report/v100-sxm2-hardening
PATH=/usr/sbin:$PATH make modules uvm-bridge modeset-bridge
sudo ./install.sh            # patched: tolerates pinned stock modules
# add the tuning options to /etc/modprobe.d/nvdriver.conf, then reboot
```

Bench (Strata, 256k, 4k prompt, 3 runs, warm cache) — swap `--mmap-experts` for the
resident arena as the workload dictates:

```sh
strata --pack <pack> --tokens-file <4k-ids> --native <shard1.gguf> --ple-gguf <shard1.gguf> \
       --expert-profile <profile.bin> --expert-cache auto --mmap-experts \
       --prefill 2048 --spec 4 --max-context 262144 --kv k8v4 --max-new 128 --stats
```

## Related issues

#58 (default OC), #63 (second process `0x65`), #76 (PCIe instability at 82/78, live-write
wedge), #133 (bare metal NVML "blocked by the OS"), #136 (power limit / synthetic power),
#160 (SXM2 `0x65`, and the workaround set used here).
