# Installation Guide (`nvdriver` / `nvidia_rs.ko`)

This step-by-step guide walks through building, installing, verifying, and (if needed) uninstalling `nvdriver` on the most common Linux distributions.

> **Before you start:** `nvdriver` is a Linux **kernel driver** replacement. You still need the standard NVIDIA **userspace** libraries (`libcuda.so`, `nvidia-smi`, etc. — 580.178.04 is the primary verified baseline) installed from your distribution. Check [PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md) to confirm your GPU's current support status before installing on a primary desktop machine.

---

## Step 1 — Install Build Prerequisites (Choose Your Distro)

### Ubuntu / Debian / Pop!\_OS / Linux Mint

```sh
sudo apt update
sudo apt install -y \
  build-essential git curl python3 binutils kmod zstd \
  linux-headers-"$(uname -r)"
```

*(If your kernel was built with Clang/LLVM, also install `clang lld llvm`.)*

### Arch Linux / CachyOS / EndeavourOS / Manjaro

```sh
sudo pacman -Syu --needed \
  base-devel git curl python binutils kmod zstd \
  linux-headers
```

*(Replace `linux-headers` with the headers package matching your running kernel — for example `linux-cachyos-headers`, `linux-zen-headers`, or `linux-lts-headers`.)*

### Fedora / Nobara / RHEL-family

```sh
sudo dnf install -y \
  gcc make git curl python3 binutils kmod zstd \
  kernel-devel-"$(uname -r)" kernel-headers
```

### NixOS

Enter a development shell with the required tools (or wait for the Nix flake integration):

```sh
nix-shell -p gnumake gcc binutils kmod zstd python3 git curl rustup
```

---

## Step 2 — Install Rust (`rustup`)

`nvdriver` uses a pinned Rust toolchain specified in `rust-toolchain.toml` (currently `1.100.0` with the bare-metal `x86_64-unknown-none` target; `aarch64-unknown-none` for ARM64). Installing via `rustup` downloads the exact version automatically when you enter the repository:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

Clone the repository and verify Rust resolves the pinned toolchain:

```sh
git clone https://github.com/QuixiAI/nvdriver.git
cd nvdriver
rustc --version
rustup target list --installed
```

You should see `x86_64-unknown-none` listed (if not, run `rustup target add x86_64-unknown-none`).

---

## Step 3 — Check Secure Boot (If Enabled)

Check whether UEFI Secure Boot is turned on:

```sh
mokutil --sb-state 2>/dev/null || echo "mokutil not installed"
```

- **If Secure Boot is disabled:** skip to Step 4.
- **If Secure Boot is enabled:** Linux refuses to load unsigned kernel modules. `./install.sh` automatically signs `nvidia_rs.ko` using your Machine Owner Key (MOK) at `/var/lib/shim-signed/mok/MOK.{priv,der}` (or custom `MOK_PRIV` / `MOK_DER` paths). If you do not have an enrolled MOK yet:
  ```sh
  sudo update-secureboot-policy --new-key
  sudo mokutil --import /var/lib/shim-signed/mok/MOK.der
  ```
  Reboot, choose **Enroll MOK** in the blue MokManager screen, and then continue to Step 4.

---

## Step 4 — Build & Install

### Option A: One-command install (recommended)

```sh
./install.sh
```

What `./install.sh` does automatically:
1. Builds `nvidia_rs.ko` (plus `nvidia_rs_drm.ko`, `nvidia_rs_modeset.ko`, `nvidia_rs_peermem.ko`, and the optional UVM/modeset compatibility bridges) and runs the static kernel-hygiene audit (`tools/check_kernel_module.py`).
2. Signs the modules if Secure Boot is enabled.
3. Extracts pre-GSP firmware packs (`gv100.fw`, `gp100.fw`, `gp10x.fw`, `gm20x.fw`) from your installed 580.178.04 `nv-kernel.o_binary` (checking both `/usr/src/nvidia-srv-580.178.04/` and `/usr/src/nvidia-580.178.04/`) and copies GSP firmware blobs (`gsp_*.bin`) to `/lib/firmware/nvidia/`.
4. Installs the kernel modules into `/lib/modules/$(uname -r)/updates/nvdriver`, writes `/etc/modprobe.d/nvdriver.conf` (blacklisting `nouveau` and stock `nvidia*` with `install nvidia /bin/false`), configures udev rules + `nvdriver-devnodes.service` (Docker/Podman CDI-compatible bind mounts), and loads `nvidia_rs`.

#### Common `./install.sh` options

| Environment Variable | Example | When to use |
|---|---|---|
| `BUILD_BRIDGES=0` | `BUILD_BRIDGES=0 ./install.sh` | Skip building the stock `nvidia-uvm.ko` / `nvidia-modeset.ko` bridge modules (use `nvidia_rs.ko`'s built-in UVM instead — useful if stock kernel modules aren't installed or have a different ABI). |
| `SKIP_VOLTA_FOREVER=1` | `SKIP_VOLTA_FOREVER=1 ./install.sh` | Skip automatic `volta-forever` installation on Volta (V100) GPUs. |
| `MODPROBE_ARGS=...` | `MODPROBE_ARGS="pci_target=* runtime_engines=1 v100_hbm_ndiv=0" ./install.sh` | Customize initial module parameters (for example keeping stock V100 HBM clocks). |
| `LLVM=1` | `LLVM=1 make modules` | Required if your distro kernel (such as some Arch/CachyOS kernels) was built with Clang/LLVM. |

### Option B: Build-only / Safe Offline Verification (Does Not Touch Your Running GPU)

If you want to verify the build first without loading anything on your host:

```sh
cargo test --workspace
make modules
```

---

## Step 5 — Reboot & Verify

If stock `nvidia.ko` previously initialized your GPU during the current boot, **reboot once** so `nvidia_rs.ko` claims the GPU cleanly from cold boot (stock `nvidia.ko` leaves some GPUs in a state that prevents clean handoff without a reboot).

After reboot, verify the driver is loaded and bound:

```sh
lsmod | grep nvidia_rs
dmesg | grep -i nvidia_rs | tail -n 30
nvidia-smi
```

Check native Linux `hwmon` telemetry (works even without `nvidia-smi`):

```sh
for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = "nvdriver" ] && \
    echo "$h: temp=$(($(cat "$h/temp1_input")/1000))C gpc=$(cat "$h/gpc_clock_mhz")MHz mem=$(cat "$h/mem_clock_mhz")MHz"
done
```

---

## Troubleshooting

### `Failed to initialize NVML: GPU access blocked by the operating system`

Stock `libnvidia-ml.so` and `libcuda.so` check `/sys/module/nvidia/initstate == "live"` before opening `/dev/nvidia0`. When `nvidia_rs.ko` is loaded without stock `nvidia.ko`, `/sys/module/nvidia` does not exist unless presented via a mount namespace:

1. Make sure `/etc/modprobe.d/nvdriver.conf` contains:
   ```text
   install nvidia /bin/false
   install nvidia_uvm /bin/false
   ```
   (A plain `blacklist nvidia` is bypassed by setuid `nvidia-modprobe`.)
2. Run your workload through `tools/rmapi_namespace_launcher.py`, passing your GPU node and PCI address (find your BDF with `lspci -D | grep -i nvidia`):
   ```sh
   sudo python3 tools/rmapi_namespace_launcher.py \
     --gpu-node 0=/dev/nvidia-rs-rmapi-gpu0 \
     --bdf 0=0000:01:00.0 -- nvidia-smi
   ```

### Bridge build fails with `modprobe: FATAL: could not get modversions ... No data available`

Some custom kernels (such as CachyOS or custom Gentoo kernels) disable `CONFIG_MODVERSIONS`. Update to the latest `master` (or pass `BUILD_BRIDGES=0 ./install.sh` to use `nvidia_rs.ko`'s built-in UVM).

### Firmware file not found (`gv100.fw` / `gp10x.fw` / `gsp_*.bin`)

- **Pre-GSP cards (Maxwell / Pascal / Volta):** Extract the signed firmware packs from your installed 580.178.04 driver package:
  ```sh
  sudo python3 tools/extract_gv100_firmware.py --family all
  sudo cp -r target/firmware/nvidia-rs /lib/firmware/
  ```
- **GSP-RM cards (Turing / Ampere / Ada / Hopper / Blackwell):** Ensure `/lib/firmware/nvidia/<version>/gsp_tu10x.bin` or `gsp_ga10x.bin` is installed (provided by your distro's `linux-firmware` or NVIDIA driver package).

### Testing Safely Without Risking Your Host Desktop (VFIO VM)

If you have an iGPU or second GPU and IOMMU enabled, test `nvdriver` inside a disposable QEMU/KVM VFIO VM instead of bare metal:

```sh
sudo python3 tools/vm/run_vfio_guest.py --bdf 0000:01:00.0 --driver rust
```

---

## Rolling Back / Uninstalling

To remove `nvdriver` and return to your distribution's stock `nvidia` or `nouveau` driver:

```sh
sudo systemctl disable --now nvdriver-devnodes.service 2>/dev/null || true
sudo rm -f \
  /etc/modprobe.d/nvdriver.conf \
  /etc/modules-load.d/nvdriver.conf \
  /etc/udev/rules.d/70-nvdriver.rules \
  /etc/systemd/system/nvdriver-devnodes.service \
  /etc/systemd/system/nvidia-cdi-refresh.service.d/10-nvdriver-dev-char.conf \
  /usr/local/sbin/nvdriver-bind-dev-nodes \
  /usr/local/sbin/nvdriver-cdi-patch
sudo rm -rf "/lib/modules/$(uname -r)/updates/nvdriver"
sudo depmod -a
sudo systemctl daemon-reload
sudo reboot
```
