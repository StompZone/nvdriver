# Nix and NixOS

The flake builds `nvidia_rs.ko` for whatever kernel a NixOS host runs. It plugs into NixOS's
own `hardware.nvidia` module, so moving a host from the stock NVIDIA kernel driver to nvdriver
(and back) is a one-line change.

## Switching a NixOS host to nvdriver

Add the input:

```nix
inputs.nvdriver = {
  url = "github:QuixiAI/nvdriver";
  inputs.nixpkgs.follows = "nixpkgs";
};
```

Then, in the host's configuration:

```nix
{ config, inputs, ... }: {
  # once; it does nothing until the package below is an nvdriver one
  imports = [ inputs.nvdriver.nixosModules.default ];

  # the stock NVIDIA setup, unchanged
  services.xserver.videoDrivers = [ "nvidia" ];
  hardware.nvidia.open = true;

  # the switch: delete this line to go back to the stock driver
  hardware.nvidia.package = inputs.nvdriver.lib.nvidiaPackage config.boot.kernelPackages { };
}
```

The running stock `nvidia.ko` cannot be unloaded while a desktop or CUDA program uses it, so
apply the change with `nixos-rebuild boot` and reboot. The previous generation stays in the boot
menu as the way back.

### Trying it next to the stock driver

To try nvdriver without making it the default, put the switch in a
[specialisation](https://nixos.org/manual/nixos/stable/#sec-specialisation). The default boot
entry keeps the stock driver, and the bootloader gets an extra entry with nvdriver:

```nix
{ inputs, ... }: {
  imports = [ inputs.nvdriver.nixosModules.default ];

  services.xserver.videoDrivers = [ "nvidia" ];
  hardware.nvidia.open = true;

  specialisation.nvdriver.configuration = { config, ... }: {
    hardware.nvidia.package = inputs.nvdriver.lib.nvidiaPackage config.boot.kernelPackages { };
  };
}
```

Run `nixos-rebuild boot` (or `nh os boot`), then pick the `nvdriver` entry when booting. nvdriver
has no display side, so a desktop session cannot run on the GPU it owns. Test from SSH or a
text console with the commands under [Checking it after a reboot](#checking-it-after-a-reboot),
then reboot into the default entry. Give every command that opens `/dev/nvidia*` a `timeout`.

### What changes

`lib.nvidiaPackage kernelPackages { ... }` takes an NVIDIA driver package from nixpkgs and
swaps only its kernel modules (`open` and `mod`) for nvdriver's. They are built for the exact
kernel in `kernelPackages`. That can be a kernel from another flake (CachyOS, zen, ...); it does
not have to come from this flake's nixpkgs. The rest stays stock: `libcuda`, NVML,
`nvidia-smi`, GL/Vulkan/EGL, the GSP firmware, `nvidia-settings` and `nvidia-persistenced`. The
`hardware.nvidia` module installs all of it as usual.

Only the backend modules are installed: `nvidia_rs.ko`, which takes the place of `nvidia.ko`
and `nvidia-uvm.ko` (UVM is built in), and `nvidia_rs_peermem.ko`. There is no display side:
no `nvidia-modeset` or `nvidia-drm`, and no KMS. A GPU owned by nvidia_rs serves CUDA, NVML
and NVENC/NVDEC, but cannot drive a desktop. A monitor attached to it gets at most the firmware
framebuffer.

`nixosModules.default` adds what nvidia_rs needs on top:

- `modprobe` aliases from the stock module names (`nvidia`, `nvidia_uvm`, `nvidia_modeset`,
  `nvidia_drm`) to `nvidia_rs`, so the stock module's module list loads nothing else. It also
  loads `nvidia_rs` explicitly, because it has no PCI aliases and never autoloads.
- `options nvidia_rs ...`, from `hardware.nvdriver.moduleParams`, which starts with these
  defaults:

  | parameter | default | |
  |---|---|---|
  | `pci_target` | `"*"` | every NVIDIA display-class device; a BDF list (`"0000:01:00.0,..."`) leaves the others alone |
  | `runtime_engines` | `1` | boot the engines at first open and keep them live |
  | `gsp_abi` | from the userspace | `620` for 620.70.06 / 620.73.04, `580` for 580.178.04 |
  | `driver_version` | from the userspace | the version string libcuda and NVML check |

  Override any of them, or add others (see the README's module options):
  `hardware.nvdriver.moduleParams.pci_target = "0000:01:00.0";`. The stock
  `hardware.nvidia.moduleParams` cannot carry them: it accepts only NVIDIA's own module names.
  Also, modprobe applies `options nvidia ...` only when the module is loaded under the name
  `nvidia`.
- Bind mounts from `/dev/nvidia-rs-rmapi-ctl`, `/dev/nvidia-rs-rmapi-gpuN` and
  `/dev/nvidia-rs-uvm` onto `/dev/nvidiactl`, `/dev/nvidiaN` and `/dev/nvidia-uvm`, the paths
  unmodified userspace opens (the same as `tools/bind_dev_nodes.sh`). A udev rule starts
  `nvdriver-bind@<node>.service` as each node appears.
- With `hardware.nvidia-container-toolkit.enable`, each bind also restarts
  `nvidia-container-toolkit-cdi-generator.service`. The toolkit does that on the `nvidia`
  module's udev event, which `nvidia_rs` never sends.

### Options

```nix
inputs.nvdriver.lib.nvidiaPackage config.boot.kernelPackages {
  userspace = "stable";  # default
}
```

`userspace` is the NVIDIA driver nvidia_rs is paired with. nvidia_rs implements three releases:
580.178.04, 620.70.06 and 620.73.04. Evaluation fails with a message for anything else. It
accepts:

- the name of a `kernelPackages.nvidiaPackages` attribute (`"stable"`, `"production"`, ...).
  `"stable"` is 620.73.04 on current nixos-unstable.
- `"580.178.04"`, the release nvdriver was reverse-engineered against. nixpkgs does not carry
  it, so the flake builds it with `nvidiaPackages.mkDriver` (`nix/nvidia-580.nix`).
- a driver package for the same kernel.

Which release a GPU needs:

| GPU | `userspace` |
|---|---|
| Turing, GA100, Ada, Hopper, Blackwell (GSP-RM) | `"stable"` (620.73.04) or `"580.178.04"` |
| GA10x, RTX 30 series (`ga10x_gsp=1` boots GSP-RM 580.178.04) | `"580.178.04"` |
| Maxwell, Pascal, Volta (no GSP) | any of the three |

Volta with CUDA 13 also needs [`volta-forever`](https://github.com/nbald/volta-forever).
`install.sh` installs it; the flake does not package it.

### Checking it after a reboot

```sh
lsmod | grep nvidia_rs
journalctl -k -b | grep -iE 'nvidia_rs|gsp'
findmnt /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia0
systemctl status 'nvdriver-bind@*'
timeout 30 nvidia-smi
NIXPKGS_ALLOW_UNFREE=1 nix shell --impure nixpkgs#cudaPackages.saxpy -c timeout 60 saxpy   # a CUDA kernel
```

## Flake outputs

| output | |
|---|---|
| `lib.nvidiaPackage` | the function above |
| `nixosModules.default` (`nvdriver`) | the wiring above |
| `packages.x86_64-linux.nvdriver-modules` (`default`) | the kernel modules for this flake's nixpkgs `linuxPackages`; a build check, not what a host loads |
| `packages.x86_64-linux.nvdriver-modules-latest` | the same for `linuxPackages_latest` |
| `checks.x86_64-linux.*` | both module builds, and `nixos-module`: a NixOS VM test (no GPU) that `nvidia_rs` loads through the stock names with its parameters, that the nodes are bound onto `/dev/nvidia*`, and that the GSP firmware is installed. Without KVM it runs under TCG and takes a few minutes. |
| `devShells.x86_64-linux.default` | the pinned toolchain from `rust-toolchain.toml`, Python, kmod, pahole |

The kernel build reads the toolchain pin from `rust-toolchain.toml` (through
[rust-overlay](https://github.com/oxalica/rust-overlay)), adds the kernel arch's bare-metal
`core`, and runs the same `make modules` as everywhere else, including
`tools/check_kernel_module.py`. The Rust object is partially linked with GNU `ld`, as upstream
does, even on clang-built kernels. `nvidia_rs.ko` and `nvidia_rs_peermem.ko` land in
`lib/modules/<version>/extra/nvdriver`. `kernel-open/Kbuild` also builds `nvidia_rs_modeset.ko`
and `nvidia_rs_drm.ko`, but they are not installed. The UVM and modeset bridges, which exist for
stock companion modules, are not built.

Only `x86_64-linux` is wired up. `ARCH=arm64` builds upstream but has not been tried through Nix.

## Developing with Nix

```sh
nix develop              # toolchain, python3, kmod, pahole
nix build .#nvdriver-modules
nix flake check
```

There is no `/lib/modules/$(uname -r)/build` on NixOS. In the dev shell, point the Makefile at
the `dev` output of a gcc-built kernel, such as the one the flake's checks use:

```sh
kdev=$(nix build --no-link --print-out-paths .#nvdriver-modules.passthru.kernel.dev)
make modules KERNEL_OUTPUT=$kdev/lib/modules/$(ls $kdev/lib/modules)/build
```

The dev shell has no clang, so for a clang-built kernel (CachyOS and the like) build through
`lib.nvidiaPackage` instead. It uses the kernel's own toolchain.
