# lib.nvidiaPackage: a hardware.nvidia.package whose kernel modules are nvdriver's.
#
#   hardware.nvidia.package = inputs.nvdriver.lib.nvidiaPackage config.boot.kernelPackages { };
#
# The userspace (libcuda, libnvidia-ml, GL/Vulkan, nvidia-smi, GSP firmware) stays the stock
# nixpkgs driver, so NixOS's hardware.nvidia module runs unchanged; only `open`/`mod` (the
# kernel modules it installs) are swapped. nixosModules.default supplies the rest of the wiring
# (module aliases and parameters, /dev/nvidia* nodes) when it sees `passthru.nvdriver`.
{
  lib,
  src,
  version,
  rustToolchainFor,
}: kernelPackages: {
  # an attribute of kernelPackages.nvidiaPackages ("stable", "production", ...), "580.178.04"
  # (built here; nixpkgs does not carry it), or an NVIDIA driver package for this kernel
  userspace ? "stable",
}: let
  inherit (kernelPackages) kernel;

  driver580 = import ./nvidia-580.nix;

  stock =
    if lib.isDerivation userspace
    then userspace
    else if userspace == driver580.version
    then kernelPackages.nvidiaPackages.mkDriver driver580
    else kernelPackages.nvidiaPackages.${userspace}
      or (throw "nvdriver: kernelPackages.nvidiaPackages has no \"${userspace}\"");

  # GSP-RM wire ABI of each userspace nvidia_rs can serve (src/nvidia/src/gpu/gsp_image.rs)
  gspAbis = {
    "580.178.04" = 580;
    "620.70.06" = 620;
    "620.73.04" = 620;
  };
  gspAbi =
    gspAbis.${
      stock.version
    }
    or (throw ''
      nvdriver: NVIDIA userspace ${stock.version} is not one nvidia_rs implements (${lib.concatStringsSep ", " (lib.attrNames gspAbis)}).
      Pass `userspace = "580.178.04"`, or a driver package of a supported version.'');

  kmod = kernelPackages.callPackage ./kmod.nix {
    inherit src version;
    rustToolchain = rustToolchainFor kernel;
  };
in
  stock.overrideAttrs (old: {
    passthru =
      old.passthru
      // {
        # nvidia_rs stands in for nvidia.ko and nvidia-uvm.ko; there is no nvidia-modeset/nvidia-drm
        open = kmod;
        mod = kmod;
        # nvidia_rs is built with -Z cf-protection=branch when the kernel has CONFIG_X86_KERNEL_IBT
        ibtSupport = true;
        nvdriver = {
          inherit kmod gspAbi;
          driverVersion = stock.version;
        };
      };
  })
