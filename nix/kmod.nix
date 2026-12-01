# The backend kernel modules for one kernel: nvidia_rs.ko (RM API, built-in UVM) and
# nvidia_rs_peermem.ko (GPUDirect RDMA).
{
  lib,
  stdenv,
  kernel,
  kernelModuleMakeFlags,
  python3,
  binutils-unwrapped,
  kmod,
  rustToolchain,
  src,
  version,
}: let
  kdir = "${kernel.dev}/lib/modules/${kernel.modDirVersion}/build";

  makeFlags =
    kernelModuleMakeFlags
    ++ [
      "KERNEL_UNAME=${kernel.modDirVersion}"
      "KERNEL_SOURCES=${kernel.dev}/lib/modules/${kernel.modDirVersion}/source"
      "KERNEL_OUTPUT=${kdir}"
      "RUSTC=${rustToolchain}/bin/rustc"
    ];
  make = "make -j\"$NIX_BUILD_CORES\" ${lib.escapeShellArgs makeFlags}";
in
  stdenv.mkDerivation {
    pname = "nvdriver";
    version = "${version}-${kernel.version}";
    inherit src;

    nativeBuildInputs =
      kernel.moduleBuildDependencies
      ++ [
        rustToolchain
        python3
        kmod # modinfo for tools/check_kernel_module.py
      ];

    # tools/check_kernel_module.py reads the kernel config from here, and parses GNU objdump syntax
    KERNEL_OUTPUT = kdir;
    preBuild = ''
      mkdir -p reports
      export PATH=${binutils-unwrapped}/bin:$PATH
    '';

    # The Rust object is partially linked with `ld -r --gc-sections` (src/nvidia/Makefile), which
    # upstream runs with GNU ld even on clang kernels; the kernel flags would hand it ld.lld.
    buildPhase = ''
      runHook preBuild
      ${make} -C src/nvidia all LD=${binutils-unwrapped}/bin/ld OBJCOPY=${binutils-unwrapped}/bin/objcopy
      ${make} modules
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      ${make} -C ${kdir} M="$PWD/kernel-open" \
        INSTALL_MOD_PATH="$out" INSTALL_MOD_DIR=extra/nvdriver modules_install
      # kernel-open/Kbuild also builds the display side (GEM-only DRM, modeset node); not shipped
      rm "$out/lib/modules/${kernel.modDirVersion}/extra/nvdriver/"nvidia_rs_{modeset,drm}.ko*
      runHook postInstall
    '';

    passthru = {inherit kernel rustToolchain;};

    meta = {
      description = "nvdriver backend kernel modules (nvidia_rs, nvidia_rs_peermem) for Linux ${kernel.version}";
      homepage = "https://github.com/QuixiAI/nvdriver";
      license = lib.licenses.mit;
      platforms = ["x86_64-linux"];
    };
  }
