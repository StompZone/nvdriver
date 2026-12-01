# NixOS VM test of the module wiring. The VM has no NVIDIA GPU: nvidia_rs loads, registers its
# control and UVM nodes and owns nothing (as in tools/vm/run_guest.py), which is enough to
# check that the stock hardware.nvidia setup plus nixosModules.default loads it under the
# stock names, with its parameters, and binds the nodes onto /dev/nvidia*.
{
  pkgs,
  nvdriver,
}:
pkgs.testers.runNixOSTest {
  name = "nvdriver-nixos-module";

  nodes.machine = {
    config,
    lib,
    ...
  }: {
    imports = [nvdriver.nixosModules.default];

    # qemu-vm.nix pins videoDrivers to [ "modesetting" ] with mkVMOverride; at the same priority the
    # lists merge, which is enough to enable hardware.nvidia
    services.xserver.videoDrivers = lib.mkVMOverride ["nvidia"];
    hardware.nvidia.open = true;
    hardware.nvidia.package = nvdriver.lib.nvidiaPackage config.boot.kernelPackages {};
    hardware.nvdriver.moduleParams.system_memory_pool_retain_mb = 0;
  };

  testScript = {nodes, ...}: let
    version = nodes.machine.hardware.nvidia.package.version;
  in ''
    machine.wait_for_unit("multi-user.target")

    with subtest("nvidia_rs is loaded through the stock module names, with its parameters"):
        machine.succeed("systemctl is-active systemd-modules-load.service")
        machine.succeed("lsmod | grep -w nvidia_rs")
        machine.fail("lsmod | grep -w nvidia")
        machine.succeed("modprobe nvidia && modprobe nvidia_uvm && modprobe nvidia_drm")
        machine.succeed("lsmod | grep -w nvidia_rs")
        machine.succeed("grep -x '${version}' /sys/module/nvidia_rs/parameters/driver_version")
        machine.succeed("grep -x 620 /sys/module/nvidia_rs/parameters/gsp_abi")
        machine.succeed("grep -x '[*]' /sys/module/nvidia_rs/parameters/pci_target")
        machine.succeed("grep -x Y /sys/module/nvidia_rs/parameters/runtime_engines")
        machine.succeed("grep -x 0 /sys/module/nvidia_rs/parameters/system_memory_pool_retain_mb")

    with subtest("nvidia_rs nodes are bound onto the stock paths"):
        machine.wait_until_succeeds("findmnt -n -o SOURCE /dev/nvidiactl | grep -F '[/nvidia-rs-rmapi-ctl]'")
        machine.wait_until_succeeds("findmnt -n -o SOURCE /dev/nvidia-uvm | grep -F '[/nvidia-rs-uvm]'")
        machine.succeed("test -c /dev/nvidiactl -a -c /dev/nvidia-uvm")
        machine.succeed("systemctl show -p Result 'nvdriver-bind@nvidia-rs-rmapi-ctl.service' | grep -x Result=success")

    with subtest("the GSP-RM firmware nvidia_rs asks for is installed"):
        machine.succeed("test -e \"$(cat /sys/module/firmware_class/parameters/path)/nvidia/${version}/gsp_tu10x.bin\"")
  '';
}
