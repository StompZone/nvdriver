//! Turing (TU102..TU117) falcon sequences for the GSP-RM boot: reset, PIO into IMEM / DMEM, the generic-bootloader
//! "boot with loader" start used for FWSEC v2 on the GSP falcon, the "boot direct" start used for Booter Load /
//! Unload on SEC2, CPU start and halt wait.
//!
//! Every sequence mirrors NVIDIA's open RM at tag 580.178.04 (MIT; the GSP-RM version this driver boots); the
//! file:line of each function is given on it (paths under `src/nvidia/src/kernel/gpu/`). Register offsets are from
//! `src/common/inc/swref/published/turing/tu102/dev_falcon_v4.h`, `dev_fbif_v4.h`, `dev_riscv_pri.h`, `dev_gsp.h`,
//! `dev_sec_pri.h`. The GA102 boot-ROM registers (`NV_PFALCON2_FALCON_BROM_*`) do not exist on Turing and are never
//! touched here.
//!
//! Every poll is bounded by a caller-given timeout and returns a [`FlcnError`] naming the stage, the register and
//! its last value; nothing here loops without a bound or panics on device data.

use crate::gpu::ga10x_gsp::{TuHsLayout, TU_BOOT_DIRECT, TU_BOOT_WITH_LOADER};

/// `NV_PGSP` (dev_gsp.h): the GSP falcon.
pub const GSP_BASE: u32 = 0x11_0000;
/// `NV_PSEC` (dev_sec_pri.h): the SEC2 falcon (nouveau `tu102_sec2_new` overrides TOP with the same address).
pub const SEC2_BASE: u32 = 0x84_0000;
/// `NV_FALCON2_GSP_BASE` - `NV_PGSP` (dev_gsp.h: 0x111000): the GSP's RISC-V register block.
pub const GSP_RISCV_OFFSET: u32 = 0x1000;

// dev_falcon_v4.h (falcon-relative)
pub const MAILBOX0: u32 = 0x040;
pub const MAILBOX1: u32 = 0x044;
pub const OS: u32 = 0x080;
pub const RM: u32 = 0x084;
pub const HWCFG2: u32 = 0x0f4;
pub const CPUCTL: u32 = 0x100;
pub const BOOTVEC: u32 = 0x104;
pub const HWCFG: u32 = 0x108;
pub const DMACTL: u32 = 0x10c;
pub const CPUCTL_ALIAS: u32 = 0x130;
pub const TRACEPC_TIDX: u32 = 0x148;
pub const TRACEPC_DATA: u32 = 0x14c;
pub const IMEMC0: u32 = 0x180;
pub const IMEMD0: u32 = 0x184;
pub const IMEMT0: u32 = 0x188;
pub const DMEMC0: u32 = 0x1c0;
pub const DMEMD0: u32 = 0x1c4;
pub const SCTL: u32 = 0x240;
/// `NV_PGSP_FALCON_ENGINE` / `NV_PSEC_FALCON_ENGINE` (0x1103c0 / 0x8403c0), bit 0 = RESET.
pub const ENGINE: u32 = 0x3c0;
/// `NV_PGSP_FBIF_BASE` / `NV_PSEC_FBIF_BASE` - falcon base.
pub const FBIF: u32 = 0x600;
/// `NV_PFALCON_FBIF_CTL` (dev_fbif_v4.h).
pub const FBIF_CTL: u32 = FBIF + 0x24;
// dev_riscv_pri.h (relative to the RISC-V block)
pub const RISCV_CORE_SWITCH_RISCV_STATUS: u32 = 0x240;
pub const RISCV_CPUCTL: u32 = 0x268;

pub const CPUCTL_STARTCPU: u32 = 1 << 1;
pub const CPUCTL_HALTED: u32 = 1 << 4;
pub const CPUCTL_ALIAS_EN: u32 = 1 << 6;
pub const DMACTL_SCRUBBING: u32 = (1 << 1) | (1 << 2);
pub const FBIF_CTL_ALLOW_PHYS_NO_CTX: u32 = 1 << 7;
pub const HWCFG2_RISCV: u32 = 1 << 10;
const IMEMC_AINCW: u32 = 1 << 24;
const IMEMC_SECURE: u32 = 1 << 28;
const DMEMC_AINCW: u32 = 1 << 24;
/// `kflcnMaskImemAddr_TU102` / `kflcnMaskDmemAddr_TU102` (kernel_falcon_tu102.c:402, :420): OFFS 7:2 | BLK 15:8.
const MEM_ADDR_MASK: u32 = 0xfffc;
/// `FLCN_RESET_PROPAGATION_DELAY_COUNT` (inc/kernel/gpu/falcon/falcon_common.h:64).
const RESET_PROPAGATION_READS: u32 = 10;
/// `FLCN_BLK_ALIGNMENT`, `FALCON_IMEM_BLKSIZE2` (falcon_common.h:29, :44).
pub const BLK: u32 = 256;
/// The generic bootloader's DMA index (`blDmemDesc.ctxDma = 4`, kernel_gsp_falcon_tu102.c:235).
pub const BL_CTX_DMA: u32 = 4;
/// `sizeof(RM_FLCN_BL_DMEM_DESC)` (arch/nvalloc/common/inc/rmflcnbl.h): 21 words.
pub const BL_DMEM_DESC_BYTES: usize = 84;

/// Register access and time for the sequences (the kernel: BAR0 and the monotonic clock; tests: a model).
pub trait FalconIo {
    fn rd(&mut self, addr: u32) -> u32;
    fn wr(&mut self, addr: u32, v: u32);
    fn now_us(&mut self) -> u64;
    fn delay_us(&mut self, us: u32);
}

/// Where a sequence stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Stage {
    ResetScrub = 1,
    ImemCopy = 2,
    DmemCopy = 3,
    LoaderFit = 4,
    Halt = 5,
    Layout = 6,
    DeviceGone = 7,
    Source = 8,
}

/// A failed sequence: the stage, the register it was on and that register's last value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlcnError {
    pub stage: Stage,
    pub reg: u32,
    pub value: u32,
}

impl FlcnError {
    const fn new(stage: Stage, reg: u32, value: u32) -> Self {
        Self { stage, reg, value }
    }
}

pub type Result<T> = core::result::Result<T, FlcnError>;

fn rmw(io: &mut impl FalconIo, a: u32, clear: u32, set: u32) {
    let v = io.rd(a);
    io.wr(a, (v & !clear) | set);
}

/// A PRI access error read back instead of a register value (`0xbadf....`, e.g. `0xbadf5040` for a timed-out or
/// unpowered unit). Not a value any polled falcon register (DMACTL, CPUCTL) holds in normal operation.
pub const fn is_pri_error(v: u32) -> bool {
    v >> 16 == 0xbadf
}

/// Polls `cond(reg value)` on `a` until true or `timeout_us`; sleeps `step_us` between reads. All-ones (the device
/// gone from the bus) ends the poll at once.
fn poll(
    io: &mut impl FalconIo,
    a: u32,
    timeout_us: u64,
    step_us: u32,
    stage: Stage,
    mut cond: impl FnMut(u32) -> bool,
) -> Result<u32> {
    let end = io.now_us().saturating_add(timeout_us);
    loop {
        let v = io.rd(a);
        // all-ones first: it would satisfy "halted" and every other set-bit test
        if v == u32::MAX {
            return Err(FlcnError::new(Stage::DeviceGone, a, v));
        }
        // a PRI error (0xbadfxxxx: falcon not responding) clears most bits and would read as "scrub done"; it
        // never satisfies a poll, so it ends as a timeout carrying that value
        if !is_pri_error(v) && cond(v) {
            return Ok(v);
        }
        if io.now_us() > end {
            let v = io.rd(a);
            return if !is_pri_error(v) && cond(v) {
                Ok(v)
            } else {
                Err(FlcnError::new(stage, a, v))
            };
        }
        io.delay_us(step_us);
    }
}

/// `kflcnReset_TU102` (falcon/arch/turing/kernel_falcon_tu102.c:177-196): no pre-reset wait on Turing
/// (`kflcnPreResetWait_56cd7a`, generated/g_kernel_falcon_nvoc.c:540), the engine reset pulse with 10 propagation
/// reads on each edge (`kgspResetHw_TU102` gsp/arch/turing/kernel_gsp_tu102.c:981, `ksec2ResetHw_TU102`
/// sec2/arch/turing/kernel_sec2_tu102.c:64), the IMEM/DMEM scrub wait (`kflcnWaitForResetToFinish_TU102`
/// kernel_falcon_tu102.c:305, DMACTL bits 1 and 2), then `NV_PFALCON_FALCON_RM` = `PMC_BOOT_0`. Leaves the core in
/// falcon mode; on Turing the same reset also readies the GSP for RISC-V (`kflcnResetIntoRiscv_TU102` :200).
/// Returns DMACTL after the scrub.
pub fn reset(io: &mut impl FalconIo, base: u32, boot0: u32, timeout_us: u64) -> Result<u32> {
    let e = base + ENGINE;
    rmw(io, e, 1, 1);
    for _ in 0..RESET_PROPAGATION_READS {
        let _ = io.rd(e);
    }
    rmw(io, e, 1, 0);
    for _ in 0..RESET_PROPAGATION_READS {
        let _ = io.rd(e);
    }
    let dmactl = poll(io, base + DMACTL, timeout_us, 10, Stage::ResetScrub, |v| {
        v & DMACTL_SCRUBBING == 0
    })?;
    io.wr(base + RM, boot0);
    Ok(dmactl)
}

/// `kflcnDisableCtxReq_TU102` (kernel_falcon_tu102.c:255-271): FBIF_CTL.ALLOW_PHYS_NO_CTX, DMACTL = 0.
pub fn disable_ctx_req(io: &mut impl FalconIo, base: u32) {
    rmw(io, base + FBIF_CTL, 0, FBIF_CTL_ALLOW_PHYS_NO_CTX);
    io.wr(base + DMACTL, 0);
}

/// IMEM bytes from `NV_PFALCON_FALCON_HWCFG.IMEM_SIZE` (8:0, 256-byte blocks).
pub fn imem_blocks(io: &mut impl FalconIo, base: u32) -> u32 {
    io.rd(base + HWCFG) & 0x1ff
}

/// `s_imemCopyTo_TU102` (gsp/arch/turing/kernel_gsp_falcon_tu102.c:101-155): IMEMC(0) = masked address | AINCW |
/// SECURE, then for every 64 words (one 256-byte block) IMEMT(0) = tag (`tag >> 8` first, incrementing), IMEMD(0) =
/// word. `word(off)` returns the source word at byte offset `off` (`src_off + 4 * i`).
#[allow(clippy::too_many_arguments)]
pub fn imem_copy(
    io: &mut impl FalconIo,
    base: u32,
    dst: u32,
    len: u32,
    secure: bool,
    tag: u32,
    src_off: u32,
    mut word: impl FnMut(u32) -> Option<u32>,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if !dst.is_multiple_of(BLK) || !len.is_multiple_of(4) {
        return Err(FlcnError::new(Stage::ImemCopy, dst, len));
    }
    let mut c = (dst & MEM_ADDR_MASK) | IMEMC_AINCW;
    if secure {
        c |= IMEMC_SECURE;
    }
    io.wr(base + IMEMC0, c);
    let mut t = tag >> 8;
    for i in 0..len / 4 {
        if i & ((1 << (8 - 2)) - 1) == 0 {
            io.wr(base + IMEMT0, t & 0xffff);
            t = t.wrapping_add(1);
        }
        let off = src_off
            .checked_add(i * 4)
            .ok_or(FlcnError::new(Stage::Source, src_off, i))?;
        let w = word(off).ok_or(FlcnError::new(Stage::Source, off, len))?;
        io.wr(base + IMEMD0, w);
    }
    Ok(())
}

/// `s_dmemCopyTo_TU102` (kernel_gsp_falcon_tu102.c:49-89): DMEMC(0) = masked address | AINCW, then DMEMD(0) per word.
pub fn dmem_copy(
    io: &mut impl FalconIo,
    base: u32,
    dst: u32,
    len: u32,
    src_off: u32,
    mut word: impl FnMut(u32) -> Option<u32>,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if !dst.is_multiple_of(4) || !len.is_multiple_of(4) {
        return Err(FlcnError::new(Stage::DmemCopy, dst, len));
    }
    io.wr(base + DMEMC0, (dst & MEM_ADDR_MASK) | DMEMC_AINCW);
    for i in 0..len / 4 {
        let off = src_off
            .checked_add(i * 4)
            .ok_or(FlcnError::new(Stage::Source, src_off, i))?;
        let w = word(off).ok_or(FlcnError::new(Stage::Source, off, len))?;
        io.wr(base + DMEMD0, w);
    }
    Ok(())
}

/// Little-endian word `off` of `b`, or `None` past its end.
pub fn le_word(b: &[u8], off: u32) -> Option<u32> {
    let o = off as usize;
    let s = b.get(o..o.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// `RM_FLCN_BL_DMEM_DESC` (arch/nvalloc/common/inc/rmflcnbl.h) as `s_prepareHsFalconWithLoader` fills it
/// (kernel_gsp_falcon_tu102.c:228-246): reserved and signature zero, `ctxDma` 4, code and data system-memory
/// addresses, the non-secure / secure code offsets and sizes, entry point 0, data size (unaligned), argc / argv 0.
/// (580.178.04 leaves `reserved` / `argc` / `argv` as stack contents; 615.71.09 zeroes the whole descriptor first,
/// which is what is done here.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlDmemDesc {
    pub ctx_dma: u32,
    pub code_dma_base: u64,
    pub non_secure_code_off: u32,
    pub non_secure_code_size: u32,
    pub secure_code_off: u32,
    pub secure_code_size: u32,
    pub code_entry_point: u32,
    pub data_dma_base: u64,
    pub data_size: u32,
}

impl BlDmemDesc {
    /// The descriptor for a with-loader layout whose buffer is at `buf_dma` (code region at 0, data region at
    /// `l.data_offset`), as `s_prepareHsFalconWithLoader` builds it from the two memdescs NVIDIA allocates.
    pub fn for_loader(l: &TuHsLayout, buf_dma: u64) -> Option<Self> {
        if l.kind != TU_BOOT_WITH_LOADER {
            return None;
        }
        Some(Self {
            ctx_dma: BL_CTX_DMA,
            code_dma_base: buf_dma,
            non_secure_code_off: l.imem_ns_pa,
            non_secure_code_size: l.imem_ns_size,
            secure_code_off: l.imem_sec_pa,
            secure_code_size: l.imem_sec_size,
            code_entry_point: 0,
            data_dma_base: buf_dma.checked_add(u64::from(l.data_offset))?,
            data_size: l.dmem_size,
        })
    }

    /// The 84 descriptor bytes (`RM_FLCN_U64` = lo, hi).
    pub fn to_bytes(&self) -> [u8; BL_DMEM_DESC_BYTES] {
        let words: [u32; 21] = [
            0,
            0,
            0,
            0, // reserved[4]
            0,
            0,
            0,
            0, // signature[4]
            self.ctx_dma,
            self.code_dma_base as u32,
            (self.code_dma_base >> 32) as u32,
            self.non_secure_code_off,
            self.non_secure_code_size,
            self.secure_code_off,
            self.secure_code_size,
            self.code_entry_point,
            self.data_dma_base as u32,
            (self.data_dma_base >> 32) as u32,
            self.data_size,
            0, // argc
            0, // argv
        ];
        let mut out = [0u8; BL_DMEM_DESC_BYTES];
        let mut i = 0;
        while i < 21 {
            let b = words[i].to_le_bytes();
            out[4 * i] = b[0];
            out[4 * i + 1] = b[1];
            out[4 * i + 2] = b[2];
            out[4 * i + 3] = b[3];
            i += 1;
        }
        out
    }
}

/// What [`setup_loader`] programmed (for the log).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoaderInfo {
    pub imem_blocks: u32,
    pub bl_imem_dst: u32,
    pub bootvec: u32,
    pub transcfg: u32,
}

/// The with-loader preparation of `s_prepareHsFalconWithLoader` (kernel_gsp_falcon_tu102.c:202-290), after the
/// descriptor is built: `kflcnDisableCtxReq`, FBIF TRANSCFG(ctxDma) TARGET = COHERENT_SYSMEM (1:0 = 1), MEM_TYPE =
/// PHYSICAL (bit 2), other bits kept; the descriptor to DMEM 0; the bootloader's code (`blCodeSize` rounded to 256)
/// to the top of IMEM (`HWCFG.IMEM_SIZE - blocks`), non-secure, tagged from `blStartTag << 8`; BOOTVEC =
/// `blStartTag << 8`. `bl_code` is the bootloader image from its start (NVIDIA copies from `pBlImg` itself).
pub fn setup_loader(
    io: &mut impl FalconIo,
    base: u32,
    bl_code: &[u8],
    bl_code_size: u32,
    bl_start_tag: u32,
    desc: &BlDmemDesc,
) -> Result<LoaderInfo> {
    let bl_size = bl_code_size.checked_add(BLK - 1).ok_or(FlcnError::new(
        Stage::LoaderFit,
        bl_code_size,
        0,
    ))? & !(BLK - 1);
    if bl_size == 0 || bl_size as usize > bl_code.len() || desc.ctx_dma >= 8 {
        return Err(FlcnError::new(
            Stage::LoaderFit,
            bl_size,
            bl_code.len() as u32,
        ));
    }
    disable_ctx_req(io, base);
    let tc = base + FBIF + 4 * desc.ctx_dma;
    rmw(io, tc, 0x7, 0x1 | 0x4);
    let transcfg = io.rd(tc);
    let d = desc.to_bytes();
    dmem_copy(io, base, 0, BL_DMEM_DESC_BYTES as u32, 0, |o| {
        le_word(&d, o)
    })?;
    let blocks = imem_blocks(io, base);
    let dst_blk = blocks.checked_sub(bl_size / BLK).ok_or(FlcnError::new(
        Stage::LoaderFit,
        base + HWCFG,
        blocks,
    ))?;
    let virt = bl_start_tag << 8;
    imem_copy(io, base, dst_blk << 8, bl_size, false, virt, 0, |o| {
        le_word(bl_code, o)
    })?;
    io.wr(base + BOOTVEC, virt);
    Ok(LoaderInfo {
        imem_blocks: blocks,
        bl_imem_dst: dst_blk << 8,
        bootvec: virt,
        transcfg,
    })
}

/// `s_prepareHsFalconDirect` (kernel_gsp_falcon_tu102.c:157-200): `kflcnDisableCtxReq`; the non-secure code to IMEM
/// 0 tagged `imemNsPa`; the secure code right after it (`NV_ALIGN_UP(imemNsSize, 256)`) tagged `imemSecPa`, secure;
/// DMEM at `dmemPa` from `dataOffset` (signature already patched); BOOTVEC 0. `word(off)` reads the (patched) image
/// at byte offset `off`.
pub fn setup_direct(
    io: &mut impl FalconIo,
    base: u32,
    l: &TuHsLayout,
    mut word: impl FnMut(u32) -> Option<u32>,
) -> Result<()> {
    if l.kind != TU_BOOT_DIRECT {
        return Err(FlcnError::new(Stage::Layout, l.kind as u32, 0));
    }
    disable_ctx_req(io, base);
    imem_copy(
        io,
        base,
        0,
        l.imem_ns_size,
        false,
        l.imem_ns_pa,
        l.imem_ns_pa,
        &mut word,
    )?;
    let sec_dst = l.imem_ns_size.checked_add(BLK - 1).ok_or(FlcnError::new(
        Stage::Layout,
        l.imem_ns_size,
        0,
    ))? & !(BLK - 1);
    imem_copy(
        io,
        base,
        sec_dst,
        l.imem_sec_size,
        true,
        l.imem_sec_pa,
        l.imem_sec_pa,
        &mut word,
    )?;
    dmem_copy(io, base, l.dmem_pa, l.dmem_size, l.data_offset, &mut word)?;
    io.wr(base + BOOTVEC, 0);
    Ok(())
}

/// `kflcnStartCpu_TU102` (kernel_falcon_tu102.c:236-251): CPUCTL_ALIAS.STARTCPU when CPUCTL.ALIAS_EN, else
/// CPUCTL.STARTCPU.
pub fn start_cpu(io: &mut impl FalconIo, base: u32) {
    if io.rd(base + CPUCTL) & CPUCTL_ALIAS_EN != 0 {
        io.wr(base + CPUCTL_ALIAS, CPUCTL_STARTCPU);
    } else {
        io.wr(base + CPUCTL, CPUCTL_STARTCPU);
    }
}

/// `kflcnWaitForHalt_TU102` (kernel_falcon_tu102.c:332-363): CPUCTL.HALTED within `timeout_us`.
pub fn wait_halt(io: &mut impl FalconIo, base: u32, timeout_us: u64) -> Result<u32> {
    poll(io, base + CPUCTL, timeout_us, 50, Stage::Halt, |v| {
        v & CPUCTL_HALTED != 0
    })
}

/// The tail of `kgspExecuteHsFalcon_TU102` (kernel_gsp_falcon_tu102.c:309-361): the mailboxes written if given,
/// the CPU started, the halt waited for, the mailboxes read back. Returns (halt result, mailbox0, mailbox1).
pub fn execute(
    io: &mut impl FalconIo,
    base: u32,
    mbox0: Option<u32>,
    mbox1: Option<u32>,
    timeout_us: u64,
) -> (Result<u32>, u32, u32) {
    if let Some(m) = mbox0 {
        io.wr(base + MAILBOX0, m);
    }
    if let Some(m) = mbox1 {
        io.wr(base + MAILBOX1, m);
    }
    start_cpu(io, base);
    let r = wait_halt(io, base, timeout_us);
    let m0 = io.rd(base + MAILBOX0);
    let m1 = io.rd(base + MAILBOX1);
    (r, m0, m1)
}

/// `kflcnIsRiscvActive_TU102` (kernel_falcon_tu102.c:139-150): `NV_PRISCV_RISCV_CORE_SWITCH_RISCV_STATUS` bit 0
/// (GSP RISC-V block + 0x240). On GA102 the check is RISCV_CPUCTL (+0x388) bit 7 instead.
pub fn gsp_riscv_active(io: &mut impl FalconIo) -> bool {
    io.rd(GSP_BASE + GSP_RISCV_OFFSET + RISCV_CORE_SWITCH_RISCV_STATUS) & 1 != 0
}

/// `_kgspIsProcessorSuspended` (gsp/arch/turing/kernel_gsp_tu102.c:1226-1239): GSP mailbox0 == 0x80000000.
pub fn gsp_processor_suspended(io: &mut impl FalconIo) -> bool {
    io.rd(GSP_BASE + MAILBOX0) == 0x8000_0000
}

/// For a failed start: SCTL, TRACEPC_TIDX and up to 8 trace entries (nouveau `gm200_flcn_tracepc`). Writes only
/// the trace index register. Returns (sctl, tidx, entries, count).
pub fn tracepc(io: &mut impl FalconIo, base: u32) -> (u32, u32, [u32; 8], usize) {
    let sctl = io.rd(base + SCTL);
    let tidx = io.rd(base + TRACEPC_TIDX);
    let nr = (((tidx >> 16) & 0xff) as usize).min(8);
    let mut pcs = [0u32; 8];
    for (sp, pc) in pcs.iter_mut().enumerate().take(nr) {
        io.wr(base + TRACEPC_TIDX, sp as u32);
        *pc = io.rd(base + TRACEPC_DATA);
    }
    (sctl, tidx, pcs, nr)
}

#[cfg(test)]
#[path = "tu102_falcon_tests.rs"]
mod tests;
