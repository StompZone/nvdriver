//! A register-level model of a Turing falcon (IMEMC/IMEMT/IMEMD and DMEMC/DMEMD auto-increment, the engine
//! reset and scrub, CPUCTL start / halt) driving the sequences of `tu102_falcon`.
extern crate std;
use super::*;
use crate::gpu::ga10x_gsp::TuHsLayout;
use std::collections::BTreeMap;
use std::vec;
use std::vec::Vec;

struct Model {
    base: u32,
    regs: BTreeMap<u32, u32>,
    imem: Vec<u32>,
    /// per 256-byte IMEM block: (tag, secure), set when the block's first word is written
    blocks: BTreeMap<u32, (u32, bool)>,
    dmem: Vec<u32>,
    imemc: u32,
    imemt: u32,
    dmemc: u32,
    t_us: u64,
    /// how long after reset the scrub takes; None = never ends
    scrub_us: Option<u64>,
    scrub_done_at: u64,
    /// how long after STARTCPU the core halts; None = never
    halt_us: Option<u64>,
    halt_at: Option<u64>,
    started: u32,
    writes: Vec<(u32, u32)>,
}

impl Model {
    fn new(base: u32, imem_blocks: u32) -> Self {
        let mut regs = BTreeMap::new();
        regs.insert(base + HWCFG, imem_blocks | (0x40 << 9));
        regs.insert(base + FBIF + 4 * 4, 0x0000_0110); // TRANSCFG(4) with unrelated high bits set
        regs.insert(base + FBIF_CTL, 0x0000_0001);
        Self {
            base,
            regs,
            imem: vec![0; (imem_blocks * 64) as usize],
            blocks: BTreeMap::new(),
            dmem: vec![0; 0x4000],
            imemc: 0,
            imemt: 0,
            dmemc: 0,
            t_us: 0,
            scrub_us: Some(30),
            scrub_done_at: 0,
            halt_us: Some(500),
            halt_at: None,
            started: 0,
            writes: Vec::new(),
        }
    }
    fn imem_bytes(&self, at: u32, n: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for i in 0..n / 4 {
            v.extend_from_slice(&self.imem[(at / 4) as usize + i].to_le_bytes());
        }
        v
    }
    fn dmem_bytes(&self, at: u32, n: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for i in 0..n / 4 {
            v.extend_from_slice(&self.dmem[(at / 4) as usize + i].to_le_bytes());
        }
        v
    }
}

impl FalconIo for Model {
    fn rd(&mut self, a: u32) -> u32 {
        let o = a.wrapping_sub(self.base);
        match o {
            DMACTL => {
                let busy = match self.scrub_us {
                    None => true,
                    Some(_) => self.t_us < self.scrub_done_at,
                };
                (self.regs.get(&a).copied().unwrap_or(0) & !DMACTL_SCRUBBING)
                    | if busy { DMACTL_SCRUBBING } else { 0 }
            }
            CPUCTL => {
                let halted = matches!(self.halt_at, Some(t) if self.t_us >= t);
                self.regs.get(&a).copied().unwrap_or(0) | if halted { CPUCTL_HALTED } else { 0 }
            }
            _ => self.regs.get(&a).copied().unwrap_or(0),
        }
    }
    fn wr(&mut self, a: u32, v: u32) {
        self.writes.push((a, v));
        let o = a.wrapping_sub(self.base);
        match o {
            IMEMC0 => self.imemc = v,
            IMEMT0 => self.imemt = v,
            IMEMD0 => {
                let addr = self.imemc & 0xfffc;
                if addr.is_multiple_of(256) {
                    self.blocks
                        .insert(addr / 256, (self.imemt, self.imemc & (1 << 28) != 0));
                }
                self.imem[(addr / 4) as usize] = v;
                if self.imemc & (1 << 24) != 0 {
                    self.imemc = (self.imemc & !0xfffc) | ((addr + 4) & 0xfffc);
                }
            }
            DMEMC0 => self.dmemc = v,
            DMEMD0 => {
                let addr = self.dmemc & 0xfffc;
                self.dmem[(addr / 4) as usize] = v;
                if self.dmemc & (1 << 24) != 0 {
                    self.dmemc = (self.dmemc & !0xfffc) | ((addr + 4) & 0xfffc);
                }
            }
            ENGINE => {
                if self.regs.get(&a).copied().unwrap_or(0) & 1 != 0 && v & 1 == 0 {
                    self.scrub_done_at = self.t_us + self.scrub_us.unwrap_or(0);
                }
                self.regs.insert(a, v);
            }
            CPUCTL | CPUCTL_ALIAS => {
                if v & CPUCTL_STARTCPU != 0 {
                    self.started += 1;
                    self.halt_at = self.halt_us.map(|d| self.t_us + d);
                }
                if o == CPUCTL {
                    self.regs.insert(a, v & !CPUCTL_STARTCPU);
                }
            }
            _ => {
                self.regs.insert(a, v);
            }
        }
    }
    fn now_us(&mut self) -> u64 {
        self.t_us
    }
    fn delay_us(&mut self, us: u32) {
        self.t_us += u64::from(us.max(1));
    }
}

#[test]
fn reset_pulses_the_engine_waits_for_scrub_and_writes_rm() {
    let mut m = Model::new(GSP_BASE, 0x100);
    let d = reset(&mut m, GSP_BASE, 0x1680_00a1, 10_000).unwrap();
    assert_eq!(d & DMACTL_SCRUBBING, 0);
    let eng: Vec<u32> = m
        .writes
        .iter()
        .filter(|w| w.0 == GSP_BASE + ENGINE)
        .map(|w| w.1)
        .collect();
    assert_eq!(eng, [1, 0]);
    assert_eq!(m.regs[&(GSP_BASE + RM)], 0x1680_00a1);
    // no GA102 registers: nothing at RV+0x668 (BCR), +0x210/0x19c/0x198/0x180 (BROM), 0x0f4 is never written
    for (a, _) in &m.writes {
        let o = a - GSP_BASE;
        assert!(
            ![0x1668, 0x1210, 0x119c, 0x1198, 0x1180, 0x0f4].contains(&o),
            "{o:#x}"
        );
    }
}

#[test]
fn reset_times_out_cleanly_when_the_scrub_never_ends() {
    let mut m = Model::new(SEC2_BASE, 0x100);
    m.scrub_us = None;
    let e = reset(&mut m, SEC2_BASE, 0x1680_00a1, 1_000).unwrap_err();
    assert_eq!(e.stage, Stage::ResetScrub);
    assert_eq!(e.reg, SEC2_BASE + DMACTL);
    assert!(m.t_us >= 1_000 && m.t_us < 2_000);
    assert!(!m.regs.contains_key(&(SEC2_BASE + RM)));
}

#[test]
fn loader_puts_the_bl_on_top_of_imem_and_the_desc_at_dmem_0() {
    let mut m = Model::new(GSP_BASE, 0x100); // 64 KiB IMEM
    let bl = crate::gpu::gsp_ucode::GENERIC_BL_TU102;
    let l = TuHsLayout {
        kind: crate::gpu::ga10x_gsp::TU_BOOT_WITH_LOADER,
        imem_ns_pa: 0,
        imem_ns_size: 0x400,
        imem_sec_pa: 0x400,
        imem_sec_size: 0x9600,
        imem_size: 0x9a00,
        data_offset: 0x9a00,
        dmem_pa: 0,
        dmem_size: 0x3f0,
        code_entry: 0,
    };
    let desc = BlDmemDesc::for_loader(&l, 0x1_2345_6700).unwrap();
    let info = setup_loader(
        &mut m,
        GSP_BASE,
        bl,
        crate::gpu::gsp_ucode::GENERIC_BL_TU102_CODE_SIZE,
        crate::gpu::gsp_ucode::GENERIC_BL_TU102_START_TAG,
        &desc,
    )
    .unwrap();
    assert_eq!(info.bl_imem_dst, 0xfe00);
    assert_eq!(info.bootvec, 0xfd00);
    assert_eq!(m.regs[&(GSP_BASE + BOOTVEC)], 0xfd00);
    // TRANSCFG(4): target coherent sysmem (1), physical (bit 2), other bits kept
    assert_eq!(m.regs[&(GSP_BASE + 0x610)], 0x115);
    assert_eq!(info.transcfg, 0x115);
    // ctx: ALLOW_PHYS_NO_CTX added to FBIF_CTL, DMACTL 0
    assert_eq!(m.regs[&(GSP_BASE + FBIF_CTL)], 0x81);
    assert_eq!(m.regs[&(GSP_BASE + DMACTL)], 0);
    // BL bytes and tags 0xfd, 0xfe, non-secure
    assert_eq!(m.imem_bytes(0xfe00, 0x200), &bl[..0x200]);
    assert_eq!(m.blocks[&0xfe], (0xfd, false));
    assert_eq!(m.blocks[&0xff], (0xfe, false));
    // the descriptor
    let d = m.dmem_bytes(0, BL_DMEM_DESC_BYTES);
    let w = |i: usize| u32::from_le_bytes([d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]]);
    assert!((0..8).all(|i| w(i) == 0));
    assert_eq!(w(8), 4); // ctxDma
    assert_eq!((w(9), w(10)), (0x2345_6700, 1)); // codeDmaBase
    assert_eq!(
        (w(11), w(12), w(13), w(14), w(15)),
        (0, 0x400, 0x400, 0x9600, 0)
    );
    assert_eq!((w(16), w(17)), (0x2345_6700 + 0x9a00, 1)); // dataDmaBase
    assert_eq!((w(18), w(19), w(20)), (0x3f0, 0, 0));
}

#[test]
fn loader_refuses_an_imem_too_small_for_the_bl() {
    let mut m = Model::new(GSP_BASE, 1);
    let l = TuHsLayout {
        kind: crate::gpu::ga10x_gsp::TU_BOOT_WITH_LOADER,
        ..TuHsLayout::default()
    };
    let desc = BlDmemDesc::for_loader(&l, 0x1000).unwrap();
    let e = setup_loader(
        &mut m,
        GSP_BASE,
        crate::gpu::gsp_ucode::GENERIC_BL_TU102,
        0x200,
        0xfd,
        &desc,
    )
    .unwrap_err();
    assert_eq!(e.stage, Stage::LoaderFit);
}

#[test]
fn direct_boot_loads_ns_secure_and_dmem_with_nvidia_tags() {
    let mut m = Model::new(SEC2_BASE, 0x100);
    // image: os code 0x100 at 0, app 0x300 at 0x100, data 0x200 at 0x400
    let mut img = vec![0u8; 0x600];
    for (i, b) in img.iter_mut().enumerate() {
        *b = (i * 7 + i / 256) as u8;
    }
    let l = TuHsLayout {
        kind: crate::gpu::ga10x_gsp::TU_BOOT_DIRECT,
        imem_ns_pa: 0,
        imem_ns_size: 0x100,
        imem_sec_pa: 0x100,
        imem_sec_size: 0x300,
        imem_size: 0x400,
        data_offset: 0x400,
        dmem_pa: 0,
        dmem_size: 0x200,
        code_entry: 0,
    };
    setup_direct(&mut m, SEC2_BASE, &l, |o| le_word(&img, o)).unwrap();
    assert_eq!(m.imem_bytes(0, 0x400), &img[..0x400]);
    assert_eq!(m.blocks[&0], (0, false));
    assert_eq!(m.blocks[&1], (1, true));
    assert_eq!(m.blocks[&2], (2, true));
    assert_eq!(m.blocks[&3], (3, true));
    assert_eq!(m.dmem_bytes(0, 0x200), &img[0x400..0x600]);
    assert_eq!(m.regs[&(SEC2_BASE + BOOTVEC)], 0);
    // a source shorter than the layout fails instead of reading past it
    let mut m = Model::new(SEC2_BASE, 0x100);
    let e = setup_direct(&mut m, SEC2_BASE, &l, |o| le_word(&img[..0x500], o)).unwrap_err();
    assert_eq!(e.stage, Stage::Source);
}

#[test]
fn execute_writes_mailboxes_starts_and_reports_a_halt_timeout() {
    let mut m = Model::new(SEC2_BASE, 0x100);
    m.regs.insert(SEC2_BASE + CPUCTL, CPUCTL_ALIAS_EN);
    let (r, m0, m1) = execute(&mut m, SEC2_BASE, Some(0x1234_5000), Some(0x1), 2_000_000);
    assert!(r.is_ok());
    assert_eq!((m0, m1), (0x1234_5000, 1));
    // ALIAS_EN set: the start goes through CPUCTL_ALIAS
    assert!(m
        .writes
        .contains(&(SEC2_BASE + CPUCTL_ALIAS, CPUCTL_STARTCPU)));
    let mut m = Model::new(GSP_BASE, 0x100);
    m.halt_us = None;
    let (r, _, _) = execute(&mut m, GSP_BASE, Some(0), None, 5_000);
    let e = r.unwrap_err();
    assert_eq!((e.stage, e.reg), (Stage::Halt, GSP_BASE + CPUCTL));
    assert_eq!(m.started, 1);
    assert!(m.writes.contains(&(GSP_BASE + CPUCTL, CPUCTL_STARTCPU)));
}

#[test]
fn a_device_gone_from_the_bus_ends_polls_at_once() {
    struct Gone;
    impl FalconIo for Gone {
        fn rd(&mut self, _: u32) -> u32 {
            u32::MAX
        }
        fn wr(&mut self, _: u32, _: u32) {}
        fn now_us(&mut self) -> u64 {
            0
        }
        fn delay_us(&mut self, _: u32) {
            panic!("must not wait on an all-ones device");
        }
    }
    // all-ones has HALTED set: it must not read as a halt
    let e = reset(&mut Gone, GSP_BASE, 0, 1_000_000).unwrap_err();
    assert_eq!(e.stage, Stage::DeviceGone);
    let e = wait_halt(&mut Gone, GSP_BASE, 1_000_000).unwrap_err();
    assert_eq!(e.stage, Stage::DeviceGone);
}

#[test]
fn a_pri_error_never_reads_as_scrub_done_or_halted() {
    struct Pri(u64);
    impl FalconIo for Pri {
        fn rd(&mut self, _: u32) -> u32 {
            0xbadf_5040 // DMACTL bits 1/2 clear and CPUCTL bit 4 clear: both tests would pass on bits alone
        }
        fn wr(&mut self, _: u32, _: u32) {}
        fn now_us(&mut self) -> u64 {
            self.0
        }
        fn delay_us(&mut self, us: u32) {
            self.0 += u64::from(us);
        }
    }
    let e = reset(&mut Pri(0), GSP_BASE, 0, 1_000).unwrap_err();
    assert_eq!((e.stage, e.value), (Stage::ResetScrub, 0xbadf_5040));
    struct PriHalt(u64);
    impl FalconIo for PriHalt {
        fn rd(&mut self, _: u32) -> u32 {
            0xbadf_1110 // bit 4 set
        }
        fn wr(&mut self, _: u32, _: u32) {}
        fn now_us(&mut self) -> u64 {
            self.0
        }
        fn delay_us(&mut self, us: u32) {
            self.0 += u64::from(us);
        }
    }
    let e = wait_halt(&mut PriHalt(0), SEC2_BASE, 1_000).unwrap_err();
    assert_eq!(e.stage, Stage::Halt);
    assert!(is_pri_error(0xbadf_0000) && !is_pri_error(0x0000_0010) && !is_pri_error(u32::MAX));
}
