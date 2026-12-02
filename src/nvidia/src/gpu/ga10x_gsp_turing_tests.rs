//! Turing (TU10x / TU11x) pieces of `ga10x_gsp`: FWSEC `FALCON_UCODE_DESC_V2`, the generic-bootloader DMEM
//! descriptor, the boot-direct Booter layout and the LibOS2 WPR heap.
//!
//! The synthetic descriptor below carries the field values of a GTX 1660 SUPER (TU116) VBIOS FWSEC-prod
//! descriptor (header 0x003c0201, IMEM 0x400 + 0x9600, DMEM 0x3f0 at 0x9a00, interface 0xe0, DMAP at 0x360,
//! command buffer at 0x3b0); no VBIOS bytes are in this file. `NVD_TU116_ROM=<path to a PROM dump>` also runs
//! the parser over a real ROM (skipped when unset).
extern crate std;
use super::*;
use std::vec;
use std::vec::Vec;

const DESC: usize = 0x200;

/// A ROM-like buffer with a v2 descriptor at `DESC` and an interface table / DMEM mapper in its DMEM.
fn v2_rom() -> (Vec<u8>, VbiosFwsec) {
    let mut rom = vec![0u8; 0x2_0000];
    let f = [
        0x003c_0201u32, // Hdr: flags 1, version 2, size 60
        0x9df0,         // StoredSize
        0x9df0,         // UncompressedSize
        0,              // VirtualEntry
        0xe0,           // InterfaceOffset
        0,              // IMEMPhysBase
        0x9a00,         // IMEMLoadSize
        0,              // IMEMVirtBase
        0x400,          // IMEMSecBase
        0x9600,         // IMEMSecSize
        0x9a00,         // DMEMOffset
        0,              // DMEMPhysBase
        0x3f0,          // DMEMLoadSize
        0x9a00,         // altIMEMLoadSize
        0x6638,         // altDMEMLoadSize
    ];
    for (i, v) in f.iter().enumerate() {
        wr32(&mut rom, DESC + 4 * i, *v).unwrap();
    }
    let img = DESC + 60;
    // recognisable IMEM bytes: the word index
    for i in (0..0x9a00).step_by(4) {
        wr32(&mut rom, img + i, (i / 4) as u32 ^ 0x5a5a_0000).unwrap();
    }
    let dmem = img + 0x9a00;
    // FALCON_APPLICATION_INTERFACE_HEADER_V1 {1, 4, 8, 2}: DMEMMAPPER (4) at 0x360, id 5 at 0x344
    rom[dmem + 0xe0] = 1;
    rom[dmem + 0xe1] = 4;
    rom[dmem + 0xe2] = 8;
    rom[dmem + 0xe3] = 2;
    wr32(&mut rom, dmem + 0xe4, 4).unwrap();
    wr32(&mut rom, dmem + 0xe8, 0x360).unwrap();
    wr32(&mut rom, dmem + 0xec, 5).unwrap();
    wr32(&mut rom, dmem + 0xf0, 0x344).unwrap();
    wr32(&mut rom, dmem + 0x360, 0x5041_4d44).unwrap(); // "DMAP"
    wr32(&mut rom, dmem + 0x368, 0x3b0).unwrap(); // cmd_in_buffer_offset
    wr32(&mut rom, dmem + 0x36c, 0x40).unwrap(); // cmd_in_buffer_size
    let v = VbiosFwsec {
        image0_size: 0,
        imaged_addr: 0,
        desc: DESC as u32,
    };
    (rom, v)
}

#[test]
fn fwsec_v2_parses_with_the_tu116_layout() {
    let (rom, v) = v2_rom();
    let f = parse_fwsec(&rom, &v).unwrap();
    assert_eq!(f.version, 2);
    assert_eq!(f.rom_image, (DESC + 60) as u32);
    assert_eq!(f.rom_image_len, 0x9a00 + 0x3f0);
    assert_eq!(f.rom_dmem_off, 0x9a00);
    assert_eq!(f.interface, 0xe0);
    assert_eq!(f.rom_sigs, 0);
    let t = f.tu;
    assert_eq!(t.kind, TU_BOOT_WITH_LOADER);
    assert_eq!((t.imem_ns_pa, t.imem_ns_size), (0, 0x400));
    assert_eq!((t.imem_sec_pa, t.imem_sec_size), (0x400, 0x9600));
    assert_eq!((t.imem_size, t.data_offset), (0x9a00, 0x9a00));
    assert_eq!((t.dmem_pa, t.dmem_size, t.code_entry), (0, 0x3f0, 0));
    // the system-memory buffer: code region (0x9a00) + data region (0x400)
    assert_eq!(f.ucode.image_len, 0x9e00);
    assert_eq!((f.ucode.dmem_base_img, f.ucode.dmem_size), (0x9a00, 0x3f0));
    // pre-signed: nothing to patch, no fuse register
    assert_eq!(f.ucode.sig_count, 0);
    assert!(f.ucode.fuse_register().is_err());
}

#[test]
fn fwsec_v2_frts_patch_lands_in_the_command_buffer() {
    let (rom, v) = v2_rom();
    let f = parse_fwsec(&rom, &v).unwrap();
    let image = span(&rom, f.rom_image as usize, f.rom_image_len as usize).unwrap();
    let mut dmem = image[f.rom_dmem_off as usize..].to_vec();
    assert_eq!(dmem.len(), 0x3f0);
    let frts_addr = 0x1_7fd0_0000u64; // 6 GiB card: FRTS 1 MiB below the VGA workspace
    let off =
        patch_fwsec_dmem(&mut dmem, f.interface, FWSEC_CMD_FRTS, frts_addr, 0x10_0000).unwrap();
    assert_eq!(off, 0x3b0);
    assert_eq!(rd32(&dmem, 0x360 + 44).unwrap(), FWSEC_CMD_FRTS);
    let words: Vec<u32> = (0..11)
        .map(|i| rd32(&dmem, 0x3b0 + 4 * i).unwrap())
        .collect();
    assert_eq!(
        words,
        [1, 24, 0, 0, 0, 2, 1, 20, (frts_addr >> 12) as u32, 0x100, 2]
    );
}

#[test]
fn fwsec_v3_is_still_parsed_by_the_v3_code() {
    // same buffer, header switched to v3: the v3 reading of these bytes has no signatures and is refused
    let (mut rom, v) = v2_rom();
    wr32(&mut rom, DESC, 0x002c_0301).unwrap();
    let r = parse_fwsec(&rom, &v);
    assert!(r.is_err(), "{r:?}");
    // v1 / v4 stay unsupported
    for h in [0x003c_0101u32, 0x003c_0401, 0x003c_0200] {
        wr32(&mut rom, DESC, h).unwrap();
        assert!(parse_fwsec(&rom, &v).is_err(), "{h:#x}");
    }
}

#[test]
fn fwsec_v2_layouts_nvidia_and_nouveau_disagree_on_are_refused() {
    // (field index, value) that would make NVIDIA's and nouveau's v2 arithmetic differ, or overrun
    let bad: [(usize, u32); 10] = [
        (3, 0x100),   // VirtualEntry
        (5, 0x100),   // IMEMPhysBase
        (7, 0x100),   // IMEMVirtBase
        (11, 0x100),  // DMEMPhysBase
        (8, 0x500),   // IMEMSecBase not right after the non-secure part
        (9, 0x9680),  // IMEMSecSize leaves an unaligned non-secure part
        (10, 0x9a10), // DMEMOffset unaligned
        (10, 0x9900), // DMEMOffset inside IMEM
        (4, 0x3f0),   // interface past DMEM
        (12, 0x3f2),  // DMEMLoadSize not a word multiple
    ];
    for (i, val) in bad {
        let (mut rom, v) = v2_rom();
        wr32(&mut rom, DESC + 4 * i, val).unwrap();
        assert!(parse_fwsec(&rom, &v).is_err(), "field {i} = {val:#x}");
    }
    // truncated ROM: the image must fit
    let (rom, v) = v2_rom();
    for len in [
        DESC + 8,
        DESC + 60,
        DESC + 60 + 0x9a00,
        DESC + 60 + 0x9a00 + 0x3ef,
    ] {
        assert!(parse_fwsec(&rom[..len], &v).is_err(), "len {len:#x}");
    }
}

/// Runs the parser over a real PROM dump when `NVD_TU116_ROM` names one (never committed; read at run time).
#[test]
fn fwsec_v2_from_a_real_tu116_rom_when_given() {
    let Ok(path) = std::env::var("NVD_TU116_ROM") else {
        std::println!("NVD_TU116_ROM unset: skipped");
        return;
    };
    let rom = std::fs::read(path).unwrap();
    let v = find_fwsec(&rom).unwrap();
    let f = parse_fwsec(&rom, &v).unwrap();
    std::println!("desc {:#x} -> {:#x?}", v.desc, f);
    assert_eq!(f.version, 2);
    let image = span(&rom, f.rom_image as usize, f.rom_image_len as usize).unwrap();
    let mut dmem = image[f.rom_dmem_off as usize..].to_vec();
    let off = patch_fwsec_dmem(
        &mut dmem,
        f.interface,
        FWSEC_CMD_FRTS,
        0x1_7fd0_0000,
        0x10_0000,
    )
    .unwrap();
    std::println!("FRTS command at DMEM {off:#x}");
}

/// A minimal `nvfw_bin_hdr` + `nvfw_hs_header_v2` + `nvfw_hs_load_header_v2` Booter with the TU116 580.178.04
/// Booter Load layout (os code 0x100 at 0, app 0x8300 at 0x100, data 0x6200 at 0x8400, patch location 0x8600,
/// one 16-byte signature); synthetic contents.
fn tu_booter(sig_count: u32, os_code_off: u32, app_off: u32) -> Vec<u8> {
    let data_off = 0x400usize;
    let image_len = 0xe600usize;
    let mut b = vec![0u8; data_off + image_len];
    let hs = 0x40usize;
    let lh = 0x100usize;
    let ptr = 0x200usize; // indirect values
    wr32(&mut b, 0, 0x10de).unwrap();
    wr32(&mut b, 12, hs as u32).unwrap();
    wr32(&mut b, 16, data_off as u32).unwrap();
    wr32(&mut b, 20, image_len as u32).unwrap();
    let sig_size = 16u32;
    wr32(&mut b, hs, 0x300).unwrap(); // sig_prod_offset
    wr32(&mut b, hs + 4, sig_size * sig_count).unwrap(); // sig_prod_size
    wr32(&mut b, hs + 8, ptr as u32).unwrap(); // -> patch_loc
    wr32(&mut b, hs + 12, ptr as u32 + 4).unwrap(); // -> patch_sig
    wr32(&mut b, hs + 16, ptr as u32 + 8).unwrap(); // meta (fuse_ver, engine, ucode)
    wr32(&mut b, hs + 24, ptr as u32 + 20).unwrap(); // -> num_sig
    wr32(&mut b, hs + 28, lh as u32).unwrap();
    wr32(&mut b, ptr, 0x8600).unwrap(); // patch_loc (image offset)
    wr32(&mut b, ptr + 4, 0).unwrap(); // patch_sig
    wr32(&mut b, ptr + 8, 0).unwrap(); // fuse_ver
    wr32(&mut b, ptr + 12, 1).unwrap(); // engine SEC2
    wr32(&mut b, ptr + 16, 0xd).unwrap(); // ucode id
    wr32(&mut b, ptr + 20, sig_count).unwrap();
    for i in 0..sig_count {
        for j in 0..4 {
            wr32(
                &mut b,
                0x300 + (i * 16 + j * 4) as usize,
                0x5150_0000 | (i << 8) | j,
            )
            .unwrap();
        }
    }
    let lhw = [os_code_off, 0x100, 0x8400, 0x6200, 1, app_off, 0x8300];
    for (i, w) in lhw.iter().enumerate() {
        wr32(&mut b, lh + 4 * i, *w).unwrap();
    }
    b
}

#[test]
fn turing_booter_boots_direct_with_signature_index_from_fuse_version_zero() {
    let t = parse_booter_tu102(&tu_booter(1, 0, 0x100)).unwrap();
    assert_eq!(t.tu.kind, TU_BOOT_DIRECT);
    assert_eq!((t.tu.imem_ns_pa, t.tu.imem_ns_size), (0, 0x100));
    assert_eq!((t.tu.imem_sec_pa, t.tu.imem_sec_size), (0x100, 0x8300));
    assert_eq!(
        (t.tu.data_offset, t.tu.dmem_pa, t.tu.dmem_size),
        (0x8400, 0, 0x6200)
    );
    assert_eq!(t.booter.ucode.sig_base_img, 0x8600);
    assert_eq!(t.booter.ucode.dmem_sign, 0x200);
    assert_eq!(t.sig_index, 0);
    // more signatures: numSigs - 1 - fuseVersion(0)
    assert_eq!(
        parse_booter_tu102(&tu_booter(3, 0, 0x100))
            .unwrap()
            .sig_index,
        2
    );
    assert_eq!(tu_booter_signature_index(0), Err(Error::BadLayout));
    // layouts where IMEM placement would differ between NVIDIA and nouveau are refused
    assert!(parse_booter_tu102(&tu_booter(1, 0x100, 0x200)).is_err());
    assert!(parse_booter_tu102(&tu_booter(1, 0, 0x200)).is_err());
}

#[test]
fn turing_booters_from_files_when_given() {
    let Ok(dir) = std::env::var("NVD_TU116_BOOTER_DIR") else {
        std::println!("NVD_TU116_BOOTER_DIR unset: skipped");
        return;
    };
    for n in ["booter_load-580.bin", "booter_unload-580.bin"] {
        let b = std::fs::read(std::format!("{dir}/{n}")).unwrap();
        let t = parse_booter_tu102(&b).unwrap();
        std::println!(
            "{n}: {:#x?} sig_index {} of {}",
            t.tu,
            t.sig_index,
            t.booter.ucode.sig_count
        );
    }
}

#[test]
fn turing_wpr_heap_is_libos2() {
    // 6 GiB: 8 + 1 + 96 = 105 MiB (GA102 sizing would give 127)
    assert_eq!(wpr_heap_tu102(6 << 30), 105 << 20);
    // 4 GiB TU117: 8 + 1 + 96
    assert_eq!(wpr_heap_tu102(4 << 30), 105 << 20);
    // 24 GiB TU102: 8 + 3 + 96 (96 KiB x 24 = 2.25 MiB -> 3)
    assert_eq!(wpr_heap_tu102(24 << 30), 107 << 20);
    let mut l = fb_layout(6144, 0).unwrap();
    l.place_wpr2_with_heap(0x1000, 30_469_792, wpr_heap_tu102(l.fb_size))
        .unwrap();
    assert_eq!(l.heap_size % (1 << 20), 0);
    assert!(l.heap_size >= 105 << 20);
    assert_eq!(l.wpr2_addr % (1 << 20), 0);
    assert_eq!(l.nonwpr_addr + l.nonwpr_size, l.wpr2_addr);
    // GA102 sizing unchanged through the refactor
    let mut g = fb_layout(6144, 0).unwrap();
    let mut h = g;
    g.place_wpr2(0x1000, 30_469_792).unwrap();
    h.place_wpr2_with_heap(0x1000, 30_469_792, 127 << 20)
        .unwrap();
    assert_eq!(g, h);
}

/// The channel group's main GR context buffer of a GTX 1660 SUPER: GSP-RM 580.178.04 reports 0x90a00 for
/// `engine[GRAPHICS]`, and with per-subcontext headers and 64 subcontexts `kgraphicsGetMainCtxBufferSize_IMPL`
/// (`kernel_graphics.c:1758-1772`) gives the page-aligned size plus 64 header pages. CUDA ran on the card with
/// exactly this size; the raw 0x90a00 (no header support reported) is not even page-aligned.
#[test]
fn tu116_main_context_buffer_has_its_subcontext_headers() {
    assert_eq!(main_ctx_buffer_size(0x9_0a00, 64, true), 0xd_1000);
    assert_eq!(main_ctx_buffer_size(0x9_0a00, 64, false), 0x9_0a00);
}
