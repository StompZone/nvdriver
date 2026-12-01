//! Real InfoROM SPI/PROM scanner and live parser (`OBJINFOROM` + ECC `PBL`/`RRL`).
//!
//! Locates the InfoROM partition inside a GPU's SPI flash (`NV_PROM_DATA` at BAR0 `0x300000`,
//! or an acquired VBIOS/SPI image) by walking PCI expansion ROM images (`0x55 0xaa` / `PCIR`)
//! and scanning for valid InfoROM object headers (`ROM` directory, `IMG`, `OBD`, `OEM`, `ECC`,
//! `PBL`, `RRL`, `PWR`, `BBX`) verified with `_nv037353rm` two's-complement 8-bit checksums.

use crate::gpu::registers::RegisterIo;
use crate::gpu::vbios_devinit::{
    inforom_verify_checksum, parse_inforom_directory, parse_inforom_ecc, parse_inforom_img,
    parse_inforom_obd, parse_inforom_oem, parse_inforom_pbl, parse_inforom_pwr, parse_inforom_rrl,
    InfoRomEcc, InfoRomImg, InfoRomObd, InfoRomOem, InfoRomPbl, InfoRomPwr, InfoRomRrl,
};

/// Base of the BAR0 PROM window (`NV_PROM_DATA`).
pub const NV_PROM_DATA_BASE: usize = 0x0030_0000;
/// Maximum PROM window size exposed at `NV_PROM_DATA` (1 MiB).
pub const NV_PROM_WINDOW_BYTES: usize = 0x0010_0000;
/// `NV_PMGR_ROM_ADDR_OFFSET` (relocates the 1 MiB PROM window in 4 KiB units).
pub const NV_PMGR_ROM_ADDR_OFFSET: usize = 0x0000_1080;

/// Compact per-GPU live InfoROM snapshot populated from SPI/PROM flash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInfoRom {
    pub valid: bool,
    pub rom_offset: u32,
    pub object_count: u8,
    pub img: Option<InfoRomImg>,
    pub obd: Option<InfoRomObd>,
    pub oem: Option<InfoRomOem>,
    pub ecc: Option<InfoRomEcc>,
    pub pbl: Option<InfoRomPbl>,
    pub rrl: Option<InfoRomRrl>,
    pub pwr: Option<InfoRomPwr>,
    pub bbx_present: bool,
    pub bbx_version: u8,
    pub bbx_subversion: u8,
}

impl LiveInfoRom {
    pub const fn empty() -> Self {
        Self {
            valid: false,
            rom_offset: 0,
            object_count: 0,
            img: None,
            obd: None,
            oem: None,
            ecc: None,
            pbl: None,
            rrl: None,
            pwr: None,
            bbx_present: false,
            bbx_version: 0,
            bbx_subversion: 0,
        }
    }

    /// Formats `IMG` version into a 16-byte NUL-terminated buffer (`"G503.0203.00.04\0"`).
    pub fn format_image_version(&self, out: &mut [u8; 16]) -> bool {
        let img = match self.img {
            Some(v) => v,
            None => return false,
        };
        let mut i = 0usize;
        while i < 16 {
            out[i] = img.version_str[i];
            i += 1;
        }
        out[15] = 0;
        out[0] != 0
    }

    /// Total retired pages from `PBL` (if present).
    pub const fn retired_page_count(&self) -> u32 {
        match self.pbl {
            Some(p) => p.retired_count as u32,
            None => 0,
        }
    }

    /// Valid row-remapping entries from `RRL` (if present).
    pub const fn remapped_row_count(&self) -> u32 {
        match self.rrl {
            Some(r) => r.valid_entries,
            None => 0,
        }
    }
}

/// Walks chained PCI expansion ROM images (`0x55 0xaa` + `PCIR`) to find the byte offset
/// immediately following the last PCI ROM image (where NVIDIA places the InfoROM / IFR).
pub fn find_post_pci_rom_offset(rom: &[u8]) -> usize {
    let mut off = 0usize;
    let mut images = 0usize;
    while off + 0x20 <= rom.len() && images < 16 {
        if rom[off] != 0x55 || rom[off + 1] != 0xaa {
            break;
        }
        let pcir_rel = u16::from_le_bytes([rom[off + 0x18], rom[off + 0x19]]) as usize;
        let pcir = off.saturating_add(pcir_rel);
        if pcir + 0x18 > rom.len() {
            break;
        }
        if &rom[pcir..pcir + 4] != b"PCIR" {
            break;
        }
        let image_blocks = u16::from_le_bytes([rom[pcir + 0x10], rom[pcir + 0x11]]) as usize;
        let indicator = rom[pcir + 0x15];
        if image_blocks == 0 {
            break;
        }
        off = off.saturating_add(image_blocks.saturating_mul(512));
        images += 1;
        if (indicator & 0x80) != 0 {
            break;
        }
    }
    off
}

/// Parses an InfoROM image from a full ROM/SPI byte slice.
///
/// First locates the `ROM` directory object (starting at the post-PCI-ROM boundary, aligned to
/// 256-byte pages, with a fallback scan across the image), verifies its checksum, then parses
/// every referenced object (`IMG`, `OBD`, `OEM`, `ECC`, `PBL`, `RRL`, `PWR`, `BBX`).
pub fn scan_inforom_from_bytes(rom: &[u8]) -> LiveInfoRom {
    let mut info = LiveInfoRom::empty();
    if rom.len() < 16 {
        return info;
    }

    let start_hint = find_post_pci_rom_offset(rom);
    let mut rom_dir_off: Option<usize> = None;

    // Pass 1: probe starting from post-PCI-ROM boundary in 256-byte steps.
    let mut off = start_hint & !0xffusize;
    while off + 16 <= rom.len() {
        if &rom[off..off + 3] == b"ROM" {
            let sz = u16::from_le_bytes([rom[off + 5], rom[off + 6]]) as usize;
            if sz >= 16 && off + sz <= rom.len() && inforom_verify_checksum(&rom[off..off + sz]) {
                rom_dir_off = Some(off);
                break;
            }
        }
        off += 256;
    }

    // Pass 2: if not found after PCI ROM, scan from offset 0 in 256-byte steps (for raw
    // InfoROM partitions or JFS images).
    if rom_dir_off.is_none() {
        let mut scan = 0usize;
        while scan + 16 <= rom.len() {
            if &rom[scan..scan + 3] == b"ROM" {
                let sz = u16::from_le_bytes([rom[scan + 5], rom[scan + 6]]) as usize;
                if sz >= 16
                    && scan + sz <= rom.len()
                    && inforom_verify_checksum(&rom[scan..scan + sz])
                {
                    rom_dir_off = Some(scan);
                    break;
                }
            }
            scan += 256;
        }
    }

    let dir_base = match rom_dir_off {
        Some(o) => o,
        None => return info,
    };

    let dir = match parse_inforom_directory(&rom[dir_base..]) {
        Ok(d) => d,
        Err(source) => {
            crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:175", source);
            return info;
        }
    };

    info.valid = true;
    info.rom_offset = dir_base as u32;
    info.object_count = dir.count;

    let mut i = 0usize;
    while i < dir.count as usize && i < dir.entries.len() {
        let entry = dir.entries[i];
        let obj_off = dir_base.saturating_add(entry.offset as usize);
        if obj_off + 8 <= rom.len() {
            let slice = &rom[obj_off..];
            match &entry.object_type {
                b"IMG" => match parse_inforom_img(slice) {
                    Ok(v) => info.img = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:190", source)
                    }
                },
                b"OBD" => match parse_inforom_obd(slice) {
                    Ok(v) => info.obd = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:196", source)
                    }
                },
                b"OEM" => match parse_inforom_oem(slice) {
                    Ok(v) => info.oem = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:201", source)
                    }
                },
                b"ECC" => match parse_inforom_ecc(slice) {
                    Ok(v) => info.ecc = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:206", source)
                    }
                },
                b"PBL" => match parse_inforom_pbl(slice) {
                    Ok(v) => info.pbl = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:211", source)
                    }
                },
                b"RRL" => match parse_inforom_rrl(slice) {
                    Ok(v) => info.rrl = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:216", source)
                    }
                },
                b"PWR" => match parse_inforom_pwr(slice) {
                    Ok(v) => info.pwr = Some(v),
                    Err(source) => {
                        crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:221", source)
                    }
                },
                b"BBX" => {
                    let sz = u16::from_le_bytes([slice[5], slice[6]]) as usize;
                    if sz >= 8 && sz <= slice.len() && inforom_verify_checksum(&slice[..sz]) {
                        info.bbx_present = true;
                        info.bbx_version = slice[3];
                        info.bbx_subversion = slice[4];
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }

    info
}

/// Reads a bounded InfoROM object directly from BAR0 `NV_PROM_DATA` (`0x300000 + offset`)
/// into a small stack buffer (`<= 512` bytes) to keep kernel stack usage under 1 KiB.
pub fn read_prom_bytes<R: RegisterIo>(regs: &mut R, prom_offset: usize, out: &mut [u8]) -> bool {
    if prom_offset.saturating_add(out.len()) > NV_PROM_WINDOW_BYTES {
        return false;
    }
    let mut i = 0usize;
    while i < out.len() {
        let word_off = (prom_offset + i) & !3usize;
        let word = match regs.read32((NV_PROM_DATA_BASE + word_off) as u32) {
            Ok(w) => w,
            Err(source) => {
                crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:259", source);
                return false;
            }
        };
        let bytes = word.to_le_bytes();
        let lane = (prom_offset + i) & 3usize;
        out[i] = bytes[lane];
        i += 1;
    }
    true
}

#[inline(never)]
fn find_prom_dir_base<R: RegisterIo>(regs: &mut R) -> Option<(usize, usize)> {
    let mut hdr_buf = [0u8; 256];
    let mut off = 0usize;
    while off + 16 <= NV_PROM_WINDOW_BYTES {
        let w0 = regs.read32((NV_PROM_DATA_BASE + off) as u32).ok()?;
        if (w0 & 0x00ff_ffff) == 0x004d_4f52 {
            let w1 = regs.read32((NV_PROM_DATA_BASE + off + 4) as u32).ok()?;
            let sz = ((w1 >> 8) & 0xffff) as usize;
            if sz >= 16
                && sz <= hdr_buf.len()
                && off + sz <= NV_PROM_WINDOW_BYTES
                && read_prom_bytes(regs, off, &mut hdr_buf[..sz])
                && inforom_verify_checksum(&hdr_buf[..sz])
            {
                return Some((off, sz));
            }
        }
        off += 256;
    }
    None
}

#[inline(never)]
fn parse_prom_object<R: RegisterIo>(
    regs: &mut R,
    obj_off: usize,
    tag: &[u8; 3],
    info: &mut LiveInfoRom,
) {
    if obj_off + 8 > NV_PROM_WINDOW_BYTES {
        return;
    }
    let ow1 = match regs.read32((NV_PROM_DATA_BASE + obj_off + 4) as u32) {
        Ok(w) => w,
        Err(source) => {
            crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:304", source);
            return;
        }
    };
    let obj_sz = ((ow1 >> 8) & 0xffff) as usize;
    let mut obj_buf = [0u8; 512];
    if obj_sz < 8
        || obj_sz > obj_buf.len()
        || !read_prom_bytes(regs, obj_off, &mut obj_buf[..obj_sz])
    {
        return;
    }
    let slice = &obj_buf[..obj_sz];
    match tag {
        b"IMG" => match parse_inforom_img(slice) {
            Ok(v) => info.img = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:311", source),
        },
        b"OBD" => match parse_inforom_obd(slice) {
            Ok(v) => info.obd = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:316", source),
        },
        b"OEM" => match parse_inforom_oem(slice) {
            Ok(v) => info.oem = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:321", source),
        },
        b"ECC" => match parse_inforom_ecc(slice) {
            Ok(v) => info.ecc = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:326", source),
        },
        b"PBL" => match parse_inforom_pbl(slice) {
            Ok(v) => info.pbl = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:331", source),
        },
        b"RRL" => match parse_inforom_rrl(slice) {
            Ok(v) => info.rrl = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:336", source),
        },
        b"PWR" => match parse_inforom_pwr(slice) {
            Ok(v) => info.pwr = Some(v),
            Err(source) => crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:341", source),
        },
        b"BBX" if inforom_verify_checksum(slice) => {
            info.bbx_present = true;
            info.bbx_version = slice[3];
            info.bbx_subversion = slice[4];
        }
        _ => {}
    }
}

/// Scans live BAR0 `NV_PROM_DATA` (`0x300000..0x3fffff`) for the InfoROM `ROM` directory
/// without allocating heap memory or exceeding the 1,024-byte kernel stack budget.
#[inline(never)]
pub fn scan_inforom_from_prom_into<R: RegisterIo>(regs: &mut R, info: &mut LiveInfoRom) {
    *info = LiveInfoRom::empty();
    let (base, dir_sz) = match find_prom_dir_base(regs) {
        Some(v) => v,
        None => return,
    };

    let mut dir_buf = [0u8; 256];
    if !read_prom_bytes(regs, base, &mut dir_buf[..dir_sz]) {
        return;
    }

    let dir = match parse_inforom_directory(&dir_buf[..dir_sz]) {
        Ok(d) => d,
        Err(source) => {
            crate::note::dropped("src/nvidia/src/gpu/inforom_spi.rs:370", source);
            return;
        }
    };

    info.valid = true;
    info.rom_offset = base as u32;
    info.object_count = dir.count;

    let mut i = 0usize;
    while i < dir.count as usize && i < dir.entries.len() {
        let entry = dir.entries[i];
        let obj_off = base.saturating_add(entry.offset as usize);
        parse_prom_object(regs, obj_off, &entry.object_type, info);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::vbios_devinit::inforom_calculate_checksum;

    fn finish_obj(buf: &mut [u8], tag: &[u8; 3], ver: u8, sub: u8) {
        buf[0..3].copy_from_slice(tag);
        buf[3] = ver;
        buf[4] = sub;
        let sz = buf.len() as u16;
        buf[5..7].copy_from_slice(&sz.to_le_bytes());
        buf[7] = 0;
        buf[7] = inforom_calculate_checksum(buf);
    }

    #[test]
    fn scans_inforom_directory_img_obd_pbl_rrl_bbx() {
        let mut rom = [0u8; 2048];
        // Fake 512-byte PCI ROM image at offset 0.
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[0x18] = 0x1c;
        rom[0x1c..0x20].copy_from_slice(b"PCIR");
        rom[0x2c..0x2e].copy_from_slice(&1u16.to_le_bytes()); // 1 * 512B
        rom[0x31] = 0x80; // last image
        assert_eq!(find_post_pci_rom_offset(&rom), 512);

        // Place ROM directory at offset 512 (0x40-byte v1.00 ROM directory; entries start at +0x0e).
        let dir_base = 512;
        let mut dir = [0u8; 0x40];
        dir[0x0e..0x11].copy_from_slice(b"IMG");
        dir[0x11..0x13].copy_from_slice(&64u16.to_le_bytes());
        dir[0x13..0x16].copy_from_slice(b"PBL");
        dir[0x16..0x18].copy_from_slice(&128u16.to_le_bytes());
        dir[0x18..0x1b].copy_from_slice(b"BBX");
        dir[0x1b..0x1d].copy_from_slice(&192u16.to_le_bytes());
        finish_obj(&mut dir, b"ROM", 1, 0);
        rom[dir_base..dir_base + dir.len()].copy_from_slice(&dir);

        let mut img = [0u8; 64];
        img[8..23].copy_from_slice(b"G503.0203.00.04");
        finish_obj(&mut img, b"IMG", 1, 0);
        rom[dir_base + 64..dir_base + 128].copy_from_slice(&img);

        let mut pbl = [0u8; 64];
        pbl[8] = 16; // page_size_log2 = 16 (64 KiB)
        pbl[9] = 2; // 2 retired pages
        finish_obj(&mut pbl, b"PBL", 2, 1);
        rom[dir_base + 128..dir_base + 192].copy_from_slice(&pbl);

        let mut bbx = [0u8; 32];
        finish_obj(&mut bbx, b"BBX", 1, 0);
        rom[dir_base + 192..dir_base + 224].copy_from_slice(&bbx);

        let parsed = scan_inforom_from_bytes(&rom);
        assert!(parsed.valid);
        assert_eq!(parsed.rom_offset, 512);
        assert!(parsed.img.is_some());
        assert!(parsed.pbl.is_some());
        assert!(parsed.bbx_present);
        assert_eq!(parsed.bbx_version, 1);
        let mut ver = [0u8; 16];
        assert!(parsed.format_image_version(&mut ver));
        assert_eq!(&ver[..15], b"G503.0203.00.04");
    }
}
