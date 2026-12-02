//! 0x20801201 `NV2080_CTRL_CMD_GR_GET_INFO` for the GM206, recorded from the original
//! on silicon.
//!
//! The GV100 path derives every answer from `GrFloorsweeping`, which this driver only
//! attaches on GV100, so the handler answered `NV_ERR_NOT_SUPPORTED` (`0x56`) on a GM206.
//! Reading the registers would not be enough: the constants the GV100 handler returns per
//! index are this chip's too (index `0x00` is 8 on a V100 and 1 on the GTX 960, index
//! `0x1d` is `sm_count * 64` there and 1024 here), so the answers are recorded, not derived.
//!
//! Provenance, nothing inferred: stock 580.159.04 on the GM206 (GeForce GTX 960, PCI
//! `10de:1401` rev `a1`) in this repository's QEMU/KVM VFIO guest
//! (`target/grinfo_probe.c`, recording in `target/gm206-grinfo-stock.txt`): the device
//! node open first — the state `cuInit` sees — one request for indices `0x00..=0x39`
//! (`count = 0x3a`, the handler's own maximum), every slot answered `status = 0x0`.
//! Recorded geometry of this card: GPCs `0x07 = 2`, TPCs `0x09 = 8`, SMs `0x08 = 8`.
use crate::rmapi::gpu::GrFloorsweeping;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// The 58 answers, indexed by the request index `0x00..=0x39`.
pub const INFO: [u32; 58] = [
    0x00000001, 0x00000000, 0x00000000, 0x00000200, 0x00000000, 0x00000010, 0x00000000, 0x00000002,
    0x00000008, 0x00000008, 0x00000000, 0x00000000, 0x00000502, 0x00000040, 0x00000020, 0x000000a0,
    0x000000a0, 0x00000020, 0x00000020, 0x00000000, 0x00000006, 0x00000006, 0x00000004, 0x00000004,
    0x00000001, 0x00000004, 0x00000001, 0x00000006, 0x00000002, 0x00000400, 0x00000002, 0x00000002,
    0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x0000000c, 0x00000000, 0x00000000,
    0x00000000, 0x00000000, 0x00000008, 0x00000000, 0x00000002, 0x00000002, 0x00000002, 0x00000000,
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x0000000f, 0x00000001, 0x00000000, 0x00000000,
    0x00000000, 0x00000000,
];

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

/// The GV100 handler's shape over [`INFO`]: `count` and the list pointer are checked the
/// same way, then each index in the nested list receives its recorded value. An index
/// above `0x39` keeps the GV100 answer (`NV_ERR_INVALID_ARGUMENT`); the original was not
/// asked for one on this chip.
pub fn gr_info(params: &[u8], nested: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_ARGUMENT;
    }
    let count = word(params, 0) as usize;
    let list_ptr = u64::from(word(params, 8)) | (u64::from(word(params, 12)) << 32);
    if list_ptr == 0 || count == 0 || count > 0x3a || nested.len() < 8 * count {
        return status::INVALID_ARGUMENT;
    }
    for index in 0..count {
        let idx = word(nested, 8 * index);
        if idx > 0x39 {
            return status::INVALID_ARGUMENT;
        }
        let value = INFO[idx as usize];
        nested[8 * index + 4..8 * index + 8].copy_from_slice(&value.to_le_bytes());
    }
    status::OK
}

/// The floorsweeping picture this card reports: the active GPC mask and the per-GPC TPC
/// masks, recorded from the original (0x2080122a / 0x2080122b). Two GPCs active, four
/// TPCs in each — the geometry `INFO` reports (GPCs `0x07 = 2`, TPCs `0x09 = 8`).
pub const GPC_MASK: u32 = 0x3;
/// TPC masks by active GPC index; the rest are zero because the card has two GPCs.
pub const TPC_MASKS: [u32; 8] = [0x0f, 0x0f, 0, 0, 0, 0, 0, 0];

/// The recorded floorsweeping in the shape the handlers take it.
pub fn floorsweeping() -> GrFloorsweeping {
    GrFloorsweeping {
        gpc_mask: GPC_MASK,
        tpc_masks: TPC_MASKS,
    }
}

/// 0x2080122a `NV2080_CTRL_CMD_GR_GET_GPC_MASK`: active GPC mask at +0x10. The GV100
/// arm's own shape over [`GPC_MASK`]; the recording shows only that word written.
pub fn gpc_mask(params: &mut [u8]) -> NvStatus {
    if params.len() < 0x14 {
        return status::INVALID_ARGUMENT;
    }
    params[0x10..0x14].copy_from_slice(&GPC_MASK.to_le_bytes());
    status::OK
}

/// 0x2080122b `NV2080_CTRL_CMD_GR_GET_TPC_MASK`: the gpcId at +0x10 selects the mask
/// written at +0x14, with the GV100 arm's bounds. The original answered `0xf` for both
/// gpcId 0 and 1; the recording covers exactly those two, the only active GPCs.
pub fn tpc_mask(params: &mut [u8]) -> NvStatus {
    if params.len() < 0x18 {
        return status::INVALID_ARGUMENT;
    }
    let gpc_id = word(params, 0x10) as usize;
    if gpc_id < GPC_MASK.count_ones() as usize && gpc_id < TPC_MASKS.len() {
        params[0x14..0x18].copy_from_slice(&TPC_MASKS[gpc_id].to_le_bytes());
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// 0x20800137 `NV2080_CTRL_CMD_GPU_GET_FERMI_GPC_INFO`, recorded: the original accepts this
/// control only at the parameter size its control-table entry declares (4 bytes:
/// `m(0x4b01b3, 0x20800137, 0x118, 0, 4, 57803)`) and writes the active GPC mask at +0x0.
/// Every other size tried on silicon — 8, 12, 16, 20, 24 and 32 — answered
/// `NV_ERR_INVALID_ARGUMENT` and left the block untouched, whatever it was pre-filled with
/// (`target/gm206-fs-stock.txt`, `target/gm206-fs-stock2.txt`, `target/gm206-fs-stock3.txt`).
/// At 4 bytes the answer is `GPC_MASK` (`0x3`), the same mask `0x2080122a` reports.
pub fn gpc_info(params: &mut [u8]) -> NvStatus {
    if params.len() != 4 {
        return status::INVALID_ARGUMENT;
    }
    params[0..4].copy_from_slice(&GPC_MASK.to_le_bytes());
    status::OK
}

/// 0x20800138 `NV2080_CTRL_CMD_GPU_GET_FERMI_TPC_INFO`, recorded: the gpcId at +0x0 selects
/// the TPC mask written at +0x4. gpcId 0 and 1 answered `0xf`; gpcId 2, 3, 4, 5, 6, 7 and 8
/// all answered `0x0`, and every one of them with `status = 0x0`. So unlike the GV100 arm —
/// and unlike `0x2080122b` on this card, whose arm rejects a gpcId beyond the active mask —
/// this control never raises `NV_ERR_INVALID_ARGUMENT` in the probed range. gpcId above 8
/// was not probed; the recorded answers run out there and this continues them as `0x0`
/// rather than inventing a boundary.
pub fn tpc_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_ARGUMENT;
    }
    let gpc_id = word(params, 0) as usize;
    let mask = TPC_MASKS.get(gpc_id).copied().unwrap_or(0);
    params[4..8].copy_from_slice(&mask.to_le_bytes());
    status::OK
}

/// 0x20801234 `NV2080_CTRL_CMD_GR_GET_ZCULL_MASK`, recorded. The *range* is the GV100 one
/// (gpcId 0 and 1 answer, 2 and above raise `NV_ERR_INVALID_ARGUMENT`, so
/// `gpc_id < popcount(GPC_MASK)`), but the *value* is this card's: `0x4` for both active
/// GPCs. The GV100 arm's floorsweeping fallback would have written `0x7f` here, and reusing
/// [`TPC_MASKS`] would have written `0xf`; neither is what the original answers
/// (`target/gm206-fs-stock.txt`, `target/gm206-fs-stock2.txt`).
pub const ZCULL_MASK_VALUE: u32 = 0x4;

pub fn zcull_mask(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus(0x3a);
    }
    let gpc_id = word(params, 0) as usize;
    if gpc_id >= GPC_MASK.count_ones() as usize {
        return status::INVALID_ARGUMENT;
    }
    params[4..8].copy_from_slice(&ZCULL_MASK_VALUE.to_le_bytes());
    status::OK
}

/// 0x20800139 `NV2080_CTRL_CMD_GPU_GET_FERMI_ZCULL_INFO` and 0x20801237
/// `NV2080_CTRL_CMD_GR_GET_PES_MASK`, recorded: the original answered these two identically,
/// so one shape serves both. gpcId 0 and 1 answer `0xf`, gpcId 2..=5 answer `0x0`, and gpcId
/// 6, 7 and 8 raise `NV_ERR_INVALID_ARGUMENT`. The GV100 arm answers a fixed `0x7` for every
/// in-range gpcId and cuts off at the active mask (2 here), so on this card both the value
/// and the boundary differ. The in-range value is exactly [`TPC_MASKS`] for the same index.
/// The cut-off is recorded as the observed boundary — 5 answers, 6 does not
/// (`target/gm206-fs-stock2.txt`, `target/gm206-fs-stock3.txt`).
pub const ZCULL_PES_MAX_GPC: usize = 6;

pub fn zcull_pes_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus(0x3a);
    }
    let gpc_id = word(params, 0) as usize;
    if gpc_id >= ZCULL_PES_MAX_GPC {
        return status::INVALID_ARGUMENT;
    }
    let value = TPC_MASKS.get(gpc_id).copied().unwrap_or(0);
    params[4..8].copy_from_slice(&value.to_le_bytes());
    status::OK
}

/// 0x20803801 `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO`: the GV100 query loop over the
/// recorded floorsweeping. Checked against the original with the two queries `cuInit`
/// sends (capture `cuinit-capture-stock.jsonl`, seq 62): type 2, gpcId 0 and 1, the
/// second query answered logical id 1 at +0x28, `status = 0x0` — byte for byte.
pub fn fs_info(params: &mut [u8]) -> NvStatus {
    crate::rmapi::gpu::grmgr_fs_info(&floorsweeping(), params)
}

/// 0x2080121b `NV2080_CTRL_CMD_GR_GET_GLOBAL_SM_ORDER`, recorded: a 36-word header and
/// the counts at +0x2400 (8 SMs, 8 TPCs). The per-SM area is left as the caller sent it
/// — the original writes only those slots (identical under both pre-fills, so the
/// written set is known exactly: words 0..=35 and the counts word).
const SM_ORDER_HEADER: [u32; 36] = [
    0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00010000, 0x00000000, 0x00000001, 0x00000000,
    0x00000000, 0x00020000, 0x00020000, 0x00000000, 0x00000000, 0x00010001, 0x00000002, 0x00000003,
    0x00000000, 0x00010000, 0x00010000, 0x00040000, 0x00000000, 0x00000000, 0x00010002, 0x00000001,
    0x00000005, 0x00000000, 0x00020000, 0x00030000, 0x00060000, 0x00000000, 0x00000000, 0x00010003,
    0x00000003, 0x00000007, 0x00000000, 0x00030000,
];
/// num_sm `0x0008`, num_tpc `0x0008`, at +0x2400.
const SM_ORDER_COUNTS: u32 = 0x0008_0008;

pub fn global_sm_order(params: &mut [u8]) -> NvStatus {
    if params.len() < 0x2404 {
        return status::INVALID_ARGUMENT;
    }
    for (index, value) in SM_ORDER_HEADER.iter().enumerate() {
        params[4 * index..4 * index + 4].copy_from_slice(&value.to_le_bytes());
    }
    params[0x2400..0x2404].copy_from_slice(&SM_ORDER_COUNTS.to_le_bytes());
    status::OK
}

/// 0x20801227 `NV2080_CTRL_CMD_GR_GET_CAPS_V2`, recorded: seven capability words
/// (0..=5 and 10), the rest of the block untouched. `cuInit` sends the block zeroed and
/// the reply to that request was recorded twice — once by `target/grcaps_probe.c` and
/// once by the ioctl capture of `cuInit` itself (`target/cuinit-capture-stock.jsonl`,
/// seq 59) — and the two agree byte for byte. Caveat, recorded honestly: to a block the
/// caller had pre-filled the original's reply is not an absolute write of this table
/// (it changed scattered bytes and left word 0 alone), and that behaviour is not
/// reproduced here; the request `cuInit` makes is.
const CAPS: [(usize, u32); 7] = [
    (0, 0x0000_62b0),
    (1, 0x0100_0000),
    (2, 0x1000_0000),
    (3, 0x1000_0801),
    (4, 0x0000_0010),
    (5, 0x0000_8005),
    (10, 0x0000_0001),
];

pub fn caps(params: &mut [u8]) -> NvStatus {
    for (index, value) in CAPS {
        let at = 4 * index;
        if at + 4 > params.len() {
            return status::INVALID_ARGUMENT;
        }
        params[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    #[test]
    fn recording_is_served_verbatim() {
        // The geometry this card reported.
        assert_eq!((INFO[0x07], INFO[0x08], INFO[0x09]), (2, 8, 8));
        assert_eq!(INFO[0x00], 1);
        assert_eq!(INFO[0x1d], 0x400);
        assert_eq!(INFO[0x39], 0);

        let mut params = vec![0u8; 32];
        params[0..4].copy_from_slice(&58u32.to_le_bytes());
        params[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        let mut nested = vec![0u8; 8 * 58];
        for index in 0..58u32 {
            nested[8 * index as usize..8 * index as usize + 4]
                .copy_from_slice(&index.to_le_bytes());
            nested[8 * index as usize + 4..8 * index as usize + 8]
                .copy_from_slice(&0xddddddddu32.to_le_bytes());
        }
        assert_eq!(gr_info(&params, &mut nested), status::OK);
        for (index, &value) in INFO.iter().enumerate() {
            assert_eq!(word(&nested, 8 * index + 4), value, "index {index:#04x}");
        }

        // The GV100 checks, unchanged.
        let mut short = vec![0u8; 8];
        assert_eq!(gr_info(&params, &mut short), status::INVALID_ARGUMENT);
        let mut zero_ptr = params.clone();
        zero_ptr[8..16].fill(0);
        let mut one = vec![0u8; 8];
        assert_eq!(gr_info(&zero_ptr, &mut one), status::INVALID_ARGUMENT);
        let mut one = vec![0u8; 8];
        one[0..4].copy_from_slice(&1u32.to_le_bytes());
        one[4..8].copy_from_slice(&0x3au32.to_le_bytes());
        assert_eq!(gr_info(&params, &mut one), status::INVALID_ARGUMENT);
        let mut out_of_range = vec![0u8; 8];
        out_of_range[0..4].copy_from_slice(&1u32.to_le_bytes());
        out_of_range[4..8].copy_from_slice(&0x40u32.to_le_bytes());
        assert_eq!(
            gr_info(&params, &mut out_of_range),
            status::INVALID_ARGUMENT
        );
    }
}
