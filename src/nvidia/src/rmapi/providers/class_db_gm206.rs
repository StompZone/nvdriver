//! The class database of the GM206 (Maxwell 2), recorded from the original on silicon.
//!
//! The GV100 descriptors of [`super::class_db_gv100`] describe a different chip. Their
//! post-sweep answer needs a display fuse this driver only reads on GV100
//! (`gpu_needs_attach_registers` asks for `is_gv100`), so on a GM206 `class_stage()` was
//! `None` and `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` answered `NV_ERR_NOT_SUPPORTED`
//! (`0x56`), which stops every CUDA client during enumeration.
//!
//! Provenance, recorded with nothing inferred: stock 580.159.04 on the GM206 (GeForce GTX
//! 960, PCI `10de:1401` rev `a1`) in this repository's QEMU/KVM VFIO guest
//! (`target/classlist_probe.c`, recording in `target/gm206-classlist-stock.txt`), control
//! `0x800292` issued after the device node opened — the state NVML and `cuInit` see.
//! Before the node opens the original answers `NV_ERR_INVALID_STATE` (`0x40`) at the
//! device allocation itself, on this chip and on this driver alike (verified in the same
//! session, A/B), so no pre-open list exists to record and none is invented here.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// The 101 classes `NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2` answered on the GM206, in the
/// original's order. The recording has no consecutive duplicate.
pub const SWEPT: [u32; 101] = [
    0x0000000f, 0x0000906f, 0x000090cc, 0x00000093, 0x000083de, 0x00000090, 0x00000100, 0x00000101,
    0x0000b1cc, 0x0000b2cc, 0x0000900e, 0x00000020, 0x00000092, 0x00000002, 0x00000080, 0x00000005,
    0x00000078, 0x0000007e, 0x00000079, 0x000090ce, 0x00000076, 0x000000b1, 0x00000082, 0x00000083,
    0x00000081, 0x000000c2, 0x0000003f, 0x0000003e, 0x00000071, 0x00000000, 0x00000041, 0x00000001,
    0x00000004, 0x00002081, 0x00002082, 0x00002080, 0x0000208f, 0x000030f1, 0x000000db, 0x0000402c,
    0x00009010, 0x0000a0bc, 0x0000a0bd, 0x00000050, 0x000090cd, 0x000000c1, 0x000000e0, 0x000000fe,
    0x000090e8, 0x000000da, 0x0000b297, 0x00000091, 0x000083df, 0x0000c574, 0x000090e0, 0x00009067,
    0x0000902d, 0x000090f1, 0x0000844c, 0x00009072, 0x000090ec, 0x0000907f, 0x000090e1, 0x000090e7,
    0x000090e6, 0x00009074, 0x00009096, 0x0000a0e1, 0x0000a0e0, 0x000085b6, 0x0000a06c, 0x0000a080,
    0x0000a140, 0x0000b197, 0x0000b06f, 0x0000b1c0, 0x0000b0b5, 0x00000060, 0x00000040, 0x00000070,
    0x00000073, 0x0000007d, 0x00005080, 0x000050a0, 0x0000503b, 0x0000503c, 0x0000917a, 0x0000917b,
    0x0000917e, 0x0000927c, 0x00009570, 0x00009571, 0x0000957d, 0x000095a1, 0x0000a081, 0x0000a082,
    0x0000a084, 0x0000b6b0, 0x0000d0b7, 0x0000c572, 0x000000de,
];

/// `gpuGetClassList` `_nv030463rm` over [`SWEPT`]: writes the classes to `list` (four
/// bytes each), listing a class equal to the previous one once, and returns their number
/// — or `NV_ERR_INVALID_PARAM_STRUCT` (`0x3a`) when more than `capacity` classes exist
/// (the first `capacity` are still written). The original's "previous class" starts at 0.
pub fn class_list(capacity: u32, list: &mut [u8]) -> Result<u32, NvStatus> {
    let mut count = 0u32;
    let mut previous = 0u32;
    let mut overflow = false;
    for &class in SWEPT.iter() {
        if class == previous {
            continue;
        }
        let offset = count as usize * 4;
        if count < capacity && offset + 4 <= list.len() {
            list[offset..offset + 4].copy_from_slice(&class.to_le_bytes());
        } else {
            overflow = true;
        }
        count += 1;
        previous = class;
    }
    if overflow {
        Err(status::INVALID_PARAM_STRUCT)
    } else {
        Ok(count)
    }
}

/// The count [`class_list`] would report without a buffer (`0x800201` asks for it first).
pub fn dedup_count() -> u32 {
    let mut count = 0u32;
    let mut previous = 0u32;
    for &class in SWEPT.iter() {
        if class != previous {
            count += 1;
            previous = class;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_is_served_verbatim() {
        assert_eq!(SWEPT.len(), 101);
        // First and last class of `target/gm206-classlist-stock.txt`.
        assert_eq!(SWEPT[0], 0x0000_000f);
        assert_eq!(SWEPT[100], 0x0000_00de);
        assert_eq!(dedup_count(), 101);

        let mut list = [0xffu8; 804];
        assert_eq!(class_list(200, &mut list), Ok(101));
        assert_eq!(u32::from_le_bytes(list[0..4].try_into().unwrap()), SWEPT[0]);
        assert_eq!(
            u32::from_le_bytes(list[400..404].try_into().unwrap()),
            SWEPT[100]
        );

        // Capacity below the recording: the first `capacity` classes, status 0x3a.
        let mut short = [0u8; 8];
        assert_eq!(class_list(1, &mut short), Err(status::INVALID_PARAM_STRUCT));
        assert_eq!(
            u32::from_le_bytes(short[0..4].try_into().unwrap()),
            SWEPT[0]
        );
    }
}
