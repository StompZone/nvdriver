//! 0x20800170 `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` for the GM206, recorded from the
//! original on silicon.
//!
//! The GV100 path of [`super::kernel_ce`] derives the engine list from a class database
//! whose stage is `None` on this chip (the display fuse is read only on GV100 and the
//! copy-engine registers were never attached), so the handler answered
//! `NV_ERR_NOT_SUPPORTED` (`0x56`) and `cuInit` stopped enumerating with
//! `CUDA_ERROR_NO_DEVICE`.
//!
//! Provenance, nothing inferred: stock 580.159.04 on the GM206 (GeForce GTX 960, PCI
//! `10de:1401` rev `a1`) in this repository's QEMU/KVM VFIO guest
//! (`target/engines_probe.c`, recording in `target/gm206-engines-stock.txt`): the device
//! node open first — the state `cuInit` sees — then the control on the subdevice, block
//! pre-filled with `0xdd`, so the untouched words show exactly what the handler writes.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Size of 0x20800170 `NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS`: a count and 84 types.
pub const ENGINES_BYTES: usize = 340;

/// The NV2080 engine types the GM206 reported, in the original's order.
pub const TYPES: [u32; 8] = [0x1, 0x9, 0xa, 0xb, 0x13, 0x1b, 0x22, 0x26];

/// Writes the count and the recorded types; words after the list are left untouched,
/// which is what the recording shows the original doing.
pub fn engines(params: &mut [u8]) -> NvStatus {
    let offset = 4 + 4 * TYPES.len();
    if offset > params.len() {
        return status::INVALID_STATE;
    }
    for (index, kind) in TYPES.iter().enumerate() {
        let at = 4 + 4 * index;
        params[at..at + 4].copy_from_slice(&kind.to_le_bytes());
    }
    params[..4].copy_from_slice(&(TYPES.len() as u32).to_le_bytes());
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_is_served_verbatim() {
        assert_eq!(TYPES.len(), 8);
        assert_eq!(TYPES[0], 0x1);
        assert_eq!(TYPES[7], 0x26);

        let mut block = [0xa5u8; ENGINES_BYTES];
        assert_eq!(engines(&mut block), status::OK);
        let word =
            |index: usize| u32::from_le_bytes(block[4 * index..4 * index + 4].try_into().unwrap());
        assert_eq!(word(0), 8);
        assert_eq!((word(1), word(2), word(3), word(4)), (0x1, 0x9, 0xa, 0xb));
        assert_eq!(
            (word(5), word(6), word(7), word(8)),
            (0x13, 0x1b, 0x22, 0x26)
        );
        // Nothing after the list is written.
        assert_eq!(word(9), 0xa5a5_a5a5);

        let mut tiny = [0u8; 8];
        assert_eq!(engines(&mut tiny), status::INVALID_STATE);
    }
}
