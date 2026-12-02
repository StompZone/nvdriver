//! 0x20802a0a `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` for the GM206, recorded from the
//! original on silicon.
//!
//! The GV100 path answers from the PCE-LCE auto-config table and the NVLink state, and
//! its arm only runs once a copy engine is `Loaded`; on this card the reply is a fixed
//! block: capability words `0x0360, 0x0360, 0x0361` and present mask `0x07` at +0x80.
//!
//! Provenance, nothing inferred: stock 580.159.04 on the GM206 (GeForce GTX 960, PCI
//! `10de:1401` rev `a1`) in this repository's QEMU/KVM VFIO guest
//! (`target/grfam_probe.c`, recording in `target/grfam-stock.txt`): the device node
//! open first — the state `cuInit` sees — the control on the class 0x2080 device
//! object, twice, pre-filled `0xdd` and `0x00`. Both runs came back byte for byte
//! identical, so the original clears the block and writes these fields whatever the
//! caller sent.
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// The 136-byte block the original returns, word by word.
pub const CAPS: [u32; 34] = {
    let mut caps = [0u32; 34];
    caps[0] = 0x0360_0360;
    caps[1] = 0x0000_0361;
    caps[32] = 0x0000_0007;
    caps
};

/// Clears the block and writes the recording — what the original does for any input.
/// The 34 recorded words cover all 136 bytes (the zeros are part of the recording), so
/// writing them is the clear: an explicit byte loop here compiled into a `memset` call
/// through the GOT, which the module checker rejects.
pub fn ce_all_caps(params: &mut [u8]) -> NvStatus {
    if params.len() < 136 {
        return status::INVALID_ARGUMENT;
    }
    for (index, value) in CAPS.iter().enumerate() {
        params[4 * index..4 * index + 4].copy_from_slice(&value.to_le_bytes());
    }
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recording_is_served_verbatim_and_input_independent() {
        let mut prefilled = [0xddu8; 136];
        assert_eq!(ce_all_caps(&mut prefilled), status::OK);
        let mut zeroed = [0u8; 136];
        assert_eq!(ce_all_caps(&mut zeroed), status::OK);
        assert_eq!(prefilled, zeroed);

        let word = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(
            (word(&prefilled, 0), word(&prefilled, 1)),
            (0x0360_0360, 0x361)
        );
        assert_eq!((word(&prefilled, 32), word(&prefilled, 33)), (7, 0));
        assert_eq!(word(&prefilled, 2), 0);

        let mut tiny = [0u8; 135];
        assert_eq!(ce_all_caps(&mut tiny), status::INVALID_ARGUMENT);
    }
}
