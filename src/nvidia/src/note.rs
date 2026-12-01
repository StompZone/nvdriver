//! Advisory-error sink: where a source error is translated into an RM status.
//!
//! Most of this driver returns `NvStatus` to userspace, and `NvStatus` cannot
//! carry a Rust error type. The translation sites therefore have to drop the
//! source error; the question is only whether the drop is *silent*. It is not:
//! every translation goes through [`mapped`] / [`translated`] / [`dropped`],
//! which name the site, take the source error by value so the binding cannot be
//! renamed away from the gate that watches for it, and append `(origin, status)`
//! to a lock-free ring.
//!
//! `#![no_std]` kernel builds have no log sink, so the record is a ring rather
//! than a print. `RING` and `WRITES` are ordinary statics, so a debugger (or an
//! Xid diagnostic dump) reads them directly; there is deliberately no reader
//! function to go stale. Each entry is `(fnv1a(origin) << 32) | status`, where
//! `status == u32::MAX` marks a deliberate drop.

use core::sync::atomic::{AtomicU64, Ordering};

use nv_rs_abi::NvStatus;

/// Depth of the ring; older entries are overwritten.
pub(crate) const DEPTH: usize = 512;

/// `(origin hash << 32) | status`.
pub(crate) static RING: [AtomicU64; DEPTH] = [const { AtomicU64::new(0) }; DEPTH];
/// Total recordings ever made; the monotonic index of an entry.
pub(crate) static WRITES: AtomicU64 = AtomicU64::new(0);

fn hash(origin: &'static str) -> u32 {
    let mut hash = 0x811c_9dc5;
    for byte in origin.as_bytes() {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn record(origin: &'static str, status: u32) {
    let packed = (u64::from(hash(origin)) << 32) | u64::from(status);
    let index = WRITES.fetch_add(1, Ordering::AcqRel);
    RING[(index as usize) % DEPTH].store(packed, Ordering::Release);
}

/// Translate a source error into an RM status at a named site.
///
/// The status is returned unchanged — this is a translation, not a status
/// change. `_source` is taken by value so the caller names it: a translation
/// whose source error is genuinely informative (a `ServiceError` with an
/// `executed` status, say) still propagates it through its own channel, and the
/// ones that reach this function are the pure `Result`-to-status conversions
/// where the only information is "this failed".
#[inline]
pub fn mapped<T>(origin: &'static str, status: NvStatus, _source: T) -> NvStatus {
    record(origin, status.0);
    status
}

/// Translate a source error into a non-`NvStatus` error value at a named site.
///
/// The same contract as [`mapped`] for the error types this crate carries
/// internally (`Error`, `SafetyError`, `I2cError`, …): the source error is
/// bound, the mapped value is chosen at the site, and the ring records the site.
#[inline]
pub fn translated<S, T>(origin: &'static str, status: S, _source: T) -> S {
    record(origin, 0);
    status
}

/// Drop a source error deliberately at a named site.
///
/// Used where an optional artifact's absent and malformed cases are the same
/// answer for the caller, and where a `match` arm maps an error to a concrete
/// alternative value. The alternative is stated at the call site; this only
/// makes the drop non-silent.
#[inline]
pub fn dropped<T>(origin: &'static str, _source: T) {
    record(origin, u32::MAX);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_origin_status_and_order() {
        let before = WRITES.load(Ordering::Acquire);
        mapped("note.rs:tests:first", NvStatus(0x1f), Err::<(), ()>(()));
        assert_eq!(hash("note.rs:tests:first"), hash("note.rs:tests:first"));
        let after = WRITES.load(Ordering::Acquire);
        assert!(after > before);
        let packed = RING[((after - 1) as usize) % DEPTH].load(Ordering::Acquire);
        assert_eq!((packed >> 32) as u32, hash("note.rs:tests:first"));
        assert_eq!(packed as u32, 0x1f);

        dropped("note.rs:tests:second", Err::<(), ()>(()));
        let packed =
            RING[((WRITES.load(Ordering::Acquire) - 1) as usize) % DEPTH].load(Ordering::Acquire);
        assert_eq!((packed >> 32) as u32, hash("note.rs:tests:second"));
        assert_eq!(packed as u32, u32::MAX);

        translated("note.rs:tests:third", 7u8, Err::<(), ()>(()));
        let packed =
            RING[((WRITES.load(Ordering::Acquire) - 1) as usize) % DEPTH].load(Ordering::Acquire);
        assert_eq!((packed >> 32) as u32, hash("note.rs:tests:third"));
        assert_eq!(packed as u32, 0);
    }
}
