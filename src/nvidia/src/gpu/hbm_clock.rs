//! Live GV100 (Tesla V100) HBM2 memory-clock unlocker.
//!
//! Raises GV100 HBM2 memory clock from NVIDIA's driver-locked 877.5 MHz (`NDIV = 65`)
//! to 1053.0 MHz (`NDIV = 78`, +20% bandwidth, default) or 1080.0 MHz (`NDIV = 80`, +23%)
//! via a single write to the write-only multicast HBM PLL coefficient register `0x98BC98`,
//! with full `PMC_BOOT_0` canary, PRI-ring read-guard, 16-partition lock polling, readback
//! verification, and automatic rollback on failure.
//!
//! Hardware register map & safety invariants derived from `FBR-RAM-Downloader` (`v100-unlock`, MIT).
use crate::gpu::registers::RegisterIo;

/// `NV_PMC_BOOT_0` chip-ID canary register (`0x000000`).
pub const PMC_BOOT_0: u32 = 0x0000_0000;
/// Expected `NV_PMC_BOOT_0` value on GV100 (`Tesla V100`).
pub const BOOT0_GV100: u32 = 0x1400_00a1;

/// Write-only multicast HBM PLL coefficient register (`0x98BC98`): one write updates all
/// 16 FBPA memory partitions simultaneously. NEVER read `0x988000..0x98C000` (hangs PRI ring).
pub const HBMPLL_COEFF_MC: u32 = 0x0098_bc98;
pub const NO_READ_START: u32 = 0x0098_8000;
pub const NO_READ_END: u32 = 0x0098_c000;

/// 16 FBPA memory partitions across 4 HBM2 stacks on GV100.
pub const FBPA_COUNT: usize = 16;
pub const FBPA_CFG_BASE: u32 = 0x0090_3c90;
pub const FBPA_COEFF_BASE: u32 = 0x0090_3c98;
pub const FBPA_STRIDE: u32 = 0x4000;
/// `PLL_LOCK` bit in `FBPA_CFG` (`bit 5`).
pub const CFG_PLL_LOCK: u32 = 1 << 5;

/// 8 HBM PLLs (each driving 2 partitions), each with a 36-bit free-running DRAM cycle counter.
pub const HBM_PLL_COUNT: usize = 8;
pub const DRAM_COUNTER_BASE: u32 = 0x0013_0000;
pub const DRAM_COUNTER_STRIDE: u32 = 0x100;

/// Stock GV100 HBM PLL dividers (`MHz = 27.0 * NDIV / MDIV / PLDIV = 13.5 * NDIV`).
pub const STOCK_MDIV: u8 = 2;
pub const STOCK_PLDIV: u8 = 1;
/// Lowest stock NDIV (V100-FHHL: 810.0 MHz).
pub const MIN_STOCK_NDIV: u8 = 60;
/// Default daily target NDIV (`78` = 1053.0 MHz, +20% bandwidth over 877.5 MHz).
pub const DEFAULT_TARGET_NDIV: u8 = 78;
/// Sprint target NDIV (`80` = 1080.0 MHz, +23% bandwidth).
pub const SPRINT_TARGET_NDIV: u8 = 80;
/// Hard safety ceiling (`82` = 1107.0 MHz, V100S factory spec).
pub const MAX_SAFE_NDIV: u8 = 82;

const LOCK_POLL_US: u32 = 20;
const LOCK_TIMEOUT_POLLS: u32 = 25_000; // 500 ms

#[inline]
pub const fn fbpa_cfg(i: usize) -> u32 {
    FBPA_CFG_BASE + (i as u32) * FBPA_STRIDE
}

#[inline]
pub const fn fbpa_coeff(i: usize) -> u32 {
    FBPA_COEFF_BASE + (i as u32) * FBPA_STRIDE
}

#[inline]
pub const fn dram_counter_lo(j: usize) -> u32 {
    DRAM_COUNTER_BASE + (j as u32) * DRAM_COUNTER_STRIDE + 0x34
}

#[inline]
pub const fn dram_counter_hi(j: usize) -> u32 {
    DRAM_COUNTER_BASE + (j as u32) * DRAM_COUNTER_STRIDE + 0x38
}

#[inline]
pub const fn is_bus_error(val: u32) -> bool {
    val == u32::MAX || (val & 0xfff0_0000) == 0xbad0_0000
}

#[inline]
pub const fn is_forbidden_read(off: u32) -> bool {
    off >= NO_READ_START && off < NO_READ_END
}

/// GV100 HBM PLL coefficient: `PLDIV` in `[21:16]`, `NDIV` in `[15:8]`, `MDIV` in `[7:0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmCoeff(pub u32);

impl HbmCoeff {
    #[inline]
    pub const fn mdiv(self) -> u8 {
        self.0 as u8
    }

    #[inline]
    pub const fn ndiv(self) -> u8 {
        (self.0 >> 8) as u8
    }

    #[inline]
    pub const fn pldiv(self) -> u8 {
        ((self.0 >> 16) & 0x3f) as u8
    }

    #[inline]
    pub const fn with_ndiv(self, ndiv: u8) -> Self {
        Self((self.0 & !0xff00) | ((ndiv as u32) << 8))
    }

    /// Frequency in kHz (`27_000 * NDIV / (MDIV * PLDIV)`).
    #[inline]
    pub const fn khz(self) -> u32 {
        let m = if self.mdiv() == 0 {
            1
        } else {
            self.mdiv() as u32
        };
        let p = if self.pldiv() == 0 {
            1
        } else {
            self.pldiv() as u32
        };
        (27_000u32 * (self.ndiv() as u32)) / (m * p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmUnlockStatus {
    /// Disabled (`target_ndiv == 0`) or non-GV100 silicon.
    Skipped,
    /// Card is already at or above `target_ndiv` (e.g. V100S at 1107 MHz).
    AlreadyAtOrAbove { current: HbmCoeff },
    /// Successfully raised HBM2 clock and verified lock + readback on all 16 partitions.
    Unlocked {
        from: HbmCoeff,
        to: HbmCoeff,
        lock_us: u32,
    },
    /// Survey/lock/readback failed; card was left untouched or rolled back to `from`.
    FailedRolledBack,
}

fn safe_read(io: &mut impl RegisterIo, off: u32) -> Option<u32> {
    if is_forbidden_read(off) {
        return None;
    }
    let v = io.read32(off).ok()?;
    if is_bus_error(v) {
        return None;
    }
    Some(v)
}

fn check_canary(io: &mut impl RegisterIo) -> bool {
    safe_read(io, PMC_BOOT_0) == Some(BOOT0_GV100)
}

/// Surveys all 16 GV100 FBPA partitions; returns `Some(coeff)` iff all 16 are locked,
/// agree on the same coefficient, and pass `PMC_BOOT_0` canary before and after.
pub fn survey_gv100_hbm(io: &mut impl RegisterIo) -> Option<HbmCoeff> {
    if !check_canary(io) {
        return None;
    }
    let mut first = 0u32;
    for i in 0..FBPA_COUNT {
        let cfg = safe_read(io, fbpa_cfg(i))?;
        let coeff = safe_read(io, fbpa_coeff(i))?;
        if (cfg & CFG_PLL_LOCK) == 0 {
            return None;
        }
        if i == 0 {
            first = coeff;
        } else if coeff != first {
            return None;
        }
    }
    if !check_canary(io) {
        return None;
    }
    Some(HbmCoeff(first))
}

fn program_coeff(
    io: &mut impl RegisterIo,
    coeff: HbmCoeff,
    mut delay_us: impl FnMut(u32),
) -> Option<u32> {
    if !check_canary(io) {
        return None;
    }
    io.write32(HBMPLL_COEFF_MC, coeff.0).ok()?;
    crate::discard::status(safe_read(io, fbpa_coeff(0))?);
    if !check_canary(io) {
        return None;
    }
    let mut elapsed_us = 0u32;
    for _ in 0..LOCK_TIMEOUT_POLLS {
        let mut all_locked = true;
        for i in 0..FBPA_COUNT {
            match safe_read(io, fbpa_cfg(i)) {
                Some(cfg) if (cfg & CFG_PLL_LOCK) != 0 => {}
                _ => {
                    all_locked = false;
                    break;
                }
            }
        }
        if all_locked {
            let confirmed = survey_gv100_hbm(io)?;
            if confirmed == coeff {
                return Some(elapsed_us);
            }
            return None;
        }
        delay_us(LOCK_POLL_US);
        elapsed_us = elapsed_us.saturating_add(LOCK_POLL_US);
    }
    None
}

/// Attempts to raise a GV100 card's HBM2 clock to `target_ndiv` (default `78` = 1053 MHz).
///
/// - Returns `Skipped` if `target_ndiv == 0` or the card is not a GV100.
/// - Clamps `target_ndiv` to `MAX_SAFE_NDIV` (`82` = 1107 MHz).
/// - Never lowers a card already at or above `target_ndiv`.
/// - Automatically rolls back to `from` if lock or readback fails.
pub fn unlock_gv100_hbm(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    mut delay_us: impl FnMut(u32),
) -> HbmUnlockStatus {
    if target_ndiv == 0 || !check_canary(io) {
        return HbmUnlockStatus::Skipped;
    }
    let target = target_ndiv.min(MAX_SAFE_NDIV);
    let Some(from) = survey_gv100_hbm(io) else {
        return HbmUnlockStatus::FailedRolledBack;
    };
    if from.mdiv() != STOCK_MDIV
        || from.pldiv() != STOCK_PLDIV
        || from.ndiv() < MIN_STOCK_NDIV
        || from.ndiv() > MAX_SAFE_NDIV
    {
        return HbmUnlockStatus::Skipped;
    }
    if from.ndiv() >= target {
        return HbmUnlockStatus::AlreadyAtOrAbove { current: from };
    }
    let to = from.with_ndiv(target);
    match program_coeff(io, to, &mut delay_us) {
        Some(lock_us) => HbmUnlockStatus::Unlocked { from, to, lock_us },
        None => {
            crate::discard::status(program_coeff(io, from, &mut delay_us));
            HbmUnlockStatus::FailedRolledBack
        }
    }
}

/// Restores a GV100 card's HBM2 clock back to `original` on driver teardown.
pub fn restore_gv100_hbm(
    io: &mut impl RegisterIo,
    original: HbmCoeff,
    delay_us: impl FnMut(u32),
) -> bool {
    program_coeff(io, original, delay_us).is_some()
}

/// Programs GV100 HBM2 PLL to `target_ndiv` in `[MIN_STOCK_NDIV, MAX_SAFE_NDIV]`
/// (supporting both upward unlock and downward stability backoff / live sysfs step-down).
pub fn set_gv100_hbm_ndiv(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    mut delay_us: impl FnMut(u32),
) -> HbmUnlockStatus {
    if target_ndiv == 0 {
        return HbmUnlockStatus::Skipped;
    }
    let target = target_ndiv.clamp(MIN_STOCK_NDIV, MAX_SAFE_NDIV);
    let Some(from) = survey_gv100_hbm(io) else {
        return HbmUnlockStatus::FailedRolledBack;
    };
    if from.mdiv() != STOCK_MDIV
        || from.pldiv() != STOCK_PLDIV
        || from.ndiv() < MIN_STOCK_NDIV
        || from.ndiv() > MAX_SAFE_NDIV
    {
        return HbmUnlockStatus::Skipped;
    }
    if from.ndiv() == target {
        return HbmUnlockStatus::AlreadyAtOrAbove { current: from };
    }
    let to = from.with_ndiv(target);
    match program_coeff(io, to, &mut delay_us) {
        Some(lock_us) => HbmUnlockStatus::Unlocked { from, to, lock_us },
        None => {
            crate::discard::status(program_coeff(io, from, &mut delay_us));
            HbmUnlockStatus::FailedRolledBack
        }
    }
}

/// Stock GV100 Tesla V100 HBM2 NDIV (`65` = 877.5 MHz at 27 MHz XTAL / 2).
pub const STOCK_V100_NDIV: u8 = 65;

/// Deterministic GV100 HBM2 stability backoff ladder (NDIV -> MHz at 27 MHz XTAL / 2):
/// `82` (1107.0 MHz) -> `78` (1053.0 MHz) -> `74` (999.0 MHz) -> `70` (945.0 MHz)
/// -> `67` (904.5 MHz) -> `65` (877.5 MHz stock).
pub const HBM_BACKOFF_LADDER: [u8; 6] = [82, 78, 74, 70, 67, STOCK_V100_NDIV];

/// Returns the next lower stability rung strictly below `current_ndiv`, or `None` if already
/// at or below stock (`65` = 877.5 MHz).
#[inline]
pub const fn next_lower_hbm_ndiv(current_ndiv: u8) -> Option<u8> {
    let mut i = 0usize;
    while i < HBM_BACKOFF_LADDER.len() {
        let rung = HBM_BACKOFF_LADDER[i];
        if rung < current_ndiv {
            return Some(rung);
        }
        i += 1;
    }
    None
}

/// Adaptive HBM2 stability backoff controller: starts at flagship `82` (1107 MHz) and
/// automatically steps down on CE timeout, ECC poison/error, or RC fault until stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmAutoBackoff {
    pub user_ndiv: u8,
    pub active_ndiv: u8,
    pub ceiling_ndiv: u8,
    pub backoff_count: u32,
}

impl HbmAutoBackoff {
    pub const fn new(initial_ndiv: u8) -> Self {
        Self {
            user_ndiv: initial_ndiv,
            active_ndiv: initial_ndiv,
            ceiling_ndiv: MAX_SAFE_NDIV,
            backoff_count: 0,
        }
    }

    /// Called when an instability signal (CE scrub timeout, ECC error, or RC fault) occurs.
    /// Returns `Some(new_ndiv)` when HBM2 should be stepped down to the next lower rung.
    pub fn on_instability(&mut self) -> Option<u8> {
        if self.active_ndiv <= STOCK_V100_NDIV {
            return None;
        }
        let next = next_lower_hbm_ndiv(self.active_ndiv)?;
        self.active_ndiv = next;
        self.ceiling_ndiv = next;
        self.backoff_count = self.backoff_count.saturating_add(1);
        Some(next)
    }

    /// Called when the user explicitly writes a new `v100_hbm_ndiv` via sysfs.
    /// Returns `Some(target)` if the PLL should be reprogrammed.
    pub fn on_user_request(&mut self, requested_ndiv: u8) -> Option<u8> {
        if requested_ndiv == self.user_ndiv {
            return None;
        }
        self.user_ndiv = requested_ndiv;
        let target = if requested_ndiv == 0 {
            STOCK_V100_NDIV
        } else {
            requested_ndiv.clamp(MIN_STOCK_NDIV, MAX_SAFE_NDIV)
        };
        self.ceiling_ndiv = target;
        if target != self.active_ndiv {
            self.active_ndiv = target;
            Some(target)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_abi::NvStatus;

    struct MockGv100 {
        boot0: u32,
        coeff: [u32; FBPA_COUNT],
        cfg: [u32; FBPA_COUNT],
        writes: usize,
        read_forbidden: bool,
    }

    impl MockGv100 {
        fn new(ndiv: u8) -> Self {
            let c = HbmCoeff(0x0001_0002 | ((ndiv as u32) << 8)).0;
            Self {
                boot0: BOOT0_GV100,
                coeff: [c; FBPA_COUNT],
                cfg: [CFG_PLL_LOCK; FBPA_COUNT],
                writes: 0,
                read_forbidden: false,
            }
        }
    }

    impl RegisterIo for MockGv100 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if is_forbidden_read(offset) {
                self.read_forbidden = true;
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            if offset == PMC_BOOT_0 {
                return Ok(self.boot0);
            }
            for i in 0..FBPA_COUNT {
                if offset == fbpa_cfg(i) {
                    return Ok(self.cfg[i]);
                }
                if offset == fbpa_coeff(i) {
                    return Ok(self.coeff[i]);
                }
            }
            Ok(0)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            if offset == HBMPLL_COEFF_MC {
                self.coeff = [value; FBPA_COUNT];
            }
            Ok(())
        }
    }

    #[test]
    fn gv100_hbm_unlock_877_to_1053_and_restore() {
        let mut gpu = MockGv100::new(65);
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 877_500);
        let st = unlock_gv100_hbm(&mut gpu, DEFAULT_TARGET_NDIV, |_| {});
        assert_eq!(
            st,
            HbmUnlockStatus::Unlocked {
                from: HbmCoeff(0x0001_4102),
                to: HbmCoeff(0x0001_4e02),
                lock_us: 0,
            }
        );
        assert!(!gpu.read_forbidden);
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 1_053_000);
        assert!(restore_gv100_hbm(&mut gpu, HbmCoeff(0x0001_4102), |_| {}));
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 877_500);
    }

    #[test]
    fn gv100_hbm_leaves_v100s_untouched_and_skips_non_gv100() {
        let mut v100s = MockGv100::new(82);
        assert_eq!(
            unlock_gv100_hbm(&mut v100s, DEFAULT_TARGET_NDIV, |_| {}),
            HbmUnlockStatus::AlreadyAtOrAbove {
                current: HbmCoeff(0x0001_5202),
            }
        );
        assert_eq!(v100s.writes, 0);

        let mut other = MockGv100::new(65);
        other.boot0 = 0x1620_00a1; // TU102
        assert_eq!(
            unlock_gv100_hbm(&mut other, DEFAULT_TARGET_NDIV, |_| {}),
            HbmUnlockStatus::Skipped
        );
        assert_eq!(other.writes, 0);
    }

    #[test]
    fn adaptive_hbm_backoff_ladder_and_bidirectional_step_down() {
        let mut backoff = HbmAutoBackoff::new(82);
        assert_eq!(backoff.on_instability(), Some(78));
        assert_eq!(backoff.on_instability(), Some(74));
        assert_eq!(backoff.on_instability(), Some(70));
        assert_eq!(backoff.on_instability(), Some(67));
        assert_eq!(backoff.on_instability(), Some(65));
        assert_eq!(backoff.on_instability(), None);
        assert_eq!(backoff.backoff_count, 5);

        // User can explicitly override via sysfs (both up and down to stock 0 -> 65).
        assert_eq!(backoff.on_user_request(78), Some(78));
        assert_eq!(backoff.on_user_request(0), Some(65));

        // Bidirectional hardware PLL programming: 65 -> 82 -> 67 -> 65.
        let mut gpu = MockGv100::new(65);
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 82, |_| {}),
            HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 82
        ));
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 67, |_| {}),
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 82 && to.ndiv() == 67
        ));
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 65, |_| {}),
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 67 && to.ndiv() == 65
        ));
    }
}
