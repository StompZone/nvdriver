//! Compute Instruction-Level Preemption (`CILP` / `RMFailOnNoCILP`) & Graphics Preemption (`GFXP`).
//!
//! Configures GV100–Blackwell `PGRAPH` compute & graphics context-switch preemption modes
//! (`NV_PGRAPH_PRI_FE_CTXSW_USER_STATE0`, `NV_PGRAPH_PRI_GPCS_TPCS_SM_PREEMPT_CTL`) so
//! long-running CUDA kernels can be preempted mid-warp for responsive timeslicing and `cuda-gdb`.

use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_PGRAPH_PRI_FE_CTXSW_USER_STATE0` (active ctxsw preemption policy).
pub const NV_PGRAPH_PRI_FE_CTXSW_USER_STATE0: u32 = 0x0040_4170;
/// `NV_PGRAPH_PRI_GPCS_TPCS_SM_PREEMPT_CTL` (SM instruction-level preemption enable).
pub const NV_PGRAPH_PRI_GPCS_TPCS_SM_PREEMPT_CTL: u32 = 0x0041_9f9c;

/// Compute preemption granularity (`NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_CTA_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ComputePreemptMode {
    Wfi = 0,  // Wait-For-Idle (non-preemptive)
    Cta = 1,  // Thread-block (CTA) boundary
    Cilp = 2, // Compute Instruction-Level Preemption (mid-warp)
}

/// Graphics preemption granularity (`NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_GFX_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GfxPreemptMode {
    Wfi = 0,
    Gfxp = 1, // Pixel-level Graphics Preemption
}

/// Per-GPU preemption controller (`RMFailOnNoCILP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptController {
    pub cilp_supported: bool,
    pub gfxp_supported: bool,
    pub fail_on_no_cilp: bool,
    pub compute_mode: ComputePreemptMode,
    pub gfx_mode: GfxPreemptMode,
    pub preemption_buffer_va: u64,
    pub preemption_buffer_size: u32,
}

impl Default for PreemptController {
    fn default() -> Self {
        Self::gv100()
    }
}

impl PreemptController {
    pub const fn gv100() -> Self {
        Self {
            cilp_supported: true,
            gfxp_supported: true,
            fail_on_no_cilp: false,
            compute_mode: ComputePreemptMode::Cta,
            gfx_mode: GfxPreemptMode::Wfi,
            preemption_buffer_va: 0,
            preemption_buffer_size: 0,
        }
    }

    /// Configures compute & graphics preemption modes on hardware.
    pub fn set_modes(
        &mut self,
        io: &mut impl RegisterIo,
        compute: ComputePreemptMode,
        gfx: GfxPreemptMode,
    ) -> NvStatus {
        if compute == ComputePreemptMode::Cilp && !self.cilp_supported {
            return if self.fail_on_no_cilp {
                NvStatus(0x56) // NV_ERR_NOT_SUPPORTED
            } else {
                self.compute_mode = ComputePreemptMode::Cta;
                NvStatus::OK
            };
        }
        if gfx == GfxPreemptMode::Gfxp && !self.gfxp_supported {
            return NvStatus(0x56);
        }
        let user_state = ((gfx as u32) << 4) | (compute as u32);
        crate::discard::status(io.write32(NV_PGRAPH_PRI_FE_CTXSW_USER_STATE0, user_state));
        let sm_ctl = if compute == ComputePreemptMode::Cilp {
            1u32
        } else {
            0u32
        };
        crate::discard::status(io.write32(NV_PGRAPH_PRI_GPCS_TPCS_SM_PREEMPT_CTL, sm_ctl));
        self.compute_mode = compute;
        self.gfx_mode = gfx;
        NvStatus::OK
    }

    /// Binds a context-switch preemption save/restore buffer (required for GFXP/CILP).
    pub fn bind_preemption_buffer(&mut self, gpu_va: u64, size: u32) -> NvStatus {
        if gpu_va == 0 || size < 65536 || (gpu_va & 0xfff) != 0 {
            return NvStatus(0x1f);
        }
        self.preemption_buffer_va = gpu_va;
        self.preemption_buffer_size = size;
        NvStatus::OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockPreemptRegs {
        user_state: u32,
        sm_ctl: u32,
    }

    impl RegisterIo for MockPreemptRegs {
        fn read32(&mut self, _offset: u32) -> Result<u32, NvStatus> {
            Ok(0)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                NV_PGRAPH_PRI_FE_CTXSW_USER_STATE0 => self.user_state = value,
                NV_PGRAPH_PRI_GPCS_TPCS_SM_PREEMPT_CTL => self.sm_ctl = value,
                _ => {}
            }
            Ok(())
        }
    }

    #[test]
    fn enables_cilp_and_gfxp_and_honors_fail_on_no_cilp() {
        let mut regs = MockPreemptRegs {
            user_state: 0,
            sm_ctl: 0,
        };
        let mut ctrl = PreemptController::gv100();
        assert_eq!(
            ctrl.bind_preemption_buffer(0x2000_0000, 2 * 1024 * 1024),
            NvStatus::OK
        );
        assert_eq!(
            ctrl.set_modes(&mut regs, ComputePreemptMode::Cilp, GfxPreemptMode::Gfxp),
            NvStatus::OK
        );
        assert_eq!(regs.sm_ctl, 1);
        assert_eq!(regs.user_state, 0x12);

        ctrl.cilp_supported = false;
        ctrl.fail_on_no_cilp = true;
        assert_eq!(
            ctrl.set_modes(&mut regs, ComputePreemptMode::Cilp, GfxPreemptMode::Wfi),
            NvStatus(0x56)
        );
    }
}
