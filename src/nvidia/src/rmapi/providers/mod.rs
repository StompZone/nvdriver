//! Producers of the state the information controls read.
//!
//! Each module reproduces what one original routine leaves in an object, from registers the
//! driver reads and from tables of the original, so that a control handler in
//! `rmapi::gpu` formats values this driver produced itself.
//!
//! | module | original producer | consumed by |
//! |---|---|---|
//! //! | `class_db` | `gpuConstructEngineTable`, `gpuBuildClassDB` `_nv030181rm`, the missing-engine sweep of `gpuStatePreInit` `_nv031220rm` | 0x800292 |
//! | `class_db_gm206` | `gpuGetClassList` `_nv030463rm`, recorded from stock 580.159.04 on GM206 silicon | 0x800292, 0x800201 |
//! | `kernel_bus` | `kbusGetDeviceCaps` `_nv039407rm` | 0x801402 |
//! | `bif` | the OBJBIF capability words at +0xbf0 | 0x2080182a |
//! | `kernel_rc` | `krcWatchdogChangeState` `_nv042163rm` | 0x2080220c, 0x20802210 |
//! | `kernel_ce` | the copy-engine class update `_nv019120rm` of KernelCE StateLoad, `gpuUpdateEngineTable` `_nv031235rm` | 0x20800170 |
//! | `engines_gm206` | `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2` recorded from stock 580.159.04 on GM206 silicon | 0x20800170 |
//! | `gr_gm206` | GR family recorded from stock 580.159.04 on GM206 silicon: GET_INFO, GET_GPC_MASK, GET_TPC_MASK, GET_CAPS_V2, GET_GLOBAL_SM_ORDER, GRMGR_GET_GR_FS_INFO | 0x20801201, 0x2080122a, 0x2080122b, 0x20801227, 0x2080121b, 0x20803801 |
//! | `ce_gm206` | `NV2080_CTRL_CMD_CE_GET_ALL_CAPS` recorded from stock 580.159.04 on GM206 silicon | 0x20802a0a |
pub mod bif;
pub mod ce_gm206;
pub mod class_db;
pub mod class_db_gm206;
pub mod class_db_gv100;
pub mod engines_gm206;
pub mod gr_gm206;
pub mod kernel_bus;
pub mod kernel_ce;
pub mod kernel_rc;
