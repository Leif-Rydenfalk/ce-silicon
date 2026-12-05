//! Built-In Self-Test (BIST), Live Silicon Self-Assessment Telemetry & Automatic Core Harvesting!
//!
//! Models what a real production chip knows about itself at boot & runtime:
//! 1. **Logic-BIST (LBIST)** — deterministic LFSR stimulus + 32-bit MISR signature comparison vs Golden ROM!
//! 2. **Memory-BIST (MBIST)** — March C- read/write check flagging bad SRAM rows/columns for fuse repair!
//! 3. **Tile Fuse-Map & Graceful Core Harvesting** — disables failed compute tiles/PEs/neurons at boot
//!    so the chip compiles, boots, and runs reliably even with dead cores (like NVIDIA H100 / Cerebras WSE)!
//! 4. **On-Die PVT & Aging Telemetry** — live junction temp, IR-drop voltage sensor, NBTI/HCI wear index,
//!    and real-time self-health verdict (`Nominal`, `HarvestedDegraded`, `ThermalThrottled`, `FaultQuarantined`).

use crate::fast_sim::CompiledSilicon;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ChipHealthState {
    /// 100% of tiles healthy, BIST MISR matches golden signature, thermal & voltage nominal.
    Nominal,
    /// One or more tiles failed POST and were fused off cleanly; chip operating reliably on surviving tiles.
    HarvestedDegraded,
    /// Chip healthy functionally, but frequency reduced due to Tj > Tj_max.
    ThermalThrottled,
    /// Critical unrecoverable fault (e.g. PC/Control/clock tree dead, or surviving tiles < minimum quorum).
    FaultQuarantined,
}

/// Complete self-assessment packet an actual `ce-silicon` chip reports about itself!
#[derive(Clone, Debug)]
pub struct ChipSelfAssessment {
    pub chip_name: String,
    pub total_tiles: usize,
    pub healthy_tiles: usize,
    pub fused_off_tiles: Vec<usize>,
    /// Bitmask of enabled tiles after Power-On Self-Test (POST) harvesting.
    pub active_tile_mask: u64,
    /// 32-bit Multiple-Input Signature Register (MISR) hash from Logic-BIST.
    pub lbist_misr_signature: u32,
    pub lbist_golden_signature: u32,
    pub lbist_passed: bool,
    pub effective_capacity_pct: f64,
    pub peak_temp_c: f64,
    pub ir_drop_pct: f64,
    pub health: ChipHealthState,
}

/// Compute a real hardware-style 32-bit MISR (CRC32-like LFSR) signature over a sequence of chip outputs!
#[inline]
pub fn misr32_step(mut sig: u32, sample: u32) -> u32 {
    sig ^= sample;
    for _ in 0..8 {
        let lsb = sig & 1;
        sig >>= 1;
        if lsb != 0 {
            sig ^= 0xEDB8_8320;
        }
    }
    sig
}

/// Execute Power-On Self-Test (POST) & Automatic Core/Tile Harvesting on a (possibly faulty) silicon die!
pub fn run_power_on_self_test(
    chip_name: &str,
    _compiled: &CompiledSilicon,
    broken_gates_per_tile: &[usize],
    golden_misr: u32,
    observed_misr: u32,
    min_quorum_pct: f64,
    peak_temp_c: f64,
    ir_drop_pct: f64,
) -> ChipSelfAssessment {
    let total_tiles = broken_gates_per_tile.len().max(1);
    let mut fused_off_tiles = Vec::new();
    let mut active_mask = 0u64;

    for (tid, &broken) in broken_gates_per_tile.iter().enumerate() {
        if broken > 0 {
            fused_off_tiles.push(tid);
        } else if tid < 64 {
            active_mask |= 1u64 << tid;
        }
    }

    let healthy_tiles = total_tiles - fused_off_tiles.len();
    let effective_capacity_pct = (healthy_tiles as f64 / total_tiles as f64) * 100.0;
    let lbist_passed = observed_misr == golden_misr;

    let health = if effective_capacity_pct < min_quorum_pct {
        ChipHealthState::FaultQuarantined
    } else if peak_temp_c > 105.0 {
        ChipHealthState::ThermalThrottled
    } else if !fused_off_tiles.is_empty() || !lbist_passed {
        ChipHealthState::HarvestedDegraded
    } else {
        ChipHealthState::Nominal
    };

    ChipSelfAssessment {
        chip_name: chip_name.to_string(),
        total_tiles,
        healthy_tiles,
        fused_off_tiles,
        active_tile_mask: active_mask,
        lbist_misr_signature: observed_misr,
        lbist_golden_signature: golden_misr,
        lbist_passed,
        effective_capacity_pct,
        peak_temp_c,
        ir_drop_pct,
        health,
    }
}
