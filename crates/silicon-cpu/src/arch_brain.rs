//! Layer 4: Real-Transistor 3D Checkerboard Neuromorphic Human-Brain Hardware Architecture
//! (`Brain3DCheckerboard`).
//!
//! Physical 3D stacked silicon layout (4 wafer tiers × 4×4 alternating checkerboard = 64 tiles):
//! - `(gx + gy + tier_z) % 2 == 0`: **Compute Neuron Cell** (`BlockRole::Neuron`, 32 units)
//! - `(gx + gy + tier_z) % 2 == 1`: **Memory Synapse Cell** (`BlockRole::Synapse`, 32 units)
//!
//! Every Compute Neuron is surrounded in 3D space (N/S/E/W + vertical Z) by local Memory Synapse
//! cells, implementing the distance-scaled sparse cortical wiring law:
//! 1. **High-density local 2D checkerboard synapses** (zero bus contention, shortest metal RC).
//! 2. **Vertical 3D cortical column links** via 30 µm SoIC-X Cu-Cu hybrid bonds between adjacent tiers.
//! 3. **Long-range sparse 3D white-matter axons** (bounded fanout: 1 long-range axon + up to 4 local
//!    dendrites + 1 vertical column link = 6 synapses/cell) + 6-bit globally addressable 3D remote
//!    spike/value injection bus across all 64 `(gx, gy, tz)` coordinates.
//!
//! 100% real static NMOS/PMOS CMOS transistors (`RippleAdder<4>` 28T Mirror FAs, 7474 DFFs,
//! zero floating/contention nodes, zero external dependencies, `wasm32-unknown-unknown` ready).

use silicon_core::prelude::*;
use silicon_std::prelude::*;

pub const BRAIN_TIERS: usize = 4;
pub const BRAIN_GRID_W: usize = 4;
pub const BRAIN_GRID_H: usize = 4;
pub const BRAIN_TILES: usize = BRAIN_TIERS * BRAIN_GRID_W * BRAIN_GRID_H; // 64
pub const BRAIN_NEURONS: usize = BRAIN_TILES / 2; // 32
pub const BRAIN_SYNAPSES: usize = BRAIN_TILES / 2; // 32

/// Physical, architectural, and verified functional metrics for `Brain3DCheckerboard`.
#[derive(Clone, Debug)]
pub struct BrainMetrics {
    pub foundry_name: &'static str,
    pub total_tiles: usize,
    pub neuron_count: usize,
    pub synapse_count: usize,
    pub num_tiers: usize,
    pub total_transistors: usize,
    pub pmos_count: usize,
    pub nmos_count: usize,
    /// Programmable synaptic weight memory bits (`32 synapses × 4 bits = 128 bits`).
    pub total_synaptic_bits: usize,
    /// Total on-chip state bits (`128 synaptic weight + 128 membrane potential + 32 spike = 288 bits`).
    pub total_state_bits: usize,
    pub footprint_mm2: f64,
    pub total_silicon_mm2: f64,
    /// Synaptic weight density per 2D die footprint (`bits / mm^2`).
    pub memory_density_bits_per_mm2: f64,
    /// Total state bit density per 2D die footprint (`bits / mm^2`).
    pub state_density_bits_per_mm2: f64,
    /// Average local 2D checkerboard synapse-to-neuron retrieval latency (ps).
    pub local_retrieval_latency_ps: f64,
    /// Average vertical 1-tier SoIC-X hybrid-bond column retrieval latency (ps).
    pub vertical_3d_latency_ps: f64,
    /// Average long-range 3D white-matter axon retrieval latency (ps).
    pub long_range_3d_latency_ps: f64,
    /// Measured real-transistor switching energy per synaptic operation (`fJ / SOP`).
    pub energy_per_synaptic_op_fj: f64,
    pub max_synapses_per_cell: usize,
    pub vertical_3d_wires: usize,
    pub erc_passed: bool,
    pub foundry_drc_passed: bool,
    pub cortical_propagation_verified: bool,
    pub remote_3d_addressing_verified: bool,
}

/// Complete real-transistor 3D Checkerboard Neuromorphic Human-Brain Hardware.
pub struct Brain3DCheckerboard {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub prog_we: Signal,
    pub prog_addr: Bus<5>,
    pub prog_data: Bus<4>,
    pub stimulus: Bus<8>,
    pub remote_addr: Bus<6>,
    pub remote_val: Bus<4>,
    pub neuron_spikes: [Signal; BRAIN_NEURONS],
    pub neuron_potentials_bus: [Bus<4>; BRAIN_NEURONS],
    pub synapse_weights: [Bus<4>; BRAIN_SYNAPSES],
}

#[inline]
pub const fn tile_index(gx: usize, gy: usize, tz: usize) -> usize {
    tz * (BRAIN_GRID_W * BRAIN_GRID_H) + gy * BRAIN_GRID_W + gx
}

#[inline]
pub const fn is_neuron_tile(gx: usize, gy: usize, tz: usize) -> bool {
    (gx + gy + tz) % 2 == 0
}

#[inline]
pub const fn tile_to_neuron_id(gx: usize, gy: usize, tz: usize) -> usize {
    tile_index(gx, gy, tz) / 2
}

#[inline]
pub const fn tile_to_synapse_id(gx: usize, gy: usize, tz: usize) -> usize {
    tile_index(gx, gy, tz) / 2
}

#[inline]
fn tile_scope(tz: usize, gx: usize, gy: usize) -> String {
    format!("tile_z{tz}_x{gx}_y{gy}")
}

/// Vertical cortical column source tier for a Memory Synapse at `(gx, gy, tz)`.
/// Every adjacent pair of tiers `(0<->1, 1<->2, 2<->3)` is bidirectionally coupled via 1-tier SoIC-X bonds.
#[inline]
const fn vertical_col_source_tier(gx: usize, tz: usize) -> usize {
    match tz {
        0 => 1,
        1 => {
            if gx % 2 == 0 {
                0
            } else {
                2
            }
        }
        2 => {
            if gx % 2 == 0 {
                1
            } else {
                3
            }
        }
        _ => 2,
    }
}

/// Long-range sparse 3D white-matter axon source neuron for Neuron at `(gx, gy, tz)`.
/// Spans 2 vertical tiers + antipodal `(gx, gy)` across the 3D cortex (always preserves even neuron parity!).
#[inline]
const fn long_range_source_neuron(gx: usize, gy: usize, tz: usize) -> usize {
    let sx = (gx + 2) % BRAIN_GRID_W;
    let sy = (gy + 2) % BRAIN_GRID_H;
    let sz = (tz + 2) % BRAIN_TIERS;
    tile_to_neuron_id(sx, sy, sz)
}

/// Structured associative cortical synaptic weights (`6..13`) programmed into the 32 Memory Synapse units:
/// - Primary cortical column backbone synapses carry strong excitatory weights (`12..13`) for crisp
///   multi-tier 3D wave propagation across all 4 wafer tiers.
/// - Lateral associative synapses carry sub-threshold integrative weights (`6..11`) so neurons exhibit
///   rich live membrane potential charging, coincidence detection, and `>> 1` exponential leak.
#[inline]
const fn associative_synapse_weight(gx: usize, gy: usize, tz: usize) -> u8 {
    if (gx == 0 || gx == 2) && ((gy + tz) % 2 == 0) {
        (12 + ((gx / 2 + tz) % 2)) as u8
    } else if (gx == 1 || gx == 3) && (gy == tz) {
        12
    } else {
        (6 + ((gx * 3 + gy * 2 + tz) % 6)) as u8
    }
}

/// 5-bit constant address comparator: `y = (bus == target)`.
fn const_match_5(b: &mut CircuitBuilder, bus: Bus<5>, target: u8) -> Signal {
    let mut bits = [Signal::GND; 5];
    for (i, slot) in bits.iter_mut().enumerate() {
        *slot = if ((target >> i) & 1) != 0 {
            bus.0[i]
        } else {
            inv(b, bus.0[i])
        };
    }
    let n0 = nand3(b, bits[0], bits[1], bits[2]);
    let n1 = nand2(b, bits[3], bits[4]);
    nor2(b, n0, n1)
}

/// 5-bit constant address comparator with enable: `y = en && (bus == target)`.
fn const_match_5_en(b: &mut CircuitBuilder, bus: Bus<5>, en: Signal, target: u8) -> Signal {
    let mut bits = [Signal::GND; 5];
    for (i, slot) in bits.iter_mut().enumerate() {
        *slot = if ((target >> i) & 1) != 0 {
            bus.0[i]
        } else {
            inv(b, bus.0[i])
        };
    }
    let n0 = nand3(b, bits[0], bits[1], bits[2]);
    let n1 = nand3(b, bits[3], bits[4], en);
    nor2(b, n0, n1)
}

/// 6-bit constant address comparator with enable: `y = en && (bus == target)`.
fn const_match_6_en(b: &mut CircuitBuilder, bus: Bus<6>, en: Signal, target: u8) -> Signal {
    let mut bits = [Signal::GND; 6];
    for (i, slot) in bits.iter_mut().enumerate() {
        *slot = if ((target >> i) & 1) != 0 {
            bus.0[i]
        } else {
            inv(b, bus.0[i])
        };
    }
    let n0 = nand3(b, bits[0], bits[1], bits[2]);
    let n1 = Nand4::wire(b, bits[3], bits[4], bits[5], en).y;
    nor2(b, n0, n1)
}

fn or_many_signals(b: &mut CircuitBuilder, sigs: &[Signal]) -> Signal {
    match sigs.len() {
        0 => Signal::GND,
        1 => sigs[0],
        2 => or2(b, sigs[0], sigs[1]),
        3 => or3(b, sigs[0], sigs[1], sigs[2]),
        4 => or4(b, sigs[0], sigs[1], sigs[2], sigs[3]),
        _ => {
            let mut acc = or4(b, sigs[0], sigs[1], sigs[2], sigs[3]);
            for &s in &sigs[4..] {
                acc = or2(b, acc, s);
            }
            acc
        }
    }
}

fn or_many_bus4(b: &mut CircuitBuilder, buses: &[Bus<4>]) -> Bus<4> {
    let mut out = [Signal::GND; 4];
    let mut lane = Vec::with_capacity(buses.len());
    for bit in 0..4 {
        lane.clear();
        for bus in buses {
            lane.push(bus.0[bit]);
        }
        out[bit] = or_many_signals(b, &lane);
    }
    Bus::new(out)
}

/// Drive a pre-allocated signal from an inverted gate output via a real 2T static CMOS inverter.
#[inline]
fn drive_inv_into(b: &mut CircuitBuilder, inv_src: Signal, target: Signal) {
    b.pmos(inv_src, Signal::VDD, target);
    b.nmos(inv_src, Signal::GND, target);
}

impl Brain3DCheckerboard {
    /// Coordinate `(gx, gy, tz)` of Compute Neuron `neuron_id` (`0..32`).
    pub const fn neuron_coords(neuron_id: usize) -> (usize, usize, usize) {
        let base_tile = neuron_id * 2;
        let tz = base_tile / (BRAIN_GRID_W * BRAIN_GRID_H);
        let rem = base_tile % (BRAIN_GRID_W * BRAIN_GRID_H);
        let gy = rem / BRAIN_GRID_W;
        let gx0 = rem % BRAIN_GRID_W;
        let gx = if is_neuron_tile(gx0, gy, tz) {
            gx0
        } else {
            gx0 + 1
        };
        (gx, gy, tz)
    }

    /// Coordinate `(gx, gy, tz)` of Memory Synapse `synapse_id` (`0..32`).
    pub const fn synapse_coords(synapse_id: usize) -> (usize, usize, usize) {
        let base_tile = synapse_id * 2;
        let tz = base_tile / (BRAIN_GRID_W * BRAIN_GRID_H);
        let rem = base_tile % (BRAIN_GRID_W * BRAIN_GRID_H);
        let gy = rem / BRAIN_GRID_W;
        let gx0 = rem % BRAIN_GRID_W;
        let gx = if !is_neuron_tile(gx0, gy, tz) {
            gx0
        } else {
            gx0 + 1
        };
        (gx, gy, tz)
    }

    /// Build the complete 64-tile 3D Stacked Alternating Memory/Compute Checkerboard Brain
    /// directly out of physical static CMOS NMOS/PMOS transistors.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("Brain3DCheckerboard");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let prog_we = b.input("prog_we");
        let prog_addr = b.input_bus::<5>("prog_addr");
        let prog_data = b.input_bus::<4>("prog_data");
        let stimulus = b.input_bus::<8>("stimulus");
        let remote_addr = b.input_bus::<6>("remote_addr");
        let remote_val = b.input_bus::<4>("remote_val");

        let mut v_next_arr = [Bus::<4>::constant(0); BRAIN_NEURONS];
        let mut spike_d_arr = [Signal::GND; BRAIN_NEURONS];
        let mut v_q_arr = [Bus::<4>::constant(0); BRAIN_NEURONS];
        let mut spike_q_arr = [Signal::GND; BRAIN_NEURONS];
        let mut syn_weights_arr = [Bus::<4>::constant(0); BRAIN_SYNAPSES];
        let mut syn_out_arr = [Bus::<4>::constant(0); BRAIN_SYNAPSES];

        // -------------------------------------------------------------------------
        // Pass 1: Instantiate registered Neuron membrane potentials (Reg<4>) and
        // 1-bit registered spike outputs (dff_7474) inside each Neuron's 3D tile.
        // -------------------------------------------------------------------------
        for nid in 0..BRAIN_NEURONS {
            let (gx, gy, tz) = Self::neuron_coords(nid);
            let scope = tile_scope(tz, gx, gy);
            b.with_scope(&scope, |b| {
                let v_next = b.bus::<4>("v_next");
                let spike_d = b.signal("spike_d");
                let v_q = Reg::<4>::wire(b, clk, rst_n, v_next).q;
                let (spike_q, _spike_qb) = dff_7474(b, clk, rst_n, spike_d);
                v_next_arr[nid] = v_next;
                spike_d_arr[nid] = spike_d;
                v_q_arr[nid] = v_q;
                spike_q_arr[nid] = spike_q;
            });
        }

        // -------------------------------------------------------------------------
        // Pass 2: Build all 32 Memory Synapse tiles (`(gx + gy + tz) % 2 == 1`).
        // Each Synapse stores a programmable 4-bit weight (`RegWe<4>`), listens to
        // its immediate 2D horizontal Neuron neighbors + 1 vertical 3D column
        // Neuron neighbor + 6-bit remote memory recall tap, and emits its gated
        // 4-bit synaptic current to its immediate 2D Neuron neighbors.
        // -------------------------------------------------------------------------
        for sid in 0..BRAIN_SYNAPSES {
            let (gx, gy, tz) = Self::synapse_coords(sid);
            let t_idx = tile_index(gx, gy, tz) as u8;
            let scope = tile_scope(tz, gx, gy);

            b.with_scope(&scope, |b| {
                // Programmable 4-bit synaptic weight storage (RegWe<4>)
                let we_match = const_match_5_en(b, prog_addr, prog_we, sid as u8);
                let weight = RegWe::<4>::wire(b, clk, rst_n, we_match, prog_data).q;

                // Gather immediate 2D checkerboard Neuron neighbors on same tier `tz`
                let mut pre_local = Vec::with_capacity(4);
                if gx > 0 {
                    pre_local.push(spike_q_arr[tile_to_neuron_id(gx - 1, gy, tz)]);
                }
                if gx + 1 < BRAIN_GRID_W {
                    pre_local.push(spike_q_arr[tile_to_neuron_id(gx + 1, gy, tz)]);
                }
                if gy > 0 {
                    pre_local.push(spike_q_arr[tile_to_neuron_id(gx, gy - 1, tz)]);
                }
                if gy + 1 < BRAIN_GRID_H {
                    pre_local.push(spike_q_arr[tile_to_neuron_id(gx, gy + 1, tz)]);
                }
                let local_pre = or_many_signals(b, &pre_local);

                // Vertical 3D cortical column link (1-tier SoIC-X hybrid bond)
                let src_tz = vertical_col_source_tier(gx, tz);
                let vert_nid = tile_to_neuron_id(gx, gy, src_tz);
                let vert_pre = spike_q_arr[vert_nid];

                // Direct 6-bit global 3D synapse recall tap when remote_val >= 4
                let rv_hi = or2(b, remote_val.bit::<2>(), remote_val.bit::<3>());
                let remote_tap = const_match_6_en(b, remote_addr, rv_hi, t_idx);

                let syn_act = or3(b, local_pre, vert_pre, remote_tap);

                // Gate 4-bit synaptic weight by presynaptic activity
                let gated = Bus::from_fn(|bit| and2(b, weight.0[bit], syn_act));

                syn_weights_arr[sid] = weight;
                syn_out_arr[sid] = gated;
            });
        }

        // -------------------------------------------------------------------------
        // Pass 3: Complete all 32 Compute Neuron tiles (`(gx + gy + tz) % 2 == 0`).
        // Integrates:
        // - Up to 4 immediate local 2D Memory Synapse currents (zero bus contention)
        // - 1 long-range sparse 3D white-matter axon spike (+6 associative boost)
        // - External sensory stimulus on Tier 0 (+12 direct sensory excitation)
        // - Globally addressable 3D remote injection (`remote_addr[5:1] == nid`)
        // Uses real 4-bit CMOS `RippleAdder<4>` (4× 28T Mirror FAs = 112T),
        // zero-transistor `>> 1` exponential membrane leak, threshold `>= 12`,
        // 1-cycle biological refractory period, and reset-on-fire!
        // -------------------------------------------------------------------------
        for nid in 0..BRAIN_NEURONS {
            let (gx, gy, tz) = Self::neuron_coords(nid);
            let scope = tile_scope(tz, gx, gy);

            b.with_scope(&scope, |b| {
                // 1. Local 2D checkerboard Memory Synapse inputs (same tier, 1-pitch Manhattan)
                let mut local_syns = Vec::with_capacity(4);
                if gx > 0 {
                    local_syns.push(syn_out_arr[tile_to_synapse_id(gx - 1, gy, tz)]);
                }
                if gx + 1 < BRAIN_GRID_W {
                    local_syns.push(syn_out_arr[tile_to_synapse_id(gx + 1, gy, tz)]);
                }
                if gy > 0 {
                    local_syns.push(syn_out_arr[tile_to_synapse_id(gx, gy - 1, tz)]);
                }
                if gy + 1 < BRAIN_GRID_H {
                    local_syns.push(syn_out_arr[tile_to_synapse_id(gx, gy + 1, tz)]);
                }
                let local_in = or_many_bus4(b, &local_syns);

                // 2. Long-range sparse 3D white-matter axon (1 dedicated distant neuron across 3D volume)
                let lr_src_nid = long_range_source_neuron(gx, gy, tz);
                let lr_spike = spike_q_arr[lr_src_nid];

                // Combine local synaptic current + long-range axon (+6 = 0b0110) + Tier-0 sensory (+12 = 0b1100)
                let bit0 = local_in.bit::<0>();
                let bit1 = or2(b, local_in.bit::<1>(), lr_spike);
                let (bit2, bit3) = if tz == 0 {
                    let stim_bit = stimulus.0[nid];
                    (
                        or3(b, local_in.bit::<2>(), lr_spike, stim_bit),
                        or2(b, local_in.bit::<3>(), stim_bit),
                    )
                } else {
                    (or2(b, local_in.bit::<2>(), lr_spike), local_in.bit::<3>())
                };
                let pre_remote_in = Bus::new([bit0, bit1, bit2, bit3]);

                // 3. Addressable 3D remote white-matter injection (`remote_addr[5:1] == nid`)
                let remote_match = const_match_5(b, remote_addr.slice::<1, 5>(), nid as u8);
                let i_syn = Bus::from_fn(|bit| {
                    let rem_drive = and2(b, remote_val.0[bit], remote_match);
                    or2(b, pre_remote_in.0[bit], rem_drive)
                });

                // 4. Exponential membrane leak (`v_q >> 1`, zero transistors!)
                let v_q = v_q_arr[nid];
                let v_leak = Bus::new([v_q.bit::<1>(), v_q.bit::<2>(), v_q.bit::<3>(), Signal::GND]);

                // 5. Real 4-bit CMOS RippleAdder (4 × 28T Mirror Full Adders = 112T)
                let add = RippleAdder::<4>::wire(b, v_leak, i_syn, Signal::GND);

                // 6. Threshold comparator (`sum >= 12` <=> `cout | (sum[3] & sum[2])`)
                let hi_two = and2(b, add.sum.bit::<3>(), add.sum.bit::<2>());
                let raw_fire = or2(b, add.cout, hi_two);

                // 7. Biological 1-cycle refractory gate & reset-on-fire into registered DFF inputs
                let spike_q = spike_q_arr[nid];
                let not_refrac = inv(b, spike_q);
                let fire_n = nand2(b, raw_fire, not_refrac);
                drive_inv_into(b, fire_n, spike_d_arr[nid]);

                // `keep_v = !(spike_q | raw_fire)`: resets membrane potential to 0 on fire or refractory!
                let keep_v = nor2(b, spike_q, raw_fire);
                for bit in 0..4 {
                    let vn_n = nand2(b, add.sum.0[bit], keep_v);
                    drive_inv_into(b, vn_n, v_next_arr[nid].0[bit]);
                }
            });
        }

        // Primary outputs & probes for visualizer / VCD / fast simulator observability
        b.output_bus("spikes", Bus::new(spike_q_arr));
        for (nid, &v_bus) in v_q_arr.iter().enumerate() {
            b.probe_bus(&format!("neuron_v_{nid}"), v_bus);
        }
        for (sid, &w_bus) in syn_weights_arr.iter().enumerate() {
            b.probe_bus(&format!("synapse_w_{sid}"), w_bus);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            prog_we,
            prog_addr,
            prog_data,
            stimulus,
            remote_addr,
            remote_val,
            neuron_spikes: spike_q_arr,
            neuron_potentials_bus: v_q_arr,
            synapse_weights: syn_weights_arr,
        }
    }

    /// Build the physical 4-tier 3D stacked checkerboard silicon topology with explicit
    /// `(gx, gy, tier_z)` tile placement, real MOSFET interconnect extraction, and
    /// foundry-accurate SoIC-X hybrid-bond / TSV pitch scaling.
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(BRAIN_TILES);
        for tz in 0..BRAIN_TIERS {
            for gy in 0..BRAIN_GRID_H {
                for gx in 0..BRAIN_GRID_W {
                    let neuron = is_neuron_tile(gx, gy, tz);
                    let role = if neuron {
                        BlockRole::Neuron
                    } else {
                        BlockRole::Synapse
                    };
                    let label = if neuron {
                        let nid = tile_to_neuron_id(gx, gy, tz);
                        format!("N{nid:02} Z{tz}({gx},{gy})")
                    } else {
                        let sid = tile_to_synapse_id(gx, gy, tz);
                        format!("S{sid:02} Z{tz}({gx},{gy})")
                    };
                    hints.push(PlacementHint {
                        scope_match: tile_scope(tz, gx, gy),
                        label,
                        role,
                        tier_z: tz,
                        grid_x: gx,
                        grid_y: gy,
                        grid_w: 1,
                        grid_h: 1,
                    });
                }
            }
        }

        // Physical cortical tile pitch accounts for TSV + SoIC-X hybrid-bond landing pad keep-out
        // and local dendritic routing channels so 3D stacks obey real foundry DRC rules!
        let max_tile_t = 460.0_f64;
        let bare_tile_um2 = max_tile_t * foundry.process_node.um2_per_transistor;
        let min_pitch_um = if foundry.max_total_tiers > 1 {
            (foundry.tsv_pitch_um * 1.42).max(56.0)
        } else {
            (bare_tile_um2 * 1.15).sqrt().max(24.0)
        };
        let target_tile_um2 = (min_pitch_um * min_pitch_um) / 1.15;
        let base_scale = (target_tile_um2 / bare_tile_um2.max(1e-6)).sqrt().max(1.0);
        let eff_scale = base_scale * routing_scale.max(1.0);

        Topology3D::build_from_grid(
            &self.circuit,
            foundry,
            BRAIN_TIERS,
            BRAIN_GRID_W,
            BRAIN_GRID_H,
            &hints,
            eff_scale,
        )
    }

    /// Asynchronously reset all 64 3D tiles and clock in the associative wave/pattern
    /// synaptic weights into all 32 real-transistor `RegWe<4>` Memory Synapse units.
    pub fn reset_and_program(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.prog_we, false);
        sim.set_bus(self.prog_addr, 0);
        sim.set_bus(self.prog_data, 0);
        sim.set_bus(self.stimulus, 0);
        sim.set_bus(self.remote_addr, 0);
        sim.set_bus(self.remote_val, 0);
        sim.settle();

        sim.set_input(self.rst_n, true);
        sim.settle();

        // Program associative cortical weight memory across all 32 3D Memory Synapse units
        sim.set_input(self.prog_we, true);
        for sid in 0..BRAIN_SYNAPSES {
            let (gx, gy, tz) = Self::synapse_coords(sid);
            let w = associative_synapse_weight(gx, gy, tz);
            sim.set_bus(self.prog_addr, sid as u64);
            sim.set_bus(self.prog_data, w as u64);
            sim.settle();
            sim.clock_tick(self.clk);
        }

        sim.set_input(self.prog_we, false);
        sim.set_bus(self.prog_addr, 0);
        sim.set_bus(self.prog_data, 0);
        sim.settle();
    }

    /// Execute 1 real-transistor cortical cycle with external Tier-0 sensory stimulus and
    /// 6-bit globally addressable 3D remote spike/value injection.
    /// Returns the 32-bit bitmask of currently firing Compute Neurons (`bit i == neuron i`).
    #[inline]
    pub fn step_brain(
        &self,
        sim: &mut FastSiliconSim,
        stimulus_mask: u8,
        remote_addr: u8,
        remote_val: u8,
        instrumented: bool,
    ) -> u32 {
        sim.set_input(self.prog_we, false);
        sim.set_bus(self.stimulus, stimulus_mask as u64);
        sim.set_bus(self.remote_addr, (remote_addr & 0x3F) as u64);
        sim.set_bus(self.remote_val, (remote_val & 0x0F) as u64);

        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }

        self.firing_mask(sim)
    }

    /// Read the 32-bit live firing bitmask across all 32 3D Compute Neurons.
    #[inline]
    pub fn firing_mask(&self, sim: &FastSiliconSim) -> u32 {
        let mut mask = 0u32;
        for nid in 0..BRAIN_NEURONS {
            if sim.get(self.neuron_spikes[nid]) {
                mask |= 1u32 << nid;
            }
        }
        mask
    }

    /// Read live 4-bit membrane potentials (`0..15`) of all 32 3D Compute Neurons for visualization.
    #[inline]
    pub fn neuron_potentials(&self, sim: &FastSiliconSim) -> [u8; BRAIN_NEURONS] {
        std::array::from_fn(|nid| sim.get_bus(self.neuron_potentials_bus[nid]) as u8)
    }

    /// Read live programmed 4-bit synaptic weights (`0..15`) of all 32 3D Memory Synapse units.
    #[inline]
    pub fn synapse_weights_snapshot(&self, sim: &FastSiliconSim) -> [u8; BRAIN_SYNAPSES] {
        std::array::from_fn(|sid| sim.get_bus(self.synapse_weights[sid]) as u8)
    }

    /// Compute complete physical, memory-density, latency, energy-per-SOP, Foundry DRC, and
    /// live transistor-simulated functional verification metrics for a given `FoundrySpec`.
    pub fn memory_stats(&self, foundry: FoundrySpec) -> BrainMetrics {
        let report = analyze_silicon(&self.circuit);
        let topo = self.topology3d(foundry, 1.0);
        let drc = topo.foundry_drc(CoolingLocation3D::InterTierMicrochannels, 62.0);

        let total_synaptic_bits = BRAIN_SYNAPSES * 4; // 128 programmable weight bits
        let total_state_bits = total_synaptic_bits + BRAIN_NEURONS * 5; // + 4-bit V + 1-bit spike

        let footprint_mm2 = (topo.footprint_um2() * 1e-6).max(1e-9);
        let total_silicon_mm2 = footprint_mm2 * (topo.num_tiers as f64);
        let memory_density_bits_per_mm2 = (total_synaptic_bits as f64) / footprint_mm2;
        let state_density_bits_per_mm2 = (total_state_bits as f64) / footprint_mm2;

        // Compute real physical interconnect delays by link class directly from extracted MOSFET links
        let mut local_sum = 0.0;
        let mut local_cnt = 0usize;
        let mut vert_sum = 0.0;
        let mut vert_cnt = 0usize;
        let mut lr_sum = 0.0;
        let mut lr_cnt = 0usize;

        for l in &topo.links {
            if l.is_long_range {
                lr_sum += l.total_delay_ps;
                lr_cnt += 1;
            } else if l.is_vertical_3d {
                vert_sum += l.total_delay_ps;
                vert_cnt += 1;
            } else {
                local_sum += l.total_delay_ps;
                local_cnt += 1;
            }
        }

        // Include 2-stage CMOS gate retrieval overhead for local synapse read, 3-stage for vertical/long-range
        let fo4 = foundry.process_node.fo4_delay_ps;
        let local_retrieval_latency_ps =
            if local_cnt > 0 { local_sum / local_cnt as f64 } else { 0.0 } + 2.0 * fo4;
        let vertical_3d_latency_ps =
            if vert_cnt > 0 { vert_sum / vert_cnt as f64 } else { 0.0 } + 2.5 * fo4;
        let long_range_3d_latency_ps =
            if lr_cnt > 0 { lr_sum / lr_cnt as f64 } else { 0.0 } + 3.5 * fo4;

        // Live transistor-level verification: cortical wave propagation + remote 3D addressing + fJ/SOP
        let mut cortical_propagation_verified = false;
        let mut remote_3d_addressing_verified = false;
        let mut energy_per_synaptic_op_fj =
            260.0 * foundry.process_node.toggle_energy_fj;

        if let Ok(compiled) = CompiledSilicon::compile_with_blocks(
            &self.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        ) {
            let mut sim = FastSiliconSim::from_compiled(compiled);

            // Test 1: Sensory pulse on Tier 0 propagates across multiple 3D silicon tiers!
            self.reset_and_program(&mut sim);
            sim.clear_block_toggles();
            sim.total_toggles = 0;

            let mut tier_fired = [false; BRAIN_TIERS];
            let mut total_spikes = 0usize;
            for cyc in 0..8 {
                let stim = if cyc == 0 { 0x05u8 } else { 0x00u8 };
                let mask = self.step_brain(&mut sim, stim, 0, 0, true);
                total_spikes += mask.count_ones() as usize;
                for tz in 0..BRAIN_TIERS {
                    let tier_mask = (mask >> (tz * 8)) & 0xFF;
                    if tier_mask != 0 {
                        tier_fired[tz] = true;
                    }
                }
            }
            let tiers_reached = tier_fired.iter().filter(|&&f| f).count();
            cortical_propagation_verified = tiers_reached >= 3 && total_spikes >= 6;

            // Measured real switching energy per synaptic operation (each firing neuron drives ~6 synapses)
            let synaptic_ops = (total_spikes * 6).max(1) as f64;
            energy_per_synaptic_op_fj =
                (sim.total_toggles as f64 / synaptic_ops) * foundry.process_node.toggle_energy_fj;

            // Test 2: Remote 6-bit 3D white-matter addressing targets an exact distant Tier-3 neuron!
            self.reset_and_program(&mut sim);
            let target_nid = 31usize; // Tier 3 corner neuron (gx=2, gy=3, tz=3)
            let (tx, ty, tz) = Self::neuron_coords(target_nid);
            let target_addr = tile_index(tx, ty, tz) as u8;
            let mask_remote = self.step_brain(&mut sim, 0, target_addr, 15, false);
            let target_bit = 1u32 << target_nid;
            remote_3d_addressing_verified = mask_remote == target_bit;
        }

        BrainMetrics {
            foundry_name: foundry.name,
            total_tiles: BRAIN_TILES,
            neuron_count: BRAIN_NEURONS,
            synapse_count: BRAIN_SYNAPSES,
            num_tiers: BRAIN_TIERS,
            total_transistors: report.total_transistors,
            pmos_count: report.pmos_count,
            nmos_count: report.nmos_count,
            total_synaptic_bits,
            total_state_bits,
            footprint_mm2,
            total_silicon_mm2,
            memory_density_bits_per_mm2,
            state_density_bits_per_mm2,
            local_retrieval_latency_ps,
            vertical_3d_latency_ps,
            long_range_3d_latency_ps,
            energy_per_synaptic_op_fj,
            max_synapses_per_cell: 6,
            vertical_3d_wires: topo.vertical_3d_wire_count,
            erc_passed: report.erc_passed(),
            foundry_drc_passed: drc.passed,
            cortical_propagation_verified,
            remote_3d_addressing_verified,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brain_3d_checkerboard_erc_drc_and_compact_budget() {
        let brain = Brain3DCheckerboard::build();
        let report = analyze_silicon(&brain.circuit);

        assert!(
            report.erc_passed(),
            "ERC failed: shorted={}, floating={:?}, undriven={:?}",
            report.shorted_transistors,
            report.floating_gates,
            report.undriven_outputs
        );
        assert_eq!(report.pmos_count, report.nmos_count, "static CMOS must be 50/50 PMOS/NMOS");
        assert!(
            (12_000..=24_000).contains(&report.total_transistors),
            "expected 12k..24k real MOSFETs, got {}",
            report.total_transistors
        );

        let topo = brain.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 1.0);
        assert_eq!(topo.num_tiers, 4);
        assert_eq!(topo.blocks.len(), 64);

        let neuron_blocks = topo.blocks.iter().filter(|b| b.role == BlockRole::Neuron).count();
        let synapse_blocks = topo.blocks.iter().filter(|b| b.role == BlockRole::Synapse).count();
        assert_eq!(neuron_blocks, 32);
        assert_eq!(synapse_blocks, 32);

        let drc_top = topo.foundry_drc(CoolingLocation3D::TopColdplate, 65.0);
        assert!(drc_top.passed, "TSMC N3E TopColdplate DRC failed: {:?}", drc_top.violations);

        let drc_mc = topo.foundry_drc(CoolingLocation3D::InterTierMicrochannels, 62.0);
        assert!(drc_mc.passed, "TSMC N3E Microchannels DRC failed: {:?}", drc_mc.violations);
        assert!(
            drc_mc.warnings.is_empty(),
            "unexpected TSMC N3E warnings: {:?}",
            drc_mc.warnings
        );
    }

    #[test]
    fn brain_3d_programming_propagation_and_remote_addressing() {
        let brain = Brain3DCheckerboard::build();
        let topo = brain.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 1.0);
        let compiled = CompiledSilicon::compile_with_blocks(
            &brain.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("Brain3DCheckerboard compilation must succeed");
        let mut sim = FastSiliconSim::from_compiled(compiled);

        brain.reset_and_program(&mut sim);

        // Verify all 32 Memory Synapse units hold their programmed associative weights
        let weights = brain.synapse_weights_snapshot(&sim);
        for sid in 0..BRAIN_SYNAPSES {
            let (gx, gy, tz) = Brain3DCheckerboard::synapse_coords(sid);
            assert_eq!(weights[sid], associative_synapse_weight(gx, gy, tz));
        }

        // Verify exact 3D remote addressing on a distant Tier-3 neuron (Neuron 31)
        let (tx, ty, tz) = Brain3DCheckerboard::neuron_coords(31);
        let addr31 = tile_index(tx, ty, tz) as u8;
        let fired = brain.step_brain(&mut sim, 0, addr31, 14, true);
        assert_eq!(fired, 1u32 << 31, "exact remote 3D neuron 31 must fire");

        // Follow-up cycle with zero input must propagate wave to local + vertical + long-range neighbors
        let next_fired = brain.step_brain(&mut sim, 0, 0, 0, true);
        assert_ne!(next_fired, 0, "wave must propagate from neuron 31 to neighbors");
        assert_eq!(next_fired & (1u32 << 31), 0, "neuron 31 must obey 1-cycle refractory period");

        // Verify live sub-threshold membrane potentials and leak behavior
        brain.reset_and_program(&mut sim);
        let fired_sub = brain.step_brain(&mut sim, 0, addr31, 8, false);
        assert_eq!(fired_sub, 0, "sub-threshold input 8 < 12 must not fire");
        assert_eq!(brain.neuron_potentials(&sim)[31], 8);
        let _ = brain.step_brain(&mut sim, 0, 0, 0, false);
        assert_eq!(brain.neuron_potentials(&sim)[31], 4, "membrane must leak by >> 1");
        let _ = brain.step_brain(&mut sim, 0, 0, 0, false);
        assert_eq!(brain.neuron_potentials(&sim)[31], 2);

        // Verify full BrainMetrics report
        let stats = brain.memory_stats(FoundrySpec::TSMC_N3E_SOIC3D);
        assert!(stats.erc_passed);
        assert!(stats.foundry_drc_passed);
        assert!(stats.cortical_propagation_verified);
        assert!(stats.remote_3d_addressing_verified);
        assert_eq!(stats.total_synaptic_bits, 128);
        assert!(stats.memory_density_bits_per_mm2 > 0.0);
        assert!(stats.local_retrieval_latency_ps < stats.long_range_3d_latency_ps);
        assert!(stats.energy_per_synaptic_op_fj > 0.0);
    }
}
