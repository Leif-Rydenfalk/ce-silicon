//! Real Transistor-Level 3D Wave-Pipeline & Surround-Compute Silicon Architectures.
//!
//! Built 100% from static CMOS NMOS/PMOS standard cells (`silicon-core` + `silicon-std`)
//! with zero external dependencies, 0 ERC errors, and full `wasm32-unknown-unknown` support:
//!
//! 1. [`WavePipeChip`]: One-way cycling `mem_0 -> comp_0 -> mem_1 -> comp_1 -> mem_2 -> comp_2`
//!    lightspeed wave-pipeline folded across 3 stacked 3D silicon tiers via vertical SoIC-X bonds.
//!    Zero backwards return buses and zero global broadcast!
//! 2. [`CenterMemChip`]: Memory-in-middle surround-compute architecture placing a central 16x8
//!    static CMOS SRAM (`center_mem`) dead-center `(1,1)` on a 3x3 grid surrounded directly on
//!    N/S/W/E by 4 independent 8-bit CMOS compute units (`comp_n`, `comp_s`, `comp_w`, `comp_e`).

use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::fmt::Write as _;

/// Zero-transistor physical wire rotation left by `R` bits on an 8-bit bus.
#[inline]
fn rotl8<const R: usize>(bus: Bus<8>) -> Bus<8> {
    Bus::from_fn(|i| bus.0[(i + 8 - (R % 8)) % 8])
}

/// Drive a pre-allocated target bus from `src` using a static CMOS 2-inverter buffer (4T/bit).
#[inline]
fn drive_bus_cmos<const W: usize>(b: &mut CircuitBuilder, src: Bus<W>, dst: Bus<W>) {
    for i in 0..W {
        let mid_n = inv(b, src.0[i]);
        b.pmos(mid_n, Signal::VDD, dst.0[i]);
        b.nmos(mid_n, Signal::GND, dst.0[i]);
    }
}

/// Build a real 2-bank ping-pong local CMOS scratchpad stage (`2x RegWe<8>` + 1-bit bank toggle +
/// dual 2:1 CMOS read muxes).
///
/// On every rising clock edge `t`:
/// - The alternating active bank captures `data_in` (`cur` immediately reflects the newly latched byte).
/// - The opposite bank preserves the previous cycle's byte (`prev`), giving the downstream local
///   compute stage both `x[t]` and `x[t-1]` over short intra-tier wires with zero backwards buses.
fn build_wave_mem_stage(
    b: &mut CircuitBuilder,
    clk: Signal,
    rst_n: Signal,
    data_in: Bus<8>,
) -> (Bus<8>, Bus<8>) {
    // 1-bit bank selector toggle flip-flop: bank_sel_next = !bank_sel
    let bank_sel_next = b.signal("bank_sel_next");
    let bank_sel = Reg::<1>::wire(b, clk, rst_n, Bus::new([bank_sel_next]))
        .q
        .bit::<0>();
    // 2T static CMOS inverter driving bank_sel_next = !bank_sel
    b.pmos(bank_sel, Signal::VDD, bank_sel_next);
    b.nmos(bank_sel, Signal::GND, bank_sel_next);

    // Alternating write enables: cycle 0 writes bank0 (we0=1), cycle 1 writes bank1 (we1=1), ...
    let we0 = bank_sel_next;
    let we1 = bank_sel;
    let bank0 = b.with_scope("bank0", |b| RegWe::<8>::wire(b, clk, rst_n, we0, data_in).q);
    let bank1 = b.with_scope("bank1", |b| RegWe::<8>::wire(b, clk, rst_n, we1, data_in).q);

    // After rising edge when bank_sel flips 0->1, bank0 holds the newly captured byte (`cur`)
    // and bank1 holds the previous byte (`prev`); when bank_sel flips 1->0, roles swap.
    let cur = b.with_scope("read_cur", |b| mux2_bus(b, bank_sel, bank1, bank0));
    let prev = b.with_scope("read_prev", |b| mux2_bus(b, bank_sel, bank0, bank1));
    (cur, prev)
}

/// Bit-exact mathematical reference for `WavePipeChip` stage `comp_0` (Tier 0).
#[inline]
pub fn wave_comp0_ref(cur: u8, prev: u8) -> u8 {
    let sum_pair = cur.wrapping_add(prev);
    let rot_bias = cur.rotate_left(1).wrapping_add(0x3D);
    sum_pair ^ rot_bias
}

/// Bit-exact mathematical reference for `WavePipeChip` stage `comp_1` (Tier 1).
#[inline]
pub fn wave_comp1_ref(cur: u8, prev: u8) -> u8 {
    let diff = cur.wrapping_sub(prev);
    let shifted = cur >> (prev & 0x03);
    (diff ^ shifted) ^ 0xA5
}

/// Bit-exact mathematical reference for `WavePipeChip` stage `comp_2` (Tier 2).
#[inline]
pub fn wave_comp2_ref(cur: u8, prev: u8) -> u8 {
    let sum_bias = cur.wrapping_add(0x1F);
    let sub_prev = cur.rotate_left(2).wrapping_sub(prev);
    let xor_ab = sum_bias ^ sub_prev;
    let sel = ((cur >> 7) ^ (prev & 1)) & 1;
    if sel != 0 {
        sum_bias
    } else {
        xor_ab
    }
}

/// One-Way Cycling `Mem -> Compute -> Mem -> Compute -> Mem -> Compute` Lightspeed Wave-Pipeline
/// folded across 3 stacked 3D silicon tiers (2 alternating stages per tier = 6 stages total).
///
/// Physical 3D folded-snake floorplan (`cols=4, rows=2, num_tiers=3`):
/// - Tier 0: `mem_0 (0,0,2x2)` --horizontal--> `comp_0 (2,0,2x2)`
/// - Vertical SoIC-X 3D hybrid bond (`dx=0, dy=0`): `comp_0 (Tier 0)` --up--> `mem_1 (Tier 1)`
/// - Tier 1: `mem_1 (2,0,2x2)` --horizontal--> `comp_1 (0,0,2x2)`
/// - Vertical SoIC-X 3D hybrid bond (`dx=0, dy=0`): `comp_1 (Tier 1)` --up--> `mem_2 (Tier 2)`
/// - Tier 2: `mem_2 (0,0,2x2)` --horizontal--> `comp_2 (2,0,2x2)` -> `wave_out`
///
/// Signals flow strictly one way with zero backwards return buses and zero global broadcast.
pub struct WavePipeChip {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub wave_in: Bus<8>,
    pub wave_out: Bus<8>,
    /// Live 8-bit outputs of all 6 alternating stages:
    /// `[mem_0, comp_0, mem_1, comp_1, mem_2, comp_2]`.
    pub stages: [Bus<8>; 6],
    /// Local 2-bank scratchpad previous-cycle history outputs `[mem_0_prev, mem_1_prev, mem_2_prev]`.
    pub mem_prev: [Bus<8>; 3],
}

impl WavePipeChip {
    /// Construct the complete 3-tier transistor-level `WavePipeChip` netlist.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("WavePipeChip");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let wave_in = b.input_bus::<8>("wave_in");

        // --- Tier 0: mem_0 -> comp_0 ---
        let (m0_cur, m0_prev) =
            b.with_scope("mem_0", |b| build_wave_mem_stage(b, clk, rst_n, wave_in));

        let c0_out = b.with_scope("comp_0", |b| {
            let sum_pair = RippleAdder::<8>::wire(b, m0_cur, m0_prev, Signal::GND).sum;
            let rot_bias = AddSub::<8>::wire(
                b,
                rotl8::<1>(m0_cur),
                bus_const!(8, 0x3D),
                Signal::GND,
            )
            .result;
            sum_pair.zip_with(rot_bias, |x, y| xor2(b, x, y))
        });

        // --- Tier 1 (SoIC-X vertical 3D hop from comp_0): mem_1 -> comp_1 ---
        let (m1_cur, m1_prev) =
            b.with_scope("mem_1", |b| build_wave_mem_stage(b, clk, rst_n, c0_out));

        let c1_out = b.with_scope("comp_1", |b| {
            let diff = AddSub::<8>::wire(b, m1_cur, m1_prev, Signal::VDD).result;
            let shamt = Bus::new([m1_prev.bit::<0>(), m1_prev.bit::<1>(), Signal::GND]);
            let shifted = barrel_shift_8(b, m1_cur, shamt, true);
            let mixed = diff.zip_with(shifted, |x, y| xor2(b, x, y));
            mixed.zip_with(bus_const!(8, 0xA5), |x, y| xor2(b, x, y))
        });

        // --- Tier 2 (SoIC-X vertical 3D hop from comp_1): mem_2 -> comp_2 ---
        let (m2_cur, m2_prev) =
            b.with_scope("mem_2", |b| build_wave_mem_stage(b, clk, rst_n, c1_out));

        let c2_out = b.with_scope("comp_2", |b| {
            let sum_bias = RippleAdder::<8>::wire(b, m2_cur, bus_const!(8, 0x1F), Signal::GND).sum;
            let sub_prev = AddSub::<8>::wire(b, rotl8::<2>(m2_cur), m2_prev, Signal::VDD).result;
            let xor_ab = sum_bias.zip_with(sub_prev, |x, y| xor2(b, x, y));
            let sel = xor2(b, m2_cur.bit::<7>(), m2_prev.bit::<0>());
            mux2_bus(b, sel, xor_ab, sum_bias)
        });

        b.output_bus("wave_out", c2_out);
        b.probe_bus("stage_mem_0", m0_cur);
        b.probe_bus("stage_comp_0", c0_out);
        b.probe_bus("stage_mem_1", m1_cur);
        b.probe_bus("stage_comp_1", c1_out);
        b.probe_bus("stage_mem_2", m2_cur);
        b.probe_bus("stage_comp_2", c2_out);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            wave_in,
            wave_out: c2_out,
            stages: [m0_cur, c0_out, m1_cur, c1_out, m2_cur, c2_out],
            mem_prev: [m0_prev, m1_prev, m2_prev],
        }
    }

    /// Build the physical 3-tier folded-snake 3D topology for `WavePipeChip`.
    ///
    /// `comp_0` on Tier 0 sits directly underneath `mem_1` on Tier 1 (`dx=0, dy=0`),
    /// and `comp_1` on Tier 1 sits directly underneath `mem_2` on Tier 2 (`dx=0, dy=0`),
    /// minimizing XY routing length via pure vertical SoIC-X 3D hybrid bonds.
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = [
            PlacementHint {
                scope_match: "mem_0".to_string(),
                label: "Tier0 Mem-0 (2x8B)".to_string(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "comp_0".to_string(),
                label: "Tier0 Comp-0 (Add+Rot)".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "mem_1".to_string(),
                label: "Tier1 Mem-1 (2x8B)".to_string(),
                role: BlockRole::Memory,
                tier_z: 1,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "comp_1".to_string(),
                label: "Tier1 Comp-1 (Sub+Shf)".to_string(),
                role: BlockRole::Compute,
                tier_z: 1,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "mem_2".to_string(),
                label: "Tier2 Mem-2 (2x8B)".to_string(),
                role: BlockRole::Memory,
                tier_z: 2,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "comp_2".to_string(),
                label: "Tier2 Comp-2 (Fold+Mux)".to_string(),
                role: BlockRole::Compute,
                tier_z: 2,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
        ];

        Topology3D::build_from_grid(&self.circuit, foundry, 3, 4, 2, &hints, routing_scale)
    }

    /// Asynchronously reset all 3 tiers of CMOS flip-flops and settle combinational stages.
    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_bus(self.wave_in, 0);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    /// Advance the 1-way 3-tier wave pipeline by one clock cycle, injecting `input_byte`
    /// into `mem_0` and returning the live final `wave_out` byte emerging from `comp_2`.
    #[inline]
    pub fn step_wave(&self, sim: &mut FastSiliconSim, input_byte: u8, instrumented: bool) -> u8 {
        sim.set_bus(self.wave_in, input_byte as u64);
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        sim.get_bus(self.wave_out) as u8
    }

    /// Read live 8-bit values at all 6 alternating stages `[mem_0, comp_0, mem_1, comp_1, mem_2, comp_2]`.
    #[inline]
    pub fn stage_values(&self, sim: &FastSiliconSim) -> [u8; 6] {
        std::array::from_fn(|i| sim.get_bus(self.stages[i]) as u8)
    }

    /// End-to-end transistor-level verification:
    /// 1. Runs static ERC & timing analysis (`analyze_silicon`) and verifies 0 ERC errors.
    /// 2. Builds 3D folded-snake topology on TSMC N3E + SoIC-X and verifies strictly 1-way links.
    /// 3. Compiles raw MOSFETs via `CompiledSilicon::compile_with_blocks`.
    /// 4. Streams a diverse 32-byte wave sequence through `FastSiliconSim` and verifies every
    ///    single cycle's 6 stage values + 3-cycle pipeline latency + final `wave_out` bit-for-bit
    ///    against the mathematical reference.
    ///
    /// Returns `Ok((total_transistors, fmax_mhz))`.
    pub fn verify_wave_exact(&self) -> Result<(usize, f64), String> {
        let report = analyze_silicon(&self.circuit);
        if !report.erc_passed() {
            return Err(format!(
                "WavePipeChip ERC failed: {} shorted, {} floating gates, {} undriven outputs",
                report.shorted_transistors,
                report.floating_gates.len(),
                report.undriven_outputs.len()
            ));
        }

        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let topo = self.topology3d(foundry, 2.0);

        // Verify strictly one-way pipeline flow: every physical link must advance forward by exactly +1 stage.
        for link in &topo.links {
            if link.dst_block != link.src_block + 1 {
                return Err(format!(
                    "WavePipeChip non-one-way link detected: block {} -> block {} ({} wires)",
                    link.src_block, link.dst_block, link.wire_count
                ));
            }
        }
        if topo.links.len() != 5 {
            return Err(format!(
                "WavePipeChip expected 5 one-way stage links, found {}",
                topo.links.len()
            ));
        }

        let compiled = CompiledSilicon::compile_with_blocks(
            &self.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )?;
        let mut sim = FastSiliconSim::from_compiled(compiled);
        self.reset_fast(&mut sim);

        // Reference state for all 3 2-bank local memory tiers: (cur, prev)
        let mut m0 = (0u8, 0u8);
        let mut m1 = (0u8, 0u8);
        let mut m2 = (0u8, 0u8);

        let initial_expected = [
            m0.0,
            wave_comp0_ref(m0.0, m0.1),
            m1.0,
            wave_comp1_ref(m1.0, m1.1),
            m2.0,
            wave_comp2_ref(m2.0, m2.1),
        ];
        let initial_got = self.stage_values(&sim);
        if initial_got != initial_expected {
            return Err(format!(
                "WavePipeChip reset mismatch: got {:?}, expected {:?}",
                initial_got, initial_expected
            ));
        }

        // Test stream: impulse latency check followed by rich edge/pattern bytes
        let stream: [u8; 32] = [
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xAA, 0x55, 0x12, 0x34, 0x56, 0x78,
            0x9A, 0xBC, 0xDE, 0xF0, 0x0F, 0x80, 0x7F, 0xC3, 0x3C, 0x99, 0x66, 0x42, 0xE7, 0x19,
            0xB4, 0x08, 0xD1, 0x2B,
        ];

        for (cyc, &inp) in stream.iter().enumerate() {
            let c0_old = wave_comp0_ref(m0.0, m0.1);
            let c1_old = wave_comp1_ref(m1.0, m1.1);

            // Simultaneous rising-edge capture across all 3 stacked tiers
            m2 = (c1_old, m2.0);
            m1 = (c0_old, m1.0);
            m0 = (inp, m0.0);

            let exp_c0 = wave_comp0_ref(m0.0, m0.1);
            let exp_c1 = wave_comp1_ref(m1.0, m1.1);
            let exp_c2 = wave_comp2_ref(m2.0, m2.1);
            let exp_stages = [m0.0, exp_c0, m1.0, exp_c1, m2.0, exp_c2];

            let out = self.step_wave(&mut sim, inp, cyc % 2 == 0);
            let got_stages = self.stage_values(&sim);

            if out != exp_c2 || got_stages != exp_stages {
                return Err(format!(
                    "WavePipeChip mismatch at cycle {cyc} (in=0x{inp:02X}): out=0x{out:02X} (exp 0x{exp_c2:02X}), stages={got_stages:?} (exp {exp_stages:?})"
                ));
            }
        }

        let fmax_mhz =
            report.estimated_fmax_mhz(foundry.process_node, topo.critical_wire_delay_ps());
        Ok((report.total_transistors, fmax_mhz))
    }
}

/// Memory-in-Middle Surround-Compute Architecture:
///
/// Places a central real-transistor 16x8-bit static CMOS SRAM (`StaticRam16x8` + 4:1 writeback mux)
/// dead-center `(gx=1, gy=1)` on a single-tier 3x3 planar grid, surrounded directly on N `(1,0)`,
/// S `(1,2)`, W `(0,1)`, and E `(2,1)` by 4 independent 8-bit CMOS compute units (`comp_n`,
/// `comp_s`, `comp_w`, `comp_e`) built from real `RippleAdder<8>`, `AddSub<8>`, XOR mixers, and
/// `Reg<8>` accumulators.
pub struct CenterMemChip {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub mem_we: Signal,
    pub mem_addr: Bus<4>,
    pub ext_wdata: Bus<8>,
    pub use_ext_wdata: Signal,
    pub wb_sel: Bus<2>,
    pub mem_rdata: Bus<8>,
    pub mem_words: [Bus<8>; 16],
    pub acc_n: Bus<8>,
    pub acc_s: Bus<8>,
    pub acc_w: Bus<8>,
    pub acc_e: Bus<8>,
}

impl CenterMemChip {
    /// Construct the complete transistor-level `CenterMemChip` netlist.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("CenterMemChip");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let mem_we = b.input("mem_we");
        let mem_addr = b.input_bus::<4>("mem_addr");
        let ext_wdata = b.input_bus::<8>("ext_wdata");
        let use_ext_wdata = b.input("use_ext_wdata");
        let wb_sel = b.input_bus::<2>("wb_sel");

        // Pre-allocate writeback bus inside `center_mem` scope so all net scopes map accurately.
        let wb_data = b.with_scope("center_mem", |b| b.bus::<8>("wb_data"));

        // --- Center (1,1): 16x8 Static CMOS SRAM + Writeback Input Mux ---
        let ram = b.with_scope("center_mem", |b| {
            let ram_wdata = mux2_bus(b, use_ext_wdata, wb_data, ext_wdata);
            StaticRam16x8::wire(b, clk, rst_n, mem_we, mem_addr, ram_wdata)
        });

        // --- North (1,0): RippleAdder<8> + XOR + Reg<8> accumulator ---
        let acc_n = b.with_scope("comp_n", |b| {
            let acc_next = b.bus::<8>("acc_next");
            let acc_q = Reg::<8>::wire(b, clk, rst_n, acc_next).q;
            let sum = RippleAdder::<8>::wire(b, acc_q, ram.rdata, Signal::GND).sum;
            let mixed = sum.zip_with(bus_const!(8, 0x11), |x, y| xor2(b, x, y));
            drive_bus_cmos(b, mixed, acc_next);
            acc_q
        });

        // --- South (1,2): AddSub<8> (sub) + Rot-XOR + Reg<8> accumulator ---
        let acc_s = b.with_scope("comp_s", |b| {
            let acc_next = b.bus::<8>("acc_next");
            let acc_q = Reg::<8>::wire(b, clk, rst_n, acc_next).q;
            let diff = AddSub::<8>::wire(b, acc_q, ram.rdata, Signal::VDD).result;
            let mixed = diff.zip_with(rotl8::<1>(ram.rdata), |x, y| xor2(b, x, y));
            drive_bus_cmos(b, mixed, acc_next);
            acc_q
        });

        // --- West (0,1): Rotate-Add (`RippleAdder<8>`) + XOR + Reg<8> accumulator ---
        let acc_w = b.with_scope("comp_w", |b| {
            let acc_next = b.bus::<8>("acc_next");
            let acc_q = Reg::<8>::wire(b, clk, rst_n, acc_next).q;
            let sum = RippleAdder::<8>::wire(b, rotl8::<2>(acc_q), ram.rdata, Signal::GND).sum;
            let mixed = sum.zip_with(acc_q, |x, y| xor2(b, x, y));
            drive_bus_cmos(b, mixed, acc_next);
            acc_q
        });

        // --- East (2,1): AddSub<8> (add) + Rot3-XOR + Reg<8> accumulator ---
        let acc_e = b.with_scope("comp_e", |b| {
            let acc_next = b.bus::<8>("acc_next");
            let acc_q = Reg::<8>::wire(b, clk, rst_n, acc_next).q;
            let add = AddSub::<8>::wire(b, acc_q, ram.rdata, Signal::GND).result;
            let mixed = add.zip_with(rotl8::<3>(ram.rdata), |x, y| xor2(b, x, y));
            drive_bus_cmos(b, mixed, acc_next);
            acc_q
        });

        // Close N/S/W/E writeback bus back into `center_mem`
        b.with_scope("center_mem", |b| {
            let wb_mux = mux4_bus(b, wb_sel, [acc_n, acc_s, acc_w, acc_e]);
            drive_bus_cmos(b, wb_mux, wb_data);
        });

        b.output_bus("mem_rdata", ram.rdata);
        b.output_bus("acc_n", acc_n);
        b.output_bus("acc_s", acc_s);
        b.output_bus("acc_w", acc_w);
        b.output_bus("acc_e", acc_e);
        for (i, &w) in ram.words.iter().enumerate() {
            b.probe_bus(&format!("center_ram_{i}"), w);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            mem_we,
            mem_addr,
            ext_wdata,
            use_ext_wdata,
            wb_sel,
            mem_rdata: ram.rdata,
            mem_words: ram.words,
            acc_n,
            acc_s,
            acc_w,
            acc_e,
        }
    }

    /// Build the 3x3 single-tier surround-compute topology with `center_mem` at `(1,1)` and
    /// `comp_n/s/w/e` directly adjacent on N `(1,0)`, S `(1,2)`, W `(0,1)`, E `(2,1)`.
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = [
            PlacementHint {
                scope_match: "center_mem".to_string(),
                label: "Center SRAM (16x8B)".to_string(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 1,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "comp_n".to_string(),
                label: "North Compute (Add+Xor)".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 1,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "comp_s".to_string(),
                label: "South Compute (Sub+Rot)".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 1,
                grid_y: 2,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "comp_w".to_string(),
                label: "West Compute (Rot+Add)".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 0,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "comp_e".to_string(),
                label: "East Compute (Add+Rot3)".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
        ];

        Topology3D::build_from_grid(&self.circuit, foundry, 1, 3, 3, &hints, routing_scale)
    }

    /// Asynchronously reset `center_mem` and all 4 surrounding compute accumulators.
    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.mem_we, false);
        sim.set_bus(self.mem_addr, 0);
        sim.set_bus(self.ext_wdata, 0);
        sim.set_input(self.use_ext_wdata, true);
        sim.set_bus(self.wb_sel, 0);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    /// Advance `CenterMemChip` by one clock cycle and return live `[N, S, W, E]` accumulator bytes.
    #[inline]
    pub fn step_fast(
        &self,
        sim: &mut FastSiliconSim,
        mem_addr: u8,
        mem_we: bool,
        use_ext_wdata: bool,
        ext_wdata: u8,
        wb_sel: u8,
        instrumented: bool,
    ) -> [u8; 4] {
        sim.set_bus(self.mem_addr, (mem_addr & 0x0F) as u64);
        sim.set_input(self.mem_we, mem_we);
        sim.set_input(self.use_ext_wdata, use_ext_wdata);
        sim.set_bus(self.ext_wdata, ext_wdata as u64);
        sim.set_bus(self.wb_sel, (wb_sel & 0x03) as u64);
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        self.acc_values(sim)
    }

    /// Live 8-bit accumulator values `[comp_n, comp_s, comp_w, comp_e]`.
    #[inline]
    pub fn acc_values(&self, sim: &FastSiliconSim) -> [u8; 4] {
        [
            sim.get_bus(self.acc_n) as u8,
            sim.get_bus(self.acc_s) as u8,
            sim.get_bus(self.acc_w) as u8,
            sim.get_bus(self.acc_e) as u8,
        ]
    }

    /// Compare `CenterMemChip` (planar memory-in-middle surround-compute) against `WavePipeChip`
    /// (3-tier 3D one-way wave-pipeline) on `foundry` at standard routing scale (`2.0`),
    /// reporting average wirelength (um), max lightspeed delay (ps), max RC delay (ps), and Fmax (MHz).
    pub fn compare_vs_wave(&self, wave: &WavePipeChip, foundry: FoundrySpec) -> String {
        self.compare_vs_wave_at_scale(wave, foundry, 2.0)
    }

    /// Parameterized comparison at an arbitrary `routing_scale` (1.0 = tight core, 2.0+ = macro pitch).
    pub fn compare_vs_wave_at_scale(
        &self,
        wave: &WavePipeChip,
        foundry: FoundrySpec,
        routing_scale: f64,
    ) -> String {
        let center_rep = analyze_silicon(&self.circuit);
        let wave_rep = analyze_silicon(&wave.circuit);

        let center_topo = self.topology3d(foundry, routing_scale);
        let wave_topo = wave.topology3d(foundry, routing_scale);

        let center_fmax =
            center_rep.estimated_fmax_mhz(foundry.process_node, center_topo.critical_wire_delay_ps());
        let wave_fmax =
            wave_rep.estimated_fmax_mhz(foundry.process_node, wave_topo.critical_wire_delay_ps());
        let fmax_ratio = wave_fmax / center_fmax.max(1e-6);

        let mut out = String::with_capacity(640);
        let _ = writeln!(
            out,
            "=== Silicon Architecture Comparison ({}, scale={:.1}x) ===",
            foundry.name,
            routing_scale.max(1.0)
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>16} | {:>16}",
            "Metric", "WavePipeChip 3D", "CenterMemChip 2D"
        );
        let _ = writeln!(
            out,
            "{:-<24}-+-{:-<16}-+-{:-<16}",
            "", "", ""
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>16} | {:>16}",
            "Transistors (MOSFETs)",
            wave_rep.total_transistors,
            center_rep.total_transistors
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>16} | {:>16}",
            "Stacked Tiers / Links",
            format!("{}T / {}L", wave_topo.num_tiers, wave_topo.links.len()),
            format!("{}T / {}L", center_topo.num_tiers, center_topo.links.len())
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>13.2} um | {:>13.2} um",
            "Avg Wirelength", wave_topo.avg_link_um, center_topo.avg_link_um
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>13.4} ps | {:>13.4} ps",
            "Max Lightspeed Delay", wave_topo.max_lightspeed_ps, center_topo.max_lightspeed_ps
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>13.3} ps | {:>13.3} ps",
            "Max RC Delay", wave_topo.max_rc_ps, center_topo.max_rc_ps
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>12.1} MHz | {:>12.1} MHz",
            "Estimated Fmax", wave_fmax, center_fmax
        );
        let _ = writeln!(
            out,
            "{:<24} | {:>13.1} um2| {:>13.1} um2",
            "Footprint Area",
            wave_topo.footprint_um2(),
            center_topo.footprint_um2()
        );
        let _ = write!(
            out,
            "WavePipe 3D Fmax advantage: {:.2}x (critical depth {} vs {} stages; 3D vertical wires: {})",
            fmax_ratio,
            wave_rep.critical_depth_stages,
            center_rep.critical_depth_stages,
            wave_topo.vertical_3d_wire_count
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_pipe_chip_exact_and_thermal3d() {
        let wave = WavePipeChip::build();
        let (transistors, fmax_mhz) = wave.verify_wave_exact().expect("WavePipeChip verify failed");
        assert!(
            (4_000..=12_000).contains(&transistors),
            "expected compact 4k..12k MOSFETs, got {transistors}"
        );
        assert!(fmax_mhz > 1_000.0, "expected GHz-class N3E Fmax, got {fmax_mhz}");

        // Exercise Thermal3DEngine with real instrumented toggles from CompiledSilicon
        let topo = wave.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        assert_eq!(topo.num_tiers, 3);
        assert!(topo.vertical_3d_wire_count >= 16);

        let compiled =
            CompiledSilicon::compile_with_blocks(&wave.circuit, &topo.net_to_block, topo.blocks.len())
                .expect("compile_with_blocks failed");
        let mut sim = FastSiliconSim::from_compiled(compiled);
        wave.reset_fast(&mut sim);
        sim.clear_block_toggles();
        for i in 0..16u8 {
            let _ = wave.step_wave(&mut sim, i.wrapping_mul(37).wrapping_add(11), true);
        }
        assert!(sim.total_toggles > 0);

        let mut thermal = Thermal3DEngine::new(&topo, 8, 8);
        thermal.step(&topo, &sim.block_toggles, 16, 0.01);
        assert!(thermal.peak_temp_c >= thermal.ambient_c);
    }

    #[test]
    fn test_center_mem_chip_and_compare_vs_wave() {
        let wave = WavePipeChip::build();
        let center = CenterMemChip::build();

        let rep = analyze_silicon(&center.circuit);
        assert!(rep.erc_passed(), "CenterMemChip ERC failed: {:?}", rep);

        let topo = center.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        assert_eq!(topo.num_tiers, 1);
        assert_eq!(topo.blocks.len(), 5);
        assert_eq!(topo.links.len(), 8); // 4 read links + 4 writeback links around center_mem

        let compiled = CompiledSilicon::compile_with_blocks(
            &center.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("CenterMemChip compile_with_blocks failed");
        let mut sim = FastSiliconSim::from_compiled(compiled);
        center.reset_fast(&mut sim);

        // Seed RAM[3] = 0x2A, then run 2 compute cycles and verify bit-exact N/S/W/E accumulators
        let acc0 = center.step_fast(&mut sim, 3, true, true, 0x2A, 0, true);
        // On cycle 0, RAM[3] was 0 before clock edge so rdata=0 during capture:
        assert_eq!(acc0, [0x11, 0x00, 0x00, 0x00]);

        // On cycle 1, RAM[3] now holds 0x2A; read it into all 4 surrounding compute units!
        let acc1 = center.step_fast(&mut sim, 3, false, false, 0, 0, true);
        let exp_n = 0x11u8.wrapping_add(0x2A) ^ 0x11;
        let exp_s = 0x00u8.wrapping_sub(0x2A) ^ 0x2Au8.rotate_left(1);
        let exp_w = 0x00u8.rotate_left(2).wrapping_add(0x2A) ^ 0x00;
        let exp_e = 0x00u8.wrapping_add(0x2A) ^ 0x2Au8.rotate_left(3);
        assert_eq!(acc1, [exp_n, exp_s, exp_w, exp_e]);

        // Write back comp_n accumulator into RAM[7]
        let _ = center.step_fast(&mut sim, 7, true, false, 0, 0, true);
        assert_eq!(sim.get_bus(center.mem_words[7]) as u8, exp_n);

        let report_txt = center.compare_vs_wave(&wave, FoundrySpec::TSMC_N3E_SOIC3D);
        assert!(report_txt.contains("WavePipeChip 3D"));
        assert!(report_txt.contains("CenterMemChip 2D"));
        assert!(report_txt.contains("Avg Wirelength"));
        assert!(report_txt.contains("Max Lightspeed Delay"));
        assert!(report_txt.contains("Max RC Delay"));
        assert!(report_txt.contains("Estimated Fmax"));
    }
}
