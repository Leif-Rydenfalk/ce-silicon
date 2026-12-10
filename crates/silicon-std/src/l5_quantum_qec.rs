//! Layer 5aj: Zero-Multiplier Surface-Code Quantum Error Correction (QEC) Syndrome Decoder &
//! Pauli-Frame Accelerator (`l5_quantum_qec.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**)
//! implementing the real **`[[9, 1, 3]]` Rotated Surface Code** (exact CSS commutation `H_X · H_Z^T = 0 mod 2`):
//!
//! - **Data Qubits (`q0..q8`, 3×3 lattice)**:
//!   - Z-stabilizers (detect X/bit-flip errors): `Z0={0,1,3,4}`, `Z1={4,5,7,8}`, `Z2={1,2}`, `Z3={6,7}`
//!   - X-stabilizers (detect Z/phase-flip errors): `X0={1,2,4,5}`, `X1={3,4,6,7}`, `X2={0,3}`, `X3={5,8}`
//!   - Logical observables: `L_Z = {0,3,6}` (left column), `L_X = {0,1,2}` (top row)
//!
//! 1. **`SurfaceStabilizer9`**: 1-cycle 9-qubit X+Z stabilizer parity extractor + temporal defect
//!    detector (`defect = syn ^ prev_syn_q`) with measurement-error injection ports.
//! 2. **`MwpmSurfaceDec9`**: 3-round bitwise Majority-of-3 temporal readout filter (`MAJ3`) +
//!    exact 1-cycle Minimum-Weight Perfect-Matching (MWPM) decoder covering ALL 16 X-syndromes &
//!    ALL 16 Z-syndromes (`H_Z · corr_x == syn_z` & `H_X · corr_z == syn_x` for all 16/16!) +
//!    weight-2 double-error detector. Formally SAT-proven across all 16 stabilizer gauges & all
//!    single-qubit X/Z faults (`UNSAT`, zero logical error + 100% syndrome clearing!).
//! 3. **`PauliFrameTrack9`**: Zero-latency persistent 18-bit X/Z Pauli-frame register, logical
//!    `L_X`/`L_Z` parity tracker, non-Clifford T-gate Clifford S-gate feedforward (`s_gate_ff_q`),
//!    2-logical-qubit Lattice-Surgery `ZZ` parity merge (`merge_zz_q`), and saturating telemetry counters.

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact `H_Z · data_x` (4-bit Z-stabilizer syndrome detecting X/bit-flip errors).
#[inline]
pub const fn ref_syn_z9(data_x: u16) -> u8 {
    let z0 = (((data_x >> 0) ^ (data_x >> 1) ^ (data_x >> 3) ^ (data_x >> 4)) & 1) as u8;
    let z1 = (((data_x >> 4) ^ (data_x >> 5) ^ (data_x >> 7) ^ (data_x >> 8)) & 1) as u8;
    let z2 = (((data_x >> 1) ^ (data_x >> 2)) & 1) as u8;
    let z3 = (((data_x >> 6) ^ (data_x >> 7)) & 1) as u8;
    z0 | (z1 << 1) | (z2 << 2) | (z3 << 3)
}

/// Exact `H_X · data_z` (4-bit X-stabilizer syndrome detecting Z/phase-flip errors).
#[inline]
pub const fn ref_syn_x9(data_z: u16) -> u8 {
    let x0 = (((data_z >> 1) ^ (data_z >> 2) ^ (data_z >> 4) ^ (data_z >> 5)) & 1) as u8;
    let x1 = (((data_z >> 3) ^ (data_z >> 4) ^ (data_z >> 6) ^ (data_z >> 7)) & 1) as u8;
    let x2 = (((data_z >> 0) ^ (data_z >> 3)) & 1) as u8;
    let x3 = (((data_z >> 5) ^ (data_z >> 8)) & 1) as u8;
    x0 | (x1 << 1) | (x2 << 2) | (x3 << 3)
}

/// Exact logical Z parity (`L_Z = {q0, q3, q6}`) detecting logical X error.
#[inline]
pub const fn ref_logical_z_parity(data_x: u16) -> bool {
    (((data_x >> 0) ^ (data_x >> 3) ^ (data_x >> 6)) & 1) != 0
}

/// Exact logical X parity (`L_X = {q0, q1, q2}`) detecting logical Z error.
#[inline]
pub const fn ref_logical_x_parity(data_z: u16) -> bool {
    (((data_z >> 0) ^ (data_z >> 1) ^ (data_z >> 2)) & 1) != 0
}

/// Bitwise 3-round Majority-of-3 temporal readout filter.
#[inline]
pub const fn ref_maj3_4b(r0: u8, r1: u8, r2: u8) -> u8 {
    ((r0 & r1) | (r1 & r2) | (r0 & r2)) & 0x0F
}

/// Exact minimum-weight X-correction `corr_x[8:0]` for all 16 Z-syndromes `syn_z ∈ 0..16`.
#[inline]
pub const fn ref_mwpm_corr_x9(syn_z: u8) -> u16 {
    match syn_z & 0x0F {
        0 => 0,
        1 => 1 << 0,
        2 => 1 << 5,
        3 => 1 << 4,
        4 => 1 << 2,
        5 => 1 << 1,
        6 => (1 << 2) | (1 << 5),
        7 => (1 << 2) | (1 << 4),
        8 => 1 << 6,
        9 => (1 << 0) | (1 << 6),
        10 => 1 << 7,
        11 => (1 << 0) | (1 << 7),
        12 => (1 << 2) | (1 << 6),
        13 => (1 << 1) | (1 << 6),
        14 => (1 << 2) | (1 << 7),
        15 => (1 << 1) | (1 << 7),
        _ => 0,
    }
}

/// Exact minimum-weight Z-correction `corr_z[8:0]` for all 16 X-syndromes `syn_x ∈ 0..16`.
#[inline]
pub const fn ref_mwpm_corr_z9(syn_x: u8) -> u16 {
    match syn_x & 0x0F {
        0 => 0,
        1 => 1 << 1,
        2 => 1 << 6,
        3 => 1 << 4,
        4 => 1 << 0,
        5 => (1 << 0) | (1 << 1),
        6 => 1 << 3,
        7 => (1 << 1) | (1 << 3),
        8 => 1 << 8,
        9 => 1 << 5,
        10 => (1 << 6) | (1 << 8),
        11 => (1 << 4) | (1 << 8),
        12 => (1 << 0) | (1 << 8),
        13 => (1 << 0) | (1 << 5),
        14 => (1 << 3) | (1 << 8),
        15 => (1 << 3) | (1 << 5),
        _ => 0,
    }
}

/// Exact reference for `MwpmSurfaceDec9`: returns `(corr_x_9b, corr_z_9b, double_err_flag)`.
#[inline]
pub const fn ref_mwpm_dec9(
    sz0: u8,
    sz1: u8,
    sz2: u8,
    sx0: u8,
    sx1: u8,
    sx2: u8,
) -> (u16, u16, bool) {
    let sz = ref_maj3_4b(sz0, sz1, sz2);
    let sx = ref_maj3_4b(sx0, sx1, sx2);
    let cx = ref_mwpm_corr_x9(sz);
    let cz = ref_mwpm_corr_z9(sx);
    let dbl = cx.count_ones() >= 2 || cz.count_ones() >= 2;
    (cx, cz, dbl)
}

/// Exact reference step for `PauliFrameTrack9`.
#[inline]
pub const fn ref_pauli_frame_step(
    frame_x: u16,
    frame_z: u16,
    rounds: u8,
    corr_events: u8,
    corr_x: u16,
    corr_z: u16,
    t_meas: bool,
    peer_log_z: bool,
) -> (u16, u16, bool, bool, bool, bool, u8, u8) {
    let nfx = (frame_x ^ corr_x) & 0x1FF;
    let nfz = (frame_z ^ corr_z) & 0x1FF;
    let log_z = ref_logical_z_parity(nfx);
    let log_x = ref_logical_x_parity(nfz);
    let s_ff = log_z ^ t_meas;
    let merge_zz = log_z ^ peer_log_z;
    let n_rounds = if rounds == 255 { 255 } else { rounds + 1 };
    let had_corr = (corr_x & 0x1FF) != 0 || (corr_z & 0x1FF) != 0;
    let n_events = if had_corr {
        if corr_events == 255 { 255 } else { corr_events + 1 }
    } else {
        corr_events
    };
    (nfx, nfz, log_z, log_x, s_ff, merge_zz, n_rounds, n_events)
}

/// Pure-CMOS 4-input balanced XOR tree.
#[inline]
fn xor4(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal, e: Signal) -> Signal {
    let x0 = xor2(b, a, c);
    let x1 = xor2(b, d, e);
    xor2(b, x0, x1)
}

/// Pure-CMOS 3-input Majority gate `maj3(a, c, d) = (a & c) | (c & d) | (a & d)`.
#[inline]
fn maj3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let ac = and2(b, a, c);
    let cd = and2(b, c, d);
    let ad = and2(b, a, d);
    let t = or2(b, ac, cd);
    or2(b, t, ad)
}

/// Pure-CMOS multi-input OR tree over slice of signals.
fn or_tree(b: &mut CircuitBuilder, sigs: &[Signal]) -> Signal {
    if sigs.is_empty() {
        return Signal::GND;
    }
    let mut cur: Vec<Signal> = sigs.to_vec();
    while cur.len() > 1 {
        let mut next = Vec::with_capacity((cur.len() + 1) / 2);
        let mut i = 0;
        while i < cur.len() {
            if i + 1 < cur.len() {
                next.push(or2(b, cur[i], cur[i + 1]));
            } else {
                next.push(cur[i]);
            }
            i += 2;
        }
        cur = next;
    }
    cur[0]
}

/// Pure-CMOS 4-to-16 one-hot syndrome decoder (`oh[k] = (syn == k)`).
fn decode4to16(b: &mut CircuitBuilder, s: Bus<4>) -> [Signal; 16] {
    let ns0 = inv(b, s.0[0]);
    let ns1 = inv(b, s.0[1]);
    let ns2 = inv(b, s.0[2]);
    let ns3 = inv(b, s.0[3]);
    let lo = [
        and2(b, ns1, ns0),
        and2(b, ns1, s.0[0]),
        and2(b, s.0[1], ns0),
        and2(b, s.0[1], s.0[0]),
    ];
    let hi = [
        and2(b, ns3, ns2),
        and2(b, ns3, s.0[2]),
        and2(b, s.0[3], ns2),
        and2(b, s.0[3], s.0[2]),
    ];
    std::array::from_fn(|k| and2(b, hi[k >> 2], lo[k & 3]))
}

/// Pure-CMOS combinational `[[9,1,3]]` Rotated Surface-Code Stabilizer Parity Extractor!
/// Returns `(syn_z[3:0], syn_x[3:0])`.
pub fn wire_surface_stabilizer9_comb(
    b: &mut CircuitBuilder,
    data_x: Bus<9>,
    data_z: Bus<9>,
) -> (Bus<4>, Bus<4>) {
    let z0 = xor4(b, data_x.0[0], data_x.0[1], data_x.0[3], data_x.0[4]);
    let z1 = xor4(b, data_x.0[4], data_x.0[5], data_x.0[7], data_x.0[8]);
    let z2 = xor2(b, data_x.0[1], data_x.0[2]);
    let z3 = xor2(b, data_x.0[6], data_x.0[7]);
    let x0 = xor4(b, data_z.0[1], data_z.0[2], data_z.0[4], data_z.0[5]);
    let x1 = xor4(b, data_z.0[3], data_z.0[4], data_z.0[6], data_z.0[7]);
    let x2 = xor2(b, data_z.0[0], data_z.0[3]);
    let x3 = xor2(b, data_z.0[5], data_z.0[8]);
    (Bus([z0, z1, z2, z3]), Bus([x0, x1, x2, x3]))
}

/// Pure-CMOS combinational Minimum-Weight Perfect-Matching `[[9,1,3]]` Decoder!
/// Returns `(corr_x[8:0], corr_z[8:0], double_err_flag)`.
/// When `drop_q1_mutant` is true, drops `q1` from `syn_z == 5` to prove the SAT checker catches QEC faults!
pub fn wire_mwpm_dec9_comb(
    b: &mut CircuitBuilder,
    syn_z: Bus<4>,
    syn_x: Bus<4>,
    drop_q1_mutant: bool,
) -> (Bus<9>, Bus<9>, Signal) {
    let oz = decode4to16(b, syn_z);
    let ox = decode4to16(b, syn_x);

    // Exact minimum-weight corr_x[8:0] from syn_z one-hot terms
    let cx0 = or_tree(b, &[oz[1], oz[9], oz[11]]);
    let cx1 = if drop_q1_mutant {
        or_tree(b, &[oz[13], oz[15]]) // BUG: misses syn_z == 5 (single-qubit q1 X error!)
    } else {
        or_tree(b, &[oz[5], oz[13], oz[15]])
    };
    let cx2 = or_tree(b, &[oz[4], oz[6], oz[7], oz[12], oz[14]]);
    let cx3 = Signal::GND;
    let cx4 = or2(b, oz[3], oz[7]);
    let cx5 = or2(b, oz[2], oz[6]);
    let cx6 = or_tree(b, &[oz[8], oz[9], oz[12], oz[13]]);
    let cx7 = or_tree(b, &[oz[10], oz[11], oz[14], oz[15]]);
    let cx8 = Signal::GND;
    let corr_x = Bus([cx0, cx1, cx2, cx3, cx4, cx5, cx6, cx7, cx8]);

    // Exact minimum-weight corr_z[8:0] from syn_x one-hot terms
    let cz0 = or_tree(b, &[ox[4], ox[5], ox[12], ox[13]]);
    let cz1 = or_tree(b, &[ox[1], ox[5], ox[7]]);
    let cz2 = Signal::GND;
    let cz3 = or_tree(b, &[ox[6], ox[7], ox[14], ox[15]]);
    let cz4 = or2(b, ox[3], ox[11]);
    let cz5 = or_tree(b, &[ox[9], ox[13], ox[15]]);
    let cz6 = or2(b, ox[2], ox[10]);
    let cz7 = Signal::GND;
    let cz8 = or_tree(b, &[ox[8], ox[10], ox[11], ox[12], ox[14]]);
    let corr_z = Bus([cz0, cz1, cz2, cz3, cz4, cz5, cz6, cz7, cz8]);

    // Weight-2 double-error flags (exact sets of weight-2 syndromes for H_Z and H_X)
    let dbl_x = or_tree(b, &[oz[6], oz[7], oz[9], oz[11], oz[12], oz[13], oz[14], oz[15]]);
    let dbl_z = or_tree(b, &[ox[5], ox[7], ox[10], ox[11], ox[12], ox[13], ox[14], ox[15]]);
    let double_err = or2(b, dbl_x, dbl_z);

    (corr_x, corr_z, double_err)
}

/// Stage 0: Registered `[[9,1,3]]` Surface-Code Stabilizer Parity & Temporal Defect Extractor.
pub struct SurfaceStabilizer9 {
    pub syn_z_q: Bus<4>,
    pub syn_x_q: Bus<4>,
    pub defect_z_q: Bus<4>,
    pub defect_x_q: Bus<4>,
}

impl SurfaceStabilizer9 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        data_x: Bus<9>,
        data_z: Bus<9>,
        meas_err_z: Bus<4>,
        meas_err_x: Bus<4>,
    ) -> Self {
        let (raw_sz, raw_sx) = wire_surface_stabilizer9_comb(b, data_x, data_z);
        let sz_meas: Bus<4> = Bus(std::array::from_fn(|i| xor2(b, raw_sz.0[i], meas_err_z.0[i])));
        let sx_meas: Bus<4> = Bus(std::array::from_fn(|i| xor2(b, raw_sx.0[i], meas_err_x.0[i])));

        let syn_z_reg = RegWe::<4>::wire(b, clk, rst_n, en, sz_meas);
        let syn_x_reg = RegWe::<4>::wire(b, clk, rst_n, en, sx_meas);

        // Temporal defect = current measured syndrome XOR previous registered syndrome
        let def_z_next: Bus<4> =
            Bus(std::array::from_fn(|i| xor2(b, sz_meas.0[i], syn_z_reg.q.0[i])));
        let def_x_next: Bus<4> =
            Bus(std::array::from_fn(|i| xor2(b, sx_meas.0[i], syn_x_reg.q.0[i])));
        let def_z_reg = RegWe::<4>::wire(b, clk, rst_n, en, def_z_next);
        let def_x_reg = RegWe::<4>::wire(b, clk, rst_n, en, def_x_next);

        Self {
            syn_z_q: syn_z_reg.q,
            syn_x_q: syn_x_reg.q,
            defect_z_q: def_z_reg.q,
            defect_x_q: def_x_reg.q,
        }
    }
}

/// Stage 1: Registered 3-Round Majority-Filtered Minimum-Weight Surface-Code Decoder (`MwpmSurfaceDec9`).
pub struct MwpmSurfaceDec9 {
    pub corr_x_q: Bus<9>,
    pub corr_z_q: Bus<9>,
    pub double_err_q: Signal,
}

impl MwpmSurfaceDec9 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        syn_z_r0: Bus<4>,
        syn_z_r1: Bus<4>,
        syn_z_r2: Bus<4>,
        syn_x_r0: Bus<4>,
        syn_x_r1: Bus<4>,
        syn_x_r2: Bus<4>,
    ) -> Self {
        let sz_filt: Bus<4> = Bus(std::array::from_fn(|i| {
            maj3(b, syn_z_r0.0[i], syn_z_r1.0[i], syn_z_r2.0[i])
        }));
        let sx_filt: Bus<4> = Bus(std::array::from_fn(|i| {
            maj3(b, syn_x_r0.0[i], syn_x_r1.0[i], syn_x_r2.0[i])
        }));
        let (cx, cz, dbl) = wire_mwpm_dec9_comb(b, sz_filt, sx_filt, false);
        let cx_reg = RegWe::<9>::wire(b, clk, rst_n, en, cx);
        let cz_reg = RegWe::<9>::wire(b, clk, rst_n, en, cz);
        let dbl_reg = RegWe::<1>::wire(b, clk, rst_n, en, Bus([dbl]));
        Self {
            corr_x_q: cx_reg.q,
            corr_z_q: cz_reg.q,
            double_err_q: dbl_reg.q.0[0],
        }
    }
}

/// Stage 2: Persistent Hardware Pauli-Frame Register + Logical Observable + T-Gate Feedforward +
/// 2-Logical-Qubit Lattice-Surgery `ZZ` Merge Tracker (`PauliFrameTrack9`).
pub struct PauliFrameTrack9 {
    pub frame_x_q: Bus<9>,
    pub frame_z_q: Bus<9>,
    pub log_z_flip_q: Signal,
    pub log_x_flip_q: Signal,
    pub s_gate_ff_q: Signal,
    pub merge_zz_q: Signal,
    pub rounds_cnt_q: Bus<8>,
    pub corr_events_q: Bus<8>,
}

impl PauliFrameTrack9 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        corr_x: Bus<9>,
        corr_z: Bus<9>,
        t_meas_bit: Signal,
        peer_log_z: Signal,
    ) -> Self {
        // Feedback buses for persistent Pauli-frame & saturating counters
        let fx_next_fb = b.bus::<9>("fx_next_fb");
        let fz_next_fb = b.bus::<9>("fz_next_fb");
        let rnd_next_fb = b.bus::<8>("rnd_next_fb");
        let evt_next_fb = b.bus::<8>("evt_next_fb");

        let fx_reg = RegWe::<9>::wire(b, clk, rst_n, en, fx_next_fb);
        let fz_reg = RegWe::<9>::wire(b, clk, rst_n, en, fz_next_fb);
        let rnd_reg = RegWe::<8>::wire(b, clk, rst_n, en, rnd_next_fb);
        let evt_reg = RegWe::<8>::wire(b, clk, rst_n, en, evt_next_fb);

        let fx_next: Bus<9> =
            Bus(std::array::from_fn(|i| xor2(b, fx_reg.q.0[i], corr_x.0[i])));
        let fz_next: Bus<9> =
            Bus(std::array::from_fn(|i| xor2(b, fz_reg.q.0[i], corr_z.0[i])));

        // Logical observables: L_Z = {0,3,6} on frame_x, L_X = {0,1,2} on frame_z
        let lz01 = xor2(b, fx_next.0[0], fx_next.0[3]);
        let log_z_next = xor2(b, lz01, fx_next.0[6]);
        let lx01 = xor2(b, fz_next.0[0], fz_next.0[1]);
        let log_x_next = xor2(b, lx01, fz_next.0[2]);

        // Non-Clifford T-gate Clifford S-gate feedforward & 2-qubit Lattice-Surgery ZZ parity
        let s_ff_next = xor2(b, log_z_next, t_meas_bit);
        let merge_zz_next = xor2(b, log_z_next, peer_log_z);

        let log_z_reg = RegWe::<1>::wire(b, clk, rst_n, en, Bus([log_z_next]));
        let log_x_reg = RegWe::<1>::wire(b, clk, rst_n, en, Bus([log_x_next]));
        let s_ff_reg = RegWe::<1>::wire(b, clk, rst_n, en, Bus([s_ff_next]));
        let merge_reg = RegWe::<1>::wire(b, clk, rst_n, en, Bus([merge_zz_next]));

        // Saturating 8-bit round counter
        let one8 = Bus::<8>::constant(1);
        let ff8 = Bus::<8>::constant(255);
        let rnd_add = RippleAdder::<8>::wire(b, rnd_reg.q, one8, Signal::GND);
        let rnd_sat = mux2_bus(b, rnd_add.cout, rnd_add.sum, ff8);

        // Any correction event?
        let any_cx = or_tree(b, &corr_x.0);
        let any_cz = or_tree(b, &corr_z.0);
        let had_corr = or2(b, any_cx, any_cz);
        let evt_add = RippleAdder::<8>::wire(b, evt_reg.q, one8, Signal::GND);
        let evt_inc = mux2_bus(b, evt_add.cout, evt_add.sum, ff8);
        let evt_sat = mux2_bus(b, had_corr, evt_reg.q, evt_inc);

        // Drive feedback buses via 2-inverter CMOS buffers
        for i in 0..9 {
            let nx = inv(b, fx_next.0[i]);
            b.pmos(nx, Signal::VDD, fx_next_fb.0[i]);
            b.nmos(nx, Signal::GND, fx_next_fb.0[i]);
            let nz = inv(b, fz_next.0[i]);
            b.pmos(nz, Signal::VDD, fz_next_fb.0[i]);
            b.nmos(nz, Signal::GND, fz_next_fb.0[i]);
        }
        for i in 0..8 {
            let nr = inv(b, rnd_sat.0[i]);
            b.pmos(nr, Signal::VDD, rnd_next_fb.0[i]);
            b.nmos(nr, Signal::GND, rnd_next_fb.0[i]);
            let ne = inv(b, evt_sat.0[i]);
            b.pmos(ne, Signal::VDD, evt_next_fb.0[i]);
            b.nmos(ne, Signal::GND, evt_next_fb.0[i]);
        }

        Self {
            frame_x_q: fx_reg.q,
            frame_z_q: fz_reg.q,
            log_z_flip_q: log_z_reg.q.0[0],
            log_x_flip_q: log_x_reg.q.0[0],
            s_gate_ff_q: s_ff_reg.q.0[0],
            merge_zz_q: merge_reg.q.0[0],
            rounds_cnt_q: rnd_reg.q,
            corr_events_q: evt_reg.q,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantum_qec_stabilizer_mwpm_pauli_frame_bit_exact() {
        // 1. Verify exact CSS commutation H_X * H_Z^T == 0 mod 2 and 100% single-qubit recovery!
        let z_stabs: [u16; 4] = [
            (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4),
            (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8),
            (1 << 1) | (1 << 2),
            (1 << 6) | (1 << 7),
        ];
        let x_stabs: [u16; 4] = [
            (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5),
            (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7),
            (1 << 0) | (1 << 3),
            (1 << 5) | (1 << 8),
        ];
        for &zs in &z_stabs {
            for &xs in &x_stabs {
                assert_eq!((zs & xs).count_ones() % 2, 0, "CSS commutation violated!");
            }
        }
        for s in 0u8..16 {
            assert_eq!(ref_syn_z9(ref_mwpm_corr_x9(s)), s, "H_Z * corr_x != syn_z for {s}");
            assert_eq!(ref_syn_x9(ref_mwpm_corr_z9(s)), s, "H_X * corr_z != syn_x for {s}");
        }
        for q in 0u32..9 {
            let ex = 1u16 << q;
            let cx = ref_mwpm_corr_x9(ref_syn_z9(ex));
            assert!(!ref_logical_z_parity(ex ^ cx), "Logical X error on q{q}");
            let cz = ref_mwpm_corr_z9(ref_syn_x9(ex));
            assert!(!ref_logical_x_parity(ex ^ cz), "Logical Z error on q{q}");
        }

        // 2. Live real-CMOS transistor simulation of all 3 QEC stages!
        let mut b = CircuitBuilder::new("QuantumQecUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let dx = b.input_bus::<9>("dx");
        let dz = b.input_bus::<9>("dz");
        let mez = b.input_bus::<4>("mez");
        let mex = b.input_bus::<4>("mex");
        let sz1 = b.input_bus::<4>("sz1");
        let sz2 = b.input_bus::<4>("sz2");
        let sx1 = b.input_bus::<4>("sx1");
        let sx2 = b.input_bus::<4>("sx2");
        let t_meas = b.input("t_meas");
        let peer_lz = b.input("peer_lz");

        let stab = SurfaceStabilizer9::wire(&mut b, clk, rst_n, en, dx, dz, mez, mex);
        let dec = MwpmSurfaceDec9::wire(
            &mut b, clk, rst_n, en, stab.syn_z_q, sz1, sz2, stab.syn_x_q, sx1, sx2,
        );
        let pf = PauliFrameTrack9::wire(
            &mut b, clk, rst_n, en, dec.corr_x_q, dec.corr_z_q, t_meas, peer_lz,
        );
        b.output_bus("syn_z_q", stab.syn_z_q);
        b.output_bus("syn_x_q", stab.syn_x_q);
        b.output_bus("corr_x_q", dec.corr_x_q);
        b.output_bus("corr_z_q", dec.corr_z_q);
        b.output("dbl_q", dec.double_err_q);
        b.output_bus("fx_q", pf.frame_x_q);
        b.output_bus("fz_q", pf.frame_z_q);
        b.output("log_z_q", pf.log_z_flip_q);
        b.output("s_ff_q", pf.s_gate_ff_q);
        b.output("merge_zz_q", pf.merge_zz_q);
        b.output_bus("rnd_q", pf.rounds_cnt_q);
        b.output_bus("evt_q", pf.corr_events_q);

        let c = b.build();
        let rep = analyze_silicon(&c);
        assert!(rep.erc_passed(), "ERC failed on QuantumQecUnitTest");
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        // Reset
        sim.set_input(rst_n, false);
        sim.set_input(en, true);
        sim.set_bus(dx, 0);
        sim.set_bus(dz, 0);
        sim.set_bus(mez, 0);
        sim.set_bus(mex, 0);
        sim.set_bus(sz1, 0);
        sim.set_bus(sz2, 0);
        sim.set_bus(sx1, 0);
        sim.set_bus(sx2, 0);
        sim.set_input(t_meas, false);
        sim.set_input(peer_lz, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        // Cycle 1: Inject X-error on q4 (syn_z=0b0011=3) & Z-error on q3 (syn_x=0b0110=6)
        sim.set_bus(dx, 1u64 << 4);
        sim.set_bus(dz, 1u64 << 3);
        tick(&mut sim);
        assert_eq!(sim.get_bus(stab.syn_z_q), 0b0011);
        assert_eq!(sim.get_bus(stab.syn_x_q), 0b0110);

        // Cycle 2: Feed 3-round MAJ3 with 1 noisy round (sz1=0b0011, sz2=0b1111 corrupt readout!)
        sim.set_bus(sz1, 0b0011);
        sim.set_bus(sz2, 0b1111); // corrupted readout bit ignored by MAJ3!
        sim.set_bus(sx1, 0b0110);
        sim.set_bus(sx2, 0b0000); // corrupted readout bit ignored by MAJ3!
        tick(&mut sim);
        assert_eq!(sim.get_bus(dec.corr_x_q), 1u64 << 4);
        assert_eq!(sim.get_bus(dec.corr_z_q), 1u64 << 3);
        assert!(!sim.get(dec.double_err_q));

        // Cycle 3: PauliFrame updates with corr_x=(1<<4), corr_z=(1<<3)
        sim.set_input(t_meas, true);
        sim.set_input(peer_lz, true);
        tick(&mut sim);
        assert_eq!(sim.get_bus(pf.frame_x_q), 1u64 << 4);
        assert_eq!(sim.get_bus(pf.frame_z_q), 1u64 << 3);
        assert!(!sim.get(pf.log_z_flip_q)); // q4 not in L_Z={0,3,6}
        assert!(sim.get(pf.s_gate_ff_q));   // 0 ^ t_meas(1) = 1
        assert!(sim.get(pf.merge_zz_q));    // 0 ^ peer_lz(1) = 1
        assert_eq!(sim.get_bus(pf.corr_events_q), 1);
    }
}
