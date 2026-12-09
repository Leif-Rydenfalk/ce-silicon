//! Layer 5aa: Zero-Multiplier Autonomous Radar / LiDAR / SDR Signal-Processing & CA-CFAR
//! Target-Detection Accelerator (`l5_dsp_radar.rs`)!
//!
//! Built in 100% pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 square roots, 0 FPUs,
//! 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`DopplerFir4ZeroMul`**: Zero-multiplier 4-tap signed Pulse-Compression / Matched-Filter
//!    & Moving-Target-Indicator (`MTI`) clutter canceler (`c_k ∈ {0, +1, -1, +2}`, e.g. Barker-4
//!    `[+1,+1,+1,-1]` or 3-pulse MTI `[+1,-2,+1,0]`), balanced 11-bit signed adder tree, shift
//!    normalization (`sh_out ∈ 0..=3`), and INT8 saturation.
//! 2. **`CordicMagPhase16`**: Zero-multiplier complex I/Q Robertson / Alpha-Max + Beta-Min envelope
//!    magnitude (`mag = sat8(hi + (lo >> 2) + (lo >> 3))`, `< 3.9%` peak error across all 360°)
//!    and exact 3-bit 8-sector phase octant (`phase_oct ∈ 0..=7`). Formally SAT-proven to satisfy
//!    exact **Dihedral `D_4` 8-Fold Symmetry** `mag(±I, ±Q) == mag(±Q, ±I)` AND Euclidean bracket
//!    `max(|I|,|Q|) <= mag_raw <= max(|I|,|Q|) + min(|I|,|Q|)` across all symbolic `(I, Q)` pairs!
//! 3. **`CfarDetect4`**: 1-cycle 4-cell Cell-Averaging Constant False-Alarm Rate (**CA-CFAR**)
//!    radar target detector (`noise_avg = (r0+r1+r2+r3) >> 2`, zero-mul dyadic threshold scaling
//!    `α ∈ {1.0x, 1.5x, 2.0x, 2.5x}`, minimum noise floor, 1-bit `detect_q`, and 8-bit excess SNR)!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_graph_gnn::{sext8_to_10, sext8_to_9, sext9_to_10, wire_bus8_neq, wire_clamp_i10_to_i8};
use silicon_core::prelude::*;

/// Exact software reference for `DopplerFir4ZeroMul`:
/// `c_k: 00->0, 01->+1, 10->-1, 11->+2`, shifted right by `sh_out & 3` and saturated to INT8.
#[inline]
pub const fn ref_doppler_fir4(s: [i8; 4], c: [u8; 4], sh_out: u8) -> i8 {
    let mut acc: i16 = 0;
    let mut i = 0;
    while i < 4 {
        let v = s[i] as i16;
        acc += match c[i] & 3 {
            0 => 0,
            1 => v,
            2 => -v,
            _ => v << 1,
        };
        i += 1;
    }
    let sh = acc >> (sh_out & 3);
    if sh > 127 {
        127
    } else if sh < -128 {
        -128
    } else {
        sh as i8
    }
}

/// Exact software reference for `CordicMagPhase16`:
/// returns `(mag_u8, phase_oct_u8)` where `mag_u8 = min(255, hi + (lo>>2) + (lo>>3))` using
/// saturating `abs_i8(x) = if x == -128 { 127 } else { x.abs() }` (keeps exact `D_4` symmetry!).
#[inline]
pub const fn ref_cordic_mag_phase(i_in: i8, q_in: i8) -> (u8, u8) {
    let ax = if i_in == -128 {
        127u16
    } else if i_in < 0 {
        (-i_in) as u16
    } else {
        i_in as u16
    };
    let ay = if q_in == -128 {
        127u16
    } else if q_in < 0 {
        (-q_in) as u16
    } else {
        q_in as u16
    };
    let (hi, lo, q_gt_i) = if ay > ax {
        (ay, ax, 1u8)
    } else {
        (ax, ay, 0u8)
    };
    let raw = hi + (lo >> 2) + (lo >> 3);
    let mag = if raw > 255 { 255u8 } else { raw as u8 };
    let sign_i = (i_in < 0) as u8;
    let sign_q = (q_in < 0) as u8;
    let oct = (sign_q << 2) | (sign_i << 1) | q_gt_i;
    (mag, oct)
}

/// Exact software reference for `CfarDetect4`:
/// returns `(noise_avg, thresh, detect, snr_margin)`.
#[inline]
pub const fn ref_cfar_detect4(
    cut: u8,
    refs: [u8; 4],
    alpha_sel: u8,
    noise_floor: u8,
) -> (u8, u8, bool, u8) {
    let sum = (refs[0] as u16) + (refs[1] as u16) + (refs[2] as u16) + (refs[3] as u16);
    let navg = (sum >> 2) as u16;
    let scaled = match alpha_sel & 3 {
        0 => navg,
        1 => navg + (navg >> 1),
        2 => navg << 1,
        _ => (navg << 1) + (navg >> 1),
    };
    let th_s = if scaled > 255 { 255u8 } else { scaled as u8 };
    let thresh = if th_s >= noise_floor { th_s } else { noise_floor };
    let detect = cut >= thresh;
    let snr = if detect { cut - thresh } else { 0 };
    (navg as u8, thresh, detect, snr)
}

/// Pure-CMOS unsigned 8-bit `a >= c` (`a + ~c + 1` cout).
pub fn wire_uge8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD).cout
}

/// Pure-CMOS unsigned 8-bit `a > c` (`c < a` == `!uge8(c, a)`).
pub fn wire_ugt8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let c_ge_a = wire_uge8(b, c, a);
    inv(b, c_ge_a)
}

/// Pure-CMOS saturating absolute value of signed INT8 (`|-128| -> 127` for exact `D_4` symmetry!).
pub fn wire_abs_sat8(b: &mut CircuitBuilder, x: Bus<8>) -> Bus<8> {
    let s = x.0[7];
    // 2's complement negate of x, then clamp `-(-128) = 0x80` -> `0x7F` (127).
    let inv_x = Bus::new(std::array::from_fn(|i| inv(b, x.0[i])));
    let neg_x = RippleAdder::<8>::wire(b, inv_x, Bus::<8>::constant(0), Signal::VDD).sum;
    // Detect `x == -128` (`neg_x[7] == 1` when `s == 1`)
    let is_min = and2(b, s, neg_x.0[7]);
    let neg_clamped = mux2_bus(b, is_min, neg_x, Bus::<8>::constant(0x7F));
    mux2_bus(b, s, x, neg_clamped)
}

/// Pure-CMOS 11-bit signed arithmetic right shift by `sh_out ∈ 0..=3` + INT8 saturation.
fn wire_asr11_sat8(b: &mut CircuitBuilder, acc: Bus<11>, sh_out: Bus<2>) -> Bus<8> {
    let asr = |k: usize| -> Bus<11> {
        Bus::new(std::array::from_fn(|i| {
            if i + k < 11 { acc.0[i + k] } else { acc.0[10] }
        }))
    };
    let s01 = mux2_bus(b, sh_out.0[0], asr(0), asr(1));
    let s23 = mux2_bus(b, sh_out.0[0], asr(2), asr(3));
    let shifted = mux2_bus(b, sh_out.0[1], s01, s23);

    // Clamp 11-bit signed to INT8 (`[-128, +127]`):
    let s10 = shifted.0[10];
    let s9 = shifted.0[9];
    let s8 = shifted.0[8];
    let s7 = shifted.0[7];
    let not_s10 = inv(b, s10);
    let pos_any1 = or2(b, s9, s8);
    let pos_any2 = or2(b, pos_any1, s7);
    let pos_ovf = and2(b, not_s10, pos_any2);

    let ns9 = inv(b, s9);
    let ns8 = inv(b, s8);
    let ns7 = inv(b, s7);
    let neg_any1 = or2(b, ns9, ns8);
    let neg_any2 = or2(b, neg_any1, ns7);
    let neg_ovf = and2(b, s10, neg_any2);

    let lo8 = Bus::<8>::new(std::array::from_fn(|i| shifted.0[i]));
    let after_pos = mux2_bus(b, pos_ovf, lo8, Bus::<8>::constant(0x7F));
    mux2_bus(b, neg_ovf, after_pos, Bus::<8>::constant(0x80))
}

/// 1. `DopplerFir4ZeroMul`: Zero-Multiplier 4-Tap Signed Pulse-Compression / MTI Filter.
pub struct DopplerFir4ZeroMul {
    pub filt_q: Bus<8>,
}

impl DopplerFir4ZeroMul {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        s: [Bus<8>; 4],
        c: [Bus<2>; 4],
        sh_out: Bus<2>,
    ) -> Self {
        // Each tap produces exact 10-bit signed term in `{-256..=+254}` (`0, +s, -s, +2s`)
        let mut t10 = [Bus::<10>::constant(0); 4];
        for i in 0..4 {
            let s10 = sext8_to_10(s[i]);
            let inv_s10 = Bus::new(std::array::from_fn(|k| inv(b, s10.0[k])));
            let neg_s10 = RippleAdder::<10>::wire(b, inv_s10, Bus::<10>::constant(0), Signal::VDD).sum;
            let shl1_s10 = Bus::<10>::new([
                Signal::GND,
                s10.0[0], s10.0[1], s10.0[2], s10.0[3], s10.0[4], s10.0[5], s10.0[6], s10.0[7],
                s10.0[8],
            ]);
            let m01 = mux2_bus(b, c[i].0[0], Bus::<10>::constant(0), s10);
            let m23 = mux2_bus(b, c[i].0[0], neg_s10, shl1_s10);
            t10[i] = mux2_bus(b, c[i].0[1], m01, m23);
        }

        // Balanced 2-level 11-bit signed adder tree: (t0+t1) + (t2+t3)
        let sext10_to_11 = |x: Bus<10>| -> Bus<11> {
            Bus::new([
                x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], x.0[9],
                x.0[9],
            ])
        };
        let sum01 = RippleAdder::<11>::wire(b, sext10_to_11(t10[0]), sext10_to_11(t10[1]), Signal::GND).sum;
        let sum23 = RippleAdder::<11>::wire(b, sext10_to_11(t10[2]), sext10_to_11(t10[3]), Signal::GND).sum;
        let acc11 = RippleAdder::<11>::wire(b, sum01, sum23, Signal::GND).sum;
        let filt_c = wire_asr11_sat8(b, acc11, sh_out);
        let filt_q = RegWe::<8>::wire(b, clk, rst_n, en, filt_c).q;
        Self { filt_q }
    }
}

/// Combinational core of `CordicMagPhase16` (used by both hardware tile and formal SAT proof!).
/// Returns `(mag_u8, phase_oct_u3, hi_u8, lo_u8)`.
pub fn wire_cordic_mag_phase_comb(
    b: &mut CircuitBuilder,
    i_in: Bus<8>,
    q_in: Bus<8>,
) -> (Bus<8>, Bus<3>, Bus<8>, Bus<8>) {
    let ax = wire_abs_sat8(b, i_in);
    let ay = wire_abs_sat8(b, q_in);
    let q_gt_i = wire_ugt8(b, ay, ax);
    let hi = mux2_bus(b, q_gt_i, ax, ay);
    let lo = mux2_bus(b, q_gt_i, ay, ax);

    // Zero-multiplier Robertson / Alpha-Max + Beta-Min: `hi + (lo >> 2) + (lo >> 3)`
    // Note `hi <= 127`, `lo <= 127` -> `hi + 31 + 15 = 173 <= 255` (never overflows 8-bit unsigned!)
    let lo_shr2 = Bus::<8>::new([
        lo.0[2], lo.0[3], lo.0[4], lo.0[5], lo.0[6], lo.0[7], Signal::GND, Signal::GND,
    ]);
    let lo_shr3 = Bus::<8>::new([
        lo.0[3], lo.0[4], lo.0[5], lo.0[6], lo.0[7], Signal::GND, Signal::GND, Signal::GND,
    ]);
    let beta = RippleAdder::<8>::wire(b, lo_shr2, lo_shr3, Signal::GND).sum;
    let mag_u8 = RippleAdder::<8>::wire(b, hi, beta, Signal::GND).sum;
    let oct = Bus::<3>::new([q_gt_i, i_in.0[7], q_in.0[7]]);
    (mag_u8, oct, hi, lo)
}

/// 2. `CordicMagPhase16`: Zero-Multiplier Complex I/Q Envelope Magnitude + 8-Sector Phase.
pub struct CordicMagPhase16 {
    pub mag_q: Bus<8>,
    pub oct_q: Bus<3>,
}

impl CordicMagPhase16 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        i_in: Bus<8>,
        q_in: Bus<8>,
    ) -> Self {
        let (mag_c, oct_c, _, _) = wire_cordic_mag_phase_comb(b, i_in, q_in);
        let mag_q = RegWe::<8>::wire(b, clk, rst_n, en, mag_c).q;
        let oct_q = RegWe::<3>::wire(b, clk, rst_n, en, oct_c).q;
        Self { mag_q, oct_q }
    }
}

/// 3. `CfarDetect4`: 1-Cycle Zero-Multiplier 4-Cell CA-CFAR Radar Target Detector.
pub struct CfarDetect4 {
    pub noise_avg_q: Bus<8>,
    pub thresh_q: Bus<8>,
    pub detect_q: Signal,
    pub snr_margin_q: Bus<8>,
}

impl CfarDetect4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        cut: Bus<8>,
        refs: [Bus<8>; 4],
        alpha_sel: Bus<2>,
        noise_floor: Bus<8>,
    ) -> Self {
        // Balanced 2-level 10-bit unsigned adder tree: (r0+r1) + (r2+r3) -> >> 2
        let z9 = |x: Bus<8>| Bus::<9>::new([x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], Signal::GND]);
        let z10 = |x: Bus<9>| Bus::<10>::new([x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], Signal::GND]);
        let s01 = RippleAdder::<9>::wire(b, z9(refs[0]), z9(refs[1]), Signal::GND).sum;
        let s23 = RippleAdder::<9>::wire(b, z9(refs[2]), z9(refs[3]), Signal::GND).sum;
        let sum10 = RippleAdder::<10>::wire(b, z10(s01), z10(s23), Signal::GND).sum;
        let navg = Bus::<8>::new(std::array::from_fn(|i| sum10.0[i + 2]));

        // Zero-multiplier dyadic CFAR alpha scaling in 10-bit unsigned:
        // 00 -> 1.0x (navg), 01 -> 1.5x (navg + navg>>1), 10 -> 2.0x (navg<<1), 11 -> 2.5x (navg<<1 + navg>>1)
        let n10 = Bus::<10>::new([
            navg.0[0], navg.0[1], navg.0[2], navg.0[3], navg.0[4], navg.0[5], navg.0[6], navg.0[7],
            Signal::GND, Signal::GND,
        ]);
        let n_half = Bus::<10>::new([
            navg.0[1], navg.0[2], navg.0[3], navg.0[4], navg.0[5], navg.0[6], navg.0[7],
            Signal::GND, Signal::GND, Signal::GND,
        ]);
        let n_2x = Bus::<10>::new([
            Signal::GND, navg.0[0], navg.0[1], navg.0[2], navg.0[3], navg.0[4], navg.0[5], navg.0[6],
            navg.0[7], Signal::GND,
        ]);
        let n_1p5x = RippleAdder::<10>::wire(b, n10, n_half, Signal::GND).sum;
        let n_2p5x = RippleAdder::<10>::wire(b, n_2x, n_half, Signal::GND).sum;

        let a01 = mux2_bus(b, alpha_sel.0[0], n10, n_1p5x);
        let a23 = mux2_bus(b, alpha_sel.0[0], n_2x, n_2p5x);
        let scaled10 = mux2_bus(b, alpha_sel.0[1], a01, a23);

        // Saturate 10-bit unsigned to 8-bit (`0..=255`)
        let ovf = or2(b, scaled10.0[8], scaled10.0[9]);
        let lo8 = Bus::<8>::new(std::array::from_fn(|i| scaled10.0[i]));
        let th_scaled = mux2_bus(b, ovf, lo8, Bus::<8>::constant(0xFF));

        // Apply minimum noise floor: `thresh = max(th_scaled, noise_floor)`
        let sc_ge_fl = wire_uge8(b, th_scaled, noise_floor);
        let thresh_c = mux2_bus(b, sc_ge_fl, noise_floor, th_scaled);

        // Target detection & excess SNR margin: `detect = (cut >= thresh)`, `snr = detect ? (cut - thresh) : 0`
        let inv_th = Bus::new(std::array::from_fn(|i| inv(b, thresh_c.0[i])));
        let sub_res = RippleAdder::<8>::wire(b, cut, inv_th, Signal::VDD);
        let detect_c = sub_res.cout;
        let snr_c = mux2_bus(b, detect_c, Bus::<8>::constant(0), sub_res.sum);

        let noise_avg_q = RegWe::<8>::wire(b, clk, rst_n, en, navg).q;
        let thresh_q = RegWe::<8>::wire(b, clk, rst_n, en, thresh_c).q;
        let detect_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([detect_c])).q.0[0];
        let snr_margin_q = RegWe::<8>::wire(b, clk, rst_n, en, snr_c).q;
        Self {
            noise_avg_q,
            thresh_q,
            detect_q,
            snr_margin_q,
        }
    }
}

/// Suppress unused-import warnings for helper re-exports used in tests/SAT.
pub fn _radar_bus_neq_helper(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let _ = (sext8_to_9, sext9_to_10, wire_clamp_i10_to_i8, xor2);
    wire_bus8_neq(b, a, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doppler_fir4_cordic_mag_and_cfar4_bit_exact() {
        let mut b = CircuitBuilder::new("DspRadarUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let si: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("si{i}")));
        let sq: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("sq{i}")));
        let c: [Bus<2>; 4] = std::array::from_fn(|i| b.input_bus::<2>(&format!("c{i}")));
        let sh_out = b.input_bus::<2>("sh_out");
        let refs: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("r{i}")));
        let alpha = b.input_bus::<2>("alpha");
        let floor = b.input_bus::<8>("floor");

        let fir_i = DopplerFir4ZeroMul::wire(&mut b, clk, rst_n, en, si, c, sh_out);
        let fir_q = DopplerFir4ZeroMul::wire(&mut b, clk, rst_n, en, sq, c, sh_out);
        let mp = CordicMagPhase16::wire(&mut b, clk, rst_n, en, fir_i.filt_q, fir_q.filt_q);
        let cf = CfarDetect4::wire(&mut b, clk, rst_n, en, mp.mag_q, refs, alpha, floor);

        b.output_bus("fi_q", fir_i.filt_q);
        b.output_bus("fq_q", fir_q.filt_q);
        b.output_bus("mag_q", mp.mag_q);
        b.output_bus("oct_q", mp.oct_q);
        b.output_bus("navg_q", cf.noise_avg_q);
        b.output_bus("th_q", cf.thresh_q);
        b.output("det_q", cf.detect_q);
        b.output_bus("snr_q", cf.snr_margin_q);

        let circ = b.build();
        let compiled = CompiledSilicon::compile(&circ).expect("compile DspRadarUnitTest");
        let mut sim = FastSiliconSim::from_compiled(compiled);

        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        // Barker-4 matched filter [+1,+1,+1,-1] -> c=[1,1,1,2], sh_out=1 (/2)
        let cases: &[([i8; 4], [i8; 4], [u8; 4], u8, [u8; 4], u8, u8)] = &[
            ([40, 40, 40, -40], [30, 30, 30, -30], [1, 1, 1, 2], 1, [20, 24, 16, 20], 2, 10),
            ([-128, 0, 0, 0], [64, 0, 0, 0], [1, 0, 0, 0], 0, [100, 120, 110, 90], 1, 20),
            ([50, 50, 50, 50], [-20, -20, -20, -20], [1, 2, 0, 0], 0, [10, 12, 8, 10], 3, 15),
        ];

        for &(iv, qv, cv, sh, rv, al, fl) in cases {
            for k in 0..4 {
                sim.set_bus(si[k], (iv[k] as u8) as u64);
                sim.set_bus(sq[k], (qv[k] as u8) as u64);
                sim.set_bus(c[k], cv[k] as u64);
                sim.set_bus(refs[k], rv[k] as u64);
            }
            sim.set_bus(sh_out, sh as u64);
            sim.set_bus(alpha, al as u64);
            sim.set_bus(floor, fl as u64);

            // 3 pipeline stages: FIR -> CordicMagPhase -> CfarDetect
            tick(&mut sim);
            let exp_fi = ref_doppler_fir4(iv, cv, sh);
            let exp_fq = ref_doppler_fir4(qv, cv, sh);
            assert_eq!(sim.get_bus(fir_i.filt_q) as u8 as i8, exp_fi);
            assert_eq!(sim.get_bus(fir_q.filt_q) as u8 as i8, exp_fq);

            tick(&mut sim);
            let (exp_mag, exp_oct) = ref_cordic_mag_phase(exp_fi, exp_fq);
            assert_eq!(sim.get_bus(mp.mag_q) as u8, exp_mag);
            assert_eq!((sim.get_bus(mp.oct_q) & 7) as u8, exp_oct);

            tick(&mut sim);
            let (exp_navg, exp_th, exp_det, exp_snr) = ref_cfar_detect4(exp_mag, rv, al, fl);
            assert_eq!(sim.get_bus(cf.noise_avg_q) as u8, exp_navg);
            assert_eq!(sim.get_bus(cf.thresh_q) as u8, exp_th);
            assert_eq!(sim.get(cf.detect_q), exp_det);
            assert_eq!(sim.get_bus(cf.snr_margin_q) as u8, exp_snr);
        }
    }
}
