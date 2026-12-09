//! Layer 5w: Zero-Multiplier Full-Duplex Speech & Neural Audio Codec Front-End (`l5_audio_codec.rs`)!
//!
//! Hardware speech/audio front-end for Omni-Modal Foundation Models (`Whisper / Moshi / EnCodec /
//! SoundStream`) built in 100% pure static NMOS/PMOS CMOS (**0 hardware multipliers, 0 dividers,
//! 0 FFT twiddle LUT ROMs, 0 FPGA DSP48E2 slices!**):
//!
//! 1. **`Wht4SpectralFilter`**: Zero-multiplier audio pre-emphasis (`x[n] - (x[n-1] >>> 1)`) +
//!    4-point orthogonal Walsh-Hadamard Spectral Transform (`H4` butterfly). Formally SAT-proven
//!    exact involution **`H4(H4(x)) == 4 * x`** (perfect-reconstruction orthogonal filterbank!).
//! 2. **`RvqCodebookSearch4`**: Programmable 4-entry Neural Audio Codec Residual Vector Quantizer
//!    (`EnCodec / Moshi` discrete audio token encoder) computing exact 4-band L1 Manhattan distance
//!    argmin (`code_id_q`, `dist_min_q`) and saturating INT8 residual vector (`res0_q..res3_q`) for
//!    multi-stage RVQ cascading with ZERO multipliers!
//! 3. **`VadEnergyGate4`**: 1-cycle Voice Activity Detector (VAD) & Zero-Crossing Rate (`ZCR`)
//!    speech/silence discriminator pruning silent audio tokens in hardware!

use crate::l0_cmos::{and2, inv, xor2};
use crate::l1_datapath::{mux2_bus, mux4_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for signed INT8 saturating subtraction `sat8(a - c)`.
#[inline]
pub const fn ref_sat_sub8(a: i8, c: i8) -> i8 {
    let d = (a as i16) - (c as i16);
    if d > 127 {
        127
    } else if d < -128 {
        -128
    } else {
        d as i8
    }
}

/// Exact software reference for unshifted 4-point Walsh-Hadamard Transform (`H4 * x`).
/// Satisfies exact involution `ref_wht4_unshifted(ref_wht4_unshifted(x)) == 4 * x`!
#[inline]
pub const fn ref_wht4_unshifted(x: [i16; 4]) -> [i16; 4] {
    let a0 = x[0] + x[1];
    let a1 = x[0] - x[1];
    let a2 = x[2] + x[3];
    let a3 = x[2] - x[3];
    [a0 + a2, a0 - a2, a1 + a3, a1 - a3]
}

/// Exact software reference for `Wht4SpectralFilter` (optional pre-emphasis + normalized `H4 >>> 2`).
#[inline]
pub const fn ref_wht4_spectral(x: [i8; 4], pre_emph_en: bool) -> [i8; 4] {
    let pe = if pre_emph_en {
        [
            x[0],
            ref_sat_sub8(x[1], x[0] >> 1),
            ref_sat_sub8(x[2], x[1] >> 1),
            ref_sat_sub8(x[3], x[2] >> 1),
        ]
    } else {
        x
    };
    let y = ref_wht4_unshifted([pe[0] as i16, pe[1] as i16, pe[2] as i16, pe[3] as i16]);
    [
        (y[0] >> 2) as i8,
        (y[1] >> 2) as i8,
        (y[2] >> 2) as i8,
        (y[3] >> 2) as i8,
    ]
}

/// Exact software reference for `RvqCodebookSearch4` (L1 argmin + saturating INT8 residual).
#[inline]
pub const fn ref_rvq_search4(f: [i8; 4], cb: [[i8; 4]; 4]) -> (u8, u16, [i8; 4]) {
    let mut dists = [0u16; 4];
    let mut k = 0;
    while k < 4 {
        let mut d = 0u16;
        let mut i = 0;
        while i < 4 {
            let diff = (f[i] as i16) - (cb[k][i] as i16);
            d += diff.unsigned_abs();
            i += 1;
        }
        dists[k] = d;
        k += 1;
    }
    let (id01, d01) = if dists[0] <= dists[1] { (0u8, dists[0]) } else { (1u8, dists[1]) };
    let (id23, d23) = if dists[2] <= dists[3] { (2u8, dists[2]) } else { (3u8, dists[3]) };
    let (best_id, best_d) = if d01 <= d23 { (id01, d01) } else { (id23, d23) };
    let c = cb[best_id as usize];
    let res = [
        ref_sat_sub8(f[0], c[0]),
        ref_sat_sub8(f[1], c[1]),
        ref_sat_sub8(f[2], c[2]),
        ref_sat_sub8(f[3], c[3]),
    ];
    (best_id, best_d, res)
}

/// Exact software reference for `VadEnergyGate4` (`(energy, zcr, voice_active)`).
#[inline]
pub const fn ref_vad_energy_gate4(x: [i8; 4], vad_thresh: u8) -> (u8, u8, bool) {
    let mut l1 = 0u16;
    let mut i = 0;
    while i < 4 {
        l1 += (x[i] as i16).unsigned_abs();
        i += 1;
    }
    let energy = (l1 >> 2) as u8;
    let z0 = if (x[0] < 0) != (x[1] < 0) { 1u8 } else { 0u8 };
    let z1 = if (x[1] < 0) != (x[2] < 0) { 1u8 } else { 0u8 };
    let z2 = if (x[2] < 0) != (x[3] < 0) { 1u8 } else { 0u8 };
    let zcr = z0 + z1 + z2;
    (energy, zcr, energy >= vad_thresh)
}

/// Pure-CMOS signed INT8 saturating subtraction `sat8(a - c)`.
fn sat_sub8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let a9 = Bus::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], a.0[7],
    ]);
    let inv_c9 = Bus::new([
        inv(b, c.0[0]),
        inv(b, c.0[1]),
        inv(b, c.0[2]),
        inv(b, c.0[3]),
        inv(b, c.0[4]),
        inv(b, c.0[5]),
        inv(b, c.0[6]),
        inv(b, c.0[7]),
        inv(b, c.0[7]),
    ]);
    let d9 = RippleAdder::<9>::wire(b, a9, inv_c9, Signal::VDD).sum;
    let s8 = d9.0[8];
    let s7 = d9.0[7];
    let ns8 = inv(b, s8);
    let ns7 = inv(b, s7);
    let ov_pos = and2(b, ns8, s7);
    let ov_neg = and2(b, s8, ns7);
    let low8 = Bus::new(std::array::from_fn(|i| d9.0[i]));
    let cp = mux2_bus(b, ov_pos, low8, Bus::<8>::constant(0x7F));
    mux2_bus(b, ov_neg, cp, Bus::<8>::constant(0x80))
}

/// Pure-CMOS unsigned 8-bit `a >= c` comparator.
fn uge8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD).cout
}

/// Pure-CMOS unsigned 10-bit `a <= c` comparator (returns 1 iff `c >= a`).
fn ule10(b: &mut CircuitBuilder, a: Bus<10>, c: Bus<10>) -> Signal {
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    RippleAdder::<10>::wire(b, c, inv_a, Signal::VDD).cout
}

/// Pure-CMOS 2's complement negation of an 8-bit bus.
fn neg8(b: &mut CircuitBuilder, a: Bus<8>) -> Bus<8> {
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    RippleAdder::<8>::wire(b, inv_a, Bus::<8>::constant(0), Signal::VDD).sum
}

/// Pure-CMOS unsigned 8-bit `|a - c|` for signed INT8 inputs `a, c ∈ [-128, +127]` (`|a-c| ∈ 0..=255`).
fn abs_diff_i8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let a9 = Bus::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], a.0[7],
    ]);
    let inv_c9 = Bus::new([
        inv(b, c.0[0]),
        inv(b, c.0[1]),
        inv(b, c.0[2]),
        inv(b, c.0[3]),
        inv(b, c.0[4]),
        inv(b, c.0[5]),
        inv(b, c.0[6]),
        inv(b, c.0[7]),
        inv(b, c.0[7]),
    ]);
    let d9 = RippleAdder::<9>::wire(b, a9, inv_c9, Signal::VDD).sum;
    let inv_d8 = Bus::new(std::array::from_fn(|i| inv(b, d9.0[i])));
    let neg_d8 = RippleAdder::<8>::wire(b, inv_d8, Bus::<8>::constant(0), Signal::VDD).sum;
    let pos_d8 = Bus::new(std::array::from_fn(|i| d9.0[i]));
    mux2_bus(b, d9.0[8], pos_d8, neg_d8)
}

/// Pure-CMOS combinational 4-point unshifted Walsh-Hadamard Transform (`H4 * x`, 12-bit signed).
/// Exposed directly for formal SAT perfect-reconstruction proof `H4(H4(x)) == 4 * x`!
pub fn wire_wht4_unshifted_12(
    b: &mut CircuitBuilder,
    x: [Bus<12>; 4],
) -> [Bus<12>; 4] {
    let sub12 = |b: &mut CircuitBuilder, u: Bus<12>, v: Bus<12>| -> Bus<12> {
        let iv = Bus::new(std::array::from_fn(|i| inv(b, v.0[i])));
        RippleAdder::<12>::wire(b, u, iv, Signal::VDD).sum
    };
    let a0 = RippleAdder::<12>::wire(b, x[0], x[1], Signal::GND).sum;
    let a1 = sub12(b, x[0], x[1]);
    let a2 = RippleAdder::<12>::wire(b, x[2], x[3], Signal::GND).sum;
    let a3 = sub12(b, x[2], x[3]);

    let y0 = RippleAdder::<12>::wire(b, a0, a2, Signal::GND).sum;
    let y1 = sub12(b, a0, a2);
    let y2 = RippleAdder::<12>::wire(b, a1, a3, Signal::GND).sum;
    let y3 = sub12(b, a1, a3);
    [y0, y1, y2, y3]
}

silicon_module! {
    /// Zero-Multiplier Audio Pre-Emphasis + 4-Point Orthogonal Walsh-Hadamard Spectral Filter (`Wht4SpectralFilter`).
    pub module Wht4SpectralFilter (name = "wht4_spectral_filter") {
        inputs Wht4SpectralFilterIn {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            pre_emph_en: Signal,
            x0: Bus<8>,
            x1: Bus<8>,
            x2: Bus<8>,
            x3: Bus<8>,
        }
        outputs Wht4SpectralFilterOut {
            f0_q: Bus<8>,
            f1_q: Bus<8>,
            f2_q: Bus<8>,
            f3_q: Bus<8>,
        }
        build(b, inp) {
            let shr1 = |v: Bus<8>| {
                Bus::new([
                    v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[7],
                ])
            };
            let pe0 = inp.x0;
            let pe1_d = sat_sub8(b, inp.x1, shr1(inp.x0));
            let pe2_d = sat_sub8(b, inp.x2, shr1(inp.x1));
            let pe3_d = sat_sub8(b, inp.x3, shr1(inp.x2));

            let pe1 = mux2_bus(b, inp.pre_emph_en, inp.x1, pe1_d);
            let pe2 = mux2_bus(b, inp.pre_emph_en, inp.x2, pe2_d);
            let pe3 = mux2_bus(b, inp.pre_emph_en, inp.x3, pe3_d);

            let sext10 = |v: Bus<8>| {
                Bus::new([
                    v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[7], v.0[7],
                ])
            };
            let sub10 = |b: &mut CircuitBuilder, u: Bus<10>, v: Bus<10>| -> Bus<10> {
                let iv = Bus::new(std::array::from_fn(|i| inv(b, v.0[i])));
                RippleAdder::<10>::wire(b, u, iv, Signal::VDD).sum
            };

            let p0 = sext10(pe0);
            let p1 = sext10(pe1);
            let p2 = sext10(pe2);
            let p3 = sext10(pe3);

            let a0 = RippleAdder::<10>::wire(b, p0, p1, Signal::GND).sum;
            let a1 = sub10(b, p0, p1);
            let a2 = RippleAdder::<10>::wire(b, p2, p3, Signal::GND).sum;
            let a3 = sub10(b, p2, p3);

            let y0 = RippleAdder::<10>::wire(b, a0, a2, Signal::GND).sum;
            let y1 = sub10(b, a0, a2);
            let y2 = RippleAdder::<10>::wire(b, a1, a3, Signal::GND).sum;
            let y3 = sub10(b, a1, a3);

            let f0 = Bus::new(std::array::from_fn(|i| y0.0[i + 2]));
            let f1 = Bus::new(std::array::from_fn(|i| y1.0[i + 2]));
            let f2 = Bus::new(std::array::from_fn(|i| y2.0[i + 2]));
            let f3 = Bus::new(std::array::from_fn(|i| y3.0[i + 2]));

            let f0_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, f0).q;
            let f1_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, f1).q;
            let f2_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, f2).q;
            let f3_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, f3).q;

            Wht4SpectralFilterOut {
                f0_q,
                f1_q,
                f2_q,
                f3_q,
            }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier 4-Entry Neural Audio Codec Residual Vector Quantizer (`RvqCodebookSearch4`).
    pub module RvqCodebookSearch4 (name = "rvq_codebook_search4") {
        inputs RvqCodebookSearch4In {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            cb_we: Signal,
            cb_addr: Bus<2>,
            cb_v0: Bus<8>,
            cb_v1: Bus<8>,
            cb_v2: Bus<8>,
            cb_v3: Bus<8>,
            f0: Bus<8>,
            f1: Bus<8>,
            f2: Bus<8>,
            f3: Bus<8>,
        }
        outputs RvqCodebookSearch4Out {
            code_id_q: Bus<2>,
            dist_min_q: Bus<10>,
            res0_q: Bus<8>,
            res1_q: Bus<8>,
            res2_q: Bus<8>,
            res3_q: Bus<8>,
        }
        build(b, inp) {
            let dec = Decoder2::wire(b, inp.cb_addr).one_hot;
            let f = [inp.f0, inp.f1, inp.f2, inp.f3];
            let cb_in = [inp.cb_v0, inp.cb_v1, inp.cb_v2, inp.cb_v3];

            let mut cb = [[Bus::<8>::constant(0); 4]; 4];
            let mut d_q = [Bus::<10>::constant(0); 4];
            let mut sr_q = [[Bus::<8>::constant(0); 4]; 4];

            let zext10 = |v: Bus<8>| {
                Bus::new([
                    v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7],
                    Signal::GND, Signal::GND,
                ])
            };

            // Stage 1: Compute L1 distances + precomputed saturated residuals, then pipeline-register!
            for k in 0..4 {
                let we_k = and2(b, inp.cb_we, dec.0[k]);
                for i in 0..4 {
                    cb[k][i] = RegWe::<8>::wire(b, inp.clk, inp.rst_n, we_k, cb_in[i]).q;
                    let sr = sat_sub8(b, f[i], cb[k][i]);
                    sr_q[k][i] = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, sr).q;
                }
                let ad0 = abs_diff_i8(b, f[0], cb[k][0]);
                let ad1 = abs_diff_i8(b, f[1], cb[k][1]);
                let ad2 = abs_diff_i8(b, f[2], cb[k][2]);
                let ad3 = abs_diff_i8(b, f[3], cb[k][3]);
                let s01 = RippleAdder::<10>::wire(b, zext10(ad0), zext10(ad1), Signal::GND).sum;
                let s23 = RippleAdder::<10>::wire(b, zext10(ad2), zext10(ad3), Signal::GND).sum;
                let dist_k = RippleAdder::<10>::wire(b, s01, s23, Signal::GND).sum;
                d_q[k] = RegWe::<10>::wire(b, inp.clk, inp.rst_n, inp.en, dist_k).q;
            }

            // Stage 2: 2-level unsigned argmin tournament on registered d_q + 4:1 select on sr_q!
            let le01 = ule10(b, d_q[0], d_q[1]);
            let d01 = mux2_bus(b, le01, d_q[1], d_q[0]);
            let id01 = mux2_bus(b, le01, Bus::<2>::constant(1), Bus::<2>::constant(0));

            let le23 = ule10(b, d_q[2], d_q[3]);
            let d23 = mux2_bus(b, le23, d_q[3], d_q[2]);
            let id23 = mux2_bus(b, le23, Bus::<2>::constant(3), Bus::<2>::constant(2));

            let le_all = ule10(b, d01, d23);
            let dist_min = mux2_bus(b, le_all, d23, d01);
            let best_id = mux2_bus(b, le_all, id23, id01);

            // Select precomputed saturating INT8 residual vector (0 subtractors after argmin!)
            let mut res = [Bus::<8>::constant(0); 4];
            for i in 0..4 {
                res[i] = mux4_bus(b, best_id, [sr_q[0][i], sr_q[1][i], sr_q[2][i], sr_q[3][i]]);
            }

            let code_id_q = RegWe::<2>::wire(b, inp.clk, inp.rst_n, inp.en, best_id).q;
            let dist_min_q = RegWe::<10>::wire(b, inp.clk, inp.rst_n, inp.en, dist_min).q;
            let res0_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, res[0]).q;
            let res1_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, res[1]).q;
            let res2_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, res[2]).q;
            let res3_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, res[3]).q;

            RvqCodebookSearch4Out {
                code_id_q,
                dist_min_q,
                res0_q,
                res1_q,
                res2_q,
                res3_q,
            }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier Voice Activity Detector & Zero-Crossing Rate Discriminator (`VadEnergyGate4`).
    pub module VadEnergyGate4 (name = "vad_energy_gate4") {
        inputs VadEnergyGate4In {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            x0: Bus<8>,
            x1: Bus<8>,
            x2: Bus<8>,
            x3: Bus<8>,
            vad_thresh: Bus<8>,
        }
        outputs VadEnergyGate4Out {
            energy_q: Bus<8>,
            zcr_q: Bus<2>,
            voice_active_q: Signal,
        }
        build(b, inp) {
            let abs8 = |b: &mut CircuitBuilder, x: Bus<8>| -> Bus<8> {
                let nx = neg8(b, x);
                mux2_bus(b, x.0[7], x, nx)
            };
            let zext10 = |x: Bus<8>| {
                Bus::new([
                    x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7],
                    Signal::GND, Signal::GND,
                ])
            };
            let a0 = abs8(b, inp.x0);
            let a1 = abs8(b, inp.x1);
            let a2 = abs8(b, inp.x2);
            let a3 = abs8(b, inp.x3);
            let s01 = RippleAdder::<10>::wire(b, zext10(a0), zext10(a1), Signal::GND).sum;
            let s23 = RippleAdder::<10>::wire(b, zext10(a2), zext10(a3), Signal::GND).sum;
            let tot = RippleAdder::<10>::wire(b, s01, s23, Signal::GND).sum;
            let energy = Bus::new(std::array::from_fn(|i| tot.0[i + 2]));

            // 3-bit popcount of adjacent sign flips via 1 single FullAdder!
            let z0 = xor2(b, inp.x0.0[7], inp.x1.0[7]);
            let z1 = xor2(b, inp.x1.0[7], inp.x2.0[7]);
            let z2 = xor2(b, inp.x2.0[7], inp.x3.0[7]);
            let zfa = RippleAdder::<1>::wire(b, Bus::new([z0]), Bus::new([z1]), z2);
            let zcr = Bus::new([zfa.sum.0[0], zfa.cout]);

            let active = uge8(b, energy, inp.vad_thresh);

            let energy_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, energy).q;
            let zcr_q = RegWe::<2>::wire(b, inp.clk, inp.rst_n, inp.en, zcr).q;
            let voice_active_q =
                RegWe::<1>::wire(b, inp.clk, inp.rst_n, inp.en, Bus::new([active])).q.0[0];

            VadEnergyGate4Out {
                energy_q,
                zcr_q,
                voice_active_q,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wht4_spectral_filter_and_vad_bit_exact() {
        let mut b = CircuitBuilder::new("test_wht4_vad");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let pe = b.input("pe");
        let x0 = b.input_bus::<8>("x0");
        let x1 = b.input_bus::<8>("x1");
        let x2 = b.input_bus::<8>("x2");
        let x3 = b.input_bus::<8>("x3");
        let vth = b.input_bus::<8>("vth");

        let wht = Wht4SpectralFilter::wire(&mut b, clk, rst_n, en, pe, x0, x1, x2, x3);
        let vad = VadEnergyGate4::wire(&mut b, clk, rst_n, en, x0, x1, x2, x3, vth);
        b.output_bus("f0_q", wht.f0_q);
        b.output_bus("f1_q", wht.f1_q);
        b.output_bus("f2_q", wht.f2_q);
        b.output_bus("f3_q", wht.f3_q);
        b.output_bus("energy_q", vad.energy_q);
        b.output_bus("zcr_q", vad.zcr_q);
        b.output("voice_active_q", vad.voice_active_q);
        let c = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |s: &mut FastSiliconSim| {
            s.set_input(clk, false);
            s.settle();
            s.set_input(clk, true);
            s.settle();
            s.set_input(clk, false);
            s.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        for (xv, pre, th) in [
            ([80i8, 80, -80, -80], false, 40u8),
            ([64, -64, 64, -64], true, 50),
            ([-128, 127, -128, 127], false, 120),
            ([4, -2, 3, -1], true, 16),
        ] {
            sim.set_input(pe, pre);
            sim.set_bus(x0, xv[0] as u8 as u64);
            sim.set_bus(x1, xv[1] as u8 as u64);
            sim.set_bus(x2, xv[2] as u8 as u64);
            sim.set_bus(x3, xv[3] as u8 as u64);
            sim.set_bus(vth, th as u64);
            tick(&mut sim);

            let ef = ref_wht4_spectral(xv, pre);
            assert_eq!(sim.get_bus(wht.f0_q) as u8 as i8, ef[0]);
            assert_eq!(sim.get_bus(wht.f1_q) as u8 as i8, ef[1]);
            assert_eq!(sim.get_bus(wht.f2_q) as u8 as i8, ef[2]);
            assert_eq!(sim.get_bus(wht.f3_q) as u8 as i8, ef[3]);

            let (ee, ez, ea) = ref_vad_energy_gate4(xv, th);
            assert_eq!(sim.get_bus(vad.energy_q) as u8, ee);
            assert_eq!(sim.get_bus(vad.zcr_q) as u8, ez);
            assert_eq!(sim.get(vad.voice_active_q), ea);
        }
    }

    #[test]
    fn rvq_codebook_search4_bit_exact() {
        let mut b = CircuitBuilder::new("test_rvq4");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let cb_we = b.input("cb_we");
        let cb_addr = b.input_bus::<2>("cb_addr");
        let cv: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("cv{i}")));
        let fv: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("fv{i}")));

        let rvq = RvqCodebookSearch4::wire(
            &mut b, clk, rst_n, en, cb_we, cb_addr, cv[0], cv[1], cv[2], cv[3], fv[0], fv[1],
            fv[2], fv[3],
        );
        b.output_bus("code_id_q", rvq.code_id_q);
        b.output_bus("dist_min_q", rvq.dist_min_q);
        b.output_bus("res0_q", rvq.res0_q);
        b.output_bus("res1_q", rvq.res1_q);
        b.output_bus("res2_q", rvq.res2_q);
        b.output_bus("res3_q", rvq.res3_q);
        let c = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |s: &mut FastSiliconSim| {
            s.set_input(clk, false);
            s.settle();
            s.set_input(clk, true);
            s.settle();
            s.set_input(clk, false);
            s.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        sim.set_input(cb_we, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        let cb: [[i8; 4]; 4] = [
            [80, 0, 0, 0],     // DC / Low pitch
            [0, 80, 0, 0],     // Low-Mid formant
            [0, 0, 80, 0],     // High-freq sibilant
            [-60, 40, -20, 10], // Mixed vocal burst
        ];
        sim.set_input(cb_we, true);
        for k in 0..4 {
            sim.set_bus(cb_addr, k as u64);
            for i in 0..4 {
                sim.set_bus(cv[i], cb[k][i] as u8 as u64);
            }
            tick(&mut sim);
        }
        sim.set_input(cb_we, false);
        sim.set_input(en, true);

        for query in [
            [75i8, 4, -3, 2],
            [-5, 88, 2, -6],
            [-55, 36, -15, 14],
            [10, -10, 92, -4],
        ] {
            for i in 0..4 {
                sim.set_bus(fv[i], query[i] as u8 as u64);
            }
            // 2-stage pipelined RVQ: tick 1 latches Stage-1 (d_q, sr_q); tick 2 latches Stage-2 outputs
            tick(&mut sim);
            tick(&mut sim);
            let (eid, edist, eres) = ref_rvq_search4(query, cb);
            assert_eq!(sim.get_bus(rvq.code_id_q) as u8, eid);
            assert_eq!(sim.get_bus(rvq.dist_min_q) as u16, edist);
            assert_eq!(sim.get_bus(rvq.res0_q) as u8 as i8, eres[0]);
            assert_eq!(sim.get_bus(rvq.res1_q) as u8 as i8, eres[1]);
            assert_eq!(sim.get_bus(rvq.res2_q) as u8 as i8, eres[2]);
            assert_eq!(sim.get_bus(rvq.res3_q) as u8 as i8, eres[3]);
        }
    }
}
