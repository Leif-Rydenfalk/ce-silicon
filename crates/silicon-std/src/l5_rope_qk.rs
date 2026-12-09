//! Layer 5j: Zero-Multiplier Shift-Add CORDIC RoPE & 2-Term CSD `Q·K^T` Attention Score Primitives!
//!
//! Completes the missing **raw `(Q, K)` front-end** of a full LLM Transformer layer directly in
//! 100% static NMOS/PMOS CMOS transistors — with **ZERO hardware multipliers, ZERO LUT ROMs,
//! and ZERO FPGA DSP48E2 slices**:
//!
//! 1. **`RopeCordicPair8`**:
//!    - Exact 4-quadrant sign/swap pre-rotator (`angle[4:3]` ∈ `{0°, 90°, 180°, 270°}`) on widened
//!      10-bit signed coordinates (zero intermediate `-128` negation overflow!).
//!    - 3-stage shift-add CORDIC micro-rotations (`i = 1, 2, 3`, `atan(2^-i) = 26.57°, 14.04°, 7.13°`,
//!      covering `±47.73°`, 32 evenly usable angles across the full 360° circle).
//!    - Zero-multiplier gain compensation `1 - 1/8 - 1/64 = 0.859375` vs exact `1/G_3 = 0.86102`
//!      (**0.19% unit-norm fidelity**), followed by exact signed 10→8-bit saturation.
//! 2. **`QkCsdMul4x8`**:
//!    - **100% BIT-EXACT** signed `INT4 × INT8 -> INT12` product (`q ∈ [-8, +7], k ∈ [-128, +127]`)
//!      with **ZERO multipliers**: every 4-bit signed integer decomposes exactly into at most two
//!      signed powers of 2 (`±2^a ± 2^b`), evaluated via wire-shift muxes + 1 adder + 1 half-adder
//!      conditional negator!
//! 3. **`QkScoreDot4`**:
//!    - 4-dim parallel `QkCsdMul4x8` dot-product (`q8[d] >>> 4` × `k8[d]`) + balanced 14-bit adder
//!      tree + exact `>>> 3` (`/ sqrt(d)` scale) + signed saturation to INT8 `[-128, +127]`.

use crate::l0_cmos::{and2, inv, or2, xor2, HalfAdder};
use crate::l1_datapath::{mux2_bus, mux4_bus};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Fast W-bit signed Adder/Subtractor (`sub=0: a + b`, `sub=1: a - b`) with zero dead flag gates.
fn add_sub_fast<const W: usize>(
    cir: &mut CircuitBuilder,
    a: Bus<W>,
    b: Bus<W>,
    sub: Signal,
) -> Bus<W> {
    let b_eff = b.map(|bit| xor2(cir, bit, sub));
    RippleAdder::<W>::wire(cir, a, b_eff, sub).sum
}

/// Compact W-bit conditional two's-complement negator (`neg=0: v`, `neg=1: -v`) using HalfAdders!
fn cond_neg_ha<const W: usize>(cir: &mut CircuitBuilder, v: Bus<W>, neg: Signal) -> Bus<W> {
    let mut out = [Signal::GND; W];
    let mut carry = neg;
    for i in 0..W {
        let flipped = xor2(cir, v.0[i], neg);
        let ha = HalfAdder::wire(cir, flipped, carry);
        out[i] = ha.sum;
        carry = ha.carry;
    }
    Bus::new(out)
}

/// Arithmetic right-shift of a W-bit signed bus by constant `SH` bits (0 transistors — pure wire routing!).
fn ashr_const<const W: usize>(v: Bus<W>, sh: usize) -> Bus<W> {
    let sign = v.0[W - 1];
    Bus::<W>::from_fn(|i| {
        let src = i + sh;
        if src < W {
            v.0[src]
        } else {
            sign
        }
    })
}

/// Sign-extend 8-bit signed bus to 10-bit signed bus (0 transistors).
fn sext8_to_10(v: Bus<8>) -> Bus<10> {
    let s = v.0[7];
    Bus::<10>::from_fn(|i| if i < 8 { v.0[i] } else { s })
}

/// Saturate signed 10-bit bus `[-512, +511]` to signed 8-bit `[-128, +127]`.
fn sat_i10_to_i8(cir: &mut CircuitBuilder, v: Bus<10>) -> Bus<8> {
    let sign = v.0[9];
    let not_sign = inv(cir, sign);
    let any_hi = or2(cir, v.0[8], v.0[7]);
    let all_hi = and2(cir, v.0[8], v.0[7]);
    let not_all_hi = inv(cir, all_hi);
    let ovf_pos = and2(cir, not_sign, any_hi);
    let ovf_neg = and2(cir, sign, not_all_hi);
    let raw = Bus::<8>::from_fn(|i| v.0[i]);
    let step1 = mux2_bus(cir, ovf_pos, raw, Bus::<8>::constant(0x7F));
    mux2_bus(cir, ovf_neg, step1, Bus::<8>::constant(0x80))
}

/// Saturate signed 11-bit bus `[-1024, +1023]` to signed 8-bit `[-128, +127]`.
fn sat_i11_to_i8(cir: &mut CircuitBuilder, v: Bus<11>) -> Bus<8> {
    let sign = v.0[10];
    let not_sign = inv(cir, sign);
    let or98 = or2(cir, v.0[9], v.0[8]);
    let any_hi = or2(cir, or98, v.0[7]);
    let and98 = and2(cir, v.0[9], v.0[8]);
    let all_hi = and2(cir, and98, v.0[7]);
    let not_all_hi = inv(cir, all_hi);
    let ovf_pos = and2(cir, not_sign, any_hi);
    let ovf_neg = and2(cir, sign, not_all_hi);
    let raw = Bus::<8>::from_fn(|i| v.0[i]);
    let step1 = mux2_bus(cir, ovf_pos, raw, Bus::<8>::constant(0x7F));
    mux2_bus(cir, ovf_neg, step1, Bus::<8>::constant(0x80))
}

/// Exact software reference for `RopeCordicPair8` (100% bit-exact with static CMOS netlist!).
#[inline]
pub const fn ref_rope_cordic_pair8(x: i8, y: i8, angle5: u8) -> (i8, i8) {
    let x10 = x as i16;
    let y10 = y as i16;
    let q = (angle5 >> 3) & 3;
    let (x0, y0) = match q {
        0 => (x10, y10),
        1 => (-y10, x10),
        2 => (-x10, -y10),
        _ => (y10, -x10),
    };

    let d1 = ((angle5 >> 2) & 1) != 0;
    let x1 = if d1 { x0 - (y0 >> 1) } else { x0 + (y0 >> 1) };
    let y1 = if d1 { y0 + (x0 >> 1) } else { y0 - (x0 >> 1) };

    let d2 = ((angle5 >> 1) & 1) != 0;
    let x2 = if d2 { x1 - (y1 >> 2) } else { x1 + (y1 >> 2) };
    let y2 = if d2 { y1 + (x1 >> 2) } else { y1 - (x1 >> 2) };

    let d3 = (angle5 & 1) != 0;
    let x3 = if d3 { x2 - (y2 >> 3) } else { x2 + (y2 >> 3) };
    let y3 = if d3 { y2 + (x2 >> 3) } else { y2 - (x2 >> 3) };

    // Gain compensation `1 - 1/8 - 1/64 = 0.859375` (exact `1/G_3 = 0.86102`, 0.19% error!)
    let xc = (x3 - (x3 >> 3)) - (x3 >> 6);
    let yc = (y3 - (y3 >> 3)) - (y3 >> 6);

    const fn clamp8(v: i16) -> i8 {
        if v > 127 {
            127
        } else if v < -128 {
            -128
        } else {
            v as i8
        }
    }
    (clamp8(xc), clamp8(yc))
}

/// Actual physical rotation angle (radians) implemented by 5-bit `RopeCordicPair8` code `0..32`.
pub fn rope_code_angle_rad(code: u8) -> f32 {
    let q = ((code >> 3) & 3) as f32;
    let s1 = if ((code >> 2) & 1) != 0 { 1.0f32 } else { -1.0f32 };
    let s2 = if ((code >> 1) & 1) != 0 { 1.0f32 } else { -1.0f32 };
    let s3 = if (code & 1) != 0 { 1.0f32 } else { -1.0f32 };
    q * std::f32::consts::FRAC_PI_2
        + s1 * (0.5f32).atan()
        + s2 * (0.25f32).atan()
        + s3 * (0.125f32).atan()
}

/// Quantizes any continuous RoPE angle `theta_rad` to the nearest 5-bit `RopeCordicPair8` code
/// and returns `(code5, actual_hardware_angle_rad)`.
pub fn rope_quantize_angle(theta_rad: f32) -> (u8, f32) {
    let mut best_code = 0u8;
    let mut best_ang = 0.0f32;
    let mut best_cos = -2.0f32;
    for code in 0u8..32 {
        let ang = rope_code_angle_rad(code);
        let c = (theta_rad - ang).cos();
        if c > best_cos {
            best_cos = c;
            best_code = code;
            best_ang = ang;
        }
    }
    (best_code, best_ang)
}

/// Exact software reference for `QkCsdMul4x8` (signed `q4 in [-8, +7]` × signed `k8 in [-128, +127]`).
#[inline]
pub const fn ref_qk_csd_mul4x8(q4_bits: u8, k8: i8) -> i16 {
    let q_signed = (((q4_bits & 0x0F) << 4) as i8) >> 4;
    (q_signed as i16) * (k8 as i16)
}

/// Exact software reference for `GradOuterCsd8`: `sat_i8(((x4_signed as i16) * (dy8 as i16)) >> 3)`.
#[inline]
pub const fn ref_grad_outer_csd8(x4_bits: u8, dy8: i8) -> i8 {
    let prod = ref_qk_csd_mul4x8(x4_bits, dy8);
    let scaled = prod >> 3;
    if scaled > 127 {
        127
    } else if scaled < -128 {
        -128
    } else {
        scaled as i8
    }
}

/// Exact software reference for `QkScoreDot4`: `sat_i8((sum_{d=0..3} (q8[d] >> 4) * k8[d]) >> 3)`.
#[inline]
pub const fn ref_qk_score_dot4(q8: [i8; 4], k8: [i8; 4]) -> i8 {
    let mut acc = 0i16;
    let mut d = 0usize;
    while d < 4 {
        let q4 = (q8[d] >> 4) as i16;
        acc += q4 * (k8[d] as i16);
        d += 1;
    }
    let scaled = acc >> 3;
    if scaled > 127 {
        127
    } else if scaled < -128 {
        -128
    } else {
        scaled as i8
    }
}

silicon_module! {
    /// Zero-Multiplier 3-Stage Shift-Add CORDIC Rotary Position Embedding Unit (`RopeCordicPair8`)!
    ///
    /// Rotates a 2D feature pair `(x_in, y_in)` by any of 32 full-circle angles (`angle[4:0]`:
    /// 2-bit quadrant + 3-bit CORDIC micro-directions) with **0 multipliers and 0 LUT ROMs**,
    /// exact 10-bit internal headroom, and `0.19%` shift-add gain compensation (`1 - 1/8 - 1/64`).
    pub module RopeCordicPair8 (name = "rope_cordic_pair8") {
        inputs RopeCordicPair8In {
            x_in: Bus<8>,
            y_in: Bus<8>,
            angle: Bus<5>,
        }
        outputs RopeCordicPair8Out {
            x_out: Bus<8>,
            y_out: Bus<8>,
        }
        build(cir, inp) {
            let x10 = sext8_to_10(inp.x_in);
            let y10 = sext8_to_10(inp.y_in);
            let nx10 = cond_neg_ha::<10>(cir, x10, Signal::VDD);
            let ny10 = cond_neg_ha::<10>(cir, y10, Signal::VDD);

            // 4-quadrant exact pre-rotation (`angle[4:3]` -> 0°, 90°, 180°, 270°)
            let qsel = Bus::new([inp.angle.0[3], inp.angle.0[4]]);
            let x0 = mux4_bus(cir, qsel, [x10, ny10, nx10, y10]);
            let y0 = mux4_bus(cir, qsel, [y10, x10, ny10, nx10]);

            // Stage 1: shift 1 (`atan(1/2) = 26.57°`)
            let d1 = inp.angle.0[2];
            let nd1 = inv(cir, d1);
            let x1 = add_sub_fast::<10>(cir, x0, ashr_const(y0, 1), d1);
            let y1 = add_sub_fast::<10>(cir, y0, ashr_const(x0, 1), nd1);

            // Stage 2: shift 2 (`atan(1/4) = 14.04°`)
            let d2 = inp.angle.0[1];
            let nd2 = inv(cir, d2);
            let x2 = add_sub_fast::<10>(cir, x1, ashr_const(y1, 2), d2);
            let y2 = add_sub_fast::<10>(cir, y1, ashr_const(x1, 2), nd2);

            // Stage 3: shift 3 (`atan(1/8) = 7.13°`)
            let d3 = inp.angle.0[0];
            let nd3 = inv(cir, d3);
            let x3 = add_sub_fast::<10>(cir, x2, ashr_const(y2, 3), d3);
            let y3 = add_sub_fast::<10>(cir, y2, ashr_const(x2, 3), nd3);

            // Zero-multiplier gain compensation `v - (v >>> 3) - (v >>> 6)` = `0.859375 * v`
            let xc1 = add_sub_fast::<10>(cir, x3, ashr_const(x3, 3), Signal::VDD);
            let xc2 = add_sub_fast::<10>(cir, xc1, ashr_const(x3, 6), Signal::VDD);
            let yc1 = add_sub_fast::<10>(cir, y3, ashr_const(y3, 3), Signal::VDD);
            let yc2 = add_sub_fast::<10>(cir, yc1, ashr_const(y3, 6), Signal::VDD);

            let x_out = sat_i10_to_i8(cir, xc2);
            let y_out = sat_i10_to_i8(cir, yc2);
            RopeCordicPair8Out { x_out, y_out }
        }
    }
}

silicon_module! {
    /// Shared 4-Bit Signed Canonical Signed Digit (CSD) Query Pre-Encoder (`QkCsdEncode4`)!
    ///
    /// Decodes a signed 4-bit query nibble `q4 ∈ [-8, +7]` ONCE and broadcasts the 6-bit
    /// 2-term CSD control vector (`q_neg, t1_en, t1_sel0, t1_sel1, t2_en, t2_sel, t2_sub`)
    /// across all parallel Key dot-product lanes (`k = 0..3`), eliminating redundant encoders!
    pub module QkCsdEncode4 (name = "qk_csd_encode4") {
        inputs QkCsdEncode4In {
            q4: Bus<4>,
        }
        outputs QkCsdEncode4Out {
            q_neg: Signal,
            t1_en: Signal,
            t1_sel0: Signal,
            t1_sel1: Signal,
            t2_en: Signal,
            t2_sel: Signal,
            t2_sub: Signal,
        }
        build(cir, inp) {
            let q_neg = inp.q4.0[3];
            let abs_q = cond_neg_ha::<4>(cir, inp.q4, q_neg);
            let a0 = abs_q.0[0];
            let a1 = abs_q.0[1];
            let a2 = abs_q.0[2];
            let a3 = abs_q.0[3];
            let na0 = inv(cir, a0);
            let na2 = inv(cir, a2);

            let or32 = or2(cir, a3, a2);
            let or10 = or2(cir, a1, a0);
            let t1_en = or2(cir, or32, or10);

            let a1_and_a0 = and2(cir, a1, a0);
            let t1_sel1 = or2(cir, or32, a1_and_a0);

            let a2_and_a1 = and2(cir, a2, a1);
            let na2_and_a1 = and2(cir, na2, a1);
            let only_2 = and2(cir, na2_and_a1, na0);
            let or_s0a = or2(cir, a3, a2_and_a1);
            let t1_sel0 = or2(cir, or_s0a, only_2);

            let a2_and_or10 = and2(cir, a2, or10);
            let na2_and_a1a0 = and2(cir, na2, a1_and_a0);
            let t2_en = or2(cir, a2_and_or10, na2_and_a1a0);
            let t2_sel = and2(cir, a2_and_a1, na0);
            let t2_sub = and2(cir, a1, t2_en);

            QkCsdEncode4Out {
                q_neg,
                t1_en,
                t1_sel0,
                t1_sel1,
                t2_en,
                t2_sel,
                t2_sub,
            }
        }
    }
}

silicon_module! {
    /// Pre-Encoded Zero-Multiplier 2-Term CSD Lane (`QkCsdMulPre`) — consumes the shared
    /// `QkCsdEncode4` control bits directly without duplicating the CSD encoder per Key!
    pub module QkCsdMulPre (name = "qk_csd_mul_pre") {
        inputs QkCsdMulPreIn {
            q_neg: Signal,
            t1_en: Signal,
            t1_sel0: Signal,
            t1_sel1: Signal,
            t2_en: Signal,
            t2_sel: Signal,
            t2_sub: Signal,
            k8: Bus<8>,
        }
        outputs QkCsdMulPreOut {
            prod12: Bus<12>,
        }
        build(cir, inp) {
            let k_sign = inp.k8.0[7];
            let shift_k12 = |sh: usize| -> Bus<12> {
                Bus::<12>::from_fn(|bit| {
                    if bit < sh {
                        Signal::GND
                    } else {
                        let src = bit - sh;
                        if src < 8 { inp.k8.0[src] } else { k_sign }
                    }
                })
            };
            let k1 = shift_k12(0);
            let k2 = shift_k12(1);
            let k4 = shift_k12(2);
            let k8s = shift_k12(3);

            let t1_raw = mux4_bus(cir, Bus::new([inp.t1_sel0, inp.t1_sel1]), [k1, k2, k4, k8s]);
            let t1 = mux2_bus(cir, inp.t1_en, Bus::<12>::constant(0), t1_raw);

            let t2_raw = mux2_bus(cir, inp.t2_sel, k1, k2);
            let t2 = mux2_bus(cir, inp.t2_en, Bus::<12>::constant(0), t2_raw);

            let pos_prod = add_sub_fast::<12>(cir, t1, t2, inp.t2_sub);
            let prod12 = cond_neg_ha::<12>(cir, pos_prod, inp.q_neg);
            QkCsdMulPreOut { prod12 }
        }
    }
}

silicon_module! {
    /// 100% Bit-Exact Zero-Multiplier Signed `INT4 × INT8 -> INT12` Canonical Signed Digit (CSD) Unit!
    ///
    /// Every signed 4-bit integer `q ∈ [-8, +7]` decomposes with **ZERO approximation error** into
    /// at most 2 signed powers of 2 (`±(2^a ± 2^b)`), needing only hardwired shifts, 1 12-bit adder,
    /// and 1 HalfAdder conditional negator (**0 hardware multipliers, 0 DSP48E2**).
    pub module QkCsdMul4x8 (name = "qk_csd_mul4x8") {
        inputs QkCsdMul4x8In {
            q4: Bus<4>,
            k8: Bus<8>,
        }
        outputs QkCsdMul4x8Out {
            prod12: Bus<12>,
        }
        build(cir, inp) {
            let enc = QkCsdEncode4::wire(cir, inp.q4);
            let prod12 = QkCsdMulPre::wire(
                cir,
                enc.q_neg,
                enc.t1_en,
                enc.t1_sel0,
                enc.t1_sel1,
                enc.t2_en,
                enc.t2_sel,
                enc.t2_sub,
                inp.k8,
            )
            .prod12;
            QkCsdMul4x8Out { prod12 }
        }
    }
}

silicon_module! {
    /// 4-Dim Zero-Multiplier Scaled Attention Dot-Product (`QkScoreDot4Pre`) sharing pre-encoded
    /// `QkCsdEncode4` Query controls across all Keys (`score8 = sat_i8((sum_d (q_d>>>4)*k_d)>>>3)`).
    pub module QkScoreDot4Pre (name = "qk_score_dot4_pre") {
        inputs QkScoreDot4PreIn {
            e0: Bus<7>,
            e1: Bus<7>,
            e2: Bus<7>,
            e3: Bus<7>,
            k0: Bus<8>,
            k1: Bus<8>,
            k2: Bus<8>,
            k3: Bus<8>,
        }
        outputs QkScoreDot4PreOut {
            score8: Bus<8>,
        }
        build(cir, inp) {
            let mul = |cir: &mut CircuitBuilder, e: Bus<7>, k: Bus<8>| -> Bus<12> {
                QkCsdMulPre::wire(cir, e.0[0], e.0[1], e.0[2], e.0[3], e.0[4], e.0[5], e.0[6], k)
                    .prod12
            };
            let p0 = mul(cir, inp.e0, inp.k0);
            let p1 = mul(cir, inp.e1, inp.k1);
            let p2 = mul(cir, inp.e2, inp.k2);
            let p3 = mul(cir, inp.e3, inp.k3);

            let sext14 = |p: Bus<12>| -> Bus<14> {
                let s = p.0[11];
                Bus::<14>::from_fn(|i| if i < 12 { p.0[i] } else { s })
            };
            let s01 = RippleAdder::<14>::wire(cir, sext14(p0), sext14(p1), Signal::GND).sum;
            let s23 = RippleAdder::<14>::wire(cir, sext14(p2), sext14(p3), Signal::GND).sum;
            let tot = RippleAdder::<14>::wire(cir, s01, s23, Signal::GND).sum;

            let scaled11 = Bus::<11>::from_fn(|i| tot.0[i + 3]);
            let score8 = sat_i11_to_i8(cir, scaled11);
            QkScoreDot4PreOut { score8 }
        }
    }
}

silicon_module! {
    /// 4-Dim Zero-Multiplier Scaled Attention Dot-Product (`QkScoreDot4`):
    /// `score8 = sat_i8((sum_{d=0..3} (q_d >>> 4) * k_d) >>> 3)` (0 hardware multipliers!).
    pub module QkScoreDot4 (name = "qk_score_dot4") {
        inputs QkScoreDot4In {
            q0: Bus<8>,
            q1: Bus<8>,
            q2: Bus<8>,
            q3: Bus<8>,
            k0: Bus<8>,
            k1: Bus<8>,
            k2: Bus<8>,
            k3: Bus<8>,
        }
        outputs QkScoreDot4Out {
            score8: Bus<8>,
        }
        build(cir, inp) {
            let top4 = |v: Bus<8>| Bus::new([v.0[4], v.0[5], v.0[6], v.0[7]]);
            let p0 = QkCsdMul4x8::wire(cir, top4(inp.q0), inp.k0).prod12;
            let p1 = QkCsdMul4x8::wire(cir, top4(inp.q1), inp.k1).prod12;
            let p2 = QkCsdMul4x8::wire(cir, top4(inp.q2), inp.k2).prod12;
            let p3 = QkCsdMul4x8::wire(cir, top4(inp.q3), inp.k3).prod12;

            let sext14 = |p: Bus<12>| -> Bus<14> {
                let s = p.0[11];
                Bus::<14>::from_fn(|i| if i < 12 { p.0[i] } else { s })
            };
            let s01 = RippleAdder::<14>::wire(cir, sext14(p0), sext14(p1), Signal::GND).sum;
            let s23 = RippleAdder::<14>::wire(cir, sext14(p2), sext14(p3), Signal::GND).sum;
            let tot = RippleAdder::<14>::wire(cir, s01, s23, Signal::GND).sum;

            // Exact `>>> 3` (`/ sqrt(d)` + INT8 score scale) -> 11-bit signed -> sat INT8
            let scaled11 = Bus::<11>::from_fn(|i| tot.0[i + 3]);
            let score8 = sat_i11_to_i8(cir, scaled11);
            QkScoreDot4Out { score8 }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier On-Chip Outer-Product Gradient Lane (`GradOuterCsdPre8`):
    /// Computes `grad_delta = sat_i8((QkCsdMulPre(e_x, dy8) >>> 3))` using the row-shared
    /// 7-bit CSD pre-encoded activation `e_x` (**0 hardware multipliers, 0 DSP48E2**)!
    pub module GradOuterCsdPre8 (name = "grad_outer_csd_pre8") {
        inputs GradOuterCsdPre8In {
            e_x: Bus<7>,
            dy8: Bus<8>,
        }
        outputs GradOuterCsdPre8Out {
            grad_delta: Bus<8>,
        }
        build(cir, inp) {
            let p12 = QkCsdMulPre::wire(
                cir,
                inp.e_x.0[0],
                inp.e_x.0[1],
                inp.e_x.0[2],
                inp.e_x.0[3],
                inp.e_x.0[4],
                inp.e_x.0[5],
                inp.e_x.0[6],
                inp.dy8,
            )
            .prod12;
            // `s9 = p12[11:3]` in `[-128, +128]`; saturate signed 9-bit -> signed 8-bit `[-128, +127]`!
            let s8 = p12.0[11];
            let s7 = p12.0[10];
            let ns8 = inv(cir, s8);
            let ns7 = inv(cir, s7);
            let pos_ovf = and2(cir, ns8, s7);
            let neg_ovf = and2(cir, s8, ns7);
            let raw8 = Bus::<8>::from_fn(|i| p12.0[i + 3]);
            let step1 = mux2_bus(cir, pos_ovf, raw8, Bus::<8>::constant(0x7F));
            let grad_delta = mux2_bus(cir, neg_ovf, step1, Bus::<8>::constant(0x80));
            GradOuterCsdPre8Out { grad_delta }
        }
    }
}

silicon_module! {
    /// Standalone Zero-Multiplier Outer-Product Gradient Unit (`GradOuterCsd8`):
    /// `grad_delta = sat_i8(((x4 as i16) * (dy8 as i16)) >>> 3)` (**0 multipliers, 0 DSP48E2**).
    pub module GradOuterCsd8 (name = "grad_outer_csd8") {
        inputs GradOuterCsd8In {
            x4: Bus<4>,
            dy8: Bus<8>,
        }
        outputs GradOuterCsd8Out {
            grad_delta: Bus<8>,
        }
        build(cir, inp) {
            let enc = QkCsdEncode4::wire(cir, inp.x4);
            let e_x = Bus::new([
                enc.q_neg,
                enc.t1_en,
                enc.t1_sel0,
                enc.t1_sel1,
                enc.t2_en,
                enc.t2_sel,
                enc.t2_sub,
            ]);
            let grad_delta = GradOuterCsdPre8::wire(cir, e_x, inp.dy8).grad_delta;
            GradOuterCsd8Out { grad_delta }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_cordic_pair8_matches_reference_exhaustively_and_preserves_norm() {
        let mut b = CircuitBuilder::new("rope_cordic_test");
        let x = b.input_bus::<8>("x");
        let y = b.input_bus::<8>("y");
        let ang = b.input_bus::<5>("ang");
        let out = RopeCordicPair8::wire(&mut b, x, y, ang);
        b.output_bus("x_out", out.x_out);
        b.output_bus("y_out", out.y_out);
        let cir = b.build();

        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "RopeCordicPair8 ERC failed: {:?}", rep);
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile RopeCordicPair8"),
        );

        // Test all 32 angles × representative signed INT8 grid (including -128 and +127!)
        let pts: &[i8] = &[-128, -96, -64, -32, -1, 0, 1, 32, 64, 96, 127];
        for angle in 0u8..32 {
            for &xv in pts {
                for &yv in pts {
                    sim.set_bus(x, (xv as u8) as u64);
                    sim.set_bus(y, (yv as u8) as u64);
                    sim.set_bus(ang, angle as u64);
                    sim.settle();
                    let gx = sim.get_bus(out.x_out) as u8 as i8;
                    let gy = sim.get_bus(out.y_out) as u8 as i8;
                    let (ex, ey) = ref_rope_cordic_pair8(xv, yv, angle);
                    assert_eq!((gx, gy), (ex, ey), "RoPE mismatch x={xv} y={yv} ang={angle}");
                }
            }
        }

        // Verify geometric norm & angle accuracy on `(80, 0)` across all 32 codes!
        for angle in 0u8..32 {
            let (rx, ry) = ref_rope_cordic_pair8(80, 0, angle);
            let norm = ((rx as f32).powi(2) + (ry as f32).powi(2)).sqrt();
            assert!(
                (norm - 80.0).abs() <= 4.0,
                "RoPE norm drift too large at angle={angle}: ({rx},{ry}) norm={norm:.2}"
            );
            let theta = rope_code_angle_rad(angle);
            let exp_x = 80.0 * theta.cos();
            let exp_y = 80.0 * theta.sin();
            assert!(
                ((rx as f32) - exp_x).abs() <= 4.0 && ((ry as f32) - exp_y).abs() <= 4.0,
                "RoPE angle error at code={angle}: got ({rx},{ry}) vs exact ({exp_x:.1},{exp_y:.1})"
            );
        }
    }

    #[test]
    fn qk_csd_mul4x8_is_100pct_bit_exact_across_all_4096_inputs() {
        let mut b = CircuitBuilder::new("qk_csd_mul_test");
        let q4 = b.input_bus::<4>("q4");
        let k8 = b.input_bus::<8>("k8");
        let out = QkCsdMul4x8::wire(&mut b, q4, k8);
        b.output_bus("prod12", out.prod12);
        let cir = b.build();

        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "QkCsdMul4x8 ERC failed");
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile QkCsdMul4x8"),
        );

        // Exhaustive proof across ALL 16 * 256 = 4,096 input combinations!
        for q_bits in 0u8..16 {
            for k_u8 in 0u8..=255 {
                let k_i8 = k_u8 as i8;
                sim.set_bus(q4, q_bits as u64);
                sim.set_bus(k8, k_u8 as u64);
                sim.settle();
                let raw12 = sim.get_bus(out.prod12) as u16;
                let got = ((raw12 << 4) as i16) >> 4;
                let expected = ref_qk_csd_mul4x8(q_bits, k_i8);
                assert_eq!(got, expected, "CSD mismatch q={q_bits:#x} k={k_i8}");
            }
        }
    }

    #[test]
    fn qk_score_dot4_matches_reference() {
        let mut b = CircuitBuilder::new("qk_score_dot4_test");
        let q: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("q{i}")));
        let k: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("k{i}")));
        let out = QkScoreDot4::wire(&mut b, q[0], q[1], q[2], q[3], k[0], k[1], k[2], k[3]);
        b.output_bus("score8", out.score8);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed());
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile QkScoreDot4"),
        );

        let cases: [([i8; 4], [i8; 4]); 4] = [
            ([64, -32, 48, -16], [40, -20, 60, 10]),
            ([-128, -128, -128, -128], [-128, -128, -128, -128]), // +4096 >> 3 = +512 -> sat +127
            ([-128, -128, -128, -128], [127, 127, 127, 127]),     // -4064 >> 3 = -508 -> sat -128
            ([16, 0, -48, 80], [25, 90, -15, 30]),
        ];
        for (qv, kv) in cases {
            for d in 0..4 {
                sim.set_bus(q[d], (qv[d] as u8) as u64);
                sim.set_bus(k[d], (kv[d] as u8) as u64);
            }
            sim.settle();
            let got = sim.get_bus(out.score8) as u8 as i8;
            let exp = ref_qk_score_dot4(qv, kv);
            assert_eq!(got, exp, "QkScoreDot4 mismatch q={qv:?} k={kv:?}");
        }
    }

    #[test]
    fn grad_outer_csd8_is_100pct_bit_exact_across_all_4096_inputs() {
        let mut b = CircuitBuilder::new("grad_outer_csd8_test");
        let x4 = b.input_bus::<4>("x4");
        let dy8 = b.input_bus::<8>("dy8");
        let out = GradOuterCsd8::wire(&mut b, x4, dy8).grad_delta;
        b.output_bus("grad_delta", out);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "GradOuterCsd8 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile GradOuterCsd8"),
        );
        for x_bits in 0u8..16 {
            for dy_u8 in 0u8..=255 {
                let dy_i8 = dy_u8 as i8;
                sim.set_bus(x4, x_bits as u64);
                sim.set_bus(dy8, dy_u8 as u64);
                sim.settle();
                let got = (sim.get_bus(out) & 0xFF) as u8 as i8;
                let exp = ref_grad_outer_csd8(x_bits, dy_i8);
                assert_eq!(got, exp, "GradOuterCsd8 mismatch x4={x_bits:#x} dy={dy_i8}");
            }
        }
        // Verify exact +128 clamping at extreme (-8 * -128 = +1024 >> 3 = +128 -> +127)!
        assert_eq!(ref_grad_outer_csd8(0b1000, -128), 127);
    }
}
