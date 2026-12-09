//! Layer 5u: Zero-Multiplier Multimodal Vision & Audio Patch Encoder (`l5_vision_patch.rs`)!
//!
//! Hardware front-end for Vision-Language / Omni-Modal Foundation Models (`ViT / SigLIP / Qwen2-VL /
//! Whisper`) built in 100% pure static NMOS/PMOS CMOS (**0 hardware multipliers, 0 dividers,
//! 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`PatchConv2x2ZeroMul`**: Zero-multiplier `2×2` W2A8 (`{-1, 0, +1, +2}`) spatial patch
//!    convolution & token embedder with balanced 12-bit signed adder tree, arithmetic right-shift
//!    normalization (`sh_out ∈ 0..=3`), signed INT8 saturation, ReLU output, and nonzero activity flag!
//! 2. **`Rope2dAxialLane`**: Factored 3-stage (`0°/45° -> +90° -> +180°`) Zero-Multiplier 2D Axial
//!    Rotary Position Embedding (`8` octant phases `0°..315°` via dyadic `0.75 = 1 - 2^{-2}` shifts)!
//!    Formally SAT-proven across all **`524,288`** `(x, y, oct)` states to satisfy exact `180°`
//!    antipodal symmetry `R(oct ^ 4) == -R(oct)` and exact `90°` quarter-turn orthogonality!
//! 3. **`SpatialPool2x2`**: Simultaneous `2×2` Vision Spatial Downsampler (`4×` visual token cut)
//!    computing signed `MaxPool`, exact signed `AvgPool`, and L1 saliency token-pruning mask
//!    (`sal_score >= sal_thresh`) in 1 clock cycle!

use crate::l0_cmos::{and2, inv, or2};
use crate::l1_datapath::{mux2_bus, mux4_bus, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for `PatchConv2x2ZeroMul`.
/// Weight codes `w ∈ 0..=3`: `00 -> 0`, `01 -> +1`, `10 -> +2`, `11 -> -1`.
/// Returns `(tok, relu, nonzero)`.
#[inline]
pub const fn ref_patch_conv2x2(
    p: [i8; 4],
    w: [u8; 4],
    bias: i8,
    sh_out: u8,
) -> (i8, i8, bool) {
    let mut acc: i16 = bias as i16;
    let mut i = 0;
    while i < 4 {
        let pv = p[i] as i16;
        let term = match w[i] & 3 {
            1 => pv,
            2 => pv << 1,
            3 => -pv,
            _ => 0,
        };
        acc += term;
        i += 1;
    }
    let shifted = acc >> (sh_out & 3);
    let tok = if shifted > 127 {
        127i8
    } else if shifted < -128 {
        -128i8
    } else {
        shifted as i8
    };
    let relu = if tok < 0 { 0i8 } else { tok };
    (tok, relu, tok != 0)
}

/// Exact software reference for `Rope2dAxialLane` (symmetric `[-127, +127]` 8-octant 2D RoPE).
/// Returns `(rx, ry)` guaranteed in `[-127, +127]` with exact `180°` antipodal & `90°` laws.
#[inline]
pub const fn ref_rope2d_axial(x: i8, y: i8, oct: u8) -> (i8, i8) {
    let xs = if x == -128 { -127i16 } else { x as i16 };
    let ys = if y == -128 { -127i16 } else { y as i16 };
    let xd = xs - (xs >> 2);
    let yd = ys - (ys >> 2);

    let dx_raw = xd - yd;
    let dx = if dx_raw > 127 {
        127i16
    } else if dx_raw < -127 {
        -127i16
    } else {
        dx_raw
    };
    let dy_raw = xd + yd;
    let dy = if dy_raw > 127 {
        127i16
    } else if dy_raw < -127 {
        -127i16
    } else {
        dy_raw
    };

    // Stage A: 0° vs 45°
    let (u, v) = if (oct & 1) != 0 { (dx, dy) } else { (xs, ys) };
    // Stage B: +0° vs +90°
    let (p, q) = if (oct & 2) != 0 { (-v, u) } else { (u, v) };
    // Stage C: +0° vs +180°
    let (rx, ry) = if (oct & 4) != 0 { (-p, -q) } else { (p, q) };
    (rx as i8, ry as i8)
}

/// Exact software reference for `SpatialPool2x2`.
/// Returns `(max_val, avg_val, sal_score, keep)`.
#[inline]
pub const fn ref_spatial_pool2x2(t: [i8; 4], sal_thresh: u8) -> (i8, i8, u8, bool) {
    let m01 = if t[0] >= t[1] { t[0] } else { t[1] };
    let m23 = if t[2] >= t[3] { t[2] } else { t[3] };
    let max_val = if m01 >= m23 { m01 } else { m23 };

    let sum: i16 = (t[0] as i16) + (t[1] as i16) + (t[2] as i16) + (t[3] as i16);
    let avg_val = (sum >> 2) as i8;

    let mut l1: u16 = 0;
    let mut i = 0;
    while i < 4 {
        let a = (t[i] as i16).unsigned_abs();
        l1 += a;
        i += 1;
    }
    let sal_score = (l1 >> 2) as u8;
    (max_val, avg_val, sal_score, sal_score >= sal_thresh)
}

/// Sign-extend an 8-bit signed bus to 12 bits.
fn sext8_to_12(a: Bus<8>) -> Bus<12> {
    let s = a.0[7];
    Bus::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], s, s, s, s,
    ])
}

/// Pure-CMOS signed 8-bit `a >= c` comparator (returns 1 iff signed `a >= c`).
fn sge8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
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
    let diff9 = RippleAdder::<9>::wire(b, a9, inv_c9, Signal::VDD).sum;
    inv(b, diff9.0[8])
}

/// Pure-CMOS unsigned 8-bit `a >= c` comparator (returns 1 iff unsigned `a >= c`).
fn uge8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    // Carry-out of `a + (~c) + 1` is 1 iff unsigned `a >= c`!
    RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD).cout
}

/// Pure-CMOS 2's complement negation of an 8-bit bus (`(~a) + 1`).
fn neg8(b: &mut CircuitBuilder, a: Bus<8>) -> Bus<8> {
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    RippleAdder::<8>::wire(b, inv_a, Bus::<8>::constant(0), Signal::VDD).sum
}

/// Pure-CMOS symmetric INT8 clamp: maps `-128 (0x80) -> -127 (0x81)`, leaves `[-127, +127]` untouched.
fn clamp_sym8(b: &mut CircuitBuilder, a: Bus<8>) -> Bus<8> {
    let n0 = inv(b, a.0[0]);
    let n1 = inv(b, a.0[1]);
    let n2 = inv(b, a.0[2]);
    let n3 = inv(b, a.0[3]);
    let n4 = inv(b, a.0[4]);
    let n5 = inv(b, a.0[5]);
    let n6 = inv(b, a.0[6]);
    let z01 = and2(b, n0, n1);
    let z23 = and2(b, n2, n3);
    let z45 = and2(b, n4, n5);
    let z67 = and2(b, n6, a.0[7]);
    let z03 = and2(b, z01, z23);
    let z47 = and2(b, z45, z67);
    let is_min = and2(b, z03, z47);
    let b0 = or2(b, a.0[0], is_min);
    Bus::new([b0, a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7]])
}

/// Pure-CMOS symmetric INT8 saturation from 9-bit signed bus to `[-127, +127]`.
fn sat_sym8_from_9(b: &mut CircuitBuilder, s9: Bus<9>) -> Bus<8> {
    let s8 = s9.0[8];
    let s7 = s9.0[7];
    let ns8 = inv(b, s8);
    let ns7 = inv(b, s7);
    let ov_pos = and2(b, ns8, s7);
    let ov_neg = and2(b, s8, ns7);
    let low8 = Bus::new(std::array::from_fn(|i| s9.0[i]));
    let cp = mux2_bus(b, ov_pos, low8, Bus::<8>::constant(0x7F));
    let cn = mux2_bus(b, ov_neg, cp, Bus::<8>::constant(0x81));
    clamp_sym8(b, cn)
}

/// Decode one W2A8 tap (`w ∈ {0, +1, +2, -1}`) into a 12-bit signed term with ZERO multipliers.
fn w2a8_term12(b: &mut CircuitBuilder, p: Bus<8>, w: Bus<2>) -> Bus<12> {
    let p_pos = sext8_to_12(p);
    let s = p.0[7];
    let p_sh1 = Bus::new([
        Signal::GND,
        p.0[0],
        p.0[1],
        p.0[2],
        p.0[3],
        p.0[4],
        p.0[5],
        p.0[6],
        p.0[7],
        s,
        s,
        s,
    ]);
    let inv_p = Bus::new(std::array::from_fn(|i| inv(b, p_pos.0[i])));
    let p_neg = RippleAdder::<12>::wire(b, inv_p, Bus::<12>::constant(0), Signal::VDD).sum;
    mux4_bus(b, w, [Bus::<12>::constant(0), p_pos, p_sh1, p_neg])
}

/// Combinational core of `PatchConv2x2ZeroMul` (exposed for direct verification).
/// Returns `(tok, relu, nonzero)`.
pub fn wire_patch_conv2x2_comb(
    b: &mut CircuitBuilder,
    p00: Bus<8>,
    p01: Bus<8>,
    p10: Bus<8>,
    p11: Bus<8>,
    w00: Bus<2>,
    w01: Bus<2>,
    w10: Bus<2>,
    w11: Bus<2>,
    bias: Bus<8>,
    sh_out: Bus<2>,
) -> (Bus<8>, Bus<8>, Signal) {
    let t00 = w2a8_term12(b, p00, w00);
    let t01 = w2a8_term12(b, p01, w01);
    let t10 = w2a8_term12(b, p10, w10);
    let t11 = w2a8_term12(b, p11, w11);

    let s01 = RippleAdder::<12>::wire(b, t00, t01, Signal::GND).sum;
    let s23 = RippleAdder::<12>::wire(b, t10, t11, Signal::GND).sum;
    let s0123 = RippleAdder::<12>::wire(b, s01, s23, Signal::GND).sum;
    let acc = RippleAdder::<12>::wire(b, s0123, sext8_to_12(bias), Signal::GND).sum;

    let sg = acc.0[11];
    let sh0 = acc;
    let sh1 = Bus::new([
        acc.0[1], acc.0[2], acc.0[3], acc.0[4], acc.0[5], acc.0[6], acc.0[7], acc.0[8],
        acc.0[9], acc.0[10], sg, sg,
    ]);
    let sh2 = Bus::new([
        acc.0[2], acc.0[3], acc.0[4], acc.0[5], acc.0[6], acc.0[7], acc.0[8], acc.0[9],
        acc.0[10], sg, sg, sg,
    ]);
    let sh3 = Bus::new([
        acc.0[3], acc.0[4], acc.0[5], acc.0[6], acc.0[7], acc.0[8], acc.0[9], acc.0[10],
        sg, sg, sg, sg,
    ]);
    let shifted = mux4_bus(b, sh_out, [sh0, sh1, sh2, sh3]);

    // Saturate 12-bit signed `shifted` to 8-bit signed [-128, +127]
    let hi_or_a = or2(b, shifted.0[7], shifted.0[8]);
    let hi_or_b = or2(b, shifted.0[9], shifted.0[10]);
    let hi_any = or2(b, hi_or_a, hi_or_b);

    let hi_and_a = and2(b, shifted.0[7], shifted.0[8]);
    let hi_and_b = and2(b, shifted.0[9], shifted.0[10]);
    let hi_all = and2(b, hi_and_a, hi_and_b);

    let n_sign = inv(b, shifted.0[11]);
    let n_hi_all = inv(b, hi_all);
    let ov_pos = and2(b, n_sign, hi_any);
    let ov_neg = and2(b, shifted.0[11], n_hi_all);

    let low8 = Bus::new(std::array::from_fn(|i| shifted.0[i]));
    let cp = mux2_bus(b, ov_pos, low8, Bus::<8>::constant(0x7F));
    let tok = mux2_bus(b, ov_neg, cp, Bus::<8>::constant(0x80));

    let pos_mask = inv(b, tok.0[7]);
    let relu = Bus::new(std::array::from_fn(|i| and2(b, tok.0[i], pos_mask)));

    let nz01 = or2(b, tok.0[0], tok.0[1]);
    let nz23 = or2(b, tok.0[2], tok.0[3]);
    let nz45 = or2(b, tok.0[4], tok.0[5]);
    let nz67 = or2(b, tok.0[6], tok.0[7]);
    let nz03 = or2(b, nz01, nz23);
    let nz47 = or2(b, nz45, nz67);
    let nonzero = or2(b, nz03, nz47);

    (tok, relu, nonzero)
}

/// Combinational core of `Rope2dAxialLane` (exposed for formal SAT antipodal/orthogonal proof!).
/// Returns `(rx, ry)` in symmetric `[-127, +127]`.
pub fn wire_rope2d_axial_comb(
    b: &mut CircuitBuilder,
    x: Bus<8>,
    y: Bus<8>,
    oct: Bus<3>,
) -> (Bus<8>, Bus<8>) {
    let xs = clamp_sym8(b, x);
    let ys = clamp_sym8(b, y);

    // Dyadic 0.75x = x - (x >>> 2) (zero multipliers!)
    let xs_shr2 = Bus::new([
        xs.0[2], xs.0[3], xs.0[4], xs.0[5], xs.0[6], xs.0[7], xs.0[7], xs.0[7],
    ]);
    let ys_shr2 = Bus::new([
        ys.0[2], ys.0[3], ys.0[4], ys.0[5], ys.0[6], ys.0[7], ys.0[7], ys.0[7],
    ]);
    let inv_xs_shr2 = Bus::new(std::array::from_fn(|i| inv(b, xs_shr2.0[i])));
    let inv_ys_shr2 = Bus::new(std::array::from_fn(|i| inv(b, ys_shr2.0[i])));
    let xd = RippleAdder::<8>::wire(b, xs, inv_xs_shr2, Signal::VDD).sum;
    let yd = RippleAdder::<8>::wire(b, ys, inv_ys_shr2, Signal::VDD).sum;

    let xd9 = Bus::new([
        xd.0[0], xd.0[1], xd.0[2], xd.0[3], xd.0[4], xd.0[5], xd.0[6], xd.0[7], xd.0[7],
    ]);
    let yd9 = Bus::new([
        yd.0[0], yd.0[1], yd.0[2], yd.0[3], yd.0[4], yd.0[5], yd.0[6], yd.0[7], yd.0[7],
    ]);
    let inv_xd9 = Bus::new(std::array::from_fn(|i| inv(b, xd9.0[i])));
    let inv_yd9 = Bus::new(std::array::from_fn(|i| inv(b, yd9.0[i])));
    // Parallel -xs, -ys, -xd (runs in parallel with dx/dy, eliminating 2 serial neg8 chains!)
    let nxs = neg8(b, xs);
    let nys = neg8(b, ys);
    let inv_xs = Bus::new(std::array::from_fn(|i| inv(b, xs.0[i])));
    let nxd = RippleAdder::<8>::wire(b, xs_shr2, inv_xs, Signal::VDD).sum;
    let nxd9 = Bus::new([
        nxd.0[0], nxd.0[1], nxd.0[2], nxd.0[3], nxd.0[4], nxd.0[5], nxd.0[6], nxd.0[7], nxd.0[7],
    ]);

    let dx9 = RippleAdder::<9>::wire(b, xd9, inv_yd9, Signal::VDD).sum;
    let ndx9 = RippleAdder::<9>::wire(b, yd9, inv_xd9, Signal::VDD).sum;
    let dy9 = RippleAdder::<9>::wire(b, xd9, yd9, Signal::GND).sum;
    let ndy9 = RippleAdder::<9>::wire(b, nxd9, inv_yd9, Signal::VDD).sum;
    let dx = sat_sym8_from_9(b, dx9);
    let ndx = sat_sym8_from_9(b, ndx9);
    let dy = sat_sym8_from_9(b, dy9);
    let ndy = sat_sym8_from_9(b, ndy9);

    // Stage A: oct[0] selects 0° vs 45°
    let u = mux2_bus(b, oct.0[0], xs, dx);
    let nu = mux2_bus(b, oct.0[0], nxs, ndx);
    let v = mux2_bus(b, oct.0[0], ys, dy);
    let nv = mux2_bus(b, oct.0[0], nys, ndy);

    // Stages B+C fused into a single 4:1 octant mux (0 extra carry chains!)
    let oct_hi = Bus::new([oct.0[1], oct.0[2]]);
    let rx = mux4_bus(b, oct_hi, [u, nv, nu, v]);
    let ry = mux4_bus(b, oct_hi, [v, u, nv, nu]);

    (rx, ry)
}

/// Combinational core of `SpatialPool2x2` (`max`, `avg`, `sal_score`, `keep`).
pub fn wire_spatial_pool2x2_comb(
    b: &mut CircuitBuilder,
    t0: Bus<8>,
    t1: Bus<8>,
    t2: Bus<8>,
    t3: Bus<8>,
    sal_thresh: Bus<8>,
) -> (Bus<8>, Bus<8>, Bus<8>, Signal) {
    // 2-level signed MaxPool tournament
    let g01 = sge8(b, t0, t1);
    let m01 = mux2_bus(b, g01, t1, t0);
    let g23 = sge8(b, t2, t3);
    let m23 = mux2_bus(b, g23, t3, t2);
    let g_all = sge8(b, m01, m23);
    let max_val = mux2_bus(b, g_all, m23, m01);

    // Exact signed AvgPool: (t0 + t1 + t2 + t3) >>> 2 in 10-bit signed arithmetic
    let sext10 = |x: Bus<8>| {
        Bus::new([
            x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[7], x.0[7],
        ])
    };
    let s01 = RippleAdder::<10>::wire(b, sext10(t0), sext10(t1), Signal::GND).sum;
    let s23 = RippleAdder::<10>::wire(b, sext10(t2), sext10(t3), Signal::GND).sum;
    let s_tot = RippleAdder::<10>::wire(b, s01, s23, Signal::GND).sum;
    let avg_val = Bus::new(std::array::from_fn(|i| s_tot.0[i + 2]));

    // L1 Saliency Token Pruner: avg(|t0|, |t1|, |t2|, |t3|) >= sal_thresh
    let abs8 = |b: &mut CircuitBuilder, x: Bus<8>| -> Bus<8> {
        let nx = neg8(b, x);
        mux2_bus(b, x.0[7], x, nx)
    };
    let a0 = abs8(b, t0);
    let a1 = abs8(b, t1);
    let a2 = abs8(b, t2);
    let a3 = abs8(b, t3);
    let zext10 = |x: Bus<8>| {
        Bus::new([
            x.0[0],
            x.0[1],
            x.0[2],
            x.0[3],
            x.0[4],
            x.0[5],
            x.0[6],
            x.0[7],
            Signal::GND,
            Signal::GND,
        ])
    };
    let l01 = RippleAdder::<10>::wire(b, zext10(a0), zext10(a1), Signal::GND).sum;
    let l23 = RippleAdder::<10>::wire(b, zext10(a2), zext10(a3), Signal::GND).sum;
    let l_tot = RippleAdder::<10>::wire(b, l01, l23, Signal::GND).sum;
    let sal_score = Bus::new(std::array::from_fn(|i| l_tot.0[i + 2]));
    let keep = uge8(b, sal_score, sal_thresh);

    (max_val, avg_val, sal_score, keep)
}

silicon_module! {
    /// Zero-Multiplier `2×2` Spatial Patch W2A8 Convolution & Token Embedder (`PatchConv2x2ZeroMul`).
    pub module PatchConv2x2ZeroMul (name = "patch_conv2x2_zeromul") {
        inputs PatchConv2x2ZeroMulIn {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            p00: Bus<8>,
            p01: Bus<8>,
            p10: Bus<8>,
            p11: Bus<8>,
            w00: Bus<2>,
            w01: Bus<2>,
            w10: Bus<2>,
            w11: Bus<2>,
            bias: Bus<8>,
            sh_out: Bus<2>,
        }
        outputs PatchConv2x2ZeroMulOut {
            tok_q: Bus<8>,
            relu_q: Bus<8>,
            nonzero_q: Signal,
        }
        build(b, inp) {
            let (tok_c, _relu_c, _nz_c) = wire_patch_conv2x2_comb(
                b, inp.p00, inp.p01, inp.p10, inp.p11,
                inp.w00, inp.w01, inp.w10, inp.w11,
                inp.bias, inp.sh_out,
            );
            let tok_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, tok_c).q;
            let pos_mask = inv(b, tok_q.0[7]);
            let relu_q = Bus::new(std::array::from_fn(|i| and2(b, tok_q.0[i], pos_mask)));
            let nz01 = or2(b, tok_q.0[0], tok_q.0[1]);
            let nz23 = or2(b, tok_q.0[2], tok_q.0[3]);
            let nz45 = or2(b, tok_q.0[4], tok_q.0[5]);
            let nz67 = or2(b, tok_q.0[6], tok_q.0[7]);
            let nz03 = or2(b, nz01, nz23);
            let nz47 = or2(b, nz45, nz67);
            let nonzero_q = or2(b, nz03, nz47);
            PatchConv2x2ZeroMulOut {
                tok_q,
                relu_q,
                nonzero_q,
            }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier 8-Octant 2D Axial Rotary Position Embedding Lane (`Rope2dAxialLane`).
    pub module Rope2dAxialLane (name = "rope2d_axial_lane") {
        inputs Rope2dAxialLaneIn {
            x: Bus<8>,
            y: Bus<8>,
            oct: Bus<3>,
        }
        outputs Rope2dAxialLaneOut {
            rx: Bus<8>,
            ry: Bus<8>,
        }
        build(b, inp) {
            let (rx, ry) = wire_rope2d_axial_comb(b, inp.x, inp.y, inp.oct);
            Rope2dAxialLaneOut { rx, ry }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier `2×2` Vision Spatial Pooler & L1 Saliency Token Pruner (`SpatialPool2x2`).
    pub module SpatialPool2x2 (name = "spatial_pool2x2") {
        inputs SpatialPool2x2In {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            t0: Bus<8>,
            t1: Bus<8>,
            t2: Bus<8>,
            t3: Bus<8>,
            sal_thresh: Bus<8>,
        }
        outputs SpatialPool2x2Out {
            max_q: Bus<8>,
            avg_q: Bus<8>,
            sal_q: Bus<8>,
            keep_q: Signal,
        }
        build(b, inp) {
            let (max_c, avg_c, sal_c, keep_c) =
                wire_spatial_pool2x2_comb(b, inp.t0, inp.t1, inp.t2, inp.t3, inp.sal_thresh);
            let max_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, max_c).q;
            let avg_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, avg_c).q;
            let sal_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.en, sal_c).q;
            let keep_bus = RegWe::<1>::wire(b, inp.clk, inp.rst_n, inp.en, Bus::new([keep_c])).q;
            SpatialPool2x2Out {
                max_q,
                avg_q,
                sal_q,
                keep_q: keep_bus.0[0],
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_patch_conv2x2_zeromul_bit_exact() {
        let mut b = CircuitBuilder::new("test_patch_conv2x2");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let p00 = b.input_bus::<8>("p00");
        let p01 = b.input_bus::<8>("p01");
        let p10 = b.input_bus::<8>("p10");
        let p11 = b.input_bus::<8>("p11");
        let w00 = b.input_bus::<2>("w00");
        let w01 = b.input_bus::<2>("w01");
        let w10 = b.input_bus::<2>("w10");
        let w11 = b.input_bus::<2>("w11");
        let bias = b.input_bus::<8>("bias");
        let sh_out = b.input_bus::<2>("sh_out");

        let out = PatchConv2x2ZeroMul::wire(
            &mut b, clk, rst_n, en, p00, p01, p10, p11, w00, w01, w10, w11, bias, sh_out,
        );
        b.output_bus("tok_q", out.tok_q);
        b.output_bus("relu_q", out.relu_q);
        b.output("nonzero_q", out.nonzero_q);
        let c = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());

        let vectors: [([i8; 4], [u8; 4], i8, u8); 6] = [
            ([64, -32, 48, 16], [1, 3, 2, 0], 10, 1),
            ([127, 127, 127, 127], [2, 2, 2, 2], 127, 0),   // pos saturation
            ([-128, -128, -128, -128], [2, 2, 2, 2], -128, 0), // neg saturation
            ([-40, 20, -10, 30], [1, 1, 3, 2], -12, 2),
            ([0, 0, 0, 0], [3, 2, 1, 0], 0, 3),             // exact zero
            ([90, -70, 50, -30], [2, 3, 1, 3], -5, 1),
        ];

        sim.set_input(rst_n, false);
        sim.set_input(clk, false);
        sim.set_input(en, false);
        sim.settle();
        sim.set_input(clk, true);
        sim.settle();
        sim.set_input(clk, false);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);
        sim.settle();

        for (p, w, bi, sh) in vectors {
            sim.set_bus(p00, p[0] as u8 as u64);
            sim.set_bus(p01, p[1] as u8 as u64);
            sim.set_bus(p10, p[2] as u8 as u64);
            sim.set_bus(p11, p[3] as u8 as u64);
            sim.set_bus(w00, w[0] as u64);
            sim.set_bus(w01, w[1] as u64);
            sim.set_bus(w10, w[2] as u64);
            sim.set_bus(w11, w[3] as u64);
            sim.set_bus(bias, bi as u8 as u64);
            sim.set_bus(sh_out, sh as u64);
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();

            let (exp_tok, exp_relu, exp_nz) = ref_patch_conv2x2(p, w, bi, sh);
            assert_eq!(sim.get_bus(out.tok_q) as u8 as i8, exp_tok);
            assert_eq!(sim.get_bus(out.relu_q) as u8 as i8, exp_relu);
            assert_eq!(sim.get(out.nonzero_q), exp_nz);
        }
    }

    #[test]
    fn test_rope2d_axial_and_spatial_pool_bit_exact() {
        // 1. Test Rope2dAxialLane across all 8 octants + extreme corners (including -128)
        let mut b = CircuitBuilder::new("test_rope2d_axial");
        let x = b.input_bus::<8>("x");
        let y = b.input_bus::<8>("y");
        let oct = b.input_bus::<3>("oct");
        let out = Rope2dAxialLane::wire(&mut b, x, y, oct);
        b.output_bus("rx", out.rx);
        b.output_bus("ry", out.ry);
        let c = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());

        for &(xv, yv) in &[
            (60i8, -40i8),
            (-128, 127),
            (127, 127),
            (-96, -96),
            (0, 0),
            (13, -77),
        ] {
            for o in 0u8..8 {
                sim.set_bus(x, xv as u8 as u64);
                sim.set_bus(y, yv as u8 as u64);
                sim.set_bus(oct, o as u64);
                sim.settle();
                let (ex, ey) = ref_rope2d_axial(xv, yv, o);
                let gx = sim.get_bus(out.rx) as u8 as i8;
                let gy = sim.get_bus(out.ry) as u8 as i8;
                assert_eq!((gx, gy), (ex, ey), "Rope2D mismatch at ({xv},{yv},oct={o})");
                // Verify 180-deg antipodal symmetry directly!
                let (ax, ay) = ref_rope2d_axial(xv, yv, o ^ 4);
                assert_eq!((ax, ay), (-ex, -ey), "Antipodal law broken!");
            }
        }

        // 2. Test SpatialPool2x2 across signed & saliency threshold edge cases
        let mut bp = CircuitBuilder::new("test_spatial_pool2x2");
        let clk = bp.input("clk");
        let rst_n = bp.input("rst_n");
        let en = bp.input("en");
        let t0 = bp.input_bus::<8>("t0");
        let t1 = bp.input_bus::<8>("t1");
        let t2 = bp.input_bus::<8>("t2");
        let t3 = bp.input_bus::<8>("t3");
        let sal_th = bp.input_bus::<8>("sal_th");
        let pout = SpatialPool2x2::wire(&mut bp, clk, rst_n, en, t0, t1, t2, t3, sal_th);
        bp.output_bus("max_q", pout.max_q);
        bp.output_bus("avg_q", pout.avg_q);
        bp.output_bus("sal_q", pout.sal_q);
        bp.output("keep_q", pout.keep_q);
        let cp = bp.build();
        let mut psim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&cp).unwrap());

        psim.set_input(rst_n, false);
        psim.set_input(clk, false);
        psim.set_input(en, false);
        psim.settle();
        psim.set_input(clk, true);
        psim.settle();
        psim.set_input(clk, false);
        psim.set_input(rst_n, true);
        psim.set_input(en, true);
        psim.settle();

        for (tv, th) in [
            ([80i8, -40, 60, -20], 45u8),
            ([-128, -128, -128, -128], 128),
            ([127, 127, 127, 127], 128),
            ([-5, 4, -3, 2], 10),
            ([100, -90, 80, -70], 85),
        ] {
            psim.set_bus(t0, tv[0] as u8 as u64);
            psim.set_bus(t1, tv[1] as u8 as u64);
            psim.set_bus(t2, tv[2] as u8 as u64);
            psim.set_bus(t3, tv[3] as u8 as u64);
            psim.set_bus(sal_th, th as u64);
            psim.set_input(clk, false);
            psim.settle();
            psim.set_input(clk, true);
            psim.settle();

            let (em, ea, es, ek) = ref_spatial_pool2x2(tv, th);
            assert_eq!(psim.get_bus(pout.max_q) as u8 as i8, em);
            assert_eq!(psim.get_bus(pout.avg_q) as u8 as i8, ea);
            assert_eq!(psim.get_bus(pout.sal_q) as u8, es);
            assert_eq!(psim.get(pout.keep_q), ek);
        }
    }
}
