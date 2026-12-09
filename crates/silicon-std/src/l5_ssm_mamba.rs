//! Layer 5s: Zero-Multiplier Shift-Decay State-Space Model (Mamba-2 / Jamba Hybrid) & Causal Conv1D (`l5_ssm_mamba.rs`)!
//!
//! Solves the `O(L)` KV-cache wall at `128K–1M+` context lengths in 100% pure static NMOS/PMOS CMOS
//! (**0 hardware multipliers, 0 dividers, 0 `exp()`, 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`ShiftDecaySsmLane`**: 1-cycle zero-multiplier selective State-Space recurrence (`O(1)` memory!):
//!    - Dyadic forget gate `a_t = 1 - 2^{-k_t}` (`k_t ∈ {0, 1, 2, 3}` -> `{0, 0.5, 0.75, 0.875}`):
//!      exact `h_dec = (k==0) ? 0 : (h - (h >>> k))` (1 arithmetic right-shift + 1 subtractor, 0 multipliers!).
//!    - Input projection `B_t ∈ {-1, 0, +1, +2}` (W2A8 shift-add/negate) -> `h_next = sat12(h_dec + B_t * x_t)`.
//!    - Output projection `C_t ∈ {-1, 0, +1, +2}` -> `y_out = sat8((C_t * h_next) >>> 4)`.
//! 2. **`DepthwiseConv1d4`**: 4-tap causal depthwise 1D convolution (`short_conv` preceding Mamba-2 SSM)
//!    with 3-cycle INT8 shift-register line buffer + W2A8 tap weights `w[0..4] ∈ {-1, 0, +1, +2}` +
//!    saturating INT8 output (`0` multipliers!).
//! 3. **`HybridBlendGate8`**: Zero-multiplier shift-blend mixer (`y = sat8(ssm_part + attn_part)`)
//!    for 7:1 Hybrid SSM-Transformer layers (`alpha ∈ {0, 0.25, 0.5, 1.0}` via arithmetic shifts!).

use crate::l0_cmos::{and2, inv, mirror_full_adder, or2};
use crate::l1_datapath::{mux2_bus, mux4_bus, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Decode 2-bit W2A8 code `00->0, 01->+1, 10->+2, 11->-1`.
#[inline]
pub const fn decode_w2_code(code: u8) -> i16 {
    match code & 3 {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => -1,
    }
}

/// Exact software reference for `ShiftDecaySsmLane` next state & output:
/// returns `(h_next_12bit_signed, y_out_i8)`.
#[inline]
pub const fn ref_shift_decay_ssm_step(
    h_prev: i16,
    x_in: i8,
    decay_k: u8,
    b_code: u8,
    c_code: u8,
) -> (i16, i8) {
    // Sign-extend 12-bit h_prev into i16 (`-2048..=2047`)
    let h = ((h_prev << 4) >> 4) as i16;
    let h_dec: i16 = match decay_k & 3 {
        0 => 0,
        1 => h - (h >> 1),
        2 => h - (h >> 2),
        _ => h - (h >> 3),
    };
    let bx = decode_w2_code(b_code) * (x_in as i16);
    let sum = h_dec + bx;
    let h_next = if sum > 2047 {
        2047
    } else if sum < -2048 {
        -2048
    } else {
        sum
    };
    let ch = (decode_w2_code(c_code) * h_next) >> 4;
    let y = if ch > 127 {
        127
    } else if ch < -128 {
        -128
    } else {
        ch as i8
    };
    (h_next, y)
}

/// Exact software reference for 4-tap W2A8 `DepthwiseConv1d4`:
/// `y = sat8((w0*x0 + w1*x1 + w2*x2 + w3*x3) >> 2)`.
#[inline]
pub const fn ref_depthwise_conv1d4(x: [i8; 4], w_codes: [u8; 4]) -> i8 {
    let mut acc: i16 = 0;
    let mut i = 0;
    while i < 4 {
        acc += decode_w2_code(w_codes[i]) * (x[i] as i16);
        i += 1;
    }
    let q = acc >> 2;
    if q > 127 {
        127
    } else if q < -128 {
        -128
    } else {
        q as i8
    }
}

/// Exact software reference for `HybridBlendGate8`:
/// `alpha_sel`: `0 -> ssm`, `1 -> (3*ssm + attn)/4`, `2 -> (ssm + attn)/2`, `3 -> attn` (using arithmetic shifts!).
#[inline]
pub const fn ref_hybrid_blend8(ssm: i8, attn: i8, alpha_sel: u8) -> i8 {
    let s = ssm as i16;
    let a = attn as i16;
    let out = match alpha_sel & 3 {
        0 => s,
        1 => (s - (s >> 2)) + (a >> 2),
        2 => (s >> 1) + (a >> 1),
        _ => a,
    };
    if out > 127 {
        127
    } else if out < -128 {
        -128
    } else {
        out as i8
    }
}

/// Pure-CMOS arithmetic right shift of signed `N`-bit bus by constant `SH`.
fn ashr_const<const N: usize>(x: Bus<N>, sh: usize) -> Bus<N> {
    let sign = x.0[N - 1];
    Bus::new(std::array::from_fn(|i| {
        if i + sh < N {
            x.0[i + sh]
        } else {
            sign
        }
    }))
}

/// Sign-extend signed `M`-bit bus to `N`-bit bus (`N >= M`).
fn sext<const M: usize, const N: usize>(x: Bus<M>) -> Bus<N> {
    let sign = x.0[M - 1];
    Bus::new(std::array::from_fn(|i| if i < M { x.0[i] } else { sign }))
}

/// Pure-CMOS zero-multiplier W2A8 product `decode(w_code) * x` (signed 8-bit `x` -> signed 12-bit product).
/// `w_code`: `00 -> 0`, `01 -> +x`, `10 -> +2x`, `11 -> -x`!
fn w2_mul_i8_to_i12(b: &mut CircuitBuilder, x8: Bus<8>, w_code: Bus<2>) -> Bus<12> {
    let x12 = sext::<8, 12>(x8);
    let x2_12 = Bus::new(std::array::from_fn(|i| {
        if i == 0 {
            Signal::GND
        } else {
            x12.0[i - 1]
        }
    }));
    let inv_x12 = Bus::new(std::array::from_fn(|i| inv(b, x12.0[i])));
    let neg_x12 = RippleAdder::<12>::wire(b, inv_x12, Bus::<12>::constant(0), Signal::VDD).sum;
    mux4_bus(b, w_code, [Bus::<12>::constant(0), x12, x2_12, neg_x12])
}

/// Pure-CMOS zero-multiplier W2 product on signed 12-bit bus (`decode(w_code) * h12` -> signed 14-bit).
fn w2_mul_i12_to_i14(b: &mut CircuitBuilder, h12: Bus<12>, w_code: Bus<2>) -> Bus<14> {
    let h14 = sext::<12, 14>(h12);
    let h2_14 = Bus::new(std::array::from_fn(|i| {
        if i == 0 {
            Signal::GND
        } else {
            h14.0[i - 1]
        }
    }));
    let inv_h14 = Bus::new(std::array::from_fn(|i| inv(b, h14.0[i])));
    let neg_h14 = RippleAdder::<14>::wire(b, inv_h14, Bus::<14>::constant(0), Signal::VDD).sum;
    mux4_bus(b, w_code, [Bus::<14>::constant(0), h14, h2_14, neg_h14])
}

/// Pure-CMOS signed saturating clamp from signed `14`-bit to signed `12`-bit (`-2048..=2047`).
fn sat_i14_to_i12(b: &mut CircuitBuilder, x: Bus<14>) -> Bus<12> {
    let s = x.0[13];
    let ns = inv(b, s);
    // Overflow positive: !s && (x[12] | x[11])
    let hi_or = or2(b, x.0[12], x.0[11]);
    let ov_pos = and2(b, ns, hi_or);
    // Overflow negative: s && !(x[12] & x[11])
    let hi_and = and2(b, x.0[12], x.0[11]);
    let not_hi_and = inv(b, hi_and);
    let ov_neg = and2(b, s, not_hi_and);

    let low12 = Bus::new(std::array::from_fn(|i| x.0[i]));
    let clamped_p = mux2_bus(b, ov_pos, low12, Bus::<12>::constant(0x7FF));
    mux2_bus(b, ov_neg, clamped_p, Bus::<12>::constant(0x800))
}

/// Pure-CMOS signed saturating clamp from signed `10`-bit to signed `8`-bit (`-128..=127`).
fn sat_i10_to_i8(b: &mut CircuitBuilder, x: Bus<10>) -> Bus<8> {
    let s = x.0[9];
    let ns = inv(b, s);
    let hi_or = or2(b, x.0[8], x.0[7]);
    let ov_pos = and2(b, ns, hi_or);
    let hi_and = and2(b, x.0[8], x.0[7]);
    let not_hi_and = inv(b, hi_and);
    let ov_neg = and2(b, s, not_hi_and);

    let low8 = Bus::new(std::array::from_fn(|i| x.0[i]));
    let clamped_p = mux2_bus(b, ov_pos, low8, Bus::<8>::constant(0x7F));
    mux2_bus(b, ov_neg, clamped_p, Bus::<8>::constant(0x80))
}

/// Combinational core of `ShiftDecaySsmLane` (extracted so formal SAT can prove it directly!):
/// computes `(h_next: Bus<12>, y_out: Bus<8>)` from `(h_prev, x_in, decay_k, b_code, c_code)`.
pub fn wire_shift_decay_ssm_comb(
    b: &mut CircuitBuilder,
    h_prev: Bus<12>,
    x_in: Bus<8>,
    decay_k: Bus<2>,
    b_code: Bus<2>,
    c_code: Bus<2>,
) -> (Bus<12>, Bus<8>) {
    // 1. Dyadic forget gate `sub_term = h >>> k` (k=0 -> h so h - h = 0)
    let sh1 = ashr_const::<12>(h_prev, 1);
    let sh2 = ashr_const::<12>(h_prev, 2);
    let sh3 = ashr_const::<12>(h_prev, 3);
    let sub_term = mux4_bus(b, decay_k, [h_prev, sh1, sh2, sh3]);

    // 2. W2A8 input projection `bx = decode(b_code) * x_in`
    let bx12 = w2_mul_i8_to_i12(b, x_in, b_code);

    // 3. Fused 3:2 CMOS Carry-Save Adder (mirror_full_adder) + single 14-bit CPA for
    //    `(h_prev - sub_term) + bx = h14 + (~st14) + bx14 + 1` (1 carry chain instead of 2!)
    let h14 = sext::<12, 14>(h_prev);
    let st14 = sext::<12, 14>(sub_term);
    let nst14: Bus<14> = Bus::new(std::array::from_fn(|i| inv(b, st14.0[i])));
    let bx14 = sext::<12, 14>(bx12);
    let mut csa_s = [Signal::GND; 14];
    let mut csa_c = [Signal::GND; 14];
    for i in 0..14 {
        let (s, c) = mirror_full_adder(b, h14.0[i], nst14.0[i], bx14.0[i]);
        csa_s[i] = s;
        csa_c[i] = c;
    }
    let csa_c_sh1 = Bus::new(std::array::from_fn(|i| {
        if i == 0 {
            Signal::GND
        } else {
            csa_c[i - 1]
        }
    }));
    let sum14 = RippleAdder::<14>::wire(b, Bus::new(csa_s), csa_c_sh1, Signal::VDD).sum;
    let h_next = sat_i14_to_i12(b, sum14);

    // 4. W2 output projection `y = sat8((decode(c_code) * h_next) >>> 4)`
    let ch14 = w2_mul_i12_to_i14(b, h_next, c_code);
    let ch_sh4 = Bus::new(std::array::from_fn(|i| ch14.0[i + 4])); // 10-bit signed (`ch14 >>> 4`)
    let y_out = sat_i10_to_i8(b, ch_sh4);
    (h_next, y_out)
}

silicon_module! {
    /// Zero-Multiplier Selective Shift-Decay State-Space Model (Mamba-2) Lane (`ShiftDecaySsmLane`)!
    ///
    /// Maintains 12-bit signed recurrent state `h_q` (`O(1)` constant memory for infinite context!)
    /// with dyadic forget gate `1 - 2^{-k}`, W2A8 `B`/`C` projections, and saturating INT8 output!
    pub module ShiftDecaySsmLane (name = "shift_decay_ssm_lane") {
        inputs ShiftDecaySsmLaneIn {
            clk: Signal,
            rst_n: Signal,
            step_en: Signal,
            x_in: Bus<8>,
            decay_k: Bus<2>,
            b_code: Bus<2>,
            c_code: Bus<2>,
        }
        outputs ShiftDecaySsmLaneOut {
            h_q: Bus<12>,
            h_next: Bus<12>,
            y_out: Bus<8>,
        }
        build(b, inp) {
            let h_d_in = b.bus::<12>("ssm_h_d");
            let h_q = RegWe::<12>::wire(b, inp.clk, inp.rst_n, inp.step_en, h_d_in).q;
            let (h_next, y_out) =
                wire_shift_decay_ssm_comb(b, h_q, inp.x_in, inp.decay_k, inp.b_code, inp.c_code);
            for i in 0..12 {
                let n = inv(b, h_next.0[i]);
                b.pmos(n, Signal::VDD, h_d_in.0[i]);
                b.nmos(n, Signal::GND, h_d_in.0[i]);
            }
            ShiftDecaySsmLaneOut { h_q, h_next, y_out }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier 4-Tap Causal Depthwise Conv1D (`DepthwiseConv1d4`) with 3-Tap Shift Register!
    ///
    /// Implements the causal `short_conv` block of Mamba-2 / Hyena / DeltaNet with W2A8 taps `w0..w3`
    /// (`{-1, 0, +1, +2}`) and zero hardware multipliers!
    pub module DepthwiseConv1d4 (name = "depthwise_conv1d4") {
        inputs DepthwiseConv1d4In {
            clk: Signal,
            rst_n: Signal,
            step_en: Signal,
            x_in: Bus<8>,
            w0: Bus<2>,
            w1: Bus<2>,
            w2: Bus<2>,
            w3: Bus<2>,
        }
        outputs DepthwiseConv1d4Out {
            conv_out: Bus<8>,
            tap1_q: Bus<8>,
            tap2_q: Bus<8>,
            tap3_q: Bus<8>,
        }
        build(b, inp) {
            let tap1_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.step_en, inp.x_in).q;
            let tap2_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.step_en, tap1_q).q;
            let tap3_q = RegWe::<8>::wire(b, inp.clk, inp.rst_n, inp.step_en, tap2_q).q;

            let p0 = w2_mul_i8_to_i12(b, inp.x_in, inp.w0);
            let p1 = w2_mul_i8_to_i12(b, tap1_q, inp.w1);
            let p2 = w2_mul_i8_to_i12(b, tap2_q, inp.w2);
            let p3 = w2_mul_i8_to_i12(b, tap3_q, inp.w3);

            let s01 = RippleAdder::<12>::wire(b, p0, p1, Signal::GND).sum;
            let s23 = RippleAdder::<12>::wire(b, p2, p3, Signal::GND).sum;
            let sum12 = RippleAdder::<12>::wire(b, s01, s23, Signal::GND).sum;

            // Arithmetic right shift by 2 -> signed 10-bit -> saturate to INT8
            let q10 = Bus::new(std::array::from_fn(|i| sum12.0[i + 2]));
            let conv_out = sat_i10_to_i8(b, q10);

            DepthwiseConv1d4Out {
                conv_out,
                tap1_q,
                tap2_q,
                tap3_q,
            }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier Shift-Blend Hybrid SSM-Attention Residual Mixer (`HybridBlendGate8`)!
    ///
    /// Blends `ssm_in` and `attn_in` with dyadic weight `alpha_sel ∈ {0, 0.25, 0.5, 1.0}` (0 multipliers!).
    pub module HybridBlendGate8 (name = "hybrid_blend_gate8") {
        inputs HybridBlendGate8In {
            ssm_in: Bus<8>,
            attn_in: Bus<8>,
            alpha_sel: Bus<2>,
        }
        outputs HybridBlendGate8Out {
            y_out: Bus<8>,
        }
        build(b, inp) {
            let s10 = sext::<8, 10>(inp.ssm_in);
            let a10 = sext::<8, 10>(inp.attn_in);

            // Option 1: `(s - (s >> 2)) + (a >> 2)`
            let s_sh2 = ashr_const::<10>(s10, 2);
            let inv_s_sh2 = Bus::new(std::array::from_fn(|i| inv(b, s_sh2.0[i])));
            let s_3q = RippleAdder::<10>::wire(b, s10, inv_s_sh2, Signal::VDD).sum;
            let a_sh2 = ashr_const::<10>(a10, 2);
            let opt1 = RippleAdder::<10>::wire(b, s_3q, a_sh2, Signal::GND).sum;

            // Option 2: `(s >> 1) + (a >> 1)`
            let s_sh1 = ashr_const::<10>(s10, 1);
            let a_sh1 = ashr_const::<10>(a10, 1);
            let opt2 = RippleAdder::<10>::wire(b, s_sh1, a_sh1, Signal::GND).sum;

            let chosen = mux4_bus(b, inp.alpha_sel, [s10, opt1, opt2, a10]);
            let y_out = sat_i10_to_i8(b, chosen);
            HybridBlendGate8Out { y_out }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_decay_ssm_lane_cmos_exact_multi_step_and_saturation() {
        let mut b = CircuitBuilder::new("test_ssm_lane");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let step_en = b.input("step_en");
        let x_in = b.input_bus::<8>("x_in");
        let decay_k = b.input_bus::<2>("decay_k");
        let b_code = b.input_bus::<2>("b_code");
        let c_code = b.input_bus::<2>("c_code");
        let u = ShiftDecaySsmLane::wire(&mut b, clk, rst_n, step_en, x_in, decay_k, b_code, c_code);
        b.output_bus("h_q", u.h_q);
        b.output_bus("h_next", u.h_next);
        b.output_bus("y_out", u.y_out);
        let c = b.build();
        let mut s = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        s.set_input(rst_n, false);
        s.set_input(step_en, false);
        tick(&mut s);
        s.set_input(rst_n, true);
        s.set_input(step_en, true);

        let mut h_ref: i16 = 0;
        let seq: [(i8, u8, u8, u8); 8] = [
            (64, 3, 2, 1),   // h = 0 + 2*64 = 128
            (80, 3, 2, 2),   // h = 112 + 160 = 272
            (-40, 2, 1, 1),  // h = 204 - 40 = 164
            (100, 1, 2, 3),  // h = 82 + 200 = 282, c=-1
            (120, 3, 2, 2),  // accumulate
            (-120, 0, 2, 1), // k=0 full forget -> h = -240
            (-100, 3, 2, 2), // negative decay
            (50, 2, 3, 1),   // b=-1
        ];
        for (x, dk, bc, cc) in seq {
            let (hn_ref, y_ref) = ref_shift_decay_ssm_step(h_ref, x, dk, bc, cc);
            s.set_bus(x_in, (x as u8) as u64);
            s.set_bus(decay_k, dk as u64);
            s.set_bus(b_code, bc as u64);
            s.set_bus(c_code, cc as u64);
            s.settle();
            let hn_hw = (((s.get_bus(u.h_next) & 0xFFF) as u16 as i16) << 4) >> 4;
            let y_hw = (s.get_bus(u.y_out) & 0xFF) as u8 as i8;
            assert_eq!(hn_hw, hn_ref, "SSM h_next mismatch on ({x},{dk},{bc},{cc})");
            assert_eq!(y_hw, y_ref, "SSM y_out mismatch on ({x},{dk},{bc},{cc})");
            tick(&mut s);
            let hq_hw = (((s.get_bus(u.h_q) & 0xFFF) as u16 as i16) << 4) >> 4;
            assert_eq!(hq_hw, hn_ref);
            h_ref = hn_ref;
        }
    }

    #[test]
    fn depthwise_conv1d4_and_hybrid_blend_gate8_cmos_exact() {
        let mut b = CircuitBuilder::new("test_conv_blend");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let x_in = b.input_bus::<8>("x_in");
        let w: [Bus<2>; 4] = std::array::from_fn(|i| b.input_bus::<2>(&format!("w{i}")));
        let attn = b.input_bus::<8>("attn");
        let alpha = b.input_bus::<2>("alpha");
        let conv = DepthwiseConv1d4::wire(&mut b, clk, rst_n, en, x_in, w[0], w[1], w[2], w[3]);
        let blend = HybridBlendGate8::wire(&mut b, conv.conv_out, attn, alpha);
        b.output_bus("conv_out", conv.conv_out);
        b.output_bus("blend_out", blend.y_out);
        let c = b.build();
        let mut s = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        s.set_input(rst_n, false);
        s.set_input(en, false);
        tick(&mut s);
        s.set_input(rst_n, true);
        s.set_input(en, true);

        let w_codes = [2u8, 1, 3, 1]; // [+2, +1, -1, +1]
        for i in 0..4 {
            s.set_bus(w[i], w_codes[i] as u64);
        }
        let mut hist = [0i8; 4];
        let stream = [40i8, -20, 60, 80, -100, 32];
        for (step, &x) in stream.iter().enumerate() {
            hist[0] = x;
            let c_ref = ref_depthwise_conv1d4(hist, w_codes);
            let a_val = 24i8;
            let al = (step as u8) & 3;
            let b_ref = ref_hybrid_blend8(c_ref, a_val, al);

            s.set_bus(x_in, (x as u8) as u64);
            s.set_bus(attn, (a_val as u8) as u64);
            s.set_bus(alpha, al as u64);
            s.settle();

            assert_eq!((s.get_bus(conv.conv_out) & 0xFF) as u8 as i8, c_ref);
            assert_eq!((s.get_bus(blend.y_out) & 0xFF) as u8 as i8, b_ref);
            tick(&mut s);
            hist = [0, hist[0], hist[1], hist[2]];
        }
    }
}
