//! Layer 5i: Zero-Multiplier Hardware FlashAttention Primitives (`AttnExp2ShiftMul` & `CausalMax4`)!
//!
//! Completes the Attention (`Q·K^T -> Max-Subtracted Softmax(2^x) -> P·V`) half of the LLM
//! Transformer pipeline directly in static NMOS/PMOS CMOS transistors — with **ZERO multipliers**:
//!
//! - **`CausalMax4`**:
//!   - Applies a 4-bit `causal_mask` (`0` -> `-128 / 0x80` masked future token, `1` -> live `Q·K` score).
//!   - Finds the exact signed 8-bit global maximum `s_max = max(ms0..ms3)` in 1 combinational pass.
//!   - Computes exact overflow-free unsigned 8-bit gaps `d_i = s_max - ms_i` (`0..=255`).
//! - **`AttnExp2ShiftMul`**:
//!   - Implements FlashAttention-style base-2 exponential `p_i = 2^(7 - (d_i >> 2))` (`{128, 64, 32, 16, 8, 4, 2, 1}`)
//!     when `valid == 1 && d_i < 32` (and `0` when masked or underflowed `d_i >= 32`!).
//!   - Because `p_i` is an exact power of 2, **`P·V` (`p_i * val8`) requires ZERO hardware multipliers**:
//!     it is an exact 8:1 barrel-shift mux over hardwired shifted copies of `sext16(val8)`!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, mux4_bus};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact signed 8-bit `a >= b` comparator in pure static CMOS (handles two's-complement overflow!).
fn i8_ge_exact(cir: &mut CircuitBuilder, a: Bus<8>, b: Bus<8>) -> Signal {
    let nb = b.map(|bit| inv(cir, bit));
    let diff = RippleAdder::<8>::wire(cir, a, nb, Signal::VDD).sum;
    let ab_diff = xor2(cir, a.0[7], b.0[7]);
    let ad_diff = xor2(cir, a.0[7], diff.0[7]);
    let ovf = and2(cir, ab_diff, ad_diff);
    let lt = xor2(cir, diff.0[7], ovf);
    inv(cir, lt)
}

/// Exact software reference for `AttnExp2ShiftMul` (used by unit tests and formal verification!).
#[inline]
pub const fn ref_attn_exp2_shift_mul(delta: u8, valid: bool, val8: i8) -> (u8, i16) {
    if !valid || delta >= 32 {
        (0, 0)
    } else {
        let k = 7u32 - ((delta >> 2) as u32);
        let p = 1u8 << k;
        let pv = (val8 as i16) << k;
        (p, pv)
    }
}

silicon_module! {
    /// Zero-Multiplier Hardware Base-2 Exponential Softmax + Power-of-2 Barrel-Shift `P·V` Lane (`AttnExp2ShiftMul`)!
    ///
    /// - `active = valid & ~(delta[7] | delta[6] | delta[5])` (`delta < 32` & unmasked!)
    /// - `sel = delta[4:2]` (`0..=7`) selects `k = 7 - sel`:
    ///   - `p_weight = active ? (1 << (7 - sel)) : 0` (`{0, 1, 2, 4, 8, 16, 32, 64, 128}`)
    ///   - `pv_term  = active ? (sext16(val8) << (7 - sel)) : 0` (ZERO multipliers — pure wire shifts + mux!)
    pub module AttnExp2ShiftMul (name = "attn_exp2_shift_mul") {
        inputs AttnExp2ShiftMulIn {
            delta: Bus<8>,  // unsigned score gap `s_max - s_i` (0..=255)
            valid: Signal,  // 1 = causal-valid key; 0 = masked future key
            val8: Bus<8>,   // signed INT8 Value element `v_i` (-128..=+127)
        }
        outputs AttnExp2ShiftMulOut {
            p_weight: Bus<8>, // exact softmax integer weight in {0, 1, 2, 4, 8, 16, 32, 64, 128}
            pv_term: Bus<16>, // exact signed 16-bit `p_weight * val8` (ZERO hardware multipliers!)
        }
        build(cir, inp) {
            // Underflow check: `delta >= 32` iff `delta[7] | delta[6] | delta[5]`
            let hi_or1 = or2(cir, inp.delta.0[7], inp.delta.0[6]);
            let underflow = or2(cir, hi_or1, inp.delta.0[5]);
            let not_underflow = inv(cir, underflow);
            let active = and2(cir, inp.valid, not_underflow);

            let sel0 = inp.delta.0[2];
            let sel1 = inp.delta.0[3];
            let sel2 = inp.delta.0[4];

            // 8 hardwired shifted versions of `sext16(val8)` (0 transistors — pure wire routing!):
            // `sh[s] = sext16(val8) << (7 - s)` for `s in 0..=7`.
            let sign = inp.val8.0[7];
            let shift_bus = |k: usize| -> Bus<16> {
                Bus::<16>::from_fn(|bit| {
                    if bit < k {
                        Signal::GND
                    } else {
                        let src = bit - k;
                        if src < 8 { inp.val8.0[src] } else { sign }
                    }
                })
            };

            let sh0 = shift_bus(7); // sel=0 -> << 7 (p=128)
            let sh1 = shift_bus(6); // sel=1 -> << 6 (p=64)
            let sh2 = shift_bus(5); // sel=2 -> << 5 (p=32)
            let sh3 = shift_bus(4); // sel=3 -> << 4 (p=16)
            let sh4 = shift_bus(3); // sel=4 -> << 3 (p=8)
            let sh5 = shift_bus(2); // sel=5 -> << 2 (p=4)
            let sh6 = shift_bus(1); // sel=6 -> << 1 (p=2)
            let sh7 = shift_bus(0); // sel=7 -> << 0 (p=1)

            // 8:1 barrel mux via two 4:1 muxes + one 2:1 mux
            let sel_lo = Bus::new([sel0, sel1]);
            let lo4 = mux4_bus(cir, sel_lo, [sh0, sh1, sh2, sh3]);
            let hi4 = mux4_bus(cir, sel_lo, [sh4, sh5, sh6, sh7]);
            let raw_pv = mux2_bus(cir, sel2, lo4, hi4);

            // Gate `pv_term` to 0 when `!active` (masked or underflowed)
            let pv_term = mux2_bus(cir, active, Bus::<16>::constant(0), raw_pv);

            // Exact 1-hot power-of-2 softmax weight `p_weight = active ? (128 >> sel) : 0`
            let p_lo4 = mux4_bus(
                cir,
                sel_lo,
                [
                    Bus::<8>::constant(128),
                    Bus::<8>::constant(64),
                    Bus::<8>::constant(32),
                    Bus::<8>::constant(16),
                ],
            );
            let p_hi4 = mux4_bus(
                cir,
                sel_lo,
                [
                    Bus::<8>::constant(8),
                    Bus::<8>::constant(4),
                    Bus::<8>::constant(2),
                    Bus::<8>::constant(1),
                ],
            );
            let raw_p = mux2_bus(cir, sel2, p_lo4, p_hi4);
            let p_weight = mux2_bus(cir, active, Bus::<8>::constant(0), raw_p);

            AttnExp2ShiftMulOut { p_weight, pv_term }
        }
    }
}

silicon_module! {
    /// 1-Cycle Causal-Masked Signed 8-Bit Global Maximum & Delta Subtractor (`CausalMax4`)!
    ///
    /// Masks keys with `causal_mask[i] == 0` to `-128 (0x80)`, finds `s_max = max(ms0..ms3)` in
    /// 2 comparator stages, and outputs exact unsigned deltas `d_i = s_max - ms_i` (`0..=255`).
    pub module CausalMax4 (name = "causal_max4") {
        inputs CausalMax4In {
            s0: Bus<8>,
            s1: Bus<8>,
            s2: Bus<8>,
            s3: Bus<8>,
            causal_mask: Bus<4>,
        }
        outputs CausalMax4Out {
            s_max: Bus<8>,
            d0: Bus<8>,
            d1: Bus<8>,
            d2: Bus<8>,
            d3: Bus<8>,
        }
        build(cir, inp) {
            let neg_inf = Bus::<8>::constant(0x80); // -128 in signed two's complement!
            let ms0 = mux2_bus(cir, inp.causal_mask.0[0], neg_inf, inp.s0);
            let ms1 = mux2_bus(cir, inp.causal_mask.0[1], neg_inf, inp.s1);
            let ms2 = mux2_bus(cir, inp.causal_mask.0[2], neg_inf, inp.s2);
            let ms3 = mux2_bus(cir, inp.causal_mask.0[3], neg_inf, inp.s3);

            // Stage 1: pairwise max
            let ge01 = i8_ge_exact(cir, ms0, ms1);
            let m01 = mux2_bus(cir, ge01, ms1, ms0);
            let ge23 = i8_ge_exact(cir, ms2, ms3);
            let m23 = mux2_bus(cir, ge23, ms3, ms2);

            // Stage 2: global max
            let ge_top = i8_ge_exact(cir, m01, m23);
            let s_max = mux2_bus(cir, ge_top, m23, m01);

            // Exact unsigned 8-bit subtraction `d_i = s_max - ms_i` (`s_max + ~ms_i + 1`)
            let sub8 = |cir: &mut CircuitBuilder, a: Bus<8>, b: Bus<8>| -> Bus<8> {
                let nb = b.map(|bit| inv(cir, bit));
                RippleAdder::<8>::wire(cir, a, nb, Signal::VDD).sum
            };
            let d0 = sub8(cir, s_max, ms0);
            let d1 = sub8(cir, s_max, ms1);
            let d2 = sub8(cir, s_max, ms2);
            let d3 = sub8(cir, s_max, ms3);

            CausalMax4Out {
                s_max,
                d0,
                d1,
                d2,
                d3,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attn_exp2_shift_mul_and_causal_max4_real_transistors_exact() {
        // 1. Verify AttnExp2ShiftMul on real NMOS/PMOS transistors across all shift regimes + mask + underflow
        let mut b = CircuitBuilder::new("TestAttnExp2ShiftMul");
        let delta = b.input_bus::<8>("delta");
        let valid = b.input("valid");
        let val8 = b.input_bus::<8>("val8");
        let u = AttnExp2ShiftMul::wire(&mut b, delta, valid, val8);
        b.output_bus("p_weight", u.p_weight);
        b.output_bus("pv_term", u.pv_term);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "AttnExp2ShiftMul ERC failed");

        let mut sim = FastSiliconSim::new(&cir).expect("compile AttnExp2ShiftMul");
        let test_vals: [i8; 8] = [-128, -73, -17, -1, 0, 1, 42, 127];
        let test_deltas: [u8; 14] = [0, 1, 3, 4, 7, 8, 12, 16, 20, 24, 28, 31, 32, 255];
        for &vld in &[false, true] {
            for &d in &test_deltas {
                for &v in &test_vals {
                    sim.set_bus(delta, d as u64);
                    sim.set_input(valid, vld);
                    sim.set_bus(val8, (v as u8) as u64);
                    sim.settle();
                    let (exp_p, exp_pv) = ref_attn_exp2_shift_mul(d, vld, v);
                    let got_p = (sim.get_bus(u.p_weight) & 0xFF) as u8;
                    let got_pv = (sim.get_bus(u.pv_term) & 0xFFFF) as u16 as i16;
                    assert_eq!(got_p, exp_p, "p mismatch for valid={vld} d={d} v={v}");
                    assert_eq!(got_pv, exp_pv, "pv mismatch for valid={vld} d={d} v={v}");
                }
            }
        }

        // 2. Verify CausalMax4 on real transistors (causal masks, negative scores, overflow boundary!)
        let mut b2 = CircuitBuilder::new("TestCausalMax4");
        let s: [Bus<8>; 4] = std::array::from_fn(|i| b2.input_bus::<8>(&format!("s{i}")));
        let mask = b2.input_bus::<4>("causal_mask");
        let cm = CausalMax4::wire(&mut b2, s[0], s[1], s[2], s[3], mask);
        b2.output_bus("s_max", cm.s_max);
        b2.output_bus("d0", cm.d0);
        b2.output_bus("d1", cm.d1);
        b2.output_bus("d2", cm.d2);
        b2.output_bus("d3", cm.d3);
        let cir2 = b2.build();
        assert!(analyze_silicon(&cir2).erc_passed(), "CausalMax4 ERC failed");

        let mut sim2 = FastSiliconSim::new(&cir2).expect("compile CausalMax4");
        let cases: [([i8; 4], u8); 5] = [
            ([10, 40, 120, 127], 0b0011),    // future tokens 2,3 masked -> max must be 40!
            ([-100, -120, -10, -50], 0b1111), // all negative -> max = -10
            ([-128, 127, 0, -1], 0b1111),    // full 255 gap (`127 - (-128) = 255`)!
            ([25, 25, 25, 25], 0b1111),      // uniform -> all deltas = 0
            ([5, 90, -40, 12], 0b0101),      // non-contiguous mask {0, 2} -> max = 5
        ];
        let d_outs = [cm.d0, cm.d1, cm.d2, cm.d3];
        for (scores, m) in cases {
            for i in 0..4 {
                sim2.set_bus(s[i], (scores[i] as u8) as u64);
            }
            sim2.set_bus(mask, m as u64);
            sim2.settle();
            let masked: [i8; 4] = std::array::from_fn(|i| if (m >> i) & 1 == 1 { scores[i] } else { -128 });
            let exp_max = *masked.iter().max().unwrap();
            let got_max = (sim2.get_bus(cm.s_max) & 0xFF) as u8 as i8;
            assert_eq!(got_max, exp_max, "s_max mismatch for scores={scores:?} mask={m:#b}");
            for i in 0..4 {
                let exp_d = ((exp_max as i16) - (masked[i] as i16)) as u8;
                let got_d = (sim2.get_bus(d_outs[i]) & 0xFF) as u8;
                assert_eq!(got_d, exp_d, "d{i} mismatch for scores={scores:?} mask={m:#b}");
            }
        }
    }
}
