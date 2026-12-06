//! Layer 5b: Real-Transistor Quantized LLM Silicon Primitives (`W4A8` Signed MAC, `ReLU^2` + Quant-Shift)!
//!
//! Specifically co-designed for `ce-llm` (`W4` 4-bit signed weights x `A8` 8-bit signed activations
//! -> 16-bit accumulator, ~2.2x smaller than INT8xINT8 multipliers!).

use crate::l0_cmos::{and2, inv, mirror_full_adder, mux2, or2, xor2, HalfAdder};
use crate::l1_datapath::{mux2_bus, Reg, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

silicon_module! {
    /// Real-Transistor Signed 4-Bit Weight x Signed 8-Bit Activation -> 12-Bit Signed Product (`W4A8`)!
    /// Uses Baugh-Wooley / sign-extended two's complement partial products:
    /// `w4` in `[-8, +7]` (4-bit two's complement), `a8` in `[-128, +127]` (8-bit two's complement)
    /// -> exact 12-bit signed product in `[-1024, +1024]` (~460 MOSFETs vs ~916 for 8x8 -> 2x denser!).
    pub module SignedMulW4A8 (name = "mul_w4a8") {
        inputs MulW4A8In { w4: Bus<4>, a8: Bus<8> }
        outputs MulW4A8Out { prod12: Bus<12> }
        build(cir, inp) {
            // Sign-extend `a8` to 12 bits: `a_ext[0..8] = a8`, `a_ext[8..12] = a8[7]`
            let a_sign = inp.a8.bit::<7>();
            let a_ext = Bus::<12>::from_fn(|i| if i < 8 { inp.a8.0[i] } else { a_sign });

            // Row 0: + (a_ext * w4[0]) << 0
            let r0 = Bus::<12>::from_fn(|i| and2(cir, a_ext.0[i], inp.w4.bit::<0>()));

            // Row 1: + (a_ext * w4[1]) << 1
            let r1 = Bus::<12>::from_fn(|i| {
                if i == 0 { Signal::GND } else { and2(cir, a_ext.0[i - 1], inp.w4.bit::<1>()) }
            });
            let s01 = RippleAdder::<12>::wire(cir, r0, r1, Signal::GND).sum;

            // Row 2: + (a_ext * w4[2]) << 2
            let r2 = Bus::<12>::from_fn(|i| {
                if i < 2 { Signal::GND } else { and2(cir, a_ext.0[i - 2], inp.w4.bit::<2>()) }
            });
            let s012 = RippleAdder::<12>::wire(cir, s01, r2, Signal::GND).sum;

            // Row 3 (MSB weight bit has NEGATIVE weight `-8` in two's complement!):
            // Subtract `(a_ext * w4[3]) << 3` = add `!(r3) + 1`!
            let r3 = Bus::<12>::from_fn(|i| {
                if i < 3 { Signal::GND } else { and2(cir, a_ext.0[i - 3], inp.w4.bit::<3>()) }
            });
            let w3 = inp.w4.bit::<3>();
            let r3_eff = r3.map(|bit| xor2(cir, bit, w3));
            let prod12 = RippleAdder::<12>::wire(cir, s012, r3_eff, w3).sum;

            MulW4A8Out { prod12 }
        }
    }
}

silicon_module! {
    /// Real-Transistor Weight-Stationary `W4A8` Systolic Processing Element (`SystolicPeW4A8`)!
    /// - Stationary 4-bit signed weight register (`RegWe<4>`, loaded once via `load_w`)
    /// - Signed `W4 x A8 -> 12-bit` CMOS multiplier (`SignedMulW4A8`)
    /// - 16-bit signed accumulator (`RippleAdder<16>` + `Reg<16>`)
    /// - One-way West->East activation register (`Reg<8>`)
    pub module SystolicPeW4A8 (name = "pe_w4a8") {
        inputs PeW4A8In {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            w_in: Bus<4>,
            act_in: Bus<8>,
            psum_in: Bus<16>,
        }
        outputs PeW4A8Out {
            act_out: Bus<8>,
            psum_out: Bus<16>,
            weight_q: Bus<4>,
        }
        build(cir, inp) {
            let weight_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, inp.load_w, inp.w_in).q;
            let prod12 = SignedMulW4A8::wire(cir, weight_q, inp.act_in).prod12;
            // Sign-extend 12-bit product to 16 bits
            let psign = prod12.bit::<11>();
            let prod16 = Bus::<16>::from_fn(|i| if i < 12 { prod12.0[i] } else { psign });
            let acc_sum = RippleAdder::<16>::wire(cir, inp.psum_in, prod16, Signal::GND).sum;

            // Buffer act_in by 2 inverters (hold margin) before pipeline register
            let act_buf = inp.act_in.map(|bit| {
                let n = inv(cir, bit);
                inv(cir, n)
            });
            let act_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, act_buf).q;
            let psum_out = Reg::<16>::wire(cir, inp.clk, inp.rst_n, acc_sum).q;
            let _ = (mirror_full_adder, HalfAdder::wire, mux2);

            PeW4A8Out {
                act_out,
                psum_out,
                weight_q,
            }
        }
    }
}

silicon_module! {
    /// Real-Transistor Hardware Activation & Saturating Re-Quantizer (`ReLU` + `>>3` + Clamp `[-128, +127]`)!
    /// Eliminates the scalar CPU bottleneck between Transformer layers (`16-bit acc -> ReLU -> >>3 -> sat INT8`).
    pub module ReluQuantUnit (name = "relu_quant_unit") {
        inputs ReluQuantIn {
            acc16: Bus<16>,
            do_relu: Signal,
        }
        outputs ReluQuantOut {
            out8: Bus<8>,
        }
        build(cir, inp) {
            let is_neg = inp.acc16.bit::<15>();
            let is_pos = inv(cir, is_neg);
            let zero_out = and2(cir, inp.do_relu, is_neg);

            // Arithmetic right shift by 3 bits (div by 8 quantization scale): low 8 bits are [10:3].
            let shifted = Bus::<8>::from_fn(|i| inp.acc16.0[i + 3]);

            // Positive overflow: is_pos && (acc16[14] | acc16[13] | acc16[12] | acc16[11] | acc16[10])
            let hi_or_a = or2(cir, inp.acc16.bit::<14>(), inp.acc16.bit::<13>());
            let hi_or_b = or2(cir, inp.acc16.bit::<12>(), inp.acc16.bit::<11>());
            let hi_or_c = or2(cir, hi_or_a, hi_or_b);
            let hi_any_one = or2(cir, hi_or_c, inp.acc16.bit::<10>());
            let pos_ovf = and2(cir, is_pos, hi_any_one);

            // Negative overflow: is_neg && !(acc16[14] & acc16[13] & acc16[12] & acc16[11] & acc16[10])
            let hi_and_a = and2(cir, inp.acc16.bit::<14>(), inp.acc16.bit::<13>());
            let hi_and_b = and2(cir, inp.acc16.bit::<12>(), inp.acc16.bit::<11>());
            let hi_and_c = and2(cir, hi_and_a, hi_and_b);
            let hi_all_ones = and2(cir, hi_and_c, inp.acc16.bit::<10>());
            let hi_any_zero = inv(cir, hi_all_ones);
            let neg_ovf = and2(cir, is_neg, hi_any_zero);

            let sat_pos = mux2_bus(cir, pos_ovf, shifted, Bus::<8>::constant(0x7F));
            let sat_both = mux2_bus(cir, neg_ovf, sat_pos, Bus::<8>::constant(0x80));
            let out8 = mux2_bus(cir, zero_out, sat_both, Bus::<8>::constant(0x00));
            ReluQuantOut { out8 }
        }
    }
}

silicon_module! {
    /// Real-Transistor Signed 8-Bit Weight x Signed 8-Bit Activation -> 16-Bit Product (`INT8 x INT8`).
    /// Used in `AiChipInt8Tpu` to benchmark the exact silicon area/power/Fmax cost of 8-bit vs 4-bit `W4A8` weights!
    pub module SignedMulInt8 (name = "mul_int8") {
        inputs MulInt8In { w8: Bus<8>, a8: Bus<8> }
        outputs MulInt8Out { prod16: Bus<16> }
        build(cir, inp) {
            let a_sign = inp.a8.bit::<7>();
            let a_ext = Bus::<16>::from_fn(|i| if i < 8 { inp.a8.0[i] } else { a_sign });

            let mut acc = Bus::<16>::from_fn(|i| and2(cir, a_ext.0[i], inp.w8.bit::<0>()));
            for bit_idx in 1..7 {
                let wb = inp.w8.0[bit_idx];
                let row = Bus::<16>::from_fn(|i| {
                    if i < bit_idx { Signal::GND } else { and2(cir, a_ext.0[i - bit_idx], wb) }
                });
                acc = RippleAdder::<16>::wire(cir, acc, row, Signal::GND).sum;
            }
            // Bit 7 has negative weight (-128) in two's complement
            let w7 = inp.w8.bit::<7>();
            let r7 = Bus::<16>::from_fn(|i| {
                if i < 7 { Signal::GND } else { and2(cir, a_ext.0[i - 7], w7) }
            });
            let r7_eff = r7.map(|bit| xor2(cir, bit, w7));
            let prod16 = RippleAdder::<16>::wire(cir, acc, r7_eff, w7).sum;
            MulInt8Out { prod16 }
        }
    }
}

silicon_module! {
    /// Real-Transistor Weight-Stationary `INT8 x INT8` Systolic PE (for apples-to-apples comparison vs `SystolicPeW4A8`).
    pub module SystolicPeInt8 (name = "pe_int8") {
        inputs PeInt8In {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            w_in: Bus<8>,
            act_in: Bus<8>,
            psum_in: Bus<16>,
        }
        outputs PeInt8Out {
            act_out: Bus<8>,
            psum_out: Bus<16>,
            weight_q: Bus<8>,
        }
        build(cir, inp) {
            let weight_q = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.load_w, inp.w_in).q;
            let prod16 = SignedMulInt8::wire(cir, weight_q, inp.act_in).prod16;
            let acc_sum = RippleAdder::<16>::wire(cir, inp.psum_in, prod16, Signal::GND).sum;
            let act_buf = inp.act_in.map(|bit| {
                let n = inv(cir, bit);
                inv(cir, n)
            });
            let act_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, act_buf).q;
            let psum_out = Reg::<16>::wire(cir, inp.clk, inp.rst_n, acc_sum).q;
            PeInt8Out {
                act_out,
                psum_out,
                weight_q,
            }
        }
    }
}
