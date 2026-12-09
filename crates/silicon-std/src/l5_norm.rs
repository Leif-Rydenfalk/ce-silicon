//! Layer 5k: Zero-Multiplier, Zero-Divider, Zero-Sqrt Hardware Pre-Normalizer (`L1ShiftNorm4`)!
//!
//! Eliminates the **LAST remaining floating-point / multiplier / square-root / divider block**
//! in a modern Pre-Norm LLM Transformer (`RMSNorm` -> `L1ShiftNorm4`) using 100% static NMOS/PMOS
//! CMOS transistors (**0 multipliers, 0 dividers, 0 sqrt units, 0 LUT ROMs, 0 DSP48E2**):
//!
//! 1. **`Abs9FromI8`**: Exact overflow-free 9-bit unsigned magnitude `|x|` for all `x ∈ [-128, +127]`
//!    (including `|-128| = +128` via HalfAdder conditional negation!).
//! 2. **10-Bit L1-Norm Sum Tree**: `l1_sum = |x0| + |x1| + |x2| + |x3|` in `0..=512`.
//! 3. **`L1ShiftNormLane16`**: Priority-encoded shift + `0.75×` half-bit reciprocal refinement on
//!    hardwired `sext16(x_i << 7)` (`mean(|y_i|) ≈ 32` across a `42×` input amplitude dynamic range!):
//!    `y_i = sat_i8((sext16(x_i << 7) >>> msb(l1_sum)) - (half_bit ? (sext16(x_i << 7) >>> (msb+2)) : 0))`

use crate::l0_cmos::{and2, inv, or2, xor2, HalfAdder};
use crate::l1_datapath::mux2_bus;
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Compact W-bit conditional two's-complement negator using HalfAdders.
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

/// Exact software reference for `Abs9FromI8` (`|x|` in `0..=128`, overflow-free at `-128`!).
#[inline]
pub const fn ref_abs9_from_i8(x: i8) -> u16 {
    let xi = x as i16;
    if xi < 0 { (-xi) as u16 } else { xi as u16 }
}

/// Exact software reference for `L1ShiftNormLane16` (100% bit-exact with static CMOS netlist!).
#[inline]
pub const fn ref_l1_shift_norm_lane(x: i8, l1_sum: u16) -> i8 {
    let d = l1_sum & 0x3FF;
    if d == 0 {
        return 0;
    }
    let x16: i32 = (x as i32) << 7;
    let mut msb: u32 = 0;
    let mut bit: u32 = 0;
    while bit < 10 {
        if ((d >> bit) & 1) != 0 {
            msb = bit;
        }
        bit += 1;
    }
    let base = x16 >> msb;
    let half_bit = msb >= 1 && (((d >> (msb - 1)) & 1) != 0);
    let qtr = if half_bit { x16 >> (msb + 2) } else { 0 };
    let refined = base - qtr;
    if refined > 127 {
        127
    } else if refined < -128 {
        -128
    } else {
        refined as i8
    }
}

/// Exact software reference for `L1ShiftNorm4`: returns `(l1_sum, [y0, y1, y2, y3])`.
#[inline]
pub const fn ref_l1_shift_norm4(x: [i8; 4]) -> (u16, [i8; 4]) {
    let l1 = ref_abs9_from_i8(x[0])
        + ref_abs9_from_i8(x[1])
        + ref_abs9_from_i8(x[2])
        + ref_abs9_from_i8(x[3]);
    let y = [
        ref_l1_shift_norm_lane(x[0], l1),
        ref_l1_shift_norm_lane(x[1], l1),
        ref_l1_shift_norm_lane(x[2], l1),
        ref_l1_shift_norm_lane(x[3], l1),
    ];
    (l1, y)
}

silicon_module! {
    /// Overflow-Free 9-Bit Unsigned Magnitude Unit (`Abs9FromI8`) in Pure Static CMOS!
    /// Computes exact `|x|` in `0..=128` for all `x ∈ [-128, +127]` (even `|-128| = +128`!).
    pub module Abs9FromI8 (name = "abs9_from_i8") {
        inputs Abs9FromI8In {
            x: Bus<8>,
        }
        outputs Abs9FromI8Out {
            abs9: Bus<9>,
        }
        build(cir, inp) {
            let sign = inp.x.0[7];
            let x9 = Bus::<9>::from_fn(|i| if i < 8 { inp.x.0[i] } else { sign });
            let abs9 = cond_neg_ha::<9>(cir, x9, sign);
            Abs9FromI8Out { abs9 }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier, Zero-Divider, Zero-Sqrt Single-Channel L1 Shift-Norm Lane (`L1ShiftNormLane16`)!
    ///
    /// Computes `sat_i8((sext16(x8 << 7) >>> msb(den10)) - (half_bit ? (sext16(x8 << 7) >>> (msb+2)) : 0))`
    /// with zero multipliers, zero dividers, and zero division-by-zero hazards (`den10 == 0 -> 0`).
    pub module L1ShiftNormLane16 (name = "l1_shift_norm_lane16") {
        inputs L1ShiftNormLane16In {
            x8: Bus<8>,
            den10: Bus<10>,
        }
        outputs L1ShiftNormLane16Out {
            y8: Bus<8>,
        }
        build(cir, inp) {
            // Hardwired `x16 = sext16(x8 << 7)` (0 transistors — pure wire routing!)
            let sign = inp.x8.0[7];
            let x16 = Bus::<16>::from_fn(|bit| {
                if bit < 7 {
                    Signal::GND
                } else if bit < 15 {
                    inp.x8.0[bit - 7]
                } else {
                    sign
                }
            });
            let ashr16 = |k: usize| -> Bus<16> {
                Bus::<16>::from_fn(|bit| {
                    let src = bit + k;
                    if src < 16 { x16.0[src] } else { sign }
                })
            };

            let zero16 = Bus::<16>::constant(0);
            let mut base = zero16;
            let mut qtr = zero16;
            for k in 0..10 {
                let cand_base = ashr16(k);
                let cand_qtr = if k >= 1 {
                    mux2_bus(cir, inp.den10.0[k - 1], zero16, ashr16(k + 2))
                } else {
                    zero16
                };
                base = mux2_bus(cir, inp.den10.0[k], base, cand_base);
                qtr = mux2_bus(cir, inp.den10.0[k], qtr, cand_qtr);
            }

            let nqtr = qtr.map(|bit| inv(cir, bit));
            let refined = RippleAdder::<16>::wire(cir, base, nqtr, Signal::VDD).sum;

            // Saturate signed 16-bit `refined` to signed INT8 `[-128, +127]`
            let mut any_hi_1 = refined.0[7];
            let mut all_hi_1 = refined.0[7];
            for bit in 8..15 {
                any_hi_1 = or2(cir, any_hi_1, refined.0[bit]);
                all_hi_1 = and2(cir, all_hi_1, refined.0[bit]);
            }
            let n_sign = inv(cir, refined.0[15]);
            let n_all_hi = inv(cir, all_hi_1);
            let pos_ovf = and2(cir, n_sign, any_hi_1);
            let neg_ovf = and2(cir, refined.0[15], n_all_hi);

            let raw8 = Bus::<8>::from_fn(|i| refined.0[i]);
            let after_pos = mux2_bus(cir, pos_ovf, raw8, Bus::<8>::constant(0x7F));
            let y8 = mux2_bus(cir, neg_ovf, after_pos, Bus::<8>::constant(0x80));
            L1ShiftNormLane16Out { y8 }
        }
    }
}

silicon_module! {
    /// Complete 4-Channel Zero-Multiplier, Zero-Divider, Zero-Sqrt Pre-Normalizer (`L1ShiftNorm4`)!
    /// Replaces Pre-RMSNorm in LLM Transformer blocks with pure static CMOS shift-add normalization
    /// (`l1_sum = sum(|x_i|)`; `y_i ≈ 32 * x_i / mean(|x|)`).
    pub module L1ShiftNorm4 (name = "l1_shift_norm4") {
        inputs L1ShiftNorm4In {
            x0: Bus<8>,
            x1: Bus<8>,
            x2: Bus<8>,
            x3: Bus<8>,
        }
        outputs L1ShiftNorm4Out {
            l1_sum: Bus<10>,
            y0: Bus<8>,
            y1: Bus<8>,
            y2: Bus<8>,
            y3: Bus<8>,
        }
        build(cir, inp) {
            let a0 = Abs9FromI8::wire(cir, inp.x0).abs9;
            let a1 = Abs9FromI8::wire(cir, inp.x1).abs9;
            let a2 = Abs9FromI8::wire(cir, inp.x2).abs9;
            let a3 = Abs9FromI8::wire(cir, inp.x3).abs9;

            let zext10 = |a: Bus<9>| -> Bus<10> {
                Bus::<10>::from_fn(|i| if i < 9 { a.0[i] } else { Signal::GND })
            };
            let s01 = RippleAdder::<10>::wire(cir, zext10(a0), zext10(a1), Signal::GND).sum;
            let s23 = RippleAdder::<10>::wire(cir, zext10(a2), zext10(a3), Signal::GND).sum;
            let l1_sum = RippleAdder::<10>::wire(cir, s01, s23, Signal::GND).sum;

            let y0 = L1ShiftNormLane16::wire(cir, inp.x0, l1_sum).y8;
            let y1 = L1ShiftNormLane16::wire(cir, inp.x1, l1_sum).y8;
            let y2 = L1ShiftNormLane16::wire(cir, inp.x2, l1_sum).y8;
            let y3 = L1ShiftNormLane16::wire(cir, inp.x3, l1_sum).y8;

            L1ShiftNorm4Out {
                l1_sum,
                y0,
                y1,
                y2,
                y3,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abs9_from_i8_is_exact_across_all_256_inputs() {
        let mut b = CircuitBuilder::new("abs9_test");
        let x = b.input_bus::<8>("x");
        let out = Abs9FromI8::wire(&mut b, x).abs9;
        b.output_bus("abs9", out);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "Abs9FromI8 ERC failed");
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile Abs9FromI8"),
        );

        for raw in 0u8..=255 {
            let xi = raw as i8;
            sim.set_bus(x, raw as u64);
            sim.settle();
            let got = (sim.get_bus(out) & 0x1FF) as u16;
            assert_eq!(got, ref_abs9_from_i8(xi), "Abs9 mismatch for x={xi}");
        }
    }

    #[test]
    fn l1_shift_norm4_matches_reference_across_42x_dynamic_range() {
        let mut b = CircuitBuilder::new("l1_shift_norm4_test");
        let x: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("x{i}")));
        let u = L1ShiftNorm4::wire(&mut b, x[0], x[1], x[2], x[3]);
        b.output_bus("l1_sum", u.l1_sum);
        b.output_bus("y0", u.y0);
        b.output_bus("y1", u.y1);
        b.output_bus("y2", u.y2);
        b.output_bus("y3", u.y3);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "L1ShiftNorm4 ERC failed");
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile L1ShiftNorm4"),
        );

        let vectors: [[i8; 4]; 8] = [
            [0, 0, 0, 0],
            [3, -3, 3, -3],
            [10, -10, 10, -10],
            [64, -64, 64, -64],
            [-128, -128, -128, -128],
            [127, 0, 0, 0],
            [20, -40, 15, -5],
            [-128, 127, -1, 2],
        ];
        for v in vectors {
            for i in 0..4 {
                sim.set_bus(x[i], (v[i] as u8) as u64);
            }
            sim.settle();
            let got_l1 = (sim.get_bus(u.l1_sum) & 0x3FF) as u16;
            let got_y = [
                (sim.get_bus(u.y0) & 0xFF) as u8 as i8,
                (sim.get_bus(u.y1) & 0xFF) as u8 as i8,
                (sim.get_bus(u.y2) & 0xFF) as u8 as i8,
                (sim.get_bus(u.y3) & 0xFF) as u8 as i8,
            ];
            let (exp_l1, exp_y) = ref_l1_shift_norm4(v);
            assert_eq!(got_l1, exp_l1, "L1 sum mismatch for v={v:?}");
            assert_eq!(got_y, exp_y, "L1ShiftNorm4 mismatch for v={v:?}");
        }
        // Verify exact 32-scale normalization at power-of-2 L1 sum (`l1_sum = 256 -> ±32`!)
        assert_eq!(ref_l1_shift_norm4([64, -64, 64, -64]), (256, [32, -32, 32, -32]));
        assert_eq!(ref_l1_shift_norm4([-128, -128, -128, -128]), (512, [-32, -32, -32, -32]));
    }
}
