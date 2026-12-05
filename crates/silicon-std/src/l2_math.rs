//! Layer 2: Typed Arithmetic Silicon Units built recursively from Layers 0 & 1!

use crate::l0_cmos::{
    and2, inv, mirror_full_adder, mux2, nor2, or2, xor2, HalfAdder,
};
use crate::l1_datapath::{barrel_shift_8, is_zero, mux2_bus, mux8_bus};
use silicon_core::prelude::*;

silicon_module! {
    /// Parameterized W-bit Ripple-Carry Adder built from real 28T CMOS Mirror Full Adders!
    pub module RippleAdder<const W: usize> (name = "ripple_adder") {
        inputs RippleAdderIn { a: Bus<W>, b: Bus<W>, cin: Signal }
        outputs RippleAdderOut { sum: Bus<W>, cout: Signal, carry_into_msb: Signal }
        build(cir, inp) {
            let mut sum = [Signal::GND; W];
            let mut c = inp.cin;
            let mut c_prev = inp.cin;
            for i in 0..W {
                c_prev = c;
                let (s, co) = mirror_full_adder(cir, inp.a.0[i], inp.b.0[i], c);
                sum[i] = s;
                c = co;
            }
            RippleAdderOut {
                sum: Bus::new(sum),
                cout: c,
                carry_into_msb: c_prev,
            }
        }
    }
}

silicon_module! {
    /// Parameterized W-bit Adder/Subtractor (`sub=0`: `a + b`, `sub=1`: `a - b`) with Z/C/N/V flags!
    pub module AddSub<const W: usize> (name = "add_sub") {
        inputs AddSubIn { a: Bus<W>, b: Bus<W>, sub: Signal }
        outputs AddSubOut {
            result: Bus<W>,
            carry: Signal,
            overflow: Signal,
            zero: Signal,
            negative: Signal,
        }
        build(cir, inp) {
            let b_eff = inp.b.map(|bit| xor2(cir, bit, inp.sub));
            let add = RippleAdder::<W>::wire(cir, inp.a, b_eff, inp.sub);
            let overflow = xor2(cir, add.cout, add.carry_into_msb);
            let zero = is_zero(cir, add.sum);
            let negative = add.sum.0[W - 1];
            AddSubOut {
                result: add.sum,
                carry: add.cout,
                overflow,
                zero,
                negative,
            }
        }
    }
}

silicon_module! {
    /// Full 8x8 -> 16-bit Combinational CMOS Braun Array Multiplier (built from AND2 + HalfAdder + 28T MirrorFA).
    pub module ArrayMultiplier8x8Full (name = "mul_8x8_full") {
        inputs Mul8FullIn { a: Bus<8>, b: Bus<8> }
        outputs Mul8FullOut { prod: Bus<16> }
        build(cir, inp) {
            let mut pp = [[Signal::GND; 8]; 8];
            for row in 0..8 {
                for col in 0..8 {
                    pp[row][col] = and2(cir, inp.a.0[col], inp.b.0[row]);
                }
            }
            let mut prod = [Signal::GND; 16];
            prod[0] = pp[0][0];
            let mut acc = [Signal::GND; 8];
            for col in 1..8 {
                acc[col - 1] = pp[0][col];
            }
            acc[7] = Signal::GND;

            for row in 1..8 {
                let mut next_acc = [Signal::GND; 8];
                let mut carry = Signal::GND;
                for col in 0..8 {
                    let (s, co) = if col == 0 {
                        let ha = HalfAdder::wire(cir, acc[0], pp[row][0]);
                        (ha.sum, ha.carry)
                    } else {
                        mirror_full_adder(cir, acc[col], pp[row][col], carry)
                    };
                    if col == 0 {
                        prod[row] = s;
                    } else {
                        next_acc[col - 1] = s;
                    }
                    carry = co;
                }
                next_acc[7] = carry;
                acc = next_acc;
            }
            for i in 0..8 {
                prod[8 + i] = acc[i];
            }
            Mul8FullOut { prod: Bus::new(prod) }
        }
    }
}

silicon_module! {
    /// Truncated WxW -> W-bit Combinational CMOS Array Multiplier (optimal low-W product for CPU ALU).
    pub module ArrayMultiplierLow<const W: usize> (name = "mul_array") {
        inputs MulLowIn { a: Bus<W>, b: Bus<W> }
        outputs MulLowOut { prod: Bus<W> }
        build(cir, inp) {
            let mut prod = [Signal::GND; W];
            let mut acc: Vec<Signal> = (0..W).map(|col| and2(cir, inp.a.0[col], inp.b.0[0])).collect();
            prod[0] = acc[0];
            for row in 1..W {
                let rem = W - row;
                let mut next_acc = Vec::with_capacity(rem);
                let mut carry = Signal::GND;
                for k in 0..rem {
                    let p_bit = and2(cir, inp.a.0[k], inp.b.0[row]);
                    let acc_bit = acc[k + 1];
                    let (s, co) = if k == 0 {
                        let ha = HalfAdder::wire(cir, acc_bit, p_bit);
                        (ha.sum, ha.carry)
                    } else {
                        mirror_full_adder(cir, acc_bit, p_bit, carry)
                    };
                    next_acc.push(s);
                    carry = co;
                }
                prod[row] = next_acc[0];
                acc = next_acc;
            }
            MulLowOut { prod: Bus::new(prod) }
        }
    }
}

silicon_module! {
    /// Combinational 8-bit Unsigned CMOS Restoring Divider (Quotient + Remainder + DivByZero flag).
    pub module RestoringDivider8 (name = "div_8bit") {
        inputs Div8In { dividend: Bus<8>, divisor: Bus<8> }
        outputs Div8Out { quotient: Bus<8>, remainder: Bus<8>, div_by_zero: Signal }
        build(cir, inp) {
            let div_by_zero = is_zero(cir, inp.divisor);
            let div_inv = inp.divisor.map(|bit| inv(cir, bit));
            let div_ext_inv: Bus<9> = div_inv.concat::<1, 9>(Bus::new([Signal::VDD]));

            let mut rem = Bus::<8>::constant(0);
            let mut quot = [Signal::GND; 8];

            for step in (0..8).rev() {
                let trial: Bus<9> = Bus::new([inp.dividend.0[step]]).concat::<8, 9>(rem);
                let sub = RippleAdder::<9>::wire(cir, trial, div_ext_inv, Signal::VDD);
                let q_bit = sub.cout;
                quot[step] = q_bit;
                rem = mux2_bus(cir, q_bit, trial.slice::<0, 8>(), sub.sum.slice::<0, 8>());
            }
            Div8Out {
                quotient: Bus::new(quot),
                remainder: rem,
                div_by_zero,
            }
        }
    }
}

pub const ALU_ADD: u8 = 0;
pub const ALU_SUB: u8 = 1;
pub const ALU_MUL: u8 = 2;
pub const ALU_AND: u8 = 3;
pub const ALU_OR: u8 = 4;
pub const ALU_XOR: u8 = 5;
pub const ALU_SHL: u8 = 6;
pub const ALU_SHR: u8 = 7;

silicon_module! {
    /// Complete 8-bit Real-Transistor CMOS ALU (ADD, SUB, MUL, AND, OR, XOR, SHL, SHR + Z/C/N/V flags).
    pub module Alu8 (name = "alu8") {
        inputs Alu8In { a: Bus<8>, b: Bus<8>, op: Bus<3> }
        outputs Alu8Out {
            result: Bus<8>,
            flag_z: Signal,
            flag_c: Signal,
            flag_n: Signal,
            flag_v: Signal,
        }
        build(cir, inp) {
            let addsub = AddSub::<8>::wire(cir, inp.a, inp.b, inp.op.bit::<0>());
            let mul = ArrayMultiplierLow::<8>::wire(cir, inp.a, inp.b);

            let (and_res, or_res, xor_res) = cir.with_scope("bitwise", |cir| {
                let a = inp.a.zip_with(inp.b, |x, y| and2(cir, x, y));
                let o = inp.a.zip_with(inp.b, |x, y| or2(cir, x, y));
                let x = inp.a.zip_with(inp.b, |x, y| xor2(cir, x, y));
                (a, o, x)
            });

            let shamt = inp.b.slice::<0, 3>();
            let (shl_res, shr_res) = cir.with_scope("barrel_shifter", |cir| {
                let l = barrel_shift_8(cir, inp.a, shamt, false);
                let r = barrel_shift_8(cir, inp.a, shamt, true);
                (l, r)
            });

            let result = cir.with_scope("result_mux", |cir| {
                mux8_bus(
                    cir,
                    inp.op,
                    [
                        addsub.result,
                        addsub.result,
                        mul.prod,
                        and_res,
                        or_res,
                        xor_res,
                        shl_res,
                        shr_res,
                    ],
                )
            });

            let (flag_z, flag_c, flag_n, flag_v) = cir.with_scope("flags", |cir| {
                let z = is_zero(cir, result);
                let n = result.msb();
                let is_addsub = nor2(cir, inp.op.bit::<1>(), inp.op.bit::<2>());
                let c = mux2(cir, is_addsub, Signal::GND, addsub.carry);
                let v = mux2(cir, is_addsub, Signal::GND, addsub.overflow);
                (z, c, n, v)
            });

            Alu8Out {
                result,
                flag_z,
                flag_c,
                flag_n,
                flag_v,
            }
        }
    }
}
