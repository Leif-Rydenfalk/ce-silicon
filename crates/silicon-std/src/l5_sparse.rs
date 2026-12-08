//! Layer 5g: Hardware Product-Key Micro-Expert Router Primitives (`l5_sparse.rs`)!
//!
//! Built 100% from real static NMOS/PMOS CMOS transistors (zero external crates) to accelerate
//! **`UltraSparse-10T`** (1M+ fine-grained PEER/Product-Key micro-experts per layer):
//! - **`SignedMaxPair8`**: Signed 8-bit hardware comparator (`a >= b`) + winner value & 2-bit expert ID mux.
//! - **`ProductKeyRouter4`**: Hardware 4-way signed Ternary Key Matcher + 1-cycle binary-tree ArgMax
//!   selector — selects the winning micro-expert ID in pure CMOS without GPU kernel-launch overhead!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::mux2_bus;
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact signed 8-bit `a >= b` comparison in pure CMOS (`a - b` signed overflow-safe!).
fn i8_ge_exact(cir: &mut CircuitBuilder, a: Bus<8>, b: Bus<8>) -> Signal {
    let nb = b.map(|bit| inv(cir, bit));
    let diff = RippleAdder::<8>::wire(cir, a, nb, Signal::VDD).sum;
    let a_s = a.bit::<7>();
    let b_s = b.bit::<7>();
    let d_s = diff.bit::<7>();
    let ab_diff = xor2(cir, a_s, b_s);
    let ad_diff = xor2(cir, a_s, d_s);
    let ovf = and2(cir, ab_diff, ad_diff);
    let lt = xor2(cir, d_s, ovf); // a < b iff sign(a-b) ^ ovf
    inv(cir, lt)
}

silicon_module! {
    /// Hardware 8-Bit Signed Max + Expert ID Selector (`SignedMaxPair8`)!
    /// Selects `(max_val, win_id)` from `(val_a, id_a)` and `(val_b, id_b)` in pure static CMOS.
    pub module SignedMaxPair8 (name = "signed_max_pair8") {
        inputs SignedMaxPair8In {
            val_a: Bus<8>,
            id_a: Bus<2>,
            val_b: Bus<8>,
            id_b: Bus<2>,
        }
        outputs SignedMaxPair8Out {
            max_val: Bus<8>,
            win_id: Bus<2>,
        }
        build(cir, inp) {
            let a_ge_b = i8_ge_exact(cir, inp.val_a, inp.val_b);
            let max_val = mux2_bus(cir, a_ge_b, inp.val_b, inp.val_a);
            let win_id = mux2_bus(cir, a_ge_b, inp.id_b, inp.id_a);
            SignedMaxPair8Out { max_val, win_id }
        }
    }
}

silicon_module! {
    /// Hardware 4-Way Product-Key Micro-Expert ArgMax Router (`ProductKeyRouter4`)!
    ///
    /// Takes 4 signed 8-bit micro-expert key scores `s0..s3` (computed by ternary key matchers)
    /// and resolves BOTH the **Top-1 Winning Micro-Expert ID (`top1_id`)** and its **Score (`top1_score`)**
    /// in a 2-stage binary comparator tree in **1 single clock cycle**!
    pub module ProductKeyRouter4 (name = "product_key_router4") {
        inputs ProductKeyRouter4In {
            s0: Bus<8>,
            s1: Bus<8>,
            s2: Bus<8>,
            s3: Bus<8>,
        }
        outputs ProductKeyRouter4Out {
            top1_id: Bus<2>,
            top1_score: Bus<8>,
        }
        build(cir, inp) {
            let m01 = SignedMaxPair8::wire(
                cir,
                inp.s0,
                Bus::<2>::constant(0),
                inp.s1,
                Bus::<2>::constant(1),
            );
            let m23 = SignedMaxPair8::wire(
                cir,
                inp.s2,
                Bus::<2>::constant(2),
                inp.s3,
                Bus::<2>::constant(3),
            );
            let win = SignedMaxPair8::wire(cir, m01.max_val, m01.win_id, m23.max_val, m23.win_id);
            let _ = (and2, or2, xor2);
            ProductKeyRouter4Out {
                top1_id: win.win_id,
                top1_score: win.max_val,
            }
        }
    }
}
