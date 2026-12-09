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

/// Helper: exact 4-bit equality comparator (`a == b`) in pure CMOS (XNOR + 4-input AND).
fn eq4_exact(cir: &mut CircuitBuilder, a: Bus<4>, b: Bus<4>) -> Signal {
    let x0 = xor2(cir, a.0[0], b.0[0]);
    let x1 = xor2(cir, a.0[1], b.0[1]);
    let x2 = xor2(cir, a.0[2], b.0[2]);
    let x3 = xor2(cir, a.0[3], b.0[3]);
    let e0 = inv(cir, x0);
    let e1 = inv(cir, x1);
    let e2 = inv(cir, x2);
    let e3 = inv(cir, x3);
    let e01 = and2(cir, e0, e1);
    let e23 = and2(cir, e2, e3);
    and2(cir, e01, e23)
}

// Helper: exact signed 8-bit Top-2 selector across 4 scores `s0..s3` in pure CMOS!
// Computes `(top1_id, top1_score, top2_id, top2_score)` in 1 combinational pass by finding
// `(max01, min01)` and `(max23, min23)`:
//   - `top1 = max(max01, max23)`
//   - `top2 = max(other_pair_max, loser_of_winning_pair)` — exact mathematical Top-2!
silicon_module! {
    /// Hardware 4-Way Signed Top-2 Selector (`Top2Router4`)!
    /// Returns both Top-1 (`id1, score1`) and Top-2 (`id2, score2`) from 4 signed 8-bit scores
    /// in a single combinational clock cycle (0 loops, 0 sorting passes!).
    pub module Top2Router4 (name = "top2_router4") {
        inputs Top2Router4In {
            s0: Bus<8>,
            s1: Bus<8>,
            s2: Bus<8>,
            s3: Bus<8>,
        }
        outputs Top2Router4Out {
            top1_id: Bus<2>,
            top1_score: Bus<8>,
            top2_id: Bus<2>,
            top2_score: Bus<8>,
        }
        build(cir, inp) {
            // Pair (0, 1): sort into (max01, min01)
            let ge01 = i8_ge_exact(cir, inp.s0, inp.s1);
            let max01_v = mux2_bus(cir, ge01, inp.s1, inp.s0);
            let max01_i = mux2_bus(cir, ge01, Bus::<2>::constant(1), Bus::<2>::constant(0));
            let min01_v = mux2_bus(cir, ge01, inp.s0, inp.s1);
            let min01_i = mux2_bus(cir, ge01, Bus::<2>::constant(0), Bus::<2>::constant(1));

            // Pair (2, 3): sort into (max23, min23)
            let ge23 = i8_ge_exact(cir, inp.s2, inp.s3);
            let max23_v = mux2_bus(cir, ge23, inp.s3, inp.s2);
            let max23_i = mux2_bus(cir, ge23, Bus::<2>::constant(3), Bus::<2>::constant(2));
            let min23_v = mux2_bus(cir, ge23, inp.s2, inp.s3);
            let min23_i = mux2_bus(cir, ge23, Bus::<2>::constant(2), Bus::<2>::constant(3));

            // Global Top-1 = max(max01, max23); Top-2 candidates = (losing pair max, winning pair min)
            let ge_top = i8_ge_exact(cir, max01_v, max23_v);
            let top1_score = mux2_bus(cir, ge_top, max23_v, max01_v);
            let top1_id = mux2_bus(cir, ge_top, max23_i, max01_i);

            let cand_a_v = mux2_bus(cir, ge_top, max01_v, max23_v);
            let cand_a_i = mux2_bus(cir, ge_top, max01_i, max23_i);
            let cand_b_v = mux2_bus(cir, ge_top, min23_v, min01_v);
            let cand_b_i = mux2_bus(cir, ge_top, min23_i, min01_i);

            let ge_t2 = i8_ge_exact(cir, cand_a_v, cand_b_v);
            let top2_score = mux2_bus(cir, ge_t2, cand_b_v, cand_a_v);
            let top2_id = mux2_bus(cir, ge_t2, cand_b_i, cand_a_i);

            Top2Router4Out {
                top1_id,
                top1_score,
                top2_id,
                top2_score,
            }
        }
    }
}

silicon_module! {
    /// True 2D Cartesian Product-Key Top-2 Micro-Expert Router (`ProductKeyRouter2D16`)!
    ///
    /// Implements the exact PEER / UltraSparse-10T Product-Key routing primitive in pure CMOS:
    /// - Splits the expert table into two orthogonal sub-key spaces `A[0..3]` (rows) and `B[0..3]`
    ///   (cols), indexing `4 × 4 = 16` micro-experts with only `4 + 4 = 8` key scores (`O(sqrt(N))`!).
    /// - Finds Top-2 in sub-key `A` (`a1, a2`) and Top-2 in sub-key `B` (`b1, b2`) in parallel:
    ///   - **Winning Micro-Expert #1 (`exp1_id = {a1, b1}`)**: guaranteed global maximum `sA[a1] + sB[b1]`!
    ///   - **Winning Micro-Expert #2 (`exp2_id`)**: exact maximum between `{a1, b2}` (`sA[a1] + sB[b2]`)
    ///     and `{a2, b1}` (`sA[a2] + sB[b1]`) — guaranteed exact global 2nd-best out of all 16 pairs!
    pub module ProductKeyRouter2D16 (name = "product_key_router_2d16") {
        inputs ProductKeyRouter2D16In {
            sa0: Bus<8>,
            sa1: Bus<8>,
            sa2: Bus<8>,
            sa3: Bus<8>,
            sb0: Bus<8>,
            sb1: Bus<8>,
            sb2: Bus<8>,
            sb3: Bus<8>,
        }
        outputs ProductKeyRouter2D16Out {
            exp1_id: Bus<4>, // {a1[1:0], b1[1:0]}
            exp2_id: Bus<4>, // exact global 2nd-best in {a1,b2} vs {a2,b1}
            exp1_score: Bus<9>,
            exp2_score: Bus<9>,
        }
        build(cir, inp) {
            let ta = Top2Router4::wire(cir, inp.sa0, inp.sa1, inp.sa2, inp.sa3);
            let tb = Top2Router4::wire(cir, inp.sb0, inp.sb1, inp.sb2, inp.sb3);

            // Sign-extend 8-bit scores to 9 bits for overflow-free Cartesian sum `sA + sB`!
            let sext9 = |v: Bus<8>| -> Bus<9> {
                Bus::new([v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[7]])
            };
            let a1_9 = sext9(ta.top1_score);
            let a2_9 = sext9(ta.top2_score);
            let b1_9 = sext9(tb.top1_score);
            let b2_9 = sext9(tb.top2_score);

            let exp1_score = RippleAdder::<9>::wire(cir, a1_9, b1_9, Signal::GND).sum;
            let cand12_score = RippleAdder::<9>::wire(cir, a1_9, b2_9, Signal::GND).sum;
            let cand21_score = RippleAdder::<9>::wire(cir, a2_9, b1_9, Signal::GND).sum;

            // Compare `cand12_score >= cand21_score` (signed 9-bit exact!)
            let nb = cand21_score.map(|bit| inv(cir, bit));
            let diff = RippleAdder::<9>::wire(cir, cand12_score, nb, Signal::VDD).sum;
            let ab_diff = xor2(cir, cand12_score.0[8], cand21_score.0[8]);
            let ad_diff = xor2(cir, cand12_score.0[8], diff.0[8]);
            let ovf = and2(cir, ab_diff, ad_diff);
            let lt = xor2(cir, diff.0[8], ovf);
            let c12_ge_c21 = inv(cir, lt);

            let exp1_id = Bus::new([tb.top1_id.0[0], tb.top1_id.0[1], ta.top1_id.0[0], ta.top1_id.0[1]]);
            let id_12 = Bus::new([tb.top2_id.0[0], tb.top2_id.0[1], ta.top1_id.0[0], ta.top1_id.0[1]]);
            let id_21 = Bus::new([tb.top1_id.0[0], tb.top1_id.0[1], ta.top2_id.0[0], ta.top2_id.0[1]]);

            let exp2_id = mux2_bus(cir, c12_ge_c21, id_21, id_12);
            let exp2_score = mux2_bus(cir, c12_ge_c21, cand21_score, cand12_score);

            ProductKeyRouter2D16Out {
                exp1_id,
                exp2_id,
                exp1_score,
                exp2_score,
            }
        }
    }
}

silicon_module! {
    /// 4-Entry Hardware Hot-Expert Tag CAM (`HotExpertCam4`)!
    ///
    /// Checks in **1 combinational cycle** whether a routed 4-bit micro-expert ID (`query_id`)
    /// resides in the chip's on-die **Hot-Expert SRAM Cache** (`hit = 1`, `slot_idx = 0..3`, 21 ns access!)
    /// or requires a **Cold HBM3e Micro-Expert Gather** (`hit = 0`, 462 ns access!).
    pub module HotExpertCam4 (name = "hot_expert_cam4") {
        inputs HotExpertCam4In {
            query_id: Bus<4>,
            tag0: Bus<4>,
            tag1: Bus<4>,
            tag2: Bus<4>,
            tag3: Bus<4>,
            valid_mask: Bus<4>,
        }
        outputs HotExpertCam4Out {
            hit: Signal,
            slot_idx: Bus<2>,
        }
        build(cir, inp) {
            let q0 = eq4_exact(cir, inp.query_id, inp.tag0);
            let q1 = eq4_exact(cir, inp.query_id, inp.tag1);
            let q2 = eq4_exact(cir, inp.query_id, inp.tag2);
            let q3 = eq4_exact(cir, inp.query_id, inp.tag3);
            let m0 = and2(cir, q0, inp.valid_mask.0[0]);
            let m1 = and2(cir, q1, inp.valid_mask.0[1]);
            let m2 = and2(cir, q2, inp.valid_mask.0[2]);
            let m3 = and2(cir, q3, inp.valid_mask.0[3]);

            let h01 = or2(cir, m0, m1);
            let h23 = or2(cir, m2, m3);
            let hit = or2(cir, h01, h23);

            // Priority-encoded 2-bit SRAM slot index: bit 0 = m1 | m3, bit 1 = m2 | m3
            let s0 = or2(cir, m1, m3);
            let s1 = or2(cir, m2, m3);
            let slot_idx = Bus::new([s0, s1]);

            HotExpertCam4Out { hit, slot_idx }
        }
    }
}
