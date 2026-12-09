//! Layer 5z: Zero-Multiplier Graph Neural Network (GNN / MPNN / GraphSAGE / Molecular)
//! Message-Passing Accelerator (`l5_graph_gnn.rs`)!
//!
//! Pure static NMOS/PMOS CMOS hardware (**0 multipliers, 0 dividers, 0 FPUs, 0 FPGA DSP48E2!**):
//!
//! 1. **`EdgeGateW2A8`**: Zero-multiplier 2-bit ternary edge-conditioned message transform
//!    (`w_code ∈ {0, +1, -1, +2}` with exact INT8 saturation and 1-bit edge-active gating).
//! 2. **`GnnMsgAgg4`**: Balanced-tree **permutation-invariant** 4-neighbor message aggregator
//!    computing exact saturating **Sum**, signed **Max**, **Degree** (`0..=4`), and dyadic
//!    degree-normalized **Mean** (`deg=1: sum`, `deg=2: sum>>1`, `deg=3: (sum+(sum>>2))>>2`,
//!    `deg=4: sum>>2`). Formally SAT-proven invariant under both generators of the symmetric
//!    group `S_4` (`swap01` and `rot4`) across all `2^36` inputs (`UNSAT`)!
//! 3. **`NodeUpdateRes4`**: Zero-multiplier GraphSAGE / GIN / PNA residual node update with
//!    programmable aggregator select (`Sum | Mean | Max | PNA-avg(Sum,Max)`), ternary self-skip,
//!    signed INT8 bias, saturation, and hardware ReLU!

use crate::l0_cmos::{and2, inv, or2, xor2, HalfAdder};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for saturating 2-bit ternary scaling:
/// `00 -> 0`, `01 -> +h`, `10 -> clamp(-h)`, `11 -> clamp(2*h)`.
#[inline]
pub const fn ref_ternary_scale_i8(h: i8, w_code: u8) -> i8 {
    let v = h as i16;
    let r = match w_code & 3 {
        0 => 0,
        1 => v,
        2 => -v,
        _ => v << 1,
    };
    if r > 127 {
        127
    } else if r < -128 {
        -128
    } else {
        r as i8
    }
}

/// Exact software reference for `EdgeGateW2A8`.
#[inline]
pub const fn ref_edge_gate_w2a8(h: i8, w_code: u8, active: bool) -> i8 {
    if !active {
        0
    } else {
        ref_ternary_scale_i8(h, w_code)
    }
}

/// Clamp a 10-bit signed integer (`-512..=511`) to signed INT8 (`-128..=127`).
#[inline]
pub const fn ref_clamp_i10_to_i8(x: i16) -> i8 {
    if x > 127 {
        127
    } else if x < -128 {
        -128
    } else {
        x as i8
    }
}

/// Exact software reference for `GnnMsgAgg4`: returns `(sum_sat, max_out, mean_out, deg)`.
#[inline]
pub const fn ref_gnn_agg4(m: [i8; 4], valid_mask: u8) -> (i8, i8, i8, u8) {
    let mut sum: i16 = 0;
    let mut max_v: i8 = -128;
    let mut deg: u8 = 0;
    let mut i = 0;
    while i < 4 {
        if ((valid_mask >> i) & 1) != 0 {
            sum += m[i] as i16;
            if m[i] > max_v {
                max_v = m[i];
            }
            deg += 1;
        }
        i += 1;
    }
    let sum_sat = ref_clamp_i10_to_i8(sum);
    let max_out = if deg == 0 { 0 } else { max_v };
    let mean10: i16 = match deg {
        0 => 0,
        1 => sum,
        2 => sum >> 1,
        3 => (sum + (sum >> 2)) >> 2,
        _ => sum >> 2,
    };
    let mean_out = ref_clamp_i10_to_i8(mean10);
    (sum_sat, max_out, mean_out, deg)
}

/// Exact software reference for `NodeUpdateRes4`.
#[inline]
pub const fn ref_node_update_res4(
    h_self: i8,
    w_self: u8,
    agg_sum: i8,
    agg_max: i8,
    agg_mean: i8,
    agg_mode: u8,
    bias: i8,
    relu_en: bool,
) -> i8 {
    let self_t = ref_ternary_scale_i8(h_self, w_self) as i16;
    let agg_t: i16 = match agg_mode & 3 {
        0 => agg_sum as i16,
        1 => agg_mean as i16,
        2 => agg_max as i16,
        _ => ((agg_sum as i16) + (agg_max as i16)) >> 1,
    };
    let total = self_t + agg_t + (bias as i16);
    let clamped = ref_clamp_i10_to_i8(total);
    if relu_en && clamped < 0 {
        0
    } else {
        clamped
    }
}

/// Sign-extend an 8-bit signed bus to 9 bits.
#[inline]
pub fn sext8_to_9(x: Bus<8>) -> Bus<9> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[7],
    ])
}

/// Sign-extend an 8-bit signed bus to 10 bits.
#[inline]
pub fn sext8_to_10(x: Bus<8>) -> Bus<10> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[7], x.0[7],
    ])
}

/// Sign-extend a 9-bit signed bus to 10 bits.
#[inline]
pub fn sext9_to_10(x: Bus<9>) -> Bus<10> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], x.0[8],
    ])
}

/// Pure-CMOS arithmetic right shift of a 10-bit signed bus by `k` bits.
#[inline]
pub fn asr10(x: Bus<10>, k: usize) -> Bus<10> {
    Bus::new(std::array::from_fn(|i| {
        if i + k < 10 {
            x.0[i + k]
        } else {
            x.0[9]
        }
    }))
}

/// Pure-CMOS signed saturation from 10-bit signed (`-512..=511`) to 8-bit signed (`-128..=127`).
pub fn wire_clamp_i10_to_i8(b: &mut CircuitBuilder, x: Bus<10>) -> Bus<8> {
    let s9 = x.0[9];
    let s8 = x.0[8];
    let s7 = x.0[7];
    let not_s9 = inv(b, s9);
    // Positive overflow: s9 == 0 && (s8 == 1 || s7 == 1) -> clamp to +127 (0x7F)
    let any_hi_pos = or2(b, s8, s7);
    let pos_ovf = and2(b, not_s9, any_hi_pos);
    // Negative overflow: s9 == 1 && (s8 == 0 || s7 == 0) -> clamp to -128 (0x80)
    let not_s8 = inv(b, s8);
    let not_s7 = inv(b, s7);
    let any_hi_neg = or2(b, not_s8, not_s7);
    let neg_ovf = and2(b, s9, any_hi_neg);

    let lo8 = Bus::<8>::new(std::array::from_fn(|i| x.0[i]));
    let after_pos = mux2_bus(b, pos_ovf, lo8, Bus::<8>::constant(0x7F));
    mux2_bus(b, neg_ovf, after_pos, Bus::<8>::constant(0x80))
}

/// Pure-CMOS saturating 2's-complement negation of INT8 (`-(-128) -> +127`).
pub fn wire_neg_sat8(b: &mut CircuitBuilder, h: Bus<8>) -> Bus<8> {
    // 9-bit exact `-sext9(h)`: inv(sext9(h)) + 1, then clamp `-(-128) = +128` -> `+127`.
    let h9 = sext8_to_9(h);
    let inv_h9 = Bus::new(std::array::from_fn(|i| inv(b, h9.0[i])));
    let neg9 = RippleAdder::<9>::wire(b, inv_h9, Bus::<9>::constant(0), Signal::VDD).sum;
    // Overflow only when neg9 == +128 (bit8 == 0 && bit7 == 1)
    let not_b8 = inv(b, neg9.0[8]);
    let pos_ovf = and2(b, not_b8, neg9.0[7]);
    let lo8 = Bus::<8>::new(std::array::from_fn(|i| neg9.0[i]));
    mux2_bus(b, pos_ovf, lo8, Bus::<8>::constant(0x7F))
}

/// Pure-CMOS saturating `2 * h` for signed INT8 (`0` multipliers!).
pub fn wire_shl1_sat8(b: &mut CircuitBuilder, h: Bus<8>) -> Bus<8> {
    // 9-bit exact `h << 1`: `[0, h[0..8]]`, then saturate to `[-128, +127]`.
    let shifted = Bus::<8>::new([
        Signal::GND,
        h.0[0],
        h.0[1],
        h.0[2],
        h.0[3],
        h.0[4],
        h.0[5],
        h.0[6],
    ]);
    let s8 = h.0[7];
    let s7 = h.0[6];
    let not_s8 = inv(b, s8);
    let not_s7 = inv(b, s7);
    // Overflow iff s8 != s7: if s8==0,s7==1 -> +127; if s8==1,s7==0 -> -128
    let pos_ovf = and2(b, not_s8, s7);
    let neg_ovf = and2(b, s8, not_s7);
    let after_pos = mux2_bus(b, pos_ovf, shifted, Bus::<8>::constant(0x7F));
    mux2_bus(b, neg_ovf, after_pos, Bus::<8>::constant(0x80))
}

/// Pure-CMOS zero-multiplier ternary scale `w_code ∈ {0, +1, -1, +2}` with INT8 saturation.
pub fn wire_ternary_scale_i8(b: &mut CircuitBuilder, h: Bus<8>, w_code: Bus<2>) -> Bus<8> {
    let h_neg = wire_neg_sat8(b, h);
    let h_2x = wire_shl1_sat8(b, h);
    let sel_01 = mux2_bus(b, w_code.0[0], Bus::<8>::constant(0), h);
    let sel_23 = mux2_bus(b, w_code.0[0], h_neg, h_2x);
    mux2_bus(b, w_code.0[1], sel_01, sel_23)
}

/// Pure-CMOS signed 8-bit `max(a, c)` (0 multipliers, exact 2's-complement!).
pub fn wire_smax8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    // Flip sign bits so unsigned comparison equals signed comparison:
    // `a_u = a ^ 0x80`, `c_u = c ^ 0x80`. `c_u + ~a_u + 1` has `cout == 1` iff `c_u >= a_u` iff `c >= a`.
    let a_msb_inv = inv(b, a.0[7]);
    let c_msb_inv = inv(b, c.0[7]);
    let a_u = Bus::<8>::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a_msb_inv,
    ]);
    let c_u = Bus::<8>::new([
        c.0[0], c.0[1], c.0[2], c.0[3], c.0[4], c.0[5], c.0[6], c_msb_inv,
    ]);
    let inv_a_u = Bus::new(std::array::from_fn(|i| inv(b, a_u.0[i])));
    let c_ge_a = RippleAdder::<8>::wire(b, c_u, inv_a_u, Signal::VDD).cout;
    mux2_bus(b, c_ge_a, a, c)
}

/// 1. `EdgeGateW2A8`: Zero-Multiplier Ternary Edge-Conditioned Message Transform.
pub struct EdgeGateW2A8 {
    pub msg_comb: Bus<8>,
    pub msg_q: Bus<8>,
    pub active_q: Signal,
}

impl EdgeGateW2A8 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        h: Bus<8>,
        w_code: Bus<2>,
        edge_active: Signal,
    ) -> Self {
        let scaled = wire_ternary_scale_i8(b, h, w_code);
        let msg_comb = Bus::new(std::array::from_fn(|i| and2(b, scaled.0[i], edge_active)));
        let msg_q = RegWe::<8>::wire(b, clk, rst_n, en, msg_comb).q;
        let active_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([edge_active])).q.0[0];
        Self {
            msg_comb,
            msg_q,
            active_q,
        }
    }
}

/// Combinational core of `GnnMsgAgg4` (used directly by both hardware tile AND formal SAT proofs!).
/// Returns `(sum_sat, max_out, mean_out, deg)`.
pub fn wire_gnn_agg4_comb(
    b: &mut CircuitBuilder,
    m: [Bus<8>; 4],
    valid: Bus<4>,
) -> (Bus<8>, Bus<8>, Bus<8>, Bus<3>) {
    // 1) Mask inactive neighbor lanes to 0 for Sum/Mean, and to -128 (0x80) for Signed Max.
    let mut ms = [Bus::<8>::constant(0); 4];
    let mut mx = [Bus::<8>::constant(0); 4];
    for i in 0..4 {
        ms[i] = Bus::new(std::array::from_fn(|bit| and2(b, m[i].0[bit], valid.0[i])));
        mx[i] = mux2_bus(b, valid.0[i], Bus::<8>::constant(0x80), m[i]);
    }

    // 2) Balanced-tree exact 10-bit signed Sum: (m0+m1) + (m2+m3)
    let s01 = RippleAdder::<9>::wire(b, sext8_to_9(ms[0]), sext8_to_9(ms[1]), Signal::GND).sum;
    let s23 = RippleAdder::<9>::wire(b, sext8_to_9(ms[2]), sext8_to_9(ms[3]), Signal::GND).sum;
    let sum10 = RippleAdder::<10>::wire(b, sext9_to_10(s01), sext9_to_10(s23), Signal::GND).sum;
    let sum_sat = wire_clamp_i10_to_i8(b, sum10);

    // 3) Degree count `deg ∈ 0..=4` via 2 HalfAdders + 3-bit RippleAdder
    let ha01 = HalfAdder::wire(b, valid.0[0], valid.0[1]);
    let ha23 = HalfAdder::wire(b, valid.0[2], valid.0[3]);
    let d01 = Bus::<3>::new([ha01.sum, ha01.carry, Signal::GND]);
    let d23 = Bus::<3>::new([ha23.sum, ha23.carry, Signal::GND]);
    let deg = RippleAdder::<3>::wire(b, d01, d23, Signal::GND).sum;

    // 4) Balanced-tree Signed Max: max(max(x0,x1), max(x2,x3)), gated to 0 when deg == 0
    let max01 = wire_smax8(b, mx[0], mx[1]);
    let max23 = wire_smax8(b, mx[2], mx[3]);
    let max_all = wire_smax8(b, max01, max23);
    let any_01 = or2(b, valid.0[0], valid.0[1]);
    let any_23 = or2(b, valid.0[2], valid.0[3]);
    let any_valid = or2(b, any_01, any_23);
    let max_out = mux2_bus(b, any_valid, Bus::<8>::constant(0), max_all);

    // 5) Zero-divider Dyadic Degree-Normalized Mean:
    //    deg==0: 0
    //    deg==1: sum10
    //    deg==2: sum10 >> 1
    //    deg==3: (sum10 + (sum10 >> 2)) >> 2  (= 5/16 ≈ 1/3)
    //    deg==4: sum10 >> 2
    let sum_asr1 = asr10(sum10, 1);
    let sum_asr2 = asr10(sum10, 2);
    let sum_plus_q = RippleAdder::<10>::wire(b, sum10, sum_asr2, Signal::GND).sum;
    let sum_div3 = asr10(sum_plus_q, 2);

    // Mux by deg[2:0] (values 0..=4):
    let d01_mux = mux2_bus(b, deg.0[0], Bus::<10>::constant(0), sum10);
    let d23_mux = mux2_bus(b, deg.0[0], sum_asr1, sum_div3);
    let d0123_mux = mux2_bus(b, deg.0[1], d01_mux, d23_mux);
    let mean10 = mux2_bus(b, deg.0[2], d0123_mux, sum_asr2);
    let mean_out = wire_clamp_i10_to_i8(b, mean10);

    (sum_sat, max_out, mean_out, deg)
}

/// 2. `GnnMsgAgg4`: Permutation-Invariant 4-Neighbor Message Aggregator (Sum + Max + Dyadic Mean).
pub struct GnnMsgAgg4 {
    pub sum_q: Bus<8>,
    pub max_q: Bus<8>,
    pub mean_q: Bus<8>,
    pub deg_q: Bus<3>,
}

impl GnnMsgAgg4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        m: [Bus<8>; 4],
        valid: Bus<4>,
    ) -> Self {
        let (sum_c, max_c, mean_c, deg_c) = wire_gnn_agg4_comb(b, m, valid);
        let sum_q = RegWe::<8>::wire(b, clk, rst_n, en, sum_c).q;
        let max_q = RegWe::<8>::wire(b, clk, rst_n, en, max_c).q;
        let mean_q = RegWe::<8>::wire(b, clk, rst_n, en, mean_c).q;
        let deg_q = RegWe::<3>::wire(b, clk, rst_n, en, deg_c).q;
        Self {
            sum_q,
            max_q,
            mean_q,
            deg_q,
        }
    }
}

/// 3. `NodeUpdateRes4`: Zero-Multiplier GraphSAGE / GIN / PNA Residual Node Update + ReLU.
pub struct NodeUpdateRes4 {
    pub h_next_q: Bus<8>,
}

impl NodeUpdateRes4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        h_self: Bus<8>,
        w_self: Bus<2>,
        agg_sum: Bus<8>,
        agg_max: Bus<8>,
        agg_mean: Bus<8>,
        agg_mode: Bus<2>,
        bias: Bus<8>,
        relu_en: Signal,
    ) -> Self {
        let self_t = wire_ternary_scale_i8(b, h_self, w_self);

        // PNA hybrid: (agg_sum + agg_max) >> 1
        let sum_max9 =
            RippleAdder::<9>::wire(b, sext8_to_9(agg_sum), sext8_to_9(agg_max), Signal::GND).sum;
        let pna_avg = Bus::<8>::new(std::array::from_fn(|i| sum_max9.0[i + 1]));

        let m01 = mux2_bus(b, agg_mode.0[0], agg_sum, agg_mean);
        let m23 = mux2_bus(b, agg_mode.0[0], agg_max, pna_avg);
        let agg_t = mux2_bus(b, agg_mode.0[1], m01, m23);

        // 10-bit exact sum: self_t + agg_t + bias
        let sa9 =
            RippleAdder::<9>::wire(b, sext8_to_9(self_t), sext8_to_9(agg_t), Signal::GND).sum;
        let total10 =
            RippleAdder::<10>::wire(b, sext9_to_10(sa9), sext8_to_10(bias), Signal::GND).sum;
        let clamped = wire_clamp_i10_to_i8(b, total10);

        // Optional ReLU: zero if relu_en && clamped[7]
        let is_neg = clamped.0[7];
        let zero_it = and2(b, relu_en, is_neg);
        let next_comb = mux2_bus(b, zero_it, clamped, Bus::<8>::constant(0));
        let h_next_q = RegWe::<8>::wire(b, clk, rst_n, en, next_comb).q;
        Self { h_next_q }
    }
}

/// Build a bit-level XOR mismatch bit between two 8-bit buses (helper for SAT proofs).
pub fn wire_bus8_neq(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let mut diffs = [Signal::GND; 8];
    for i in 0..8 {
        diffs[i] = xor2(b, a.0[i], c.0[i]);
    }
    let o01 = or2(b, diffs[0], diffs[1]);
    let o23 = or2(b, diffs[2], diffs[3]);
    let o45 = or2(b, diffs[4], diffs[5]);
    let o67 = or2(b, diffs[6], diffs[7]);
    let o03 = or2(b, o01, o23);
    let o47 = or2(b, o45, o67);
    or2(b, o03, o47)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_gate_and_gnn_agg4_and_node_update_bit_exact() {
        let mut b = CircuitBuilder::new("GnnUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let h: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("h{i}")));
        let w: [Bus<2>; 4] = std::array::from_fn(|i| b.input_bus::<2>(&format!("w{i}")));
        let valid = b.input_bus::<4>("valid");
        let h_self = b.input_bus::<8>("h_self");
        let w_self = b.input_bus::<2>("w_self");
        let agg_mode = b.input_bus::<2>("agg_mode");
        let bias = b.input_bus::<8>("bias");
        let relu_en = b.input("relu_en");

        let mut msgs = [Bus::<8>::constant(0); 4];
        for i in 0..4 {
            let eg = EdgeGateW2A8::wire(&mut b, clk, rst_n, en, h[i], w[i], valid.0[i]);
            msgs[i] = eg.msg_comb;
            b.output_bus(&format!("msg{i}"), eg.msg_comb);
        }
        let agg = GnnMsgAgg4::wire(&mut b, clk, rst_n, en, msgs, valid);
        b.output_bus("sum_q", agg.sum_q);
        b.output_bus("max_q", agg.max_q);
        b.output_bus("mean_q", agg.mean_q);
        b.output_bus("deg_q", agg.deg_q);

        let upd = NodeUpdateRes4::wire(
            &mut b,
            clk,
            rst_n,
            en,
            h_self,
            w_self,
            agg.sum_q,
            agg.max_q,
            agg.mean_q,
            agg_mode,
            bias,
            relu_en,
        );
        b.output_bus("h_next_q", upd.h_next_q);

        let circ = b.build();
        let compiled = CompiledSilicon::compile(&circ).expect("compile GnnUnitTest");
        let mut sim = FastSiliconSim::from_compiled(compiled);

        // Reset
        sim.set_input(clk, false);
        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        sim.settle();
        sim.set_input(clk, true);
        sim.settle();
        sim.set_input(clk, false);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        let cases: &[([i8; 4], [u8; 4], u8, i8, u8, u8, i8, bool)] = &[
            ([10, -20, 40, 30], [1, 2, 3, 1], 0b1111, 12, 1, 0, -5, false),
            ([-128, 127, 64, -64], [2, 3, 1, 2], 0b1111, -100, 2, 1, 10, true),
            ([15, -30, 45, 0], [1, 1, 1, 0], 0b0111, 20, 3, 2, 3, true),
            ([-50, -20, -80, -10], [1, 1, 1, 1], 0b1010, -10, 1, 3, 0, false),
            ([33, 44, 55, 66], [1, 2, 3, 1], 0b0000, -15, 1, 0, 5, true),
        ];

        for &(hv, wv, vm, hs, ws, mode, bv, relu) in cases {
            for i in 0..4 {
                sim.set_bus(h[i], (hv[i] as u8) as u64);
                sim.set_bus(w[i], wv[i] as u64);
            }
            sim.set_bus(valid, vm as u64);
            sim.set_bus(h_self, (hs as u8) as u64);
            sim.set_bus(w_self, ws as u64);
            sim.set_bus(agg_mode, mode as u64);
            sim.set_bus(bias, (bv as u8) as u64);
            sim.set_input(relu_en, relu);

            // Cycle 1: latch GnnMsgAgg4
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();

            let mut exp_m = [0i8; 4];
            for i in 0..4 {
                exp_m[i] = ref_edge_gate_w2a8(hv[i], wv[i], ((vm >> i) & 1) != 0);
            }
            let (exp_sum, exp_max, exp_mean, exp_deg) = ref_gnn_agg4(exp_m, vm);
            assert_eq!(sim.get_bus(agg.sum_q) as u8 as i8, exp_sum);
            assert_eq!(sim.get_bus(agg.max_q) as u8 as i8, exp_max);
            assert_eq!(sim.get_bus(agg.mean_q) as u8 as i8, exp_mean);
            assert_eq!(sim.get_bus(agg.deg_q) as u8, exp_deg);

            // Cycle 2: latch NodeUpdateRes4 from agg.*_q
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();

            let exp_next =
                ref_node_update_res4(hs, ws, exp_sum, exp_max, exp_mean, mode, bv, relu);
            assert_eq!(sim.get_bus(upd.h_next_q) as u8 as i8, exp_next);
        }
    }
}
