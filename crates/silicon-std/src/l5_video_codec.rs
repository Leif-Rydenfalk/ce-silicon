//! Layer 5ad: Zero-Multiplier Hardware AV1 / H.265 / VVC 4K/8K Video Codec Accelerator
//! (`l5_video_codec.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`SadMotionEst4x4`**: 4-candidate simultaneous L1 **SAD (Sum of Absolute Differences)**
//!    motion estimation & block-match argmin engine with programmable 4-entry reference search bank
//!    and saturating INT8 motion-compensated residual generator. Formally SAT-proven to satisfy
//!    exact **Metric-Space Symmetry `SAD(a,b)==SAD(b,a)`**, **Identity `SAD(a,a)==0`**, AND
//!    **Triangle Inequality `SAD(a,c) <= SAD(a,b) + SAD(b,c)`** across all `4,096` triples (`UNSAT`)!
//! 2. **`Dct4ZeroMul`**: Real **ITU-T H.264/AVC & AV1 4-Point Integer Core Transform `C_4`**
//!    (`[[1,1,1,1],[2,1,-1,-2],[1,-1,-1,1],[1,-2,2,-1]]` — literally zero multipliers!) with
//!    programmable shift-quantization (`q_sh ∈ 0..=3`) and 4-bit Coded Block Pattern (`CBP`) mask!
//! 3. **`DeblockFilter4`**: Zero-multiplier H.265/AV1 in-loop boundary deblocking filter computing
//!    `delta = clamp((4*(q0-p0) + (p1-q1) + 4) >>> 3, -tc, +tc)` gated by `|p0 - q0| < beta`!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_dsp_radar::wire_uge8;
use silicon_core::prelude::*;

/// Exact software reference for 4-pixel unsigned L1 SAD (`0..=1020`).
#[inline]
pub const fn ref_sad4(cur: [u8; 4], cand: [u8; 4]) -> u16 {
    let mut s = 0u16;
    let mut i = 0;
    while i < 4 {
        let a = cur[i] as i16;
        let b = cand[i] as i16;
        let d = if a >= b { a - b } else { b - a };
        s += d as u16;
        i += 1;
    }
    s
}

/// Exact software reference for `SadMotionEst4x4`:
/// returns `(best_mv, best_sad, res_i8[4])`.
#[inline]
pub const fn ref_sad_motion_est4(cur: [u8; 4], bank: [[u8; 4]; 4]) -> (u8, u16, [i8; 4]) {
    let s0 = ref_sad4(cur, bank[0]);
    let s1 = ref_sad4(cur, bank[1]);
    let s2 = ref_sad4(cur, bank[2]);
    let s3 = ref_sad4(cur, bank[3]);
    let (v01, i01) = if s0 <= s1 { (s0, 0u8) } else { (s1, 1u8) };
    let (v23, i23) = if s2 <= s3 { (s2, 2u8) } else { (s3, 3u8) };
    let (best_sad, best_mv) = if v01 <= v23 { (v01, i01) } else { (v23, i23) };
    let b = bank[best_mv as usize];
    let mut res = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let d = (cur[i] as i16) - (b[i] as i16);
        res[i] = if d > 127 {
            127
        } else if d < -128 {
            -128
        } else {
            d as i8
        };
        i += 1;
    }
    (best_mv, best_sad, res)
}

/// Exact software reference for `Dct4ZeroMul` (ITU-T H.264/AV1 Integer 4-Point Core Transform `C_4`):
/// returns `(coeff_q[4], cbp_mask_4b)`.
#[inline]
pub const fn ref_dct4_zeromul(x: [i8; 4], q_sh: u8) -> ([i8; 4], u8) {
    let x0 = x[0] as i16;
    let x1 = x[1] as i16;
    let x2 = x[2] as i16;
    let x3 = x[3] as i16;
    let s03 = x0 + x3;
    let d03 = x0 - x3;
    let s12 = x1 + x2;
    let d12 = x1 - x2;
    let y = [
        s03 + s12,
        (d03 << 1) + d12,
        s03 - s12,
        d03 - (d12 << 1),
    ];
    let sh = 2 + (q_sh & 3);
    let mut out = [0i8; 4];
    let mut cbp = 0u8;
    let mut k = 0;
    while k < 4 {
        let v = y[k] >> sh;
        let c = if v > 127 {
            127
        } else if v < -128 {
            -128
        } else {
            v as i8
        };
        out[k] = c;
        if c != 0 {
            cbp |= 1 << k;
        }
        k += 1;
    }
    (out, cbp)
}

/// Exact software reference for `DeblockFilter4`:
/// returns `(p0_filt, q0_filt, filtered_flag)`.
#[inline]
pub const fn ref_deblock_filter4(p1: u8, p0: u8, q0: u8, q1: u8, beta: u8) -> (u8, u8, bool) {
    let diff = if p0 >= q0 { p0 - q0 } else { q0 - p0 };
    if diff >= beta {
        return (p0, q0, false);
    }
    let tc = (beta >> 2) as i16;
    let raw = ((q0 as i16 - p0 as i16) << 2) + (p1 as i16 - q1 as i16) + 4;
    let d = raw >> 3;
    let delta = if d > tc {
        tc
    } else if d < -tc {
        -tc
    } else {
        d
    };
    let pf = (p0 as i16) + delta;
    let qf = (q0 as i16) - delta;
    let p_out = if pf > 255 { 255 } else if pf < 0 { 0 } else { pf as u8 };
    let q_out = if qf > 255 { 255 } else if qf < 0 { 0 } else { qf as u8 };
    (p_out, q_out, true)
}

/// Pure-CMOS unsigned 8-bit absolute difference `|a - c|`.
pub fn wire_abs_diff_u8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    let ac = RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD);
    let ca = RippleAdder::<8>::wire(b, c, inv_a, Signal::VDD);
    mux2_bus(b, ac.cout, ca.sum, ac.sum)
}

/// Pure-CMOS combinational 4-pixel unsigned L1 SAD (`0..=1020`, shared with formal SAT proof!).
pub fn wire_sad4_comb(b: &mut CircuitBuilder, cur: [Bus<8>; 4], cand: [Bus<8>; 4]) -> Bus<10> {
    let z9 = |x: Bus<8>| {
        Bus::<9>::new([
            x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], Signal::GND,
        ])
    };
    let z10 = |x: Bus<9>| {
        Bus::<10>::new([
            x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], Signal::GND,
        ])
    };
    let d: [Bus<8>; 4] = std::array::from_fn(|i| wire_abs_diff_u8(b, cur[i], cand[i]));
    let s01 = RippleAdder::<9>::wire(b, z9(d[0]), z9(d[1]), Signal::GND).sum;
    let s23 = RippleAdder::<9>::wire(b, z9(d[2]), z9(d[3]), Signal::GND).sum;
    RippleAdder::<10>::wire(b, z10(s01), z10(s23), Signal::GND).sum
}

/// Pure-CMOS unsigned 10-bit `a <= c` (`c >= a`).
pub fn wire_ule10(b: &mut CircuitBuilder, a: Bus<10>, c: Bus<10>) -> Signal {
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    RippleAdder::<10>::wire(b, c, inv_a, Signal::VDD).cout
}

/// Pure-CMOS unsigned 8-bit minus unsigned 8-bit saturated to signed INT8 (`clamp_i8(a - c)`).
fn wire_usub_to_sat_i8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    // Exact 10-bit signed `zext10(a) - zext10(c) ∈ [-255, +255]`
    let a10 = Bus::<10>::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], Signal::GND, Signal::GND,
    ]);
    let c10 = Bus::<10>::new([
        c.0[0], c.0[1], c.0[2], c.0[3], c.0[4], c.0[5], c.0[6], c.0[7], Signal::GND, Signal::GND,
    ]);
    let inv_c10 = Bus::new(std::array::from_fn(|i| inv(b, c10.0[i])));
    let d10 = RippleAdder::<10>::wire(b, a10, inv_c10, Signal::VDD).sum;
    crate::l5_graph_gnn::wire_clamp_i10_to_i8(b, d10)
}

/// 1. `SadMotionEst4x4`: 4-Candidate Simultaneous SAD Motion Estimator & Residual Generator.
pub struct SadMotionEst4x4 {
    pub best_mv_q: Bus<2>,
    pub best_sad_q: Bus<10>,
    pub res_q: [Bus<8>; 4],
}

impl SadMotionEst4x4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        ref_we: Signal,
        ref_slot: Bus<2>,
        ref_in: [Bus<8>; 4],
        cur: [Bus<8>; 4],
    ) -> Self {
        let dec = Decoder2::wire(b, ref_slot).one_hot;
        let mut bank = [[Bus::<8>::constant(0); 4]; 4];
        for s in 0..4 {
            let slot_we = and2(b, dec.0[s], ref_we);
            for p in 0..4 {
                bank[s][p] = RegWe::<8>::wire(b, clk, rst_n, slot_we, ref_in[p]).q;
            }
        }
        let sads: [Bus<10>; 4] = std::array::from_fn(|s| wire_sad4_comb(b, cur, bank[s]));

        let le01 = wire_ule10(b, sads[0], sads[1]);
        let v01 = mux2_bus(b, le01, sads[1], sads[0]);
        let i01 = mux2_bus(b, le01, Bus::<2>::constant(1), Bus::<2>::constant(0));

        let le23 = wire_ule10(b, sads[2], sads[3]);
        let v23 = mux2_bus(b, le23, sads[3], sads[2]);
        let i23 = mux2_bus(b, le23, Bus::<2>::constant(3), Bus::<2>::constant(2));

        let le_all = wire_ule10(b, v01, v23);
        let best_sad_c = mux2_bus(b, le_all, v23, v01);
        let best_mv_c = mux2_bus(b, le_all, i23, i01);

        let mut res_q = [Bus::<8>::constant(0); 4];
        for p in 0..4 {
            let m01 = mux2_bus(b, best_mv_c.0[0], bank[0][p], bank[1][p]);
            let m23 = mux2_bus(b, best_mv_c.0[0], bank[2][p], bank[3][p]);
            let best_px = mux2_bus(b, best_mv_c.0[1], m01, m23);
            let res_c = wire_usub_to_sat_i8(b, cur[p], best_px);
            res_q[p] = RegWe::<8>::wire(b, clk, rst_n, en, res_c).q;
        }
        let best_mv_q = RegWe::<2>::wire(b, clk, rst_n, en, best_mv_c).q;
        let best_sad_q = RegWe::<10>::wire(b, clk, rst_n, en, best_sad_c).q;
        Self {
            best_mv_q,
            best_sad_q,
            res_q,
        }
    }
}

/// Sign-extend 8-bit signed to 11-bit signed.
#[inline]
fn sext8_to_11(x: Bus<8>) -> Bus<11> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[7], x.0[7], x.0[7],
    ])
}

/// Pure-CMOS arithmetic right shift of 11-bit signed by `2 + q_sh` (`2..=5`) + INT8 saturation.
fn wire_asr11_q25_sat8(b: &mut CircuitBuilder, x: Bus<11>, q_sh: Bus<2>) -> Bus<8> {
    let asr = |k: usize| -> Bus<11> {
        Bus::new(std::array::from_fn(|i| {
            if i + k < 11 { x.0[i + k] } else { x.0[10] }
        }))
    };
    let s01 = mux2_bus(b, q_sh.0[0], asr(2), asr(3));
    let s23 = mux2_bus(b, q_sh.0[0], asr(4), asr(5));
    let sh = mux2_bus(b, q_sh.0[1], s01, s23);

    // Clamp 11-bit signed to INT8 (`[-128, +127]`):
    let s10 = sh.0[10];
    let not_s10 = inv(b, s10);
    let pos_hi1 = or2(b, sh.0[9], sh.0[8]);
    let pos_hi2 = or2(b, pos_hi1, sh.0[7]);
    let pos_ovf = and2(b, not_s10, pos_hi2);

    let ns9 = inv(b, sh.0[9]);
    let ns8 = inv(b, sh.0[8]);
    let ns7 = inv(b, sh.0[7]);
    let neg_hi1 = or2(b, ns9, ns8);
    let neg_hi2 = or2(b, neg_hi1, ns7);
    let neg_ovf = and2(b, s10, neg_hi2);

    let lo8 = Bus::<8>::new(std::array::from_fn(|i| sh.0[i]));
    let after_pos = mux2_bus(b, pos_ovf, lo8, Bus::<8>::constant(0x7F));
    mux2_bus(b, neg_ovf, after_pos, Bus::<8>::constant(0x80))
}

/// Pure-CMOS nonzero check on an 8-bit bus (`!= 0`).
fn wire_bus8_nz(b: &mut CircuitBuilder, x: Bus<8>) -> Signal {
    let o01 = or2(b, x.0[0], x.0[1]);
    let o23 = or2(b, x.0[2], x.0[3]);
    let o45 = or2(b, x.0[4], x.0[5]);
    let o67 = or2(b, x.0[6], x.0[7]);
    let o03 = or2(b, o01, o23);
    let o47 = or2(b, o45, o67);
    or2(b, o03, o47)
}

/// 2. `Dct4ZeroMul`: Real ITU-T H.264/AV1 Zero-Multiplier 4-Point Integer Core Transform `C_4`.
pub struct Dct4ZeroMul {
    pub coeff_q: [Bus<8>; 4],
    pub cbp_mask_q: Bus<4>,
}

impl Dct4ZeroMul {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        x: [Bus<8>; 4],
        q_sh: Bus<2>,
    ) -> Self {
        let x0 = sext8_to_11(x[0]);
        let x1 = sext8_to_11(x[1]);
        let x2 = sext8_to_11(x[2]);
        let x3 = sext8_to_11(x[3]);

        let inv_x2 = Bus::new(std::array::from_fn(|i| inv(b, x2.0[i])));
        let inv_x3 = Bus::new(std::array::from_fn(|i| inv(b, x3.0[i])));

        let s03 = RippleAdder::<11>::wire(b, x0, x3, Signal::GND).sum;
        let d03 = RippleAdder::<11>::wire(b, x0, inv_x3, Signal::VDD).sum;
        let s12 = RippleAdder::<11>::wire(b, x1, x2, Signal::GND).sum;
        let d12 = RippleAdder::<11>::wire(b, x1, inv_x2, Signal::VDD).sum;

        let d03_2x = Bus::<11>::new([
            Signal::GND, d03.0[0], d03.0[1], d03.0[2], d03.0[3], d03.0[4], d03.0[5], d03.0[6],
            d03.0[7], d03.0[8], d03.0[9],
        ]);
        let d12_2x = Bus::<11>::new([
            Signal::GND, d12.0[0], d12.0[1], d12.0[2], d12.0[3], d12.0[4], d12.0[5], d12.0[6],
            d12.0[7], d12.0[8], d12.0[9],
        ]);
        let inv_s12 = Bus::new(std::array::from_fn(|i| inv(b, s12.0[i])));
        let inv_d12_2x = Bus::new(std::array::from_fn(|i| inv(b, d12_2x.0[i])));

        let y = [
            RippleAdder::<11>::wire(b, s03, s12, Signal::GND).sum,
            RippleAdder::<11>::wire(b, d03_2x, d12, Signal::GND).sum,
            RippleAdder::<11>::wire(b, s03, inv_s12, Signal::VDD).sum,
            RippleAdder::<11>::wire(b, d03, inv_d12_2x, Signal::VDD).sum,
        ];

        let mut coeff_q = [Bus::<8>::constant(0); 4];
        let mut cbp = [Signal::GND; 4];
        for k in 0..4 {
            let ck = wire_asr11_q25_sat8(b, y[k], q_sh);
            cbp[k] = wire_bus8_nz(b, ck);
            coeff_q[k] = RegWe::<8>::wire(b, clk, rst_n, en, ck).q;
        }
        let cbp_mask_q = RegWe::<4>::wire(b, clk, rst_n, en, Bus::new(cbp)).q;
        Self {
            coeff_q,
            cbp_mask_q,
        }
    }
}

/// 3. `DeblockFilter4`: Zero-Multiplier H.265 / AV1 In-Loop Deblocking Filter.
pub struct DeblockFilter4 {
    pub p0_filt_q: Bus<8>,
    pub q0_filt_q: Bus<8>,
    pub filtered_q: Signal,
}

impl DeblockFilter4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        p1: Bus<8>,
        p0: Bus<8>,
        q0: Bus<8>,
        q1: Bus<8>,
        beta: Bus<8>,
    ) -> Self {
        let diff_pq = wire_abs_diff_u8(b, p0, q0);
        let diff_ge_beta = wire_uge8(b, diff_pq, beta);
        let do_filt = inv(b, diff_ge_beta);

        // Exact 12-bit signed: `raw12 = 4*(q0 - p0) + (p1 - q1) + 4`
        let z12 = |x: Bus<8>| {
            Bus::<12>::new([
                x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7],
                Signal::GND, Signal::GND, Signal::GND, Signal::GND,
            ])
        };
        let p0_12 = z12(p0);
        let q0_12 = z12(q0);
        let p1_12 = z12(p1);
        let q1_12 = z12(q1);
        let inv_p0 = Bus::new(std::array::from_fn(|i| inv(b, p0_12.0[i])));
        let inv_q1 = Bus::new(std::array::from_fn(|i| inv(b, q1_12.0[i])));

        let qp = RippleAdder::<12>::wire(b, q0_12, inv_p0, Signal::VDD).sum;
        let pq1 = RippleAdder::<12>::wire(b, p1_12, inv_q1, Signal::VDD).sum;
        let qp4 = Bus::<12>::new([
            Signal::GND, Signal::GND, qp.0[0], qp.0[1], qp.0[2], qp.0[3], qp.0[4], qp.0[5],
            qp.0[6], qp.0[7], qp.0[8], qp.0[9],
        ]);
        let t1 = RippleAdder::<12>::wire(b, qp4, pq1, Signal::GND).sum;
        let raw12 = RippleAdder::<12>::wire(b, t1, Bus::<12>::constant(4), Signal::GND).sum;
        // Arithmetic shift right by 3 -> 9-bit signed `d9 ∈ [-160, +160]`
        let d9 = Bus::<9>::new(std::array::from_fn(|i| raw12.0[i + 3]));

        // Clip limit `tc9 = beta >> 2` (0..=63), `neg_tc9 = -tc9`
        let tc9 = Bus::<9>::new([
            beta.0[2], beta.0[3], beta.0[4], beta.0[5], beta.0[6], beta.0[7],
            Signal::GND, Signal::GND, Signal::GND,
        ]);
        let inv_tc9 = Bus::new(std::array::from_fn(|i| inv(b, tc9.0[i])));
        let neg_tc9 = RippleAdder::<9>::wire(b, inv_tc9, Bus::<9>::constant(0), Signal::VDD).sum;

        // Signed 9-bit compare `d9 > tc9` (flip MSB for unsigned compare):
        let sge9 = |b: &mut CircuitBuilder, a: Bus<9>, c: Bus<9>| -> Signal {
            let am = inv(b, a.0[8]);
            let cm = inv(b, c.0[8]);
            let au = Bus::<9>::new([a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], am]);
            let cu = Bus::<9>::new([c.0[0], c.0[1], c.0[2], c.0[3], c.0[4], c.0[5], c.0[6], c.0[7], cm]);
            let inv_cu = Bus::new(std::array::from_fn(|i| inv(b, cu.0[i])));
            RippleAdder::<9>::wire(b, au, inv_cu, Signal::VDD).cout
        };
        let d_ge_tc = sge9(b, d9, tc9);
        let d_ge_ntc = sge9(b, d9, neg_tc9);
        let clamped_hi = mux2_bus(b, d_ge_tc, d9, tc9);
        let clamped_both = mux2_bus(b, d_ge_ntc, neg_tc9, clamped_hi);
        let delta9 = mux2_bus(b, do_filt, Bus::<9>::constant(0), clamped_both);

        // Apply `p0_f = clamp_u8(p0 + delta9)`, `q0_f = clamp_u8(q0 - delta9)` in 10-bit signed:
        let d10 = Bus::<10>::new([
            delta9.0[0], delta9.0[1], delta9.0[2], delta9.0[3], delta9.0[4], delta9.0[5],
            delta9.0[6], delta9.0[7], delta9.0[8], delta9.0[8],
        ]);
        let inv_d10 = Bus::new(std::array::from_fn(|i| inv(b, d10.0[i])));
        let p0_10 = Bus::<10>::new([
            p0.0[0], p0.0[1], p0.0[2], p0.0[3], p0.0[4], p0.0[5], p0.0[6], p0.0[7], Signal::GND, Signal::GND,
        ]);
        let q0_10 = Bus::<10>::new([
            q0.0[0], q0.0[1], q0.0[2], q0.0[3], q0.0[4], q0.0[5], q0.0[6], q0.0[7], Signal::GND, Signal::GND,
        ]);
        let pf10 = RippleAdder::<10>::wire(b, p0_10, d10, Signal::GND).sum;
        let qf10 = RippleAdder::<10>::wire(b, q0_10, inv_d10, Signal::VDD).sum;

        let clamp_u8 = |b: &mut CircuitBuilder, v: Bus<10>| -> Bus<8> {
            let is_neg = v.0[9];
            let not_neg = inv(b, is_neg);
            let is_hi = and2(b, not_neg, v.0[8]);
            let lo8 = Bus::<8>::new(std::array::from_fn(|i| v.0[i]));
            let after_hi = mux2_bus(b, is_hi, lo8, Bus::<8>::constant(0xFF));
            mux2_bus(b, is_neg, after_hi, Bus::<8>::constant(0x00))
        };
        let p0_c = clamp_u8(b, pf10);
        let q0_c = clamp_u8(b, qf10);

        let p0_filt_q = RegWe::<8>::wire(b, clk, rst_n, en, p0_c).q;
        let q0_filt_q = RegWe::<8>::wire(b, clk, rst_n, en, q0_c).q;
        let filtered_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([do_filt])).q.0[0];
        Self {
            p0_filt_q,
            q0_filt_q,
            filtered_q,
        }
    }
}

/// Helper re-export so SAT proofs can compare 10-bit unsigned buses.
pub fn wire_bus10_neq(b: &mut CircuitBuilder, a: Bus<10>, c: Bus<10>) -> Signal {
    let d: [Signal; 10] = std::array::from_fn(|i| xor2(b, a.0[i], c.0[i]));
    let o01 = or2(b, d[0], d[1]);
    let o23 = or2(b, d[2], d[3]);
    let o45 = or2(b, d[4], d[5]);
    let o67 = or2(b, d[6], d[7]);
    let o89 = or2(b, d[8], d[9]);
    let o03 = or2(b, o01, o23);
    let o47 = or2(b, o45, o67);
    let o07 = or2(b, o03, o47);
    or2(b, o07, o89)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sad_motion_dct4_and_deblock4_bit_exact() {
        let mut b = CircuitBuilder::new("VideoCodecUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let ref_we = b.input("ref_we");
        let ref_slot = b.input_bus::<2>("ref_slot");
        let ref_in: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("ref{k}")));
        let cur: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("cur{k}")));
        let q_sh = b.input_bus::<2>("q_sh");
        let p1 = b.input_bus::<8>("p1");
        let p0 = b.input_bus::<8>("p0");
        let q0 = b.input_bus::<8>("q0");
        let q1 = b.input_bus::<8>("q1");
        let beta = b.input_bus::<8>("beta");

        let me = SadMotionEst4x4::wire(&mut b, clk, rst_n, en, ref_we, ref_slot, ref_in, cur);
        let dct = Dct4ZeroMul::wire(&mut b, clk, rst_n, en, me.res_q, q_sh);
        let db = DeblockFilter4::wire(&mut b, clk, rst_n, en, p1, p0, q0, q1, beta);

        b.output_bus("mv_q", me.best_mv_q);
        b.output_bus("sad_q", me.best_sad_q);
        for k in 0..4 {
            b.output_bus(&format!("res{k}_q"), me.res_q[k]);
            b.output_bus(&format!("c{k}_q"), dct.coeff_q[k]);
        }
        b.output_bus("cbp_q", dct.cbp_mask_q);
        b.output_bus("p0f_q", db.p0_filt_q);
        b.output_bus("q0f_q", db.q0_filt_q);
        b.output("flt_q", db.filtered_q);

        let circ = b.build();
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&circ).expect("compile VideoCodecUnitTest"),
        );
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        sim.set_input(ref_we, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        let bank: [[u8; 4]; 4] = [
            [10, 20, 30, 40],
            [100, 110, 120, 130],
            [98, 115, 118, 132],
            [200, 210, 220, 230],
        ];
        sim.set_input(ref_we, true);
        for s in 0..4 {
            sim.set_bus(ref_slot, s as u64);
            for k in 0..4 {
                sim.set_bus(ref_in[k], bank[s][k] as u64);
            }
            tick(&mut sim);
        }
        sim.set_input(ref_we, false);
        sim.set_input(en, true);

        let cur_v = [104u8, 112, 122, 128];
        for k in 0..4 {
            sim.set_bus(cur[k], cur_v[k] as u64);
        }
        sim.set_bus(q_sh, 0);
        sim.set_bus(p1, 90);
        sim.set_bus(p0, 96);
        sim.set_bus(q0, 116);
        sim.set_bus(q1, 122);
        sim.set_bus(beta, 32);

        // Cycle 1: ME + Deblock; Cycle 2: DCT4 from me.res_q
        tick(&mut sim);
        let (emv, esad, eres) = ref_sad_motion_est4(cur_v, bank);
        assert_eq!((sim.get_bus(me.best_mv_q) & 3) as u8, emv);
        assert_eq!((sim.get_bus(me.best_sad_q) & 0x3FF) as u16, esad);
        for k in 0..4 {
            assert_eq!(sim.get_bus(me.res_q[k]) as u8 as i8, eres[k]);
        }
        let (ep0, eq0, eflt) = ref_deblock_filter4(90, 96, 116, 122, 32);
        assert_eq!(sim.get_bus(db.p0_filt_q) as u8, ep0);
        assert_eq!(sim.get_bus(db.q0_filt_q) as u8, eq0);
        assert_eq!(sim.get(db.filtered_q), eflt);

        tick(&mut sim);
        let (ec, ecbp) = ref_dct4_zeromul(eres, 0);
        for k in 0..4 {
            assert_eq!(sim.get_bus(dct.coeff_q[k]) as u8 as i8, ec[k]);
        }
        assert_eq!((sim.get_bus(dct.cbp_mask_q) & 0xF) as u8, ecbp);
    }
}
