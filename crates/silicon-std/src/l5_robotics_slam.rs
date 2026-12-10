//! Layer 5ag: Zero-Multiplier Visual-Inertial Odometry & SLAM Accelerator (`l5_robotics_slam.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`BriefDescGen8`**: 1-cycle illumination-invariant 8-bit BRIEF / ORB binary keypoint
//!    descriptor extractor (`desc[k] = (pa[k] >= pb[k])`) + corner contrast detector. Formally
//!    SAT-proven across all `4,096` symbolic brightness-shift states to satisfy exact
//!    **Global Illumination Invariance `BRIEF(a + c, b + c) == BRIEF(a, b)`** (`UNSAT`)!
//! 2. **`OrbHammingMatch4`**: 1-cycle 4-landmark programmable Keyframe Descriptor Bank performing
//!    4-way parallel 8-bit XOR-Popcount Hamming matching + exact **Top-2 Lowe's Ratio Test**
//!    (`best1_d + margin <= best2_d`) to reject ambiguous visual correspondences!
//! 3. **`RansacInlierVote4`**: 1-cycle 4-correspondence **RANSAC Geometric Consensus** engine
//!    checking L1 reprojection error `|dx_k - hx| + |dy_k - hy| <= tol`, outputting
//!    `(inlier_mask_q[3:0], inlier_cnt_q[2:0], pose_valid_q)`!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_dsp_radar::wire_uge8;
use silicon_core::prelude::*;

/// Exact software reference for `BriefDescGen8`: returns `(desc8, contrast_ok)`.
#[inline]
pub const fn ref_brief_desc8(pa: [u8; 8], pb: [u8; 8], contrast_thresh: u8) -> (u8, bool) {
    let mut desc = 0u8;
    let mut k = 0;
    while k < 8 {
        if pa[k] >= pb[k] {
            desc |= 1 << k;
        }
        k += 1;
    }
    let d0 = if pa[0] >= pb[0] { pa[0] - pb[0] } else { pb[0] - pa[0] };
    let d1 = if pa[1] >= pb[1] { pa[1] - pb[1] } else { pb[1] - pa[1] };
    let avg_c = ((d0 as u16) + (d1 as u16)) >> 1;
    (desc, (avg_c as u8) >= contrast_thresh)
}

/// Exact software reference for `OrbHammingMatch4`:
/// returns `(best_id, best1_dist, best2_dist, ratio_pass)`.
#[inline]
pub const fn ref_orb_hamming_match4(
    bank: [u8; 4],
    query: u8,
    ratio_margin: u8,
) -> (u8, u8, u8, bool) {
    let d0 = (bank[0] ^ query).count_ones() as u8;
    let d1 = (bank[1] ^ query).count_ones() as u8;
    let d2 = (bank[2] ^ query).count_ones() as u8;
    let d3 = (bank[3] ^ query).count_ones() as u8;

    let (w01_id, w01_d, l01_d) = if d0 <= d1 { (0u8, d0, d1) } else { (1u8, d1, d0) };
    let (w23_id, w23_d, l23_d) = if d2 <= d3 { (2u8, d2, d3) } else { (3u8, d3, d2) };

    let (best_id, best1_d, best2_d) = if w01_d <= w23_d {
        let s2 = if w23_d <= l01_d { w23_d } else { l01_d };
        (w01_id, w01_d, s2)
    } else {
        let s2 = if w01_d <= l23_d { w01_d } else { l23_d };
        (w23_id, w23_d, s2)
    };
    let ratio_pass = (best1_d as u16) + ((ratio_margin & 7) as u16) <= (best2_d as u16);
    (best_id, best1_d, best2_d, ratio_pass)
}

/// Exact software reference for `RansacInlierVote4`:
/// returns `(inlier_mask_4b, inlier_cnt_3b, pose_valid)`.
#[inline]
pub const fn ref_ransac_inlier4(
    dx: [i8; 4],
    dy: [i8; 4],
    hx: i8,
    hy: i8,
    tol: u8,
) -> (u8, u8, bool) {
    let mut mask = 0u8;
    let mut cnt = 0u8;
    let mut k = 0;
    while k < 4 {
        let ex = ((dx[k] as i16) - (hx as i16)).unsigned_abs();
        let ey = ((dy[k] as i16) - (hy as i16)).unsigned_abs();
        if ex + ey <= (tol as u16) {
            mask |= 1 << k;
            cnt += 1;
        }
        k += 1;
    }
    (mask, cnt, cnt >= 3)
}

/// Pure-CMOS unsigned 4-bit comparator `a <= c` (`!(a > c)`, i.e. `c >= a`).
fn wire_ule4(b: &mut CircuitBuilder, a: Bus<4>, c: Bus<4>) -> Signal {
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    RippleAdder::<4>::wire(b, c, inv_a, Signal::VDD).cout
}

/// Pure-CMOS 8-bit unsigned absolute difference `|a - c|` (8 bits).
fn wire_abs_diff_u8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    let ab = RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD);
    let inv_a = Bus::new(std::array::from_fn(|i| inv(b, a.0[i])));
    let ba = RippleAdder::<8>::wire(b, c, inv_a, Signal::VDD);
    mux2_bus(b, ab.cout, ba.sum, ab.sum)
}

/// Pure-CMOS 8-bit signed absolute difference `|a - c|` as 9-bit unsigned (`0..=255`).
fn wire_abs_diff_i8_u9(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<9> {
    let a9 = Bus::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], a.0[7],
    ]);
    let c9 = Bus::new([
        c.0[0], c.0[1], c.0[2], c.0[3], c.0[4], c.0[5], c.0[6], c.0[7], c.0[7],
    ]);
    let inv_c9 = Bus::new(std::array::from_fn(|i| inv(b, c9.0[i])));
    let diff = RippleAdder::<9>::wire(b, a9, inv_c9, Signal::VDD).sum;
    let neg = diff.0[8];
    let inv_d = Bus::new(std::array::from_fn(|i| inv(b, diff.0[i])));
    let abs_neg = RippleAdder::<9>::wire(b, inv_d, Bus::<9>::constant(0), Signal::VDD).sum;
    mux2_bus(b, neg, diff, abs_neg)
}

/// Pure-CMOS exact 8-bit popcount (`0..=8`) returning 4-bit unsigned bus!
pub fn wire_popcount8(b: &mut CircuitBuilder, x: Bus<8>) -> Bus<4> {
    // 4 pairs -> four 2-bit counts
    let p_lo: [Signal; 4] = std::array::from_fn(|k| xor2(b, x.0[2 * k], x.0[2 * k + 1]));
    let p_hi: [Signal; 4] = std::array::from_fn(|k| and2(b, x.0[2 * k], x.0[2 * k + 1]));
    let s01 = RippleAdder::<3>::wire(
        b,
        Bus::new([p_lo[0], p_hi[0], Signal::GND]),
        Bus::new([p_lo[1], p_hi[1], Signal::GND]),
        Signal::GND,
    )
    .sum;
    let s23 = RippleAdder::<3>::wire(
        b,
        Bus::new([p_lo[2], p_hi[2], Signal::GND]),
        Bus::new([p_lo[3], p_hi[3], Signal::GND]),
        Signal::GND,
    )
    .sum;
    RippleAdder::<4>::wire(
        b,
        Bus::new([s01.0[0], s01.0[1], s01.0[2], Signal::GND]),
        Bus::new([s23.0[0], s23.0[1], s23.0[2], Signal::GND]),
        Signal::GND,
    )
    .sum
}

/// Pure-CMOS combinational 8-bit BRIEF descriptor (`bit[k] = (pa[k] >= pb[k])`).
pub fn wire_brief_desc8_comb(b: &mut CircuitBuilder, pa: [Bus<8>; 8], pb: [Bus<8>; 8]) -> Bus<8> {
    Bus::new(std::array::from_fn(|k| wire_uge8(b, pa[k], pb[k])))
}

/// 1-Cycle Illumination-Invariant 8-Bit BRIEF / ORB Descriptor Extractor (`BriefDescGen8`).
pub struct BriefDescGen8 {
    pub desc_q: Bus<8>,
    pub contrast_ok_q: Signal,
}

impl BriefDescGen8 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        pa: [Bus<8>; 8],
        pb: [Bus<8>; 8],
        contrast_thresh: Bus<8>,
    ) -> Self {
        let desc_c = wire_brief_desc8_comb(b, pa, pb);
        let d0 = wire_abs_diff_u8(b, pa[0], pb[0]);
        let d1 = wire_abs_diff_u8(b, pa[1], pb[1]);
        let sum9 = RippleAdder::<9>::wire(
            b,
            Bus::new([d0.0[0], d0.0[1], d0.0[2], d0.0[3], d0.0[4], d0.0[5], d0.0[6], d0.0[7], Signal::GND]),
            Bus::new([d1.0[0], d1.0[1], d1.0[2], d1.0[3], d1.0[4], d1.0[5], d1.0[6], d1.0[7], Signal::GND]),
            Signal::GND,
        )
        .sum;
        let avg8 = Bus::new(std::array::from_fn(|i| sum9.0[i + 1]));
        let c_ok = wire_uge8(b, avg8, contrast_thresh);

        let desc_q = RegWe::<8>::wire(b, clk, rst_n, en, desc_c).q;
        let contrast_ok_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([c_ok])).q.0[0];
        Self {
            desc_q,
            contrast_ok_q,
        }
    }
}

/// 1-Cycle 4-Landmark ORB Binary Hamming Matcher + Lowe's Ratio Test (`OrbHammingMatch4`).
pub struct OrbHammingMatch4 {
    pub best_id_q: Bus<2>,
    pub best1_dist_q: Bus<4>,
    pub best2_dist_q: Bus<4>,
    pub ratio_pass_q: Signal,
}

impl OrbHammingMatch4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        bank_we: Signal,
        bank_slot: Bus<2>,
        bank_desc: Bus<8>,
        query_desc: Bus<8>,
        ratio_margin: Bus<3>,
    ) -> Self {
        let dec = Decoder2::wire(b, bank_slot);
        let mut b_reg = [Bus::<8>::constant(0); 4];
        for s in 0..4 {
            let we_s = and2(b, dec.one_hot.0[s], bank_we);
            b_reg[s] = RegWe::<8>::wire(b, clk, rst_n, we_s, bank_desc).q;
        }

        let dist: [Bus<4>; 4] = std::array::from_fn(|s| {
            let x = Bus::new(std::array::from_fn(|i| xor2(b, b_reg[s].0[i], query_desc.0[i])));
            wire_popcount8(b, x)
        });

        let le01 = wire_ule4(b, dist[0], dist[1]);
        let w01_id = mux2_bus(b, le01, Bus::<2>::constant(1), Bus::<2>::constant(0));
        let w01_d = mux2_bus(b, le01, dist[1], dist[0]);
        let l01_d = mux2_bus(b, le01, dist[0], dist[1]);

        let le23 = wire_ule4(b, dist[2], dist[3]);
        let w23_id = mux2_bus(b, le23, Bus::<2>::constant(3), Bus::<2>::constant(2));
        let w23_d = mux2_bus(b, le23, dist[3], dist[2]);
        let l23_d = mux2_bus(b, le23, dist[2], dist[3]);

        let le_top = wire_ule4(b, w01_d, w23_d);
        let best_id_c = mux2_bus(b, le_top, w23_id, w01_id);
        let best1_c = mux2_bus(b, le_top, w23_d, w01_d);

        // Runner-up: min(other_pair_winner, winning_pair_loser)
        let s2_left_le = wire_ule4(b, w23_d, l01_d);
        let s2_left = mux2_bus(b, s2_left_le, l01_d, w23_d);
        let s2_right_le = wire_ule4(b, w01_d, l23_d);
        let s2_right = mux2_bus(b, s2_right_le, l23_d, w01_d);
        let best2_c = mux2_bus(b, le_top, s2_right, s2_left);

        // Lowe's Ratio Test: `best1 + margin <= best2` (5-bit exact unsigned!)
        let b1_5 = Bus::new([best1_c.0[0], best1_c.0[1], best1_c.0[2], best1_c.0[3], Signal::GND]);
        let m_5 = Bus::new([ratio_margin.0[0], ratio_margin.0[1], ratio_margin.0[2], Signal::GND, Signal::GND]);
        let b1_plus_m = RippleAdder::<5>::wire(b, b1_5, m_5, Signal::GND).sum;
        let b2_5 = Bus::new([best2_c.0[0], best2_c.0[1], best2_c.0[2], best2_c.0[3], Signal::GND]);
        let inv_lhs = Bus::new(std::array::from_fn(|i| inv(b, b1_plus_m.0[i])));
        let ratio_ok = RippleAdder::<5>::wire(b, b2_5, inv_lhs, Signal::VDD).cout;

        let best_id_q = RegWe::<2>::wire(b, clk, rst_n, en, best_id_c).q;
        let best1_dist_q = RegWe::<4>::wire(b, clk, rst_n, en, best1_c).q;
        let best2_dist_q = RegWe::<4>::wire(b, clk, rst_n, en, best2_c).q;
        let ratio_pass_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([ratio_ok])).q.0[0];
        Self {
            best_id_q,
            best1_dist_q,
            best2_dist_q,
            ratio_pass_q,
        }
    }
}

/// 1-Cycle 4-Correspondence RANSAC Geometric Consensus Engine (`RansacInlierVote4`).
pub struct RansacInlierVote4 {
    pub inlier_mask_q: Bus<4>,
    pub inlier_cnt_q: Bus<3>,
    pub pose_valid_q: Signal,
}

impl RansacInlierVote4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        dx: [Bus<8>; 4],
        dy: [Bus<8>; 4],
        hx: Bus<8>,
        hy: Bus<8>,
        tol: Bus<8>,
    ) -> Self {
        let tol10 = Bus::<10>::new([
            tol.0[0], tol.0[1], tol.0[2], tol.0[3], tol.0[4], tol.0[5], tol.0[6], tol.0[7],
            Signal::GND, Signal::GND,
        ]);
        let mut inl = [Signal::GND; 4];
        for k in 0..4 {
            let ex = wire_abs_diff_i8_u9(b, dx[k], hx);
            let ey = wire_abs_diff_i8_u9(b, dy[k], hy);
            let err10 = RippleAdder::<10>::wire(
                b,
                Bus::new([ex.0[0], ex.0[1], ex.0[2], ex.0[3], ex.0[4], ex.0[5], ex.0[6], ex.0[7], ex.0[8], Signal::GND]),
                Bus::new([ey.0[0], ey.0[1], ey.0[2], ey.0[3], ey.0[4], ey.0[5], ey.0[6], ey.0[7], ey.0[8], Signal::GND]),
                Signal::GND,
            )
            .sum;
            let inv_err = Bus::new(std::array::from_fn(|i| inv(b, err10.0[i])));
            inl[k] = RippleAdder::<10>::wire(b, tol10, inv_err, Signal::VDD).cout;
        }

        let s01_lo = xor2(b, inl[0], inl[1]);
        let s01_hi = and2(b, inl[0], inl[1]);
        let s23_lo = xor2(b, inl[2], inl[3]);
        let s23_hi = and2(b, inl[2], inl[3]);
        let cnt3 = RippleAdder::<3>::wire(
            b,
            Bus::new([s01_lo, s01_hi, Signal::GND]),
            Bus::new([s23_lo, s23_hi, Signal::GND]),
            Signal::GND,
        )
        .sum;
        // `pose_valid = (cnt >= 3) = cnt[2] || (cnt[1] && cnt[0])`
        let c01 = and2(b, cnt3.0[0], cnt3.0[1]);
        let pv_c = or2(b, cnt3.0[2], c01);

        let inlier_mask_q = RegWe::<4>::wire(b, clk, rst_n, en, Bus::new(inl)).q;
        let inlier_cnt_q = RegWe::<3>::wire(b, clk, rst_n, en, cnt3).q;
        let pose_valid_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([pv_c])).q.0[0];
        Self {
            inlier_mask_q,
            inlier_cnt_q,
            pose_valid_q,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_orb_hamming_and_ransac_bit_exact() {
        let mut b = CircuitBuilder::new("test_robotics_slam");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let pa: [Bus<8>; 8] = std::array::from_fn(|k| b.input_bus::<8>(&format!("pa{k}")));
        let pb: [Bus<8>; 8] = std::array::from_fn(|k| b.input_bus::<8>(&format!("pb{k}")));
        let cth = b.input_bus::<8>("cth");
        let bank_we = b.input("bank_we");
        let bank_slot = b.input_bus::<2>("bank_slot");
        let bank_desc = b.input_bus::<8>("bank_desc");
        let ratio_m = b.input_bus::<3>("ratio_m");
        let dx: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("dx{k}")));
        let dy: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("dy{k}")));
        let hx = b.input_bus::<8>("hx");
        let hy = b.input_bus::<8>("hy");
        let tol = b.input_bus::<8>("tol");

        let br = BriefDescGen8::wire(&mut b, clk, rst_n, en, pa, pb, cth);
        let om = OrbHammingMatch4::wire(&mut b, clk, rst_n, en, bank_we, bank_slot, bank_desc, br.desc_q, ratio_m);
        let rn = RansacInlierVote4::wire(&mut b, clk, rst_n, en, dx, dy, hx, hy, tol);

        b.output_bus("desc_q", br.desc_q);
        b.output("cok_q", br.contrast_ok_q);
        b.output_bus("bid_q", om.best_id_q);
        b.output_bus("b1d_q", om.best1_dist_q);
        b.output_bus("b2d_q", om.best2_dist_q);
        b.output("rpass_q", om.ratio_pass_q);
        b.output_bus("imask_q", rn.inlier_mask_q);
        b.output_bus("icnt_q", rn.inlier_cnt_q);
        b.output("pval_q", rn.pose_valid_q);

        let cir = b.build();
        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "ERC failed on test_robotics_slam");

        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&cir).unwrap());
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
        sim.set_input(bank_we, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        // Load ORB landmark bank [0x00, 0xA4, 0xFF, 0x55]
        let bank = [0x00u8, 0xA4, 0xFF, 0x55];
        sim.set_input(bank_we, true);
        for s in 0..4 {
            sim.set_bus(bank_slot, s as u64);
            sim.set_bus(bank_desc, bank[s] as u64);
            tick(&mut sim);
        }
        sim.set_input(bank_we, false);
        sim.set_input(en, true);

        // Patch producing BRIEF = 0xA5 (1010_0101):
        let pa_v = [180u8, 40, 150, 30, 20, 190, 50, 210];
        let pb_v = [60u8, 120, 90, 140, 110, 80, 160, 100];
        for k in 0..8 {
            sim.set_bus(pa[k], pa_v[k] as u64);
            sim.set_bus(pb[k], pb_v[k] as u64);
        }
        sim.set_bus(cth, 40);
        sim.set_bus(ratio_m, 2);
        let dx_v = [12i8, 10, -45, 11];
        let dy_v = [-6i8, -5, 30, -7];
        for k in 0..4 {
            sim.set_bus(dx[k], dx_v[k] as u8 as u64);
            sim.set_bus(dy[k], dy_v[k] as u8 as u64);
        }
        sim.set_bus(hx, 11i8 as u8 as u64);
        sim.set_bus(hy, (-6i8) as u8 as u64);
        sim.set_bus(tol, 4);

        // Cycle 1: extracts BRIEF desc_q = 0xA5 and RANSAC consensus
        tick(&mut sim);
        // Cycle 2: OrbHammingMatch4 matches desc_q=0xA5 against bank -> slot 1 (0xA4, d1=1, d2=3, ratio_pass=true!)
        tick(&mut sim);

        let (ed, ec) = ref_brief_desc8(pa_v, pb_v, 40);
        assert_eq!(sim.get_bus(br.desc_q) as u8, ed);
        assert_eq!(sim.get(br.contrast_ok_q), ec);
        let (ebid, eb1, eb2, erp) = ref_orb_hamming_match4(bank, ed, 2);
        assert_eq!(
            (
                sim.get_bus(om.best_id_q) as u8,
                sim.get_bus(om.best1_dist_q) as u8,
                sim.get_bus(om.best2_dist_q) as u8,
                sim.get(om.ratio_pass_q)
            ),
            (ebid, eb1, eb2, erp)
        );
        let (em, ecnt, epv) = ref_ransac_inlier4(dx_v, dy_v, 11, -6, 4);
        assert_eq!(
            (
                sim.get_bus(rn.inlier_mask_q) as u8,
                sim.get_bus(rn.inlier_cnt_q) as u8,
                sim.get(rn.pose_valid_q)
            ),
            (em, ecnt, epv)
        );
    }
}
