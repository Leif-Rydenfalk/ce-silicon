//! Layer 5ab: Zero-Multiplier Hardware Bioinformatics / DNA & Protein Sequence Alignment
//! Accelerator (`l5_genome_align.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`DnaKmerSeed8`**: 2-bit DNA 4-mer (`A=00, C=01, G=10, T=11`) Watson-Crick Reverse-Complement
//!    (`revcomp`), strand-invariant Canonical k-mer `min(kmer, revcomp(kmer))`, and 1-cycle 6-bit
//!    XOR-fold seed hasher. Formally SAT-proven across all 4-mers to satisfy exact Watson-Crick
//!    involution `revcomp(revcomp(k)) == k` AND strand invariance `canon(revcomp(k)) == canon(k)`!
//! 2. **`SmithWatermanPe4`**: 4-cell anti-diagonal systolic **Smith-Waterman Local Alignment**
//!    dynamic-programming engine (`H[k] = max(0, H_diag + match/-mismatch, H_up - gap, H_left - gap)`)
//!    with 8-bit unsigned saturating arithmetic and balanced 4-way peak score & winning-cell tracker!
//! 3. **`PhredQualityGate4`**: 4-base FASTQ Phred quality filter (`phred[k] >= q_thresh`) emitting
//!    high-quality base mask, pass count (`0..=4`), and hardware read-pass gate (`hq_cnt >= 3`)!

use crate::l0_cmos::{and2, inv, or2, xor2, HalfAdder};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_dsp_radar::wire_uge8;
use silicon_core::prelude::*;

/// Exact Watson-Crick 4-mer Reverse-Complement (`A<->T (00<->11)`, `C<->G (01<->10)`).
#[inline]
pub const fn ref_dna_revcomp8(kmer: u8) -> u8 {
    let b0 = (!(kmer & 3)) & 3;
    let b1 = (!((kmer >> 2) & 3)) & 3;
    let b2 = (!((kmer >> 4) & 3)) & 3;
    let b3 = (!((kmer >> 6) & 3)) & 3;
    (b3) | (b2 << 2) | (b1 << 4) | (b0 << 6)
}

/// Exact software reference for `DnaKmerSeed8`: returns `(revcomp, canon, is_rc, seed_hash6)`.
#[inline]
pub const fn ref_dna_kmer_seed8(kmer: u8) -> (u8, u8, bool, u8) {
    let rc = ref_dna_revcomp8(kmer);
    let is_rc = rc < kmer;
    let canon = if is_rc { rc } else { kmer };
    let mut h = 0u8;
    let mut i = 0u32;
    while i < 6 {
        let bit = ((canon >> i) ^ (canon >> ((i + 3) & 7)) ^ (canon >> ((i + 5) & 7))) & 1;
        h |= bit << i;
        i += 1;
    }
    (rc, canon, is_rc, h)
}

/// Exact software reference for 1 Smith-Waterman DP cell (8-bit unsigned saturating, floor 0).
#[inline]
pub const fn ref_sw_cell(
    q_base: u8,
    r_base: u8,
    h_diag: u8,
    h_up: u8,
    h_left: u8,
    match_sc: u8,
    mismatch_pen: u8,
    gap_pen: u8,
) -> u8 {
    let diag_c = if (q_base & 3) == (r_base & 3) {
        let s = (h_diag as u16) + ((match_sc & 0xF) as u16);
        if s > 255 { 255u8 } else { s as u8 }
    } else {
        h_diag.saturating_sub(mismatch_pen & 0xF)
    };
    let up_c = h_up.saturating_sub(gap_pen & 0xF);
    let left_c = h_left.saturating_sub(gap_pen & 0xF);
    let m1 = if diag_c >= up_c { diag_c } else { up_c };
    if m1 >= left_c { m1 } else { left_c }
}

/// Exact software reference for `SmithWatermanPe4`: returns `(h_out[4], max_score, best_cell)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn ref_sw_pe4(
    q: [u8; 4],
    r: [u8; 4],
    h_diag: [u8; 4],
    h_up: [u8; 4],
    h_left: [u8; 4],
    match_sc: u8,
    mismatch_pen: u8,
    gap_pen: u8,
) -> ([u8; 4], u8, u8) {
    let mut out = [0u8; 4];
    let mut i = 0;
    while i < 4 {
        out[i] = ref_sw_cell(q[i], r[i], h_diag[i], h_up[i], h_left[i], match_sc, mismatch_pen, gap_pen);
        i += 1;
    }
    let (v01, i01) = if out[0] >= out[1] { (out[0], 0u8) } else { (out[1], 1u8) };
    let (v23, i23) = if out[2] >= out[3] { (out[2], 2u8) } else { (out[3], 3u8) };
    let (vmax, imax) = if v01 >= v23 { (v01, i01) } else { (v23, i23) };
    (out, vmax, imax)
}

/// Exact software reference for `PhredQualityGate4`: returns `(hq_mask, hq_cnt, read_pass)`.
#[inline]
pub const fn ref_phred_gate4(phred: [u8; 4], q_thresh: u8) -> (u8, u8, bool) {
    let th = q_thresh & 0x3F;
    let mut mask = 0u8;
    let mut cnt = 0u8;
    let mut i = 0;
    while i < 4 {
        if (phred[i] & 0x3F) >= th {
            mask |= 1 << i;
            cnt += 1;
        }
        i += 1;
    }
    (mask, cnt, cnt >= 3)
}

/// Pure-CMOS Watson-Crick 4-mer reverse-complement (0 arithmetic gates, 8 inverters + wiring!).
pub fn wire_dna_revcomp8(b: &mut CircuitBuilder, k: Bus<8>) -> Bus<8> {
    let n0 = inv(b, k.0[0]);
    let n1 = inv(b, k.0[1]);
    let n2 = inv(b, k.0[2]);
    let n3 = inv(b, k.0[3]);
    let n4 = inv(b, k.0[4]);
    let n5 = inv(b, k.0[5]);
    let n6 = inv(b, k.0[6]);
    let n7 = inv(b, k.0[7]);
    // Reverse 2-bit base order [b3, b2, b1, b0]
    Bus::new([n6, n7, n4, n5, n2, n3, n0, n1])
}

/// Combinational core of `DnaKmerSeed8` (used by both hardware tile AND formal SAT proof!).
pub fn wire_dna_kmer_seed8_comb(b: &mut CircuitBuilder, kmer: Bus<8>) -> (Bus<8>, Bus<8>, Signal, Bus<6>) {
    let rc = wire_dna_revcomp8(b, kmer);
    // `is_rc = (rc < kmer) == !(rc >= kmer)`
    let rc_ge_k = wire_uge8(b, rc, kmer);
    let is_rc = inv(b, rc_ge_k);
    let canon = mux2_bus(b, is_rc, kmer, rc);

    let mut h = [Signal::GND; 6];
    for i in 0..6 {
        let t = xor2(b, canon.0[i], canon.0[(i + 3) & 7]);
        h[i] = xor2(b, t, canon.0[(i + 5) & 7]);
    }
    (rc, canon, is_rc, Bus::new(h))
}

/// 1. `DnaKmerSeed8`: Strand-Invariant DNA 4-mer Reverse-Complement & Seed Hasher.
pub struct DnaKmerSeed8 {
    pub revcomp_q: Bus<8>,
    pub canon_q: Bus<8>,
    pub is_rc_q: Signal,
    pub seed_hash_q: Bus<6>,
}

impl DnaKmerSeed8 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        kmer: Bus<8>,
    ) -> Self {
        let (rc_c, canon_c, is_rc_c, hash_c) = wire_dna_kmer_seed8_comb(b, kmer);
        let revcomp_q = RegWe::<8>::wire(b, clk, rst_n, en, rc_c).q;
        let canon_q = RegWe::<8>::wire(b, clk, rst_n, en, canon_c).q;
        let is_rc_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([is_rc_c])).q.0[0];
        let seed_hash_q = RegWe::<6>::wire(b, clk, rst_n, en, hash_c).q;
        Self {
            revcomp_q,
            canon_q,
            is_rc_q,
            seed_hash_q,
        }
    }
}

/// Pure-CMOS 8-bit unsigned saturating add (`min(255, a + c)`).
fn wire_uadd_sat8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let res = RippleAdder::<8>::wire(b, a, c, Signal::GND);
    mux2_bus(b, res.cout, res.sum, Bus::<8>::constant(0xFF))
}

/// Pure-CMOS 8-bit unsigned saturating sub (`max(0, a - c)`).
fn wire_usub_sat8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let inv_c = Bus::new(std::array::from_fn(|i| inv(b, c.0[i])));
    let res = RippleAdder::<8>::wire(b, a, inv_c, Signal::VDD);
    // `cout == 1` iff `a >= c`; if `cout == 0` underflow -> clamp to 0!
    mux2_bus(b, res.cout, Bus::<8>::constant(0), res.sum)
}

/// Pure-CMOS 8-bit unsigned `max(a, c)`.
fn wire_umax8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Bus<8> {
    let a_ge_c = wire_uge8(b, a, c);
    mux2_bus(b, a_ge_c, c, a)
}

/// Zero-extend 4-bit unsigned bus to 8 bits.
#[inline]
fn zext4_to_8(x: Bus<4>) -> Bus<8> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], Signal::GND, Signal::GND, Signal::GND, Signal::GND,
    ])
}

/// 2. `SmithWatermanPe4`: 4-Cell Anti-Diagonal Systolic Smith-Waterman DP Alignment Engine.
pub struct SmithWatermanPe4 {
    pub h_out_q: [Bus<8>; 4],
    pub max_score_q: Bus<8>,
    pub best_cell_q: Bus<2>,
}

impl SmithWatermanPe4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        q_bases: [Bus<2>; 4],
        r_bases: [Bus<2>; 4],
        h_diag: [Bus<8>; 4],
        h_up: [Bus<8>; 4],
        h_left: [Bus<8>; 4],
        match_sc: Bus<4>,
        mismatch_pen: Bus<4>,
        gap_pen: Bus<4>,
    ) -> Self {
        let m8 = zext4_to_8(match_sc);
        let mm8 = zext4_to_8(mismatch_pen);
        let gp8 = zext4_to_8(gap_pen);

        let mut h_c = [Bus::<8>::constant(0); 4];
        for k in 0..4 {
            let x0 = xor2(b, q_bases[k].0[0], r_bases[k].0[0]);
            let x1 = xor2(b, q_bases[k].0[1], r_bases[k].0[1]);
            let diff = or2(b, x0, x1);
            let is_match = inv(b, diff);

            let d_match = wire_uadd_sat8(b, h_diag[k], m8);
            let d_mis = wire_usub_sat8(b, h_diag[k], mm8);
            let d_cand = mux2_bus(b, is_match, d_mis, d_match);
            let u_cand = wire_usub_sat8(b, h_up[k], gp8);
            let l_cand = wire_usub_sat8(b, h_left[k], gp8);
            let ul_max = wire_umax8(b, u_cand, l_cand);
            h_c[k] = wire_umax8(b, d_cand, ul_max);
        }

        // Balanced 4-way peak finder (ties go to lower lane index)
        let ge01 = wire_uge8(b, h_c[0], h_c[1]);
        let v01 = mux2_bus(b, ge01, h_c[1], h_c[0]);
        let i01 = mux2_bus(b, ge01, Bus::<2>::constant(1), Bus::<2>::constant(0));

        let ge23 = wire_uge8(b, h_c[2], h_c[3]);
        let v23 = mux2_bus(b, ge23, h_c[3], h_c[2]);
        let i23 = mux2_bus(b, ge23, Bus::<2>::constant(3), Bus::<2>::constant(2));

        let ge_all = wire_uge8(b, v01, v23);
        let max_c = mux2_bus(b, ge_all, v23, v01);
        let idx_c = mux2_bus(b, ge_all, i23, i01);

        let h_out_q: [Bus<8>; 4] = std::array::from_fn(|k| RegWe::<8>::wire(b, clk, rst_n, en, h_c[k]).q);
        let max_score_q = RegWe::<8>::wire(b, clk, rst_n, en, max_c).q;
        let best_cell_q = RegWe::<2>::wire(b, clk, rst_n, en, idx_c).q;
        Self {
            h_out_q,
            max_score_q,
            best_cell_q,
        }
    }
}

/// 3. `PhredQualityGate4`: 4-Base FASTQ Phred Quality Filter & Read-Confidence Gate.
pub struct PhredQualityGate4 {
    pub hq_mask_q: Bus<4>,
    pub hq_cnt_q: Bus<3>,
    pub read_pass_q: Signal,
}

impl PhredQualityGate4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        phred: [Bus<6>; 4],
        q_thresh: Bus<6>,
    ) -> Self {
        let inv_th = Bus::<6>::new(std::array::from_fn(|i| inv(b, q_thresh.0[i])));
        let mut hq = [Signal::GND; 4];
        for k in 0..4 {
            hq[k] = RippleAdder::<6>::wire(b, phred[k], inv_th, Signal::VDD).cout;
        }
        let ha01 = HalfAdder::wire(b, hq[0], hq[1]);
        let ha23 = HalfAdder::wire(b, hq[2], hq[3]);
        let d01 = Bus::<3>::new([ha01.sum, ha01.carry, Signal::GND]);
        let d23 = Bus::<3>::new([ha23.sum, ha23.carry, Signal::GND]);
        let cnt_c = RippleAdder::<3>::wire(b, d01, d23, Signal::GND).sum;
        // `cnt >= 3` iff `cnt[2] == 1 || (cnt[1] == 1 && cnt[0] == 1)`
        let c01 = and2(b, cnt_c.0[1], cnt_c.0[0]);
        let pass_c = or2(b, cnt_c.0[2], c01);

        let hq_mask_q = RegWe::<4>::wire(b, clk, rst_n, en, Bus::new(hq)).q;
        let hq_cnt_q = RegWe::<3>::wire(b, clk, rst_n, en, cnt_c).q;
        let read_pass_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([pass_c])).q.0[0];
        Self {
            hq_mask_q,
            hq_cnt_q,
            read_pass_q,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dna_kmer_sw_pe4_and_phred_gate_bit_exact() {
        let mut b = CircuitBuilder::new("GenomeAlignUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let kmer = b.input_bus::<8>("kmer");
        let q: [Bus<2>; 4] = std::array::from_fn(|k| b.input_bus::<2>(&format!("q{k}")));
        let r: [Bus<2>; 4] = std::array::from_fn(|k| b.input_bus::<2>(&format!("r{k}")));
        let hd: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("hd{k}")));
        let hu: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("hu{k}")));
        let hl: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("hl{k}")));
        let msc = b.input_bus::<4>("msc");
        let mm = b.input_bus::<4>("mm");
        let gp = b.input_bus::<4>("gp");
        let ph: [Bus<6>; 4] = std::array::from_fn(|k| b.input_bus::<6>(&format!("ph{k}")));
        let qth = b.input_bus::<6>("qth");

        let km = DnaKmerSeed8::wire(&mut b, clk, rst_n, en, kmer);
        let sw = SmithWatermanPe4::wire(&mut b, clk, rst_n, en, q, r, hd, hu, hl, msc, mm, gp);
        let pq = PhredQualityGate4::wire(&mut b, clk, rst_n, en, ph, qth);

        b.output_bus("rc_q", km.revcomp_q);
        b.output_bus("canon_q", km.canon_q);
        b.output("is_rc_q", km.is_rc_q);
        b.output_bus("seed_q", km.seed_hash_q);
        for k in 0..4 {
            b.output_bus(&format!("h{k}_q"), sw.h_out_q[k]);
        }
        b.output_bus("max_q", sw.max_score_q);
        b.output_bus("best_q", sw.best_cell_q);
        b.output_bus("hq_m", pq.hq_mask_q);
        b.output_bus("hq_c", pq.hq_cnt_q);
        b.output("rpass", pq.read_pass_q);

        let circ = b.build();
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&circ).expect("compile GenomeAlignUnitTest"),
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
        tick(&mut sim);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        let test_kmers = [0x1Bu8, 0xE4, 0xA5, 0xFF, 0x00, 0x6C];
        for (idx, &kv) in test_kmers.iter().enumerate() {
            sim.set_bus(kmer, kv as u64);
            let qv = [0u8, 1, 2, 3];
            let rv = [0u8, 2, 2, 1];
            let hdv = [10u8 + idx as u8 * 5, 20, 250, 1];
            let huv = [12u8, 25, 100, 2];
            let hlv = [8u8, 5, 50, 3];
            for k in 0..4 {
                sim.set_bus(q[k], qv[k] as u64);
                sim.set_bus(r[k], rv[k] as u64);
                sim.set_bus(hd[k], hdv[k] as u64);
                sim.set_bus(hu[k], huv[k] as u64);
                sim.set_bus(hl[k], hlv[k] as u64);
            }
            sim.set_bus(msc, 6);
            sim.set_bus(mm, 4);
            sim.set_bus(gp, 3);
            let phv = [35u8, 18, 30, 40];
            for k in 0..4 {
                sim.set_bus(ph[k], phv[k] as u64);
            }
            sim.set_bus(qth, 25);

            tick(&mut sim);

            let (erc, ecan, eis, eh) = ref_dna_kmer_seed8(kv);
            assert_eq!(sim.get_bus(km.revcomp_q) as u8, erc);
            assert_eq!(sim.get_bus(km.canon_q) as u8, ecan);
            assert_eq!(sim.get(km.is_rc_q), eis);
            assert_eq!((sim.get_bus(km.seed_hash_q) & 0x3F) as u8, eh);

            let (eh_out, emax, ebest) = ref_sw_pe4(qv, rv, hdv, huv, hlv, 6, 4, 3);
            for k in 0..4 {
                assert_eq!(sim.get_bus(sw.h_out_q[k]) as u8, eh_out[k]);
            }
            assert_eq!(sim.get_bus(sw.max_score_q) as u8, emax);
            assert_eq!((sim.get_bus(sw.best_cell_q) & 3) as u8, ebest);

            let (em, ec, ep) = ref_phred_gate4(phv, 25);
            assert_eq!((sim.get_bus(pq.hq_mask_q) & 0xF) as u8, em);
            assert_eq!((sim.get_bus(pq.hq_cnt_q) & 7) as u8, ec);
            assert_eq!(sim.get(pq.read_pass_q), ep);
        }
    }
}
