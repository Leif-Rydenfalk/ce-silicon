//! Layer 5q: Zero-Multiplier HBM3E/LPDDR5X Memory PHY, SEC-DED ECC, UCIe CRC-8 & Banked Row Scheduler (`l5_memphy.rs`)!
//!
//! Connects our 7-chiplet Zero-Multiplier AI SoC to real-world HBM3E / LPDDR5X DRAM and UCIe
//! die-to-die optical/electrical links in 100% pure static NMOS/PMOS CMOS
//! (**0 hardware multipliers, 0 dividers, 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`Hamming13x8SecDedEnc` & `Hamming13x8SecDedDec`**: Extended Hamming `(13, 8)` SEC-DED ECC!
//!    - Protects every HBM / SRAM / UCIe byte with 4 Hamming parity bits (`p1,p2,p4,p8`) + 1 overall
//!      parity bit (`p0`).
//!    - **100% Single-Bit Error Correction (SEC)** on all 13 bit positions (`sec_corrected = 1`).
//!    - **100% Double-Bit Error Detection (DED)** across all `C(13,2) = 78` 2-bit fault pairs (`ded_err = 1`)
//!      with zero silent data corruption (`data_out` is never mis-flipped on a DED event!).
//! 2. **`Crc8FlitCheck16`**: Pure-CMOS 1-cycle combinational GF(2) XOR-matrix CRC-8-CCITT (`poly = 0x07`)
//!    engine over 16-bit UCIe chiplet-to-chiplet flits + 1-cycle `crc_err` link-replay detector!
//! 3. **`BankedMemSched4`**: 4-bank open-page HBM3E/LPDDR5X row-buffer miss-aware memory scheduler
//!    tracking `open_valid` + `open_row[3:0]` per bank, emitting `row_hit` / `row_miss` / `precharge_req` /
//!    `activate_req`, saturating `hit_cnt_q[8]` / `miss_cnt_q[8]` / `sec_cnt_q[4]`, sticky `ded_alert_q`,
//!    patrol `scrub_req`, and thermal/reliability `clk_div2_en`!

use crate::l0_cmos::{and2, inv, mux2, or2, xor2};
use crate::l1_datapath::{mux4_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Balanced binary-tree XOR reducer over a non-empty slice of `Signal`s (keeps critical depth `ceil(log2(n))`!).
fn xor_tree(b: &mut CircuitBuilder, signals: &[Signal]) -> Signal {
    assert!(!signals.is_empty());
    let mut layer: Vec<Signal> = signals.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut i = 0;
        while i < layer.len() {
            if i + 1 < layer.len() {
                next.push(xor2(b, layer[i], layer[i + 1]));
            } else {
                next.push(layer[i]);
            }
            i += 2;
        }
        layer = next;
    }
    layer[0]
}

/// Exact software reference for Extended Hamming `(13, 8)` SEC-DED encoding.
/// Layout: `cw[0]=p0, cw[1]=p1, cw[2]=p2, cw[3]=d0, cw[4]=p4, cw[5]=d1, cw[6]=d2, cw[7]=d3,
///          cw[8]=p8, cw[9]=d4, cw[10]=d5, cw[11]=d6, cw[12]=d7`.
#[inline]
pub const fn ref_hamming13x8_encode(data: u8) -> u16 {
    let d0 = (data >> 0) & 1;
    let d1 = (data >> 1) & 1;
    let d2 = (data >> 2) & 1;
    let d3 = (data >> 3) & 1;
    let d4 = (data >> 4) & 1;
    let d5 = (data >> 5) & 1;
    let d6 = (data >> 6) & 1;
    let d7 = (data >> 7) & 1;

    let p1 = d0 ^ d1 ^ d3 ^ d4 ^ d6;
    let p2 = d0 ^ d2 ^ d3 ^ d5 ^ d6;
    let p4 = d1 ^ d2 ^ d3 ^ d7;
    let p8 = d4 ^ d5 ^ d6 ^ d7;

    let cw12: u16 = ((p1 as u16) << 1)
        | ((p2 as u16) << 2)
        | ((d0 as u16) << 3)
        | ((p4 as u16) << 4)
        | ((d1 as u16) << 5)
        | ((d2 as u16) << 6)
        | ((d3 as u16) << 7)
        | ((p8 as u16) << 8)
        | ((d4 as u16) << 9)
        | ((d5 as u16) << 10)
        | ((d6 as u16) << 11)
        | ((d7 as u16) << 12);

    let p0 = (cw12.count_ones() & 1) as u16;
    cw12 | p0
}

/// Exact software reference for Extended Hamming `(13, 8)` SEC-DED decoding.
/// Returns `(decoded_data, syndrome4, sec_corrected, ded_err)`.
#[inline]
pub const fn ref_hamming13x8_decode(rx13: u16) -> (u8, u8, bool, bool) {
    let r = rx13 & 0x1FFF;
    let b1 = ((r >> 1) & 1) as u8;
    let b2 = ((r >> 2) & 1) as u8;
    let b3 = ((r >> 3) & 1) as u8;
    let b4 = ((r >> 4) & 1) as u8;
    let b5 = ((r >> 5) & 1) as u8;
    let b6 = ((r >> 6) & 1) as u8;
    let b7 = ((r >> 7) & 1) as u8;
    let b8 = ((r >> 8) & 1) as u8;
    let b9 = ((r >> 9) & 1) as u8;
    let b10 = ((r >> 10) & 1) as u8;
    let b11 = ((r >> 11) & 1) as u8;
    let b12 = ((r >> 12) & 1) as u8;

    let s0 = b1 ^ b3 ^ b5 ^ b7 ^ b9 ^ b11;
    let s1 = b2 ^ b3 ^ b6 ^ b7 ^ b10 ^ b11;
    let s2 = b4 ^ b5 ^ b6 ^ b7 ^ b12;
    let s3 = b8 ^ b9 ^ b10 ^ b11 ^ b12;
    let syn = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3);
    let overall = (r.count_ones() & 1) != 0;

    let sec = overall;
    let ded = (syn != 0) && !overall;

    let d0 = b3 ^ ((overall && syn == 3) as u8);
    let d1 = b5 ^ ((overall && syn == 5) as u8);
    let d2 = b6 ^ ((overall && syn == 6) as u8);
    let d3 = b7 ^ ((overall && syn == 7) as u8);
    let d4 = b9 ^ ((overall && syn == 9) as u8);
    let d5 = b10 ^ ((overall && syn == 10) as u8);
    let d6 = b11 ^ ((overall && syn == 11) as u8);
    let d7 = b12 ^ ((overall && syn == 12) as u8);
    let data = d0
        | (d1 << 1)
        | (d2 << 2)
        | (d3 << 3)
        | (d4 << 4)
        | (d5 << 5)
        | (d6 << 6)
        | (d7 << 7);

    (data, syn, sec, ded)
}

/// Exact software reference for MSB-first CRC-8-CCITT (`x^8 + x^2 + x + 1`, poly `0x07`, init `0x00`)
/// over a 16-bit UCIe chiplet flit.
#[inline]
pub const fn ref_crc8_ccitt16(flit16: u16) -> u8 {
    let mut crc: u8 = 0;
    let mut bit: i32 = 15;
    while bit >= 0 {
        let in_bit = ((flit16 >> (bit as u32)) & 1) as u8;
        let fb = ((crc >> 7) & 1) ^ in_bit;
        crc = (crc << 1) ^ if fb != 0 { 0x07 } else { 0x00 };
        bit -= 1;
    }
    crc
}

silicon_module! {
    /// Extended Hamming `(13, 8)` SEC-DED ECC Encoder (`Hamming13x8SecDedEnc`).
    pub module Hamming13x8SecDedEnc (name = "hamming13x8_secded_enc") {
        inputs Hamming13x8SecDedEncIn {
            data: Bus<8>,
        }
        outputs Hamming13x8SecDedEncOut {
            codeword: Bus<13>,
        }
        build(b, inp) {
            let d = inp.data.0;
            let p1 = xor_tree(b, &[d[0], d[1], d[3], d[4], d[6]]);
            let p2 = xor_tree(b, &[d[0], d[2], d[3], d[5], d[6]]);
            let p4 = xor_tree(b, &[d[1], d[2], d[3], d[7]]);
            let p8 = xor_tree(b, &[d[4], d[5], d[6], d[7]]);
            let cw_hi = [
                p1, p2, d[0], p4, d[1], d[2], d[3], p8, d[4], d[5], d[6], d[7],
            ];
            let p0 = xor_tree(b, &cw_hi);
            Hamming13x8SecDedEncOut {
                codeword: Bus::new([
                    p0, p1, p2, d[0], p4, d[1], d[2], d[3], p8, d[4], d[5], d[6], d[7],
                ]),
            }
        }
    }
}

silicon_module! {
    /// Extended Hamming `(13, 8)` SEC-DED ECC Decoder (`Hamming13x8SecDedDec`).
    /// Corrects any 1-bit error across all 13 bits and detects 100% of 2-bit errors (`ded_err = 1`).
    pub module Hamming13x8SecDedDec (name = "hamming13x8_secded_dec") {
        inputs Hamming13x8SecDedDecIn {
            rx: Bus<13>,
        }
        outputs Hamming13x8SecDedDecOut {
            data_out: Bus<8>,
            syndrome: Bus<4>,
            sec_corrected: Signal,
            ded_err: Signal,
        }
        build(b, inp) {
            let r = inp.rx.0;
            let s0 = xor_tree(b, &[r[1], r[3], r[5], r[7], r[9], r[11]]);
            let s1 = xor_tree(b, &[r[2], r[3], r[6], r[7], r[10], r[11]]);
            let s2 = xor_tree(b, &[r[4], r[5], r[6], r[7], r[12]]);
            let s3 = xor_tree(b, &[r[8], r[9], r[10], r[11], r[12]]);
            let overall = xor_tree(b, &r);

            let s01 = or2(b, s0, s1);
            let s23 = or2(b, s2, s3);
            let syn_nz = or2(b, s01, s23);
            let not_overall = inv(b, overall);
            let ded_err = and2(b, syn_nz, not_overall);
            let sec_corrected = overall;

            let ns0 = inv(b, s0);
            let ns1 = inv(b, s1);
            let ns2 = inv(b, s2);
            let ns3 = inv(b, s3);

            // Decode exact 4-bit syndrome match for each of the 8 data positions (3,5,6,7,9,10,11,12),
            // gated by `overall` so a 2-bit DED error NEVER flips a data bit!
            let match_pos = |b: &mut CircuitBuilder, pos: u8| -> Signal {
                let b0 = if (pos & 1) != 0 { s0 } else { ns0 };
                let b1 = if (pos & 2) != 0 { s1 } else { ns1 };
                let b2 = if (pos & 4) != 0 { s2 } else { ns2 };
                let b3 = if (pos & 8) != 0 { s3 } else { ns3 };
                let m01 = and2(b, b0, b1);
                let m23 = and2(b, b2, b3);
                let m = and2(b, m01, m23);
                and2(b, m, overall)
            };

            let data_positions: [usize; 8] = [3, 5, 6, 7, 9, 10, 11, 12];
            let mut out_bits = [Signal::GND; 8];
            for (idx, &pos) in data_positions.iter().enumerate() {
                let flip = match_pos(b, pos as u8);
                out_bits[idx] = xor2(b, r[pos], flip);
            }

            Hamming13x8SecDedDecOut {
                data_out: Bus::new(out_bits),
                syndrome: Bus::new([s0, s1, s2, s3]),
                sec_corrected,
                ded_err,
            }
        }
    }
}

silicon_module! {
    /// 1-Cycle Pure-CMOS GF(2) XOR-Matrix UCIe CRC-8-CCITT Flit Integrity Engine (`Crc8FlitCheck16`).
    /// Computes exact CRC-8 (`poly = 0x07`) over `flit16` in `<= 4` XOR stages and flags `crc_err`!
    pub module Crc8FlitCheck16 (name = "crc8_flit_check16") {
        inputs Crc8FlitCheck16In {
            flit16: Bus<16>,
            rx_crc: Bus<8>,
        }
        outputs Crc8FlitCheck16Out {
            calc_crc: Bus<8>,
            crc_err: Signal,
        }
        build(b, inp) {
            // Exact GF(2) linearity: `crc(flit16) = XOR_{i : flit16[i]=1} ref_crc8_ccitt16(1 << i)`.
            let mut basis = [0u8; 16];
            for i in 0..16 {
                basis[i] = ref_crc8_ccitt16(1u16 << i);
            }
            let mut calc = [Signal::GND; 8];
            for bit in 0..8 {
                let mut terms = Vec::new();
                for (i, &col) in basis.iter().enumerate() {
                    if ((col >> bit) & 1) != 0 {
                        terms.push(inp.flit16.0[i]);
                    }
                }
                calc[bit] = xor_tree(b, &terms);
            }
            let mut diffs = [Signal::GND; 8];
            for bit in 0..8 {
                diffs[bit] = xor2(b, calc[bit], inp.rx_crc.0[bit]);
            }
            let d01 = or2(b, diffs[0], diffs[1]);
            let d23 = or2(b, diffs[2], diffs[3]);
            let d45 = or2(b, diffs[4], diffs[5]);
            let d67 = or2(b, diffs[6], diffs[7]);
            let d03 = or2(b, d01, d23);
            let d47 = or2(b, d45, d67);
            let crc_err = or2(b, d03, d47);
            Crc8FlitCheck16Out {
                calc_crc: Bus::new(calc),
                crc_err,
            }
        }
    }
}

/// Pure-CMOS 4-bit equality comparator (`a == b`).
fn eq4_bus(b: &mut CircuitBuilder, a: Bus<4>, c: Bus<4>) -> Signal {
    let mut eq = [Signal::GND; 4];
    for i in 0..4 {
        let d = xor2(b, a.0[i], c.0[i]);
        eq[i] = inv(b, d);
    }
    let e01 = and2(b, eq[0], eq[1]);
    let e23 = and2(b, eq[2], eq[3]);
    and2(b, e01, e23)
}

/// Saturating 8-bit `+1` incrementer (`if inc && x != 255 { x + 1 } else { x }`).
fn sat_inc8(b: &mut CircuitBuilder, cur: Bus<8>, inc: Signal) -> Bus<8> {
    let a01 = and2(b, cur.0[0], cur.0[1]);
    let a23 = and2(b, cur.0[2], cur.0[3]);
    let a45 = and2(b, cur.0[4], cur.0[5]);
    let a67 = and2(b, cur.0[6], cur.0[7]);
    let a03 = and2(b, a01, a23);
    let a47 = and2(b, a45, a67);
    let is_max = and2(b, a03, a47);
    let not_max = inv(b, is_max);
    let do_inc = and2(b, inc, not_max);
    let next_p1 = RippleAdder::<8>::wire(b, cur, Bus::<8>::constant(0), do_inc).sum;
    next_p1
}

/// Saturating 4-bit `+1` incrementer (`if inc && x != 15 { x + 1 } else { x }`).
fn sat_inc4(b: &mut CircuitBuilder, cur: Bus<4>, inc: Signal) -> Bus<4> {
    let a01 = and2(b, cur.0[0], cur.0[1]);
    let a23 = and2(b, cur.0[2], cur.0[3]);
    let is_max = and2(b, a01, a23);
    let not_max = inv(b, is_max);
    let do_inc = and2(b, inc, not_max);
    RippleAdder::<4>::wire(b, cur, Bus::<4>::constant(0), do_inc).sum
}

silicon_module! {
    /// 4-Bank Open-Page HBM3E/LPDDR5X Row-Buffer Memory Scheduler + ECC/Thermal Telemetry (`BankedMemSched4`).
    pub module BankedMemSched4 (name = "banked_mem_sched4") {
        inputs BankedMemSched4In {
            clk: Signal,
            rst_n: Signal,
            req_valid: Signal,
            bank_sel: Bus<2>,
            req_row: Bus<4>,
            ecc_sec: Signal,
            ecc_ded: Signal,
            temp_hot: Signal,
        }
        outputs BankedMemSched4Out {
            row_hit: Signal,
            row_miss: Signal,
            precharge_req: Signal,
            activate_req: Signal,
            hit_cnt_q: Bus<8>,
            miss_cnt_q: Bus<8>,
            sec_cnt_q: Bus<4>,
            ded_alert_q: Signal,
            scrub_req: Signal,
            clk_div2_en: Signal,
        }
        build(b, inp) {
            let bank_oh = Decoder2::wire(b, inp.bank_sel).one_hot;

            let mut open_valid_q = [Signal::GND; 4];
            let mut open_row_q = [Bus::<4>::constant(0); 4];
            for k in 0..4 {
                let bank_we = and2(b, inp.req_valid, bank_oh.0[k]);
                // Bank becomes open on first valid access and latches `req_row`.
                let v_reg = RegWe::<1>::wire(
                    b,
                    inp.clk,
                    inp.rst_n,
                    bank_we,
                    Bus::new([Signal::VDD]),
                );
                open_valid_q[k] = v_reg.q.0[0];
                open_row_q[k] = RegWe::<4>::wire(b, inp.clk, inp.rst_n, bank_we, inp.req_row).q;
            }

            // Select active bank's current open_valid & open_row
            let cur_valid_bus = mux4_bus(
                b,
                inp.bank_sel,
                [
                    Bus::new([open_valid_q[0]]),
                    Bus::new([open_valid_q[1]]),
                    Bus::new([open_valid_q[2]]),
                    Bus::new([open_valid_q[3]]),
                ],
            );
            let cur_valid = cur_valid_bus.0[0];
            let cur_row = mux4_bus(b, inp.bank_sel, open_row_q);

            let row_eq = eq4_bus(b, cur_row, inp.req_row);
            let open_and_eq = and2(b, cur_valid, row_eq);
            let row_hit = and2(b, inp.req_valid, open_and_eq);

            let not_open_eq = inv(b, open_and_eq);
            let row_miss = and2(b, inp.req_valid, not_open_eq);
            let not_row_eq = inv(b, row_eq);
            let conflict = and2(b, cur_valid, not_row_eq);
            let precharge_req = and2(b, inp.req_valid, conflict);
            let activate_req = row_miss;

            // Saturating hit/miss & SEC telemetry counters + sticky DED alert latch
            let hit_d_in = b.bus::<8>("hit_d_in");
            let hit_reg = RegWe::<8>::wire(b, inp.clk, inp.rst_n, Signal::VDD, hit_d_in);
            let hit_next = sat_inc8(b, hit_reg.q, row_hit);
            for i in 0..8 {
                let d_sig = mux2(b, row_hit, hit_reg.q.0[i], hit_next.0[i]);
                let n = inv(b, d_sig);
                b.pmos(n, Signal::VDD, hit_d_in.0[i]);
                b.nmos(n, Signal::GND, hit_d_in.0[i]);
            }

            let miss_d_in = b.bus::<8>("miss_d_in");
            let miss_reg = RegWe::<8>::wire(b, inp.clk, inp.rst_n, Signal::VDD, miss_d_in);
            let miss_next = sat_inc8(b, miss_reg.q, row_miss);
            for i in 0..8 {
                let d_sig = mux2(b, row_miss, miss_reg.q.0[i], miss_next.0[i]);
                let n = inv(b, d_sig);
                b.pmos(n, Signal::VDD, miss_d_in.0[i]);
                b.nmos(n, Signal::GND, miss_d_in.0[i]);
            }

            let sec_d_in = b.bus::<4>("sec_d_in");
            let sec_reg = RegWe::<4>::wire(b, inp.clk, inp.rst_n, Signal::VDD, sec_d_in);
            let sec_next = sat_inc4(b, sec_reg.q, inp.ecc_sec);
            for i in 0..4 {
                let d_sig = mux2(b, inp.ecc_sec, sec_reg.q.0[i], sec_next.0[i]);
                let n = inv(b, d_sig);
                b.pmos(n, Signal::VDD, sec_d_in.0[i]);
                b.nmos(n, Signal::GND, sec_d_in.0[i]);
            }

            let ded_reg = RegWe::<1>::wire(
                b,
                inp.clk,
                inp.rst_n,
                inp.ecc_ded,
                Bus::new([Signal::VDD]),
            );
            let ded_alert_q = ded_reg.q.0[0];
            // Trigger background patrol scrub once >= 4 corrected errors accumulate
            let scrub_req = or2(b, sec_reg.q.0[2], sec_reg.q.0[3]);
            let clk_div2_en = or2(b, inp.temp_hot, ded_alert_q);

            BankedMemSched4Out {
                row_hit,
                row_miss,
                precharge_req,
                activate_req,
                hit_cnt_q: hit_reg.q,
                miss_cnt_q: miss_reg.q,
                sec_cnt_q: sec_reg.q,
                ded_alert_q,
                scrub_req,
                clk_div2_en,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamming13x8_secded_cmos_exhaustive_zero_single_and_double_bit_faults() {
        let mut b = CircuitBuilder::new("test_hamming13x8");
        let data = b.input_bus::<8>("data");
        let err_mask = b.input_bus::<13>("err_mask");
        let enc = Hamming13x8SecDedEnc::wire(&mut b, data);
        let mut noisy = [Signal::GND; 13];
        for i in 0..13 {
            noisy[i] = xor2(&mut b, enc.codeword.0[i], err_mask.0[i]);
        }
        let dec = Hamming13x8SecDedDec::wire(&mut b, Bus::new(noisy));
        b.output_bus("cw", enc.codeword);
        b.output_bus("data_out", dec.data_out);
        b.output_bus("syn", dec.syndrome);
        b.output("sec", dec.sec_corrected);
        b.output("ded", dec.ded_err);
        let circ = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&circ).unwrap());

        // 1. Exhaustive 0-bit and 1-bit error correction across all 256 bytes x 14 error patterns = 3,584 cases!
        for d in 0u8..=255u8 {
            let ref_cw = ref_hamming13x8_encode(d);
            sim.set_bus(data, d as u64);
            sim.set_bus(err_mask, 0);
            sim.settle();
            assert_eq!(sim.get_bus(enc.codeword) as u16, ref_cw);
            assert_eq!(sim.get_bus(dec.data_out) as u8, d);
            assert!(!sim.get(dec.sec_corrected));
            assert!(!sim.get(dec.ded_err));

            for bit in 0..13 {
                let mask = 1u64 << bit;
                sim.set_bus(err_mask, mask);
                sim.settle();
                assert_eq!(
                    sim.get_bus(dec.data_out) as u8,
                    d,
                    "Failed SEC on byte {d:#04x} bit {bit}"
                );
                assert!(sim.get(dec.sec_corrected));
                assert!(!sim.get(dec.ded_err));
            }
        }

        // 2. Exhaustive 2-bit error detection across all C(13,2) = 78 pairs on representative bytes!
        for &d in &[0x00u8, 0x5A, 0xA5, 0xFF, 0x3C, 0x96] {
            sim.set_bus(data, d as u64);
            for i in 0..13 {
                for j in (i + 1)..13 {
                    let mask = (1u64 << i) | (1u64 << j);
                    sim.set_bus(err_mask, mask);
                    sim.settle();
                    assert!(
                        sim.get(dec.ded_err),
                        "Missed DED on byte {d:#04x} bits ({i},{j})"
                    );
                    assert!(!sim.get(dec.sec_corrected));
                }
            }
        }
    }

    #[test]
    fn crc8_flit_check16_and_banked_mem_sched4_cmos_exact() {
        // 1. CRC-8 GF(2) XOR-matrix vs bit-serial reference across 256 diverse flits + single-bit corruption
        let mut b = CircuitBuilder::new("test_crc8");
        let flit = b.input_bus::<16>("flit16");
        let rx_crc = b.input_bus::<8>("rx_crc");
        let u = Crc8FlitCheck16::wire(&mut b, flit, rx_crc);
        b.output_bus("calc_crc", u.calc_crc);
        b.output("crc_err", u.crc_err);
        let circ = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&circ).unwrap());

        for k in 0u16..256 {
            let f = k.wrapping_mul(0x9E37) ^ 0xA55A;
            let expected = ref_crc8_ccitt16(f);
            sim.set_bus(flit, f as u64);
            sim.set_bus(rx_crc, expected as u64);
            sim.settle();
            assert_eq!(sim.get_bus(u.calc_crc) as u8, expected);
            assert!(!sim.get(u.crc_err));
            // Corrupt 1 bit of flit -> CRC MUST catch it!
            sim.set_bus(flit, (f ^ (1u16 << (k & 15))) as u64);
            sim.settle();
            assert!(sim.get(u.crc_err));
        }

        // 2. BankedMemSched4 open-page hit/miss/precharge/telemetry check
        let mut b2 = CircuitBuilder::new("test_memsched4");
        let clk = b2.input("clk");
        let rst_n = b2.input("rst_n");
        let req_valid = b2.input("req_valid");
        let bank_sel = b2.input_bus::<2>("bank_sel");
        let req_row = b2.input_bus::<4>("req_row");
        let ecc_sec = b2.input("ecc_sec");
        let ecc_ded = b2.input("ecc_ded");
        let temp_hot = b2.input("temp_hot");
        let m = BankedMemSched4::wire(
            &mut b2, clk, rst_n, req_valid, bank_sel, req_row, ecc_sec, ecc_ded, temp_hot,
        );
        b2.output("hit", m.row_hit);
        b2.output("miss", m.row_miss);
        b2.output("pre", m.precharge_req);
        b2.output("act", m.activate_req);
        b2.output_bus("hits", m.hit_cnt_q);
        b2.output_bus("misses", m.miss_cnt_q);
        b2.output_bus("secs", m.sec_cnt_q);
        b2.output("ded_q", m.ded_alert_q);
        b2.output("scrub", m.scrub_req);
        b2.output("div2", m.clk_div2_en);
        let c2 = b2.build();
        let mut s2 = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c2).unwrap());

        let tick = |s: &mut FastSiliconSim| {
            s.set_input(clk, false);
            s.settle();
            s.set_input(clk, true);
            s.settle();
            s.set_input(clk, false);
            s.settle();
        };

        s2.set_input(rst_n, false);
        s2.set_input(req_valid, false);
        s2.set_input(ecc_sec, false);
        s2.set_input(ecc_ded, false);
        s2.set_input(temp_hot, false);
        tick(&mut s2);
        s2.set_input(rst_n, true);

        // Access Bank 0 Row 5 -> cold miss (activate=1, precharge=0)
        s2.set_input(req_valid, true);
        s2.set_bus(bank_sel, 0);
        s2.set_bus(req_row, 5);
        s2.settle();
        assert!(!s2.get(m.row_hit) && s2.get(m.row_miss) && !s2.get(m.precharge_req) && s2.get(m.activate_req));
        tick(&mut s2);

        // Access Bank 0 Row 5 again -> ROW HIT!
        s2.settle();
        assert!(s2.get(m.row_hit) && !s2.get(m.row_miss) && !s2.get(m.precharge_req));
        tick(&mut s2);

        // Access Bank 0 Row 9 -> ROW CONFLICT (precharge=1, activate=1)!
        s2.set_bus(req_row, 9);
        s2.settle();
        assert!(!s2.get(m.row_hit) && s2.get(m.row_miss) && s2.get(m.precharge_req) && s2.get(m.activate_req));
        s2.set_input(ecc_sec, true);
        for _ in 0..4 {
            tick(&mut s2);
            s2.set_input(req_valid, false);
        }
        assert_eq!(s2.get_bus(m.hit_cnt_q), 1);
        assert_eq!(s2.get_bus(m.miss_cnt_q), 2);
        assert_eq!(s2.get_bus(m.sec_cnt_q), 4);
        assert!(s2.get(m.scrub_req));
        assert!(!s2.get(m.clk_div2_en));

        // Inject DED -> sticky ded_alert_q + clk_div2_en!
        s2.set_input(ecc_sec, false);
        s2.set_input(ecc_ded, true);
        tick(&mut s2);
        s2.set_input(ecc_ded, false);
        s2.settle();
        assert!(s2.get(m.ded_alert_q) && s2.get(m.clk_div2_en));
    }
}
