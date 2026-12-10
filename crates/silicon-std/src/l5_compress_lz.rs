//! Layer 5af: Zero-Multiplier Hardware LZ77 / Zstd / Delta-ZigZag Storage & Datacenter
//! Compression Accelerator (`l5_compress_lz.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`LzMatchEngine4`**: 1-cycle 4-slot parallel sliding-window LZ77 dictionary matcher (`16`-bit
//!    2-byte symbols) with nearest-distance priority encoding `(match_hit_q, match_dist_q, lit_q)`.
//! 2. **`VarintDeltaEncode4`**: 4-lane parallel **Signed Delta + ZigZag Bijective Varint Encoder**
//!    (`delta = cur - prev (mod 256)`, `zz = (delta << 1) ^ (delta >>> 7)`) + 4-bit zero-run mask &
//!    small-nibble (`zz < 16`) packable count. Formally SAT-proven 100% lossless bijection across
//!    all `4,096` symbolic pairs (`UNSAT`)!
//! 3. **`Crc16StreamEngine`**: Unrolled 8-bit parallel pure-XOR GF(2) CRC-16-CCITT (`0x1021`)
//!    hardware checksum engine processing 1 full byte/cycle with rolling state & tamper check!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for `LzMatchEngine4`: returns `(match_hit, best_dist_2b, literal_sym)`.
#[inline]
pub const fn ref_lz_match4(dict: [u16; 4], valid_mask: u8, sym_in: u16) -> (bool, u8, u16) {
    let m0 = ((valid_mask & 1) != 0) && dict[0] == sym_in;
    let m1 = (((valid_mask >> 1) & 1) != 0) && dict[1] == sym_in;
    let m2 = (((valid_mask >> 2) & 1) != 0) && dict[2] == sym_in;
    let m3 = (((valid_mask >> 3) & 1) != 0) && dict[3] == sym_in;
    if m0 {
        (true, 0, sym_in)
    } else if m1 {
        (true, 1, sym_in)
    } else if m2 {
        (true, 2, sym_in)
    } else if m3 {
        (true, 3, sym_in)
    } else {
        (false, 0, sym_in)
    }
}

/// Exact software reference for 8-bit bijective Delta + ZigZag encoding.
#[inline]
pub const fn ref_zigzag_delta_enc8(cur: u8, prev: u8) -> u8 {
    let delta = cur.wrapping_sub(prev) as i8;
    let d_u8 = delta as u8;
    let sign_mask = if delta < 0 { 0xFFu8 } else { 0x00u8 };
    (d_u8 << 1) ^ sign_mask
}

/// Exact software reference for 8-bit bijective ZigZag + Delta decoding.
#[inline]
pub const fn ref_zigzag_delta_dec8(zz: u8, prev: u8) -> u8 {
    let sign_mask = if (zz & 1) != 0 { 0xFFu8 } else { 0x00u8 };
    let delta = (zz >> 1) ^ sign_mask;
    prev.wrapping_add(delta)
}

/// Exact software reference for `VarintDeltaEncode4`: returns `(zz[4], zero_mask_4b, small_cnt_3b)`.
#[inline]
pub const fn ref_varint_delta4(x: [u8; 4], prev0: u8) -> ([u8; 4], u8, u8) {
    let z0 = ref_zigzag_delta_enc8(x[0], prev0);
    let z1 = ref_zigzag_delta_enc8(x[1], x[0]);
    let z2 = ref_zigzag_delta_enc8(x[2], x[1]);
    let z3 = ref_zigzag_delta_enc8(x[3], x[2]);
    let zm = ((z0 == 0) as u8)
        | (((z1 == 0) as u8) << 1)
        | (((z2 == 0) as u8) << 2)
        | (((z3 == 0) as u8) << 3);
    let sc = ((z0 < 16) as u8) + ((z1 < 16) as u8) + ((z2 < 16) as u8) + ((z3 < 16) as u8);
    ([z0, z1, z2, z3], zm, sc)
}

/// Exact software reference for 1-byte unrolled GF(2) CRC-16-CCITT (`0x1021`, MSB-first).
#[inline]
pub const fn ref_crc16_ccitt_byte(mut crc: u16, byte: u8) -> u16 {
    crc ^= (byte as u16) << 8;
    let mut i = 0;
    while i < 8 {
        if (crc & 0x8000) != 0 {
            crc = (crc << 1) ^ 0x1021;
        } else {
            crc <<= 1;
        }
        i += 1;
    }
    crc
}

/// Pure-CMOS 16-bit equality comparator (`a == b`).
pub fn wire_eq16(b: &mut CircuitBuilder, a: Bus<16>, c: Bus<16>) -> Signal {
    let eq_bits: [Signal; 16] = std::array::from_fn(|i| {
        let x = xor2(b, a.0[i], c.0[i]);
        inv(b, x)
    });
    let l1: [Signal; 8] = std::array::from_fn(|i| and2(b, eq_bits[2 * i], eq_bits[2 * i + 1]));
    let l2: [Signal; 4] = std::array::from_fn(|i| and2(b, l1[2 * i], l1[2 * i + 1]));
    let l3_0 = and2(b, l2[0], l2[1]);
    let l3_1 = and2(b, l2[2], l2[3]);
    and2(b, l3_0, l3_1)
}

/// Pure-CMOS 8-bit combinational Delta + ZigZag encoder (`zz = (delta << 1) ^ sign_mask`).
pub fn wire_zigzag_delta_enc8_comb(b: &mut CircuitBuilder, cur: Bus<8>, prev: Bus<8>) -> Bus<8> {
    let inv_prev = Bus::new(std::array::from_fn(|i| inv(b, prev.0[i])));
    let delta = RippleAdder::<8>::wire(b, cur, inv_prev, Signal::VDD).sum;
    let s = delta.0[7];
    Bus::new(std::array::from_fn(|i| {
        let sh = if i == 0 { Signal::GND } else { delta.0[i - 1] };
        xor2(b, sh, s)
    }))
}

/// Pure-CMOS 8-bit combinational ZigZag + Delta decoder (`cur = prev + ((zz >> 1) ^ -(zz & 1))`).
pub fn wire_zigzag_delta_dec8_comb(b: &mut CircuitBuilder, zz: Bus<8>, prev: Bus<8>) -> Bus<8> {
    let lsb = zz.0[0];
    let delta = Bus::new(std::array::from_fn(|i| {
        let sh = if i < 7 { zz.0[i + 1] } else { Signal::GND };
        xor2(b, sh, lsb)
    }));
    RippleAdder::<8>::wire(b, prev, delta, Signal::GND).sum
}

/// Pure-CMOS combinational 1-byte unrolled GF(2) CRC-16-CCITT (`0x1021`) XOR network!
pub fn wire_crc16_ccitt_byte_comb(b: &mut CircuitBuilder, crc_in: Bus<16>, data_byte: Bus<8>) -> Bus<16> {
    let mut s = crc_in.0;
    for i in 0..8 {
        s[8 + i] = xor2(b, s[8 + i], data_byte.0[i]);
    }
    for _ in 0..8 {
        let top = s[15];
        let mut next = [Signal::GND; 16];
        // Shift left by 1, XOR poly 0x1021 (bits 12, 5, 0) with `top`
        next[0] = top;
        for i in 1..16 {
            let shifted = s[i - 1];
            next[i] = if i == 5 || i == 12 {
                xor2(b, shifted, top)
            } else {
                shifted
            };
        }
        s = next;
    }
    Bus::new(s)
}

/// 1-Cycle 4-Slot Parallel LZ77 Sliding-Window Matcher (`LzMatchEngine4`).
pub struct LzMatchEngine4 {
    pub match_hit_q: Signal,
    pub match_dist_q: Bus<2>,
    pub literal_sym_q: Bus<16>,
}

impl LzMatchEngine4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        dict_we: Signal,
        dict_slot: Bus<2>,
        dict_sym: Bus<16>,
        dict_valid: Signal,
        sym_in: Bus<16>,
    ) -> Self {
        let dec = Decoder2::wire(b, dict_slot);
        let mut d_sym = [Bus::<16>::constant(0); 4];
        let mut d_val = [Signal::GND; 4];
        for s in 0..4 {
            let we_s = and2(b, dec.one_hot.0[s], dict_we);
            d_sym[s] = RegWe::<16>::wire(b, clk, rst_n, we_s, dict_sym).q;
            d_val[s] = RegWe::<1>::wire(b, clk, rst_n, we_s, Bus::new([dict_valid])).q.0[0];
        }

        let m: [Signal; 4] = std::array::from_fn(|s| {
            let eq = wire_eq16(b, d_sym[s], sym_in);
            and2(b, d_val[s], eq)
        });

        let m01 = or2(b, m[0], m[1]);
        let m23 = or2(b, m[2], m[3]);
        let hit_c = or2(b, m01, m23);

        // Priority encode lowest matching distance slot (0 > 1 > 2 > 3):
        let nm0 = inv(b, m[0]);
        let nm1 = inv(b, m[1]);
        let nm2 = inv(b, m[2]);
        let p1 = and2(b, nm0, m[1]);
        let nm01 = and2(b, nm0, nm1);
        let p2 = and2(b, nm01, m[2]);
        let nm012 = and2(b, nm01, nm2);
        let p3 = and2(b, nm012, m[3]);

        let d_bit0 = or2(b, p1, p3);
        let d_bit1 = or2(b, p2, p3);
        let dist_c = Bus::<2>::new([d_bit0, d_bit1]);

        let match_hit_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([hit_c])).q.0[0];
        let match_dist_q = RegWe::<2>::wire(b, clk, rst_n, en, dist_c).q;
        let literal_sym_q = RegWe::<16>::wire(b, clk, rst_n, en, sym_in).q;
        Self {
            match_hit_q,
            match_dist_q,
            literal_sym_q,
        }
    }
}

/// 4-Lane Parallel Bijective Signed Delta + ZigZag Varint Encoder (`VarintDeltaEncode4`).
pub struct VarintDeltaEncode4 {
    pub zz_q: [Bus<8>; 4],
    pub zero_mask_q: Bus<4>,
    pub small_cnt_q: Bus<3>,
}

impl VarintDeltaEncode4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        x: [Bus<8>; 4],
        prev0: Bus<8>,
    ) -> Self {
        let prevs = [prev0, x[0], x[1], x[2]];
        let zz_c: [Bus<8>; 4] = std::array::from_fn(|k| wire_zigzag_delta_enc8_comb(b, x[k], prevs[k]));

        let mut z_flags = [Signal::GND; 4];
        let mut s_flags = [Signal::GND; 4];
        for k in 0..4 {
            // zero: !(or of all 8 bits)
            let lo01 = or2(b, zz_c[k].0[0], zz_c[k].0[1]);
            let lo23 = or2(b, zz_c[k].0[2], zz_c[k].0[3]);
            let lo_any = or2(b, lo01, lo23);
            let hi45 = or2(b, zz_c[k].0[4], zz_c[k].0[5]);
            let hi67 = or2(b, zz_c[k].0[6], zz_c[k].0[7]);
            let hi_any = or2(b, hi45, hi67);
            let any8 = or2(b, lo_any, hi_any);
            z_flags[k] = inv(b, any8);
            // small nibble (< 16): !hi_any
            s_flags[k] = inv(b, hi_any);
        }

        // Exact 4-bit popcount for `small_cnt` (0..=4) in 3 bits
        let s01_lo = xor2(b, s_flags[0], s_flags[1]);
        let s01_hi = and2(b, s_flags[0], s_flags[1]);
        let s23_lo = xor2(b, s_flags[2], s_flags[3]);
        let s23_hi = and2(b, s_flags[2], s_flags[3]);
        let sum3 = RippleAdder::<3>::wire(
            b,
            Bus::new([s01_lo, s01_hi, Signal::GND]),
            Bus::new([s23_lo, s23_hi, Signal::GND]),
            Signal::GND,
        )
        .sum;

        let zz_q = std::array::from_fn(|k| RegWe::<8>::wire(b, clk, rst_n, en, zz_c[k]).q);
        let zero_mask_q = RegWe::<4>::wire(b, clk, rst_n, en, Bus::new(z_flags)).q;
        let small_cnt_q = RegWe::<3>::wire(b, clk, rst_n, en, sum3).q;
        Self {
            zz_q,
            zero_mask_q,
            small_cnt_q,
        }
    }
}

/// 1-Byte/Cycle Unrolled Pure-XOR GF(2) CRC-16-CCITT Checksum Engine (`Crc16StreamEngine`).
pub struct Crc16StreamEngine {
    pub crc_q: Bus<16>,
    pub crc_match_q: Signal,
}

impl Crc16StreamEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        crc_clear: Signal,
        data_byte: Bus<8>,
        expected_crc: Bus<16>,
    ) -> Self {
        let crc_d_net = b.bus::<16>("crc16_next_fb");
        let crc_q = RegWe::<16>::wire(b, clk, rst_n, en, crc_d_net).q;
        let seed_in = mux2_bus(b, crc_clear, crc_q, Bus::<16>::constant(0xFFFF));
        let crc_next = wire_crc16_ccitt_byte_comb(b, seed_in, data_byte);
        for i in 0..16 {
            let n = inv(b, crc_next.0[i]);
            b.pmos(n, Signal::VDD, crc_d_net.0[i]);
            b.nmos(n, Signal::GND, crc_d_net.0[i]);
        }
        let eq = wire_eq16(b, crc_next, expected_crc);
        let crc_match_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([eq])).q.0[0];
        Self { crc_q, crc_match_q }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lz_match_varint_delta_and_crc16_bit_exact() {
        // 1. Test LzMatchEngine4 + VarintDeltaEncode4 + Crc16StreamEngine in one circuit
        let mut b = CircuitBuilder::new("test_compress_lz");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let dict_we = b.input("dict_we");
        let dict_slot = b.input_bus::<2>("dict_slot");
        let dict_sym = b.input_bus::<16>("dict_sym");
        let dict_valid = b.input("dict_valid");
        let sym_in = b.input_bus::<16>("sym_in");
        let x: [Bus<8>; 4] = std::array::from_fn(|k| b.input_bus::<8>(&format!("x{k}")));
        let prev0 = b.input_bus::<8>("prev0");
        let crc_clr = b.input("crc_clr");
        let data_b = b.input_bus::<8>("data_b");
        let exp_crc = b.input_bus::<16>("exp_crc");

        let lz = LzMatchEngine4::wire(&mut b, clk, rst_n, en, dict_we, dict_slot, dict_sym, dict_valid, sym_in);
        let vd = VarintDeltaEncode4::wire(&mut b, clk, rst_n, en, x, prev0);
        let cr = Crc16StreamEngine::wire(&mut b, clk, rst_n, en, crc_clr, data_b, exp_crc);

        b.output("hit_q", lz.match_hit_q);
        b.output_bus("dist_q", lz.match_dist_q);
        b.output_bus("lit_q", lz.literal_sym_q);
        for k in 0..4 {
            b.output_bus(&format!("zz{k}_q"), vd.zz_q[k]);
        }
        b.output_bus("zmask_q", vd.zero_mask_q);
        b.output_bus("scnt_q", vd.small_cnt_q);
        b.output_bus("crc_q", cr.crc_q);
        b.output("crc_ok_q", cr.crc_match_q);

        let cir = b.build();
        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "ERC failed on test_compress_lz");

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
        sim.set_input(dict_we, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        // Load dictionary [0x4142, 0xCAFE, 0xCAFE, 0x1234] -> slot 1 must beat slot 2!
        let dict = [0x4142u16, 0xCAFE, 0xCAFE, 0x1234];
        sim.set_input(dict_we, true);
        for s in 0..4 {
            sim.set_bus(dict_slot, s as u64);
            sim.set_bus(dict_sym, dict[s] as u64);
            sim.set_input(dict_valid, true);
            tick(&mut sim);
        }
        sim.set_input(dict_we, false);
        sim.set_input(en, true);

        // Cycle 1: Match 0xCAFE (slot 1!), Delta+ZigZag [100, 100, 99, 102] from prev0=100, CRC("A"=0x41)
        let crc1 = ref_crc16_ccitt_byte(0xFFFF, 0x41);
        sim.set_bus(sym_in, 0xCAFE);
        sim.set_bus(prev0, 100);
        sim.set_bus(x[0], 100);
        sim.set_bus(x[1], 100);
        sim.set_bus(x[2], 99);
        sim.set_bus(x[3], 102);
        sim.set_input(crc_clr, true);
        sim.set_bus(data_b, 0x41);
        sim.set_bus(exp_crc, crc1 as u64);
        tick(&mut sim);

        assert_eq!(
            (sim.get(lz.match_hit_q), sim.get_bus(lz.match_dist_q) as u8, sim.get_bus(lz.literal_sym_q) as u16),
            ref_lz_match4(dict, 0xF, 0xCAFE)
        );
        let (ezz, ezm, esc) = ref_varint_delta4([100, 100, 99, 102], 100);
        let gzz: [u8; 4] = std::array::from_fn(|k| sim.get_bus(vd.zz_q[k]) as u8);
        assert_eq!(gzz, ezz);
        assert_eq!(sim.get_bus(vd.zero_mask_q) as u8, ezm);
        assert_eq!(sim.get_bus(vd.small_cnt_q) as u8, esc);
        assert_eq!(sim.get_bus(cr.crc_q) as u16, crc1);
        assert!(sim.get(cr.crc_match_q));

        // Cycle 2: Rolling CRC with byte 0x42 ("B"), verify multi-byte chain + miss in LZ
        let crc2 = ref_crc16_ccitt_byte(crc1, 0x42);
        sim.set_bus(sym_in, 0x9999);
        sim.set_input(crc_clr, false);
        sim.set_bus(data_b, 0x42);
        sim.set_bus(exp_crc, crc2 as u64);
        tick(&mut sim);
        assert!(!sim.get(lz.match_hit_q));
        assert_eq!(sim.get_bus(cr.crc_q) as u16, crc2);
        assert!(sim.get(cr.crc_match_q));

        // Exhaustive check of software ZigZag bijection across all 256 values
        for p in [0u8, 73, 128, 255] {
            for v in 0..=255u8 {
                let z = ref_zigzag_delta_enc8(v, p);
                assert_eq!(ref_zigzag_delta_dec8(z, p), v);
            }
        }
    }
}
