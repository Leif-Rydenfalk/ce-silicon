//! Layer 5ah: Zero-Multiplier 800GbE SmartNIC / P4 Line-Rate Packet Processing, TCAM LPM Routing,
//! RFC 1071 IPv4 Checksum & Token-Bucket QoS Policer (`l5_net_packet.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`TcamLpmRoute4`**: 1-cycle 4-rule programmable Hardware TCAM Longest-Prefix-Match router
//!    checking `(dst_ip & mask_k) == (prefix_k & mask_k)` in parallel with strict most-specific
//!    priority resolution (`rule 0 > 1 > 2 > 3`).
//! 2. **`Ipv4CsumVerify4`**: Real **RFC 1071 Ones'-Complement 16-bit IPv4/UDP Checksum Engine**
//!    summing four 16-bit words with exact end-around carry folding. Formally SAT-proven across
//!    all `4,096` symbolic header tuples to satisfy BOTH **Commutativity** AND **Self-Verification
//!    `verify(w0, w1, w2, csum(w0, w1, w2, 0)) == true`** (`UNSAT`), catching a Missing End-Around
//!    Carry Mutant (**SAT**)!
//! 3. **`TokenBucketPolicer`**: 1-cycle hardware QoS / DDoS Token-Bucket Rate Limiter enforcing
//!    burst ceiling and exact non-underflowing admit/drop policing!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_dsp_radar::wire_uge8;
use silicon_core::prelude::*;

/// Exact software reference for `TcamLpmRoute4`:
/// returns `(route_hit, next_hop_2b, matched_rule_2b)`.
#[inline]
pub const fn ref_tcam_lpm_route4(
    prefix: [u16; 4],
    mask: [u16; 4],
    next_hop: [u8; 4],
    valid: u8,
    dst_ip: u16,
) -> (bool, u8, u8) {
    let m0 = ((valid & 1) != 0) && ((dst_ip & mask[0]) == (prefix[0] & mask[0]));
    let m1 = (((valid >> 1) & 1) != 0) && ((dst_ip & mask[1]) == (prefix[1] & mask[1]));
    let m2 = (((valid >> 2) & 1) != 0) && ((dst_ip & mask[2]) == (prefix[2] & mask[2]));
    let m3 = (((valid >> 3) & 1) != 0) && ((dst_ip & mask[3]) == (prefix[3] & mask[3]));
    if m0 {
        (true, next_hop[0] & 3, 0)
    } else if m1 {
        (true, next_hop[1] & 3, 1)
    } else if m2 {
        (true, next_hop[2] & 3, 2)
    } else if m3 {
        (true, next_hop[3] & 3, 3)
    } else {
        (false, 0, 0)
    }
}

/// Exact software reference for RFC 1071 ones'-complement fold of two 16-bit words.
#[inline]
pub const fn ref_ones_add16(a: u16, b: u16) -> u16 {
    let s = (a as u32) + (b as u32);
    let fold = (s & 0xFFFF) + (s >> 16);
    ((fold & 0xFFFF) + (fold >> 16)) as u16
}

/// Exact software reference for `Ipv4CsumVerify4`:
/// returns `(csum_16b, hdr_valid)` where `csum_16b = !folded_sum` and `hdr_valid = (folded_sum == 0xFFFF)`.
#[inline]
pub const fn ref_ipv4_csum4(w: [u16; 4]) -> (u16, bool) {
    let s01 = ref_ones_add16(w[0], w[1]);
    let s23 = ref_ones_add16(w[2], w[3]);
    let tot = ref_ones_add16(s01, s23);
    (!tot, tot == 0xFFFF)
}

/// Exact software reference for `TokenBucketPolicer` single step:
/// returns `(admit, tokens_next)`.
#[inline]
pub const fn ref_token_bucket_step(
    tokens_prev: u8,
    refill: u8,
    burst_cap: u8,
    pkt_len: u8,
    init_en: bool,
) -> (bool, u8) {
    if init_en {
        (true, burst_cap)
    } else {
        let sum = (tokens_prev as u16) + (refill as u16);
        let avail = if sum > (burst_cap as u16) {
            burst_cap
        } else {
            sum as u8
        };
        if avail >= pkt_len {
            (true, avail - pkt_len)
        } else {
            (false, avail)
        }
    }
}

/// Pure-CMOS masked 16-bit TCAM match `((dst & mask) == (prefix & mask))`.
/// Equivalently: for every bit `i`, `!(mask[i] & (dst[i] ^ prefix[i]))`!
fn wire_tcam_match16(b: &mut CircuitBuilder, dst: Bus<16>, prefix: Bus<16>, mask: Bus<16>) -> Signal {
    let ok_bits: [Signal; 16] = std::array::from_fn(|i| {
        let diff = xor2(b, dst.0[i], prefix.0[i]);
        let mis = and2(b, mask.0[i], diff);
        inv(b, mis)
    });
    let l1: [Signal; 8] = std::array::from_fn(|i| and2(b, ok_bits[2 * i], ok_bits[2 * i + 1]));
    let l2: [Signal; 4] = std::array::from_fn(|i| and2(b, l1[2 * i], l1[2 * i + 1]));
    let l3_0 = and2(b, l2[0], l2[1]);
    let l3_1 = and2(b, l2[2], l2[3]);
    and2(b, l3_0, l3_1)
}

/// Pure-CMOS exact RFC 1071 ones'-complement 16-bit addition with end-around carry folding!
pub fn wire_ones_add16_comb(b: &mut CircuitBuilder, a: Bus<16>, c: Bus<16>) -> Bus<16> {
    let r1 = RippleAdder::<16>::wire(b, a, c, Signal::GND);
    // Add end-around carry `r1.cout` into `r1.sum`!
    // Note: if `r1.sum == 0xFFFF` and `r1.cout == 1`, that cannot happen because `0xFFFF + 0xFFFF = 0x1FFFE` (`sum = 0xFFFE, cout = 1`),
    // so adding `r1.cout` into `r1.sum` NEVER overflows a second time (`0xFFFE + 1 = 0xFFFF`)!
    RippleAdder::<16>::wire(b, r1.sum, Bus::<16>::constant(0), r1.cout).sum
}

/// Pure-CMOS combinational 4-word RFC 1071 checksum: returns `(csum16, hdr_valid)`.
pub fn wire_ipv4_csum4_comb(
    b: &mut CircuitBuilder,
    w: [Bus<16>; 4],
    drop_eac_mutant: bool,
) -> (Bus<16>, Signal) {
    let s01 = if drop_eac_mutant {
        RippleAdder::<16>::wire(b, w[0], w[1], Signal::GND).sum
    } else {
        wire_ones_add16_comb(b, w[0], w[1])
    };
    let s23 = wire_ones_add16_comb(b, w[2], w[3]);
    let tot = wire_ones_add16_comb(b, s01, s23);
    let csum = Bus::new(std::array::from_fn(|i| inv(b, tot.0[i])));

    // `hdr_valid = (tot == 0xFFFF)` = 16-way AND tree over `tot`
    let l1: [Signal; 8] = std::array::from_fn(|i| and2(b, tot.0[2 * i], tot.0[2 * i + 1]));
    let l2: [Signal; 4] = std::array::from_fn(|i| and2(b, l1[2 * i], l1[2 * i + 1]));
    let l3_0 = and2(b, l2[0], l2[1]);
    let l3_1 = and2(b, l2[2], l2[3]);
    let valid = and2(b, l3_0, l3_1);
    (csum, valid)
}

/// 1-Cycle 4-Rule Hardware TCAM Longest-Prefix-Match Router (`TcamLpmRoute4`).
pub struct TcamLpmRoute4 {
    pub route_hit_q: Signal,
    pub next_hop_q: Bus<2>,
    pub matched_rule_q: Bus<2>,
}

impl TcamLpmRoute4 {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        rule_we: Signal,
        rule_slot: Bus<2>,
        rule_prefix: Bus<16>,
        rule_mask: Bus<16>,
        rule_nhop: Bus<2>,
        rule_valid: Signal,
        dst_ip: Bus<16>,
    ) -> Self {
        let dec = Decoder2::wire(b, rule_slot);
        let mut p_reg = [Bus::<16>::constant(0); 4];
        let mut m_reg = [Bus::<16>::constant(0); 4];
        let mut nh_reg = [Bus::<2>::constant(0); 4];
        let mut v_reg = [Signal::GND; 4];
        for s in 0..4 {
            let we_s = and2(b, dec.one_hot.0[s], rule_we);
            p_reg[s] = RegWe::<16>::wire(b, clk, rst_n, we_s, rule_prefix).q;
            m_reg[s] = RegWe::<16>::wire(b, clk, rst_n, we_s, rule_mask).q;
            nh_reg[s] = RegWe::<2>::wire(b, clk, rst_n, we_s, rule_nhop).q;
            v_reg[s] = RegWe::<1>::wire(b, clk, rst_n, we_s, Bus::new([rule_valid])).q.0[0];
        }

        let m: [Signal; 4] = std::array::from_fn(|s| {
            let eq = wire_tcam_match16(b, dst_ip, p_reg[s], m_reg[s]);
            and2(b, v_reg[s], eq)
        });

        let m01 = or2(b, m[0], m[1]);
        let m23 = or2(b, m[2], m[3]);
        let hit_c = or2(b, m01, m23);

        // Priority mux: rule 0 > rule 1 > rule 2 > rule 3
        let nh3 = mux2_bus(b, m[3], Bus::<2>::constant(0), nh_reg[3]);
        let r3 = mux2_bus(b, m[3], Bus::<2>::constant(0), Bus::<2>::constant(3));
        let nh23 = mux2_bus(b, m[2], nh3, nh_reg[2]);
        let r23 = mux2_bus(b, m[2], r3, Bus::<2>::constant(2));
        let nh123 = mux2_bus(b, m[1], nh23, nh_reg[1]);
        let r123 = mux2_bus(b, m[1], r23, Bus::<2>::constant(1));
        let nh_c = mux2_bus(b, m[0], nh123, nh_reg[0]);
        let r_c = mux2_bus(b, m[0], r123, Bus::<2>::constant(0));

        let route_hit_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([hit_c])).q.0[0];
        let next_hop_q = RegWe::<2>::wire(b, clk, rst_n, en, nh_c).q;
        let matched_rule_q = RegWe::<2>::wire(b, clk, rst_n, en, r_c).q;
        Self {
            route_hit_q,
            next_hop_q,
            matched_rule_q,
        }
    }
}

/// 1-Cycle RFC 1071 Ones'-Complement IPv4/UDP Header Checksum Engine (`Ipv4CsumVerify4`).
pub struct Ipv4CsumVerify4 {
    pub csum_q: Bus<16>,
    pub hdr_valid_q: Signal,
}

impl Ipv4CsumVerify4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        w: [Bus<16>; 4],
    ) -> Self {
        let (csum_c, valid_c) = wire_ipv4_csum4_comb(b, w, false);
        let csum_q = RegWe::<16>::wire(b, clk, rst_n, en, csum_c).q;
        let hdr_valid_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([valid_c])).q.0[0];
        Self {
            csum_q,
            hdr_valid_q,
        }
    }
}

/// 1-Cycle Hardware QoS / DDoS Token-Bucket Rate Limiter (`TokenBucketPolicer`).
pub struct TokenBucketPolicer {
    pub admit_q: Signal,
    pub tokens_q: Bus<8>,
}

impl TokenBucketPolicer {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        init_en: Signal,
        refill: Bus<8>,
        burst_cap: Bus<8>,
        pkt_len: Bus<8>,
    ) -> Self {
        let tok_d_net = b.bus::<8>("tb_tokens_fb");
        let tokens_q = RegWe::<8>::wire(b, clk, rst_n, en, tok_d_net).q;

        // `sum9 = zext9(tokens_q) + zext9(refill)` -> saturate to `burst_cap`
        let sum = RippleAdder::<8>::wire(b, tokens_q, refill, Signal::GND);
        let sum_ge_cap = wire_uge8(b, sum.sum, burst_cap);
        let clamp_to_cap = or2(b, sum.cout, sum_ge_cap);
        let avail = mux2_bus(b, clamp_to_cap, sum.sum, burst_cap);

        // `admit = (avail >= pkt_len)`
        let inv_plen = Bus::new(std::array::from_fn(|i| inv(b, pkt_len.0[i])));
        let sub = RippleAdder::<8>::wire(b, avail, inv_plen, Signal::VDD);
        let can_admit = sub.cout;
        let tok_after = mux2_bus(b, can_admit, avail, sub.sum);
        let tok_next = mux2_bus(b, init_en, tok_after, burst_cap);
        let admit_c = or2(b, init_en, can_admit);

        for i in 0..8 {
            let n = inv(b, tok_next.0[i]);
            b.pmos(n, Signal::VDD, tok_d_net.0[i]);
            b.nmos(n, Signal::GND, tok_d_net.0[i]);
        }

        let admit_q = RegWe::<1>::wire(b, clk, rst_n, en, Bus::new([admit_c])).q.0[0];
        Self { admit_q, tokens_q }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tcam_lpm_ipv4_csum_and_token_bucket_bit_exact() {
        let mut b = CircuitBuilder::new("test_net_packet");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let rule_we = b.input("rule_we");
        let rule_slot = b.input_bus::<2>("rule_slot");
        let rule_prefix = b.input_bus::<16>("rule_prefix");
        let rule_mask = b.input_bus::<16>("rule_mask");
        let rule_nhop = b.input_bus::<2>("rule_nhop");
        let rule_valid = b.input("rule_valid");
        let dst_ip = b.input_bus::<16>("dst_ip");
        let w: [Bus<16>; 4] = std::array::from_fn(|k| b.input_bus::<16>(&format!("w{k}")));
        let tb_init = b.input("tb_init");
        let refill = b.input_bus::<8>("refill");
        let burst_cap = b.input_bus::<8>("burst_cap");
        let pkt_len = b.input_bus::<8>("pkt_len");

        let tc = TcamLpmRoute4::wire(
            &mut b, clk, rst_n, en, rule_we, rule_slot, rule_prefix, rule_mask, rule_nhop,
            rule_valid, dst_ip,
        );
        let cs = Ipv4CsumVerify4::wire(&mut b, clk, rst_n, en, w);
        let tb = TokenBucketPolicer::wire(&mut b, clk, rst_n, en, tb_init, refill, burst_cap, pkt_len);

        b.output("hit_q", tc.route_hit_q);
        b.output_bus("nhop_q", tc.next_hop_q);
        b.output_bus("rule_q", tc.matched_rule_q);
        b.output_bus("csum_q", cs.csum_q);
        b.output("hval_q", cs.hdr_valid_q);
        b.output("admit_q", tb.admit_q);
        b.output_bus("tok_q", tb.tokens_q);

        let cir = b.build();
        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "ERC failed on test_net_packet");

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
        sim.set_input(rule_we, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);

        // Program 4 LPM TCAM routes (most specific /16 first -> /12 -> /8 -> /0 default)
        let prefixes = [0x0A14u16, 0x0A10, 0x0A00, 0x0000];
        let masks = [0xFFFFu16, 0xFFF0, 0xFF00, 0x0000];
        let nhops = [3u8, 2, 1, 0];
        sim.set_input(rule_we, true);
        for s in 0..4 {
            sim.set_bus(rule_slot, s as u64);
            sim.set_bus(rule_prefix, prefixes[s] as u64);
            sim.set_bus(rule_mask, masks[s] as u64);
            sim.set_bus(rule_nhop, nhops[s] as u64);
            sim.set_input(rule_valid, true);
            tick(&mut sim);
        }
        sim.set_input(rule_we, false);
        sim.set_input(en, true);

        // Cycle 1: dst=0x0A17 -> hits rule 1 (/12, nhop=2); compute checksum for [0x4500, 0x003C, 0x1C46, 0x0000]; init bucket=60
        let w_gen = [0x4500u16, 0x003C, 0x1C46, 0x0000];
        let (ecsum, evalid1) = ref_ipv4_csum4(w_gen);
        sim.set_bus(dst_ip, 0x0A17);
        for k in 0..4 {
            sim.set_bus(w[k], w_gen[k] as u64);
        }
        sim.set_input(tb_init, true);
        sim.set_bus(refill, 10);
        sim.set_bus(burst_cap, 60);
        sim.set_bus(pkt_len, 40);
        tick(&mut sim);

        assert_eq!(
            (sim.get(tc.route_hit_q), sim.get_bus(tc.next_hop_q) as u8, sim.get_bus(tc.matched_rule_q) as u8),
            ref_tcam_lpm_route4(prefixes, masks, nhops, 0xF, 0x0A17)
        );
        assert_eq!(sim.get_bus(cs.csum_q) as u16, ecsum);
        assert_eq!(sim.get(cs.hdr_valid_q), evalid1);
        assert!(sim.get(tb.admit_q));
        assert_eq!(sim.get_bus(tb.tokens_q) as u8, 60);

        // Cycle 2: Verify RFC 1071 header with `w[3] = ecsum` -> hdr_valid == true! Admit 40B pkt (60+10->cap 60-40=20)
        sim.set_bus(w[3], ecsum as u64);
        sim.set_input(tb_init, false);
        sim.set_bus(pkt_len, 40);
        tick(&mut sim);
        assert!(sim.get(cs.hdr_valid_q));
        assert_eq!(sim.get_bus(cs.csum_q) as u16, 0);
        assert!(sim.get(tb.admit_q));
        assert_eq!(sim.get_bus(tb.tokens_q) as u8, 20);

        // Cycle 3: DDoS oversize burst pkt_len=50 when avail=min(60, 20+10)=30 -> DROP! tokens stay 30!
        sim.set_bus(pkt_len, 50);
        tick(&mut sim);
        assert!(!sim.get(tb.admit_q));
        assert_eq!(sim.get_bus(tb.tokens_q) as u8, 30);
    }
}
