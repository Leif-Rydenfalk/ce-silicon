//! Layer 5h: `SiCore-Edge30` Dual-Mode 1.58-Bit Ternary + W2A8 Sparse MoE & On-Chip SRAM KV-Cache Primitives!
//!
//! Co-designed specifically for our **30-Laptop Kenya Datacenter & Edge Silicon (`15 W/node`, `450 W/pod`)**:
//! - **Zero Hardware Multipliers (`0` array multipliers, `0` DSP48E2)**:
//!   - **Mode 0 (`w2_mode = 0`, 1.58-bit BitNet Ternary `w in {-1, 0, +1}`)**:
//!     - `00` or `10` -> `0` (strict hardware zero-weight gating — 0 switching activity!)
//!     - `01`         -> `+act`
//!     - `11`         -> `-act` (`~act + cin=1` exact two's complement!)
//!   - **Mode 1 (`w2_mode = 1`, Sub-2-Bit `W2A8` Asymmetric `w in {-1, 0, +1, +2}`)**:
//!     - `00` -> `0`
//!     - `01` -> `+act`
//!     - `11` -> `-act`
//!     - `10` -> **`+2 * act` (`act << 1`)** via a **0-transistor hardwired 1-bit wire shift**!
//!       Captures outlier/attention weights with ZERO multipliers and only a single 2:1 mux!
//! - **Hardware Sparse MoE Expert Gating (`expert_en`)**:
//!   - When the on-chip `Edge30MoeRouter` (Top-2 of 4 expert banks) does NOT select a column,
//!     `expert_en = 0` gates the MAC operand to `0` in real CMOS — eliminating ~50–75% of
//!     `1/2 C V^2 f` dynamic switching toggles in inactive expert banks!
//! - **Integrated Static CMOS SRAM KV-Cache Tile (`Edge30KvCacheTile`)**:
//!   - 4x8-bit dual-port read/write on-chip MLA KV-cache bank stacked on Tier 1 (`SoIC-X`),
//!     supplying activations directly to the MAC array with zero off-chip DRAM stall!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, mux4_bus, Decoder2, Reg, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_sparse::Top2Router4;
use silicon_core::prelude::*;

/// Encode a weight `w` for `Edge30DualModeMul`:
/// - `0`  -> `0b00`
/// - `+1` -> `0b01`
/// - `-1` -> `0b11`
/// - `+2` -> `0b10` (active when `w2_mode = 1`; treated as `0` when `w2_mode = 0`!)
#[inline]
pub const fn encode_edge30_weight(w: i8) -> u8 {
    match w {
        1 => 0b01,
        -1 => 0b11,
        2 => 0b10,
        _ => 0b00,
    }
}

silicon_module! {
    /// Zero-Multiplier Dual-Mode **1.58-Bit Ternary (`{-1,0,+1}`) + W2A8 (`{-1,0,+1,+2}`)**
    /// Sparse MoE Gated Multiply-Prepare Unit (`Edge30DualModeMul`)!
    ///
    /// Exact pure-CMOS truth table when `expert_en == 1`:
    /// - `w_bits = 00`: `0` (`term16 = 0, sub_cin = 0`)
    /// - `w_bits = 01`: `+a8` (`term16 = sext16(a8), sub_cin = 0`)
    /// - `w_bits = 11`: `-a8` (`term16 = ~sext16(a8), sub_cin = 1`)
    /// - `w_bits = 10, w2_mode = 0`: `0` (pure 1.58b ternary zero-gated!)
    /// - `w_bits = 10, w2_mode = 1`: `+2 * a8` (`term16 = sext16(a8) << 1, sub_cin = 0`, 0 multipliers!)
    /// When `expert_en == 0`: strictly outputs `0` (`term16 = 0, sub_cin = 0`), gating downstream toggles!
    pub module Edge30DualModeMul (name = "edge30_dual_mode_mul") {
        inputs Edge30DualModeMulIn {
            w_bits: Bus<2>,   // bit0 = w0, bit1 = w1
            w2_mode: Signal,  // 0 = 1.58b Ternary {-1,0,+1}; 1 = W2A8 {-1,0,+1,+2}
            expert_en: Signal,// 1 = expert active (from on-chip Top-K MoE router); 0 = gated off
            a8: Bus<8>,       // signed INT8 activation
        }
        outputs Edge30DualModeMulOut {
            term16: Bus<16>,
            sub_cin: Signal,
        }
        build(cir, inp) {
            let w0 = inp.w_bits.bit::<0>();
            let w1 = inp.w_bits.bit::<1>();
            let nw0 = inv(cir, w0);

            // `is_shift2`: w_bits == 10 AND w2_mode == 1 AND expert_en == 1
            let w_is_10 = and2(cir, w1, nw0);
            let s2_mode = and2(cir, w_is_10, inp.w2_mode);
            let is_shift2 = and2(cir, s2_mode, inp.expert_en);

            // `eff_en`: active for (+1/-1 when w0=1) OR (+2 when is_shift2=1), gated by expert_en
            let tern_en = and2(cir, w0, inp.expert_en);
            let eff_en = or2(cir, tern_en, is_shift2);

            // `eff_neg`: active ONLY for w_bits == 11 AND expert_en == 1
            let is_neg = and2(cir, w0, w1);
            let eff_neg = and2(cir, is_neg, inp.expert_en);

            let a_sign = inp.a8.bit::<7>();
            // 16-bit sign-extended `a8`
            let sext_a = Bus::<16>::from_fn(|i| {
                if i < 8 { inp.a8.0[i] } else { a_sign }
            });
            // 16-bit hardwired `a8 << 1` (ZERO transistors for the shift!)
            let shift_a = Bus::<16>::from_fn(|i| {
                if i == 0 {
                    Signal::GND
                } else if i <= 8 {
                    inp.a8.0[i - 1]
                } else {
                    a_sign
                }
            });

            // Select `a8` vs `a8 << 1`, gate by `eff_en`, and conditionally invert for two's complement `-a8`!
            let mag = mux2_bus(cir, is_shift2, sext_a, shift_a);
            let term16 = Bus::<16>::from_fn(|i| {
                let gated = and2(cir, mag.0[i], eff_en);
                xor2(cir, gated, eff_neg)
            });

            Edge30DualModeMulOut {
                term16,
                sub_cin: eff_neg,
            }
        }
    }
}

silicon_module! {
    /// Real-Transistor `SiCore-Edge30` Dual-Mode Ternary/W2A8 Sparse MoE Processing Element (`Edge30MoePe`)!
    /// - Stationary 2-bit weight bitcell (`RegWe<2>`, `0.0 um` weight wirelength!)
    /// - Zero-multiplier `Edge30DualModeMul` fused directly into `RippleAdder<16>` (`cin = sub_cin`)
    /// - Hardware `expert_en` Sparse MoE gating + `pe_dead` BIST fault bypass mux!
    pub module Edge30MoePe (name = "edge30_moe_pe") {
        inputs Edge30MoePeIn {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            w2_mode: Signal,
            expert_en: Signal,
            pe_dead: Signal,
            w_in: Bus<2>,
            act_in: Bus<8>,
            psum_in: Bus<16>,
        }
        outputs Edge30MoePeOut {
            act_out: Bus<8>,
            psum_out: Bus<16>,
            weight_q: Bus<2>,
        }
        build(cir, inp) {
            let weight_q = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, inp.load_w, inp.w_in).q;
            let mul = Edge30DualModeMul::wire(cir, weight_q, inp.w2_mode, inp.expert_en, inp.act_in);
            let acc_sum = RippleAdder::<16>::wire(cir, inp.psum_in, mul.term16, mul.sub_cin).sum;

            // Hardware BIST fault bypass: if `pe_dead == 1`, pass `psum_in` unchanged!
            let safe_psum = mux2_bus(cir, inp.pe_dead, acc_sum, inp.psum_in);

            let act_buf = inp.act_in.map(|bit| {
                let n = inv(cir, bit);
                inv(cir, n)
            });
            let act_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, act_buf).q;
            let psum_out = Reg::<16>::wire(cir, inp.clk, inp.rst_n, safe_psum).q;

            Edge30MoePeOut {
                act_out,
                psum_out,
                weight_q,
            }
        }
    }
}

silicon_module! {
    /// On-Chip Sparse MoE Top-2 Expert Router + 4-Bit Active Bank Gating Mask (`Edge30MoeRouter`)!
    ///
    /// Selects Top-2 of 4 expert banks in 1 combinational cycle via `Top2Router4` and outputs a
    /// 4-bit hardware enable mask `expert_mask[0..3]` (with `override_dense=1` forcing all 4 banks on
    /// for dense Attention/Shared-Expert layers!).
    pub module Edge30MoeRouter (name = "edge30_moe_router") {
        inputs Edge30MoeRouterIn {
            s0: Bus<8>,
            s1: Bus<8>,
            s2: Bus<8>,
            s3: Bus<8>,
            override_dense: Signal,
        }
        outputs Edge30MoeRouterOut {
            top1_id: Bus<2>,
            top2_id: Bus<2>,
            top1_score: Bus<8>,
            top2_score: Bus<8>,
            expert_mask: Bus<4>,
        }
        build(cir, inp) {
            let t2 = Top2Router4::wire(cir, inp.s0, inp.s1, inp.s2, inp.s3);
            let oh1 = Decoder2::wire(cir, t2.top1_id).one_hot;
            let oh2 = Decoder2::wire(cir, t2.top2_id).one_hot;
            let expert_mask = Bus::<4>::from_fn(|i| {
                let sparse_en = or2(cir, oh1.0[i], oh2.0[i]);
                or2(cir, sparse_en, inp.override_dense)
            });
            Edge30MoeRouterOut {
                top1_id: t2.top1_id,
                top2_id: t2.top2_id,
                top1_score: t2.top1_score,
                top2_score: t2.top2_score,
                expert_mask,
            }
        }
    }
}

silicon_module! {
    /// Integrated On-Chip Static CMOS MLA KV-Cache SRAM Tile (`Edge30KvCacheTile`, 4x8-bit Dual-Read)!
    ///
    /// Placed on Tier 1 (`SoIC-X` stacked SRAM directly above the `Edge30MoePe` array) to keep
    /// compressed MLA KV vectors `< 20 um` from compute with zero off-chip LPDDR5 stall!
    pub module Edge30KvCacheTile (name = "edge30_kv_cache_tile") {
        inputs Edge30KvCacheTileIn {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            waddr: Bus<2>,
            wdata: Bus<8>,
            raddr_a: Bus<2>,
            raddr_b: Bus<2>,
        }
        outputs Edge30KvCacheTileOut {
            rdata_a: Bus<8>,
            rdata_b: Bus<8>,
        }
        build(cir, inp) {
            let wdec = Decoder2::wire(cir, inp.waddr).one_hot;
            let slots: [Bus<8>; 4] = std::array::from_fn(|i| {
                cir.with_scope(&format!("kv_slot_{i}"), |cir| {
                    let en = and2(cir, inp.we, wdec.0[i]);
                    RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
                })
            });
            let rdata_a = cir.with_scope("kv_read_a", |cir| mux4_bus(cir, inp.raddr_a, slots));
            let rdata_b = cir.with_scope("kv_read_b", |cir| mux4_bus(cir, inp.raddr_b, slots));
            Edge30KvCacheTileOut { rdata_a, rdata_b }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge30_dual_mode_mul_exhaustive_all_4096_vectors_exact() {
        let mut b = CircuitBuilder::new("edge30_mul_test");
        let w_bits = b.input_bus::<2>("w_bits");
        let w2_mode = b.input("w2_mode");
        let expert_en = b.input("expert_en");
        let a8 = b.input_bus::<8>("a8");
        let out = Edge30DualModeMul::wire(&mut b, w_bits, w2_mode, expert_en, a8);
        b.output_bus("term16", out.term16);
        b.output("sub_cin", out.sub_cin);
        let cir = b.build();

        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "ERC must pass with 0 errors");

        let mut sim = FastSiliconSim::new(&cir).expect("CCC compile must succeed");

        let mut checked = 0usize;
        for mode in 0..=1u8 {
            for exp_en in 0..=1u8 {
                for wb in 0..4u8 {
                    for a in -128i16..=127i16 {
                        sim.set_bus(w_bits, wb as u64);
                        sim.set_input(w2_mode, mode != 0);
                        sim.set_input(expert_en, exp_en != 0);
                        sim.set_bus(a8, (a as i8 as u8) as u64);
                        sim.settle();

                        let term = sim.get_bus(out.term16) as u16;
                        let cin = if sim.get(out.sub_cin) { 1u16 } else { 0u16 };
                        let got = term.wrapping_add(cin) as i16;

                        let expected_w: i16 = if exp_en == 0 {
                            0
                        } else {
                            match (wb, mode) {
                                (0b01, _) => 1,
                                (0b11, _) => -1,
                                (0b10, 1) => 2,
                                _ => 0,
                            }
                        };
                        let expected = a * expected_w;
                        assert_eq!(
                            got, expected,
                            "Mismatch for mode={mode} exp_en={exp_en} wb={wb:02b} a={a}: got {got}, expected {expected}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 4096);
    }

    #[test]
    fn edge30_moe_router_and_kv_cache_tile_exact() {
        let mut b = CircuitBuilder::new("edge30_router_kv_test");
        let s0 = b.input_bus::<8>("s0");
        let s1 = b.input_bus::<8>("s1");
        let s2 = b.input_bus::<8>("s2");
        let s3 = b.input_bus::<8>("s3");
        let ovr = b.input("override_dense");
        let r = Edge30MoeRouter::wire(&mut b, s0, s1, s2, s3, ovr);
        b.output_bus("top1_id", r.top1_id);
        b.output_bus("top2_id", r.top2_id);
        b.output_bus("expert_mask", r.expert_mask);

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let we = b.input("we");
        let waddr = b.input_bus::<2>("waddr");
        let wdata = b.input_bus::<8>("wdata");
        let ra = b.input_bus::<2>("raddr_a");
        let rb = b.input_bus::<2>("raddr_b");
        let kv = Edge30KvCacheTile::wire(&mut b, clk, rst_n, we, waddr, wdata, ra, rb);
        b.output_bus("kv_a", kv.rdata_a);
        b.output_bus("kv_b", kv.rdata_b);

        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed());
        let mut sim = FastSiliconSim::new(&cir).unwrap();

        // Router test: scores [-12, +45, +19, +88] -> Top1=3 (+88), Top2=1 (+45), mask=0b1010 (10)
        sim.set_bus(s0, (-12i8 as u8) as u64);
        sim.set_bus(s1, 45u64);
        sim.set_bus(s2, 19u64);
        sim.set_bus(s3, 88u64);
        sim.set_input(ovr, false);
        sim.settle();
        assert_eq!(sim.get_bus(r.top1_id), 3);
        assert_eq!(sim.get_bus(r.top2_id), 1);
        assert_eq!(sim.get_bus(r.expert_mask), 0b1010);

        // Dense override -> all 4 experts enabled (0b1111)
        sim.set_input(ovr, true);
        sim.settle();
        assert_eq!(sim.get_bus(r.expert_mask), 0b1111);

        // KV-cache tile write/dual-read test
        sim.set_input(rst_n, false);
        sim.set_input(clk, false);
        sim.set_input(we, false);
        sim.settle();
        sim.set_input(rst_n, true);
        sim.settle();

        let vals = [0x1A_u8, 0x2B, 0x3C, 0x4D];
        sim.set_input(we, true);
        for (i, &v) in vals.iter().enumerate() {
            sim.set_bus(waddr, i as u64);
            sim.set_bus(wdata, v as u64);
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        }
        sim.set_input(we, false);
        sim.set_bus(ra, 1);
        sim.set_bus(rb, 3);
        sim.settle();
        assert_eq!(sim.get_bus(kv.rdata_a), 0x2B);
        assert_eq!(sim.get_bus(kv.rdata_b), 0x4D);
    }
}
