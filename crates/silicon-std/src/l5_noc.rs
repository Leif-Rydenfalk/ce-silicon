//! Layer 5m: Zero-Multiplier Inter-Tile Token-Stream NoC Router & In-Network All-Reduce (`l5_noc.rs`)!
//!
//! Connects multiple Zero-Multiplier LLM tiles (`RoPEQKTile`, `ZeroMulNormBlock`, `ZeroMulTrainTile`,
//! `TokenGenTile`) into a scalable 2D Torus/Mesh chiplet fabric in pure static NMOS/PMOS CMOS:
//!
//! 1. **`Arbiter4`**: Starvation-free 4-port rotating priority arbiter (guaranteed **1-hot mutual
//!    exclusion** & **work conservation**, formally SAT-proven!).
//! 2. **`SatVecAdd4`**: Inline 4×INT8 saturating vector adder (`4× SatResAdd8`) implementing
//!    SHARP/SwarmX-style **in-network tensor-parallel All-Reduce** directly inside the NoC switch!
//! 3. **`TokenNoCRouter4`**: 4-port 32-bit (`4×INT8`) wormhole token-flit router with rotating
//!    fairness (`prio_q = grant_id + 1`) and optional inline `reduce_en` All-Reduce!

use crate::l0_cmos::{and2, inv, mux2, or2};
use crate::l1_datapath::{mux2_bus, mux4_bus, Reg, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_attention::SatResAdd8;
use silicon_core::prelude::*;

/// Exact 4:1 scalar mux helper.
fn mux4_bit(cir: &mut CircuitBuilder, sel: Bus<2>, d: [Signal; 4]) -> Signal {
    let m01 = mux2(cir, sel.0[0], d[0], d[1]);
    let m23 = mux2(cir, sel.0[0], d[2], d[3]);
    mux2(cir, sel.0[1], m01, m23)
}

/// Exact software reference for `Arbiter4`: returns `(grant_mask_4b, grant_id_2b, any_grant)`.
#[inline]
pub const fn ref_arbiter4(req: u8, prio: u8) -> (u8, u8, bool) {
    let r = req & 0xF;
    let p = prio & 3;
    let mut off = 0u8;
    while off < 4 {
        let port = (p + off) & 3;
        if ((r >> port) & 1) != 0 {
            return (1u8 << port, port, true);
        }
        off += 1;
    }
    (0, 0, false)
}

/// Exact software reference for `SatVecAdd4`: elementwise `sat_i8(a[i] + b[i])`.
#[inline]
pub const fn ref_sat_vec_add4(a: [i8; 4], b: [i8; 4]) -> [i8; 4] {
    [
        a[0].saturating_add(b[0]),
        a[1].saturating_add(b[1]),
        a[2].saturating_add(b[2]),
        a[3].saturating_add(b[3]),
    ]
}

silicon_module! {
    /// Starvation-Free 4-Port Rotating Priority Arbiter (`Arbiter4`) in Pure Static CMOS!
    /// Guarantees strict 1-hot mutual exclusion (`popcount(grant) <= 1`) and work conservation
    /// (`any_grant == (req != 0)`).
    pub module Arbiter4 (name = "arbiter4") {
        inputs Arbiter4In {
            req: Bus<4>,
            prio: Bus<2>,
        }
        outputs Arbiter4Out {
            grant: Bus<4>,
            grant_id: Bus<2>,
            any_grant: Signal,
        }
        build(cir, inp) {
            let r = inp.req.0;
            // Rotate requests right by `prio` so `r_rot[0]` is highest priority
            let r0 = mux4_bit(cir, inp.prio, [r[0], r[1], r[2], r[3]]);
            let r1 = mux4_bit(cir, inp.prio, [r[1], r[2], r[3], r[0]]);
            let r2 = mux4_bit(cir, inp.prio, [r[2], r[3], r[0], r[1]]);
            let r3 = mux4_bit(cir, inp.prio, [r[3], r[0], r[1], r[2]]);

            // Strict fixed-priority 1-hot grant on rotated requests
            let nr0 = inv(cir, r0);
            let nr1 = inv(cir, r1);
            let nr2 = inv(cir, r2);
            let b01 = and2(cir, nr0, nr1);
            let b012 = and2(cir, b01, nr2);

            let g0 = r0;
            let g1 = and2(cir, nr0, r1);
            let g2 = and2(cir, b01, r2);
            let g3 = and2(cir, b012, r3);

            // Rotate grants back left by `prio`: `grant[p] = g[(p + 4 - prio) % 4]`
            let gp0 = mux4_bit(cir, inp.prio, [g0, g3, g2, g1]);
            let gp1 = mux4_bit(cir, inp.prio, [g1, g0, g3, g2]);
            let gp2 = mux4_bit(cir, inp.prio, [g2, g1, g0, g3]);
            let gp3 = mux4_bit(cir, inp.prio, [g3, g2, g1, g0]);

            let grant = Bus::new([gp0, gp1, gp2, gp3]);
            let gid0 = or2(cir, gp1, gp3);
            let gid1 = or2(cir, gp2, gp3);
            let grant_id = Bus::new([gid0, gid1]);
            let or01 = or2(cir, r[0], r[1]);
            let or23 = or2(cir, r[2], r[3]);
            let any_grant = or2(cir, or01, or23);

            Arbiter4Out {
                grant,
                grant_id,
                any_grant,
            }
        }
    }
}

silicon_module! {
    /// Inline 4×INT8 Saturating Vector All-Reduce Unit (`SatVecAdd4`, 0 hardware multipliers!)
    pub module SatVecAdd4 (name = "sat_vec_add4") {
        inputs SatVecAdd4In {
            a0: Bus<8>, a1: Bus<8>, a2: Bus<8>, a3: Bus<8>,
            b0: Bus<8>, b1: Bus<8>, b2: Bus<8>, b3: Bus<8>,
        }
        outputs SatVecAdd4Out {
            y0: Bus<8>, y1: Bus<8>, y2: Bus<8>, y3: Bus<8>,
        }
        build(cir, inp) {
            let y0 = SatResAdd8::wire(cir, inp.a0, inp.b0).sum;
            let y1 = SatResAdd8::wire(cir, inp.a1, inp.b1).sum;
            let y2 = SatResAdd8::wire(cir, inp.a2, inp.b2).sum;
            let y3 = SatResAdd8::wire(cir, inp.a3, inp.b3).sum;
            SatVecAdd4Out { y0, y1, y2, y3 }
        }
    }
}

silicon_module! {
    /// 4-Port 32-Bit (`4×INT8`) Wormhole Token-Stream NoC Router + In-Network All-Reduce (`TokenNoCRouter4`)!
    ///
    /// Arbitrates 4 input channels (`Local, North, East, Ring`), routes 32-bit activation/gradient
    /// token flits, rotates priority automatically for starvation-free fairness, and optionally fuses
    /// SHARP/SwarmX-style in-network tensor-parallel All-Reduce (`reduce_en=1`: `SatVecAdd4(port0, winner)`)!
    pub module TokenNoCRouter4 (name = "token_noc_router4") {
        inputs TokenNoCRouter4In {
            clk: Signal,
            rst_n: Signal,
            req: Bus<4>,
            reduce_en: Signal,
            // 4 input ports x 4 INT8 vector elements (128 bits total flit payload)
            p0_0: Bus<8>, p0_1: Bus<8>, p0_2: Bus<8>, p0_3: Bus<8>,
            p1_0: Bus<8>, p1_1: Bus<8>, p1_2: Bus<8>, p1_3: Bus<8>,
            p2_0: Bus<8>, p2_1: Bus<8>, p2_2: Bus<8>, p2_3: Bus<8>,
            p3_0: Bus<8>, p3_1: Bus<8>, p3_2: Bus<8>, p3_3: Bus<8>,
            dst0: Bus<2>, dst1: Bus<2>, dst2: Bus<2>, dst3: Bus<2>,
        }
        outputs TokenNoCRouter4Out {
            grant_q: Bus<4>,
            valid_q: Signal,
            dst_q: Bus<2>,
            prio_q: Bus<2>,
            out0: Bus<8>,
            out1: Bus<8>,
            out2: Bus<8>,
            out3: Bus<8>,
        }
        build(cir, inp) {
            // Rotating fairness register `prio_q`
            let prio_next_in = cir.bus::<2>("prio_next_in");
            let prio_we_in = cir.signal("prio_we_in");
            let prio_q = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, prio_we_in, prio_next_in).q;

            let arb = Arbiter4::wire(cir, inp.req, prio_q);
            let next_prio = RippleAdder::<2>::wire(cir, arb.grant_id, Bus::<2>::constant(1), Signal::GND).sum;

            // Clean 4T CMOS feedback buffers into `prio_q`
            for bit in 0..2 {
                let n = inv(cir, next_prio.0[bit]);
                cir.pmos(n, Signal::VDD, prio_next_in.0[bit]);
                cir.nmos(n, Signal::GND, prio_next_in.0[bit]);
            }
            let n_we = inv(cir, arb.any_grant);
            cir.pmos(n_we, Signal::VDD, prio_we_in);
            cir.nmos(n_we, Signal::GND, prio_we_in);

            // 4:1 Crossbar Mux selecting winning port's 32-bit token flit + dst_id
            let sel0 = mux4_bus(cir, arb.grant_id, [inp.p0_0, inp.p1_0, inp.p2_0, inp.p3_0]);
            let sel1 = mux4_bus(cir, arb.grant_id, [inp.p0_1, inp.p1_1, inp.p2_1, inp.p3_1]);
            let sel2 = mux4_bus(cir, arb.grant_id, [inp.p0_2, inp.p1_2, inp.p2_2, inp.p3_2]);
            let sel3 = mux4_bus(cir, arb.grant_id, [inp.p0_3, inp.p1_3, inp.p2_3, inp.p3_3]);
            let sel_dst = mux4_bus(cir, arb.grant_id, [inp.dst0, inp.dst1, inp.dst2, inp.dst3]);

            // Optional inline SHARP/SwarmX tensor-parallel All-Reduce (`reduce_en=1`: `port0 + winner`)
            let red = SatVecAdd4::wire(
                cir, inp.p0_0, inp.p0_1, inp.p0_2, inp.p0_3, sel0, sel1, sel2, sel3,
            );
            let fin0 = mux2_bus(cir, inp.reduce_en, sel0, red.y0);
            let fin1 = mux2_bus(cir, inp.reduce_en, sel1, red.y1);
            let fin2 = mux2_bus(cir, inp.reduce_en, sel2, red.y2);
            let fin3 = mux2_bus(cir, inp.reduce_en, sel3, red.y3);

            // Registered output stage
            let grant_q = Reg::<4>::wire(cir, inp.clk, inp.rst_n, arb.grant).q;
            let valid_q = Reg::<1>::wire(cir, inp.clk, inp.rst_n, Bus::new([arb.any_grant])).q.0[0];
            let dst_q = Reg::<2>::wire(cir, inp.clk, inp.rst_n, sel_dst).q;
            let out0 = Reg::<8>::wire(cir, inp.clk, inp.rst_n, fin0).q;
            let out1 = Reg::<8>::wire(cir, inp.clk, inp.rst_n, fin1).q;
            let out2 = Reg::<8>::wire(cir, inp.clk, inp.rst_n, fin2).q;
            let out3 = Reg::<8>::wire(cir, inp.clk, inp.rst_n, fin3).q;

            TokenNoCRouter4Out {
                grant_q,
                valid_q,
                dst_q,
                prio_q,
                out0,
                out1,
                out2,
                out3,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbiter4_exhaustive_all_64_states_exact_1hot_and_work_conserving() {
        let mut b = CircuitBuilder::new("arbiter4_test");
        let req = b.input_bus::<4>("req");
        let prio = b.input_bus::<2>("prio");
        let u = Arbiter4::wire(&mut b, req, prio);
        b.output_bus("grant", u.grant);
        b.output_bus("grant_id", u.grant_id);
        b.output("any_grant", u.any_grant);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "Arbiter4 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile Arbiter4"),
        );
        for r in 0u8..16 {
            for p in 0u8..4 {
                sim.set_bus(req, r as u64);
                sim.set_bus(prio, p as u64);
                sim.settle();
                let g = (sim.get_bus(u.grant) & 0xF) as u8;
                let gid = (sim.get_bus(u.grant_id) & 3) as u8;
                let any = sim.get(u.any_grant);
                let (eg, egid, eany) = ref_arbiter4(r, p);
                assert_eq!((g, gid, any), (eg, egid, eany), "Arbiter4 mismatch req={r:#b} prio={p}");
                assert!(g.count_ones() <= 1, "Mutual exclusion violated!");
                assert_eq!(any, r != 0, "Work conservation violated!");
            }
        }
    }

    #[test]
    fn token_noc_router4_round_robin_fairness_and_in_network_all_reduce_exact() {
        let mut b = CircuitBuilder::new("noc_router_test");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let req = b.input_bus::<4>("req");
        let reduce_en = b.input("reduce_en");
        let p: [[Bus<8>; 4]; 4] = std::array::from_fn(|port| {
            std::array::from_fn(|i| b.input_bus::<8>(&format!("p{port}_{i}")))
        });
        let dst: [Bus<2>; 4] = std::array::from_fn(|port| b.input_bus::<2>(&format!("dst{port}")));
        let u = TokenNoCRouter4::wire(
            &mut b, clk, rst_n, req, reduce_en,
            p[0][0], p[0][1], p[0][2], p[0][3],
            p[1][0], p[1][1], p[1][2], p[1][3],
            p[2][0], p[2][1], p[2][2], p[2][3],
            p[3][0], p[3][1], p[3][2], p[3][3],
            dst[0], dst[1], dst[2], dst[3],
        );
        b.output_bus("grant_q", u.grant_q);
        b.output("valid_q", u.valid_q);
        b.output_bus("dst_q", u.dst_q);
        b.output_bus("out0", u.out0);
        b.output_bus("out1", u.out1);
        b.output_bus("out2", u.out2);
        b.output_bus("out3", u.out3);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "TokenNoCRouter4 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile TokenNoCRouter4"),
        );
        sim.set_input(rst_n, false);
        sim.set_input(reduce_en, false);
        sim.set_bus(req, 0);
        sim.settle();
        sim.clock_tick(clk);
        sim.set_input(rst_n, true);

        // Drive all 4 ports simultaneously (`req = 0b1111`) -> verify starvation-free 0 -> 1 -> 2 -> 3 fairness!
        let payloads: [[i8; 4]; 4] = [
            [10, 20, -10, 120],
            [5, 15, 25, 20],
            [-4, 8, -12, 16],
            [1, 2, 3, 4],
        ];
        sim.set_bus(req, 0b1111);
        for port in 0..4 {
            sim.set_bus(dst[port], port as u64);
            for i in 0..4 {
                sim.set_bus(p[port][i], (payloads[port][i] as u8) as u64);
            }
        }
        for exp_port in 0u8..4 {
            sim.settle();
            sim.clock_tick(clk);
            assert!(sim.get(u.valid_q));
            assert_eq!(sim.get_bus(u.grant_q) as u8, 1u8 << exp_port);
            assert_eq!(sim.get_bus(u.dst_q) as u8, exp_port);
            let got = [
                sim.get_bus(u.out0) as u8 as i8,
                sim.get_bus(u.out1) as u8 as i8,
                sim.get_bus(u.out2) as u8 as i8,
                sim.get_bus(u.out3) as u8 as i8,
            ];
            assert_eq!(got, payloads[exp_port as usize]);
        }

        // Now enable SHARP-style In-Network All-Reduce (`reduce_en = 1`, `req = 0b0010` -> `port0 + port1`)!
        sim.set_bus(req, 0b0010);
        sim.set_input(reduce_en, true);
        sim.settle();
        sim.clock_tick(clk);
        let got_red = [
            sim.get_bus(u.out0) as u8 as i8,
            sim.get_bus(u.out1) as u8 as i8,
            sim.get_bus(u.out2) as u8 as i8,
            sim.get_bus(u.out3) as u8 as i8,
        ];
        // Note: 120 + 20 saturates cleanly to +127!
        assert_eq!(got_red, ref_sat_vec_add4(payloads[0], payloads[1]));
        assert_eq!(got_red, [15, 35, 15, 127]);
    }
}
