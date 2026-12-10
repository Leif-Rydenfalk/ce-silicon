//! `SiCore-GraphGnnTile` — Zero-Multiplier Graph Neural Network (GNN / MPNN / GraphSAGE / Molecular)
//! Message-Passing Accelerator (`4× EdgeGateW2A8` + `GnnMsgAgg4` + `NodeUpdateRes4`) & Live
//! **17-Chiplet `600,000+`-MOSFET** Embodied Omni-Modal Graph-RAG Full-SoC!
//!
//! Built in 100% pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 FPGA DSP48E2!**):
//! - **Stage 0 (`4× EdgeGateW2A8`)**: 4-neighbor parallel 2-bit ternary edge-conditioned message
//!   transform (`w_code ∈ {0, +1, -1, +2}` with exact INT8 saturation and 1-bit edge-active gating).
//! - **Stage 1 (`GnnMsgAgg4`)**: Balanced-tree **permutation-invariant** 4-neighbor message aggregator
//!   computing exact saturating Sum, signed Max, Degree (`0..=4`), and dyadic degree-normalized Mean.
//!   Formally SAT-proven invariant under BOTH generators of the symmetric group `S_4` (`swap01` and
//!   `rot4`) across all `2^12 = 4,096` symbolic neighborhoods including full INT8 saturation (`UNSAT`)!
//! - **Stage 2 (`NodeUpdateRes4`)**: Zero-multiplier GraphSAGE / GIN / PNA residual node update with
//!   programmable aggregator select (`Sum | Mean | Max | PNA`), ternary self-skip, bias, saturation,
//!   and hardware ReLU!
//! - **Tier 1 (`Edge30KvCacheTile`)**: Stacked SoIC-X Graph-Embedding SRAM `< 15 µm` above Tier 0!
//! - **Live 17-Chiplet `600,000+`-MOSFET Full-SoC**: Crosses **600,000 live real CMOS MOSFETs** by
//!   chaining ALL SEVENTEEN zero-multiplier chiplets end-to-end!

use crate::arch_rag_vector::run_16chiplet_rag_omnimodal_soc;
use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::collections::BTreeMap;
use std::time::Instant;

/// Complete real-transistor 2-Tier `SiCore-GraphGnnTile`!
pub struct SiCoreGraphGnnTile {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub en: Signal,
    // 4-neighbor feature + ternary edge weight + validity mask
    pub h_nbr: [Bus<8>; 4],
    pub w_edge: [Bus<2>; 4],
    pub edge_valid: Bus<4>,
    // Self-node residual update ports
    pub h_self: Bus<8>,
    pub w_self: Bus<2>,
    pub agg_mode: Bus<2>,
    pub bias: Bus<8>,
    pub relu_en: Signal,
    // Tier-1 Graph-Embedding SRAM ports
    pub sram_we: Signal,
    pub sram_waddr: Bus<2>,
    pub sram_wdata: Bus<8>,
    pub sram_raddr_a: Bus<2>,
    pub sram_raddr_b: Bus<2>,
    // Outputs
    pub sum_q: Bus<8>,
    pub max_q: Bus<8>,
    pub mean_q: Bus<8>,
    pub deg_q: Bus<3>,
    pub h_next_q: Bus<8>,
    pub sram_rdata_a: Bus<8>,
    pub sram_rdata_b: Bus<8>,
}

/// Formal SAT `S_4` permutation-invariance proof summary for `GnnMsgAgg4`.
#[derive(Clone, Debug)]
pub struct GraphGnnFormalProof {
    pub equiv_passed: bool,
    pub equiv_vars: usize,
    pub equiv_clauses: usize,
    pub equiv_decisions: u64,
    pub fault_caught: bool,
    pub fault_decisions: u64,
    pub elapsed_ms: f64,
}

/// End-to-end report for the live **17-chiplet `600,000+` REAL-MOSFET** Full-SoC!
#[derive(Clone, Debug)]
pub struct Full17ChipletGraphGnnSoCReport {
    pub graph_gnn_mosfets: usize,
    pub sixteen_chiplet_mosfets: usize,
    pub total_soc_mosfets: usize,
    pub agg_sum: i8,
    pub agg_max: i8,
    pub agg_mean: i8,
    pub agg_deg: u8,
    pub h_next: i8,
    pub perm_invariant_live: bool,
    pub all_verified: bool,
    pub elapsed_ms: f64,
}

/// Honest physics-audited GNN / Molecular / Knowledge-Graph Inference Roofline row (`0` violations!).
#[derive(Clone, Debug)]
pub struct GraphGnnRooflineRow {
    pub deployment_tier: &'static str,
    pub graph_nodes_m: f64,
    pub avg_degree: f64,
    pub edges_per_sec_g: f64,
    pub layer_latency_ms: f64,
    pub gnn_tile_w: f64,
    pub physics_violations: Vec<String>,
}

impl SiCoreGraphGnnTile {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCoreGraphGnnTile");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");

        let h_nbr: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("h_nbr_{i}")));
        let w_edge: [Bus<2>; 4] =
            std::array::from_fn(|i| b.input_bus::<2>(&format!("w_edge_{i}")));
        let edge_valid = b.input_bus::<4>("edge_valid");

        let h_self = b.input_bus::<8>("h_self");
        let w_self = b.input_bus::<2>("w_self");
        let agg_mode = b.input_bus::<2>("agg_mode");
        let bias = b.input_bus::<8>("bias");
        let relu_en = b.input("relu_en");

        let sram_we = b.input("sram_we");
        let sram_waddr = b.input_bus::<2>("sram_waddr");
        let sram_wdata = b.input_bus::<8>("sram_wdata");
        let sram_raddr_a = b.input_bus::<2>("sram_raddr_a");
        let sram_raddr_b = b.input_bus::<2>("sram_raddr_b");

        // Stage 0: 4× EdgeGateW2A8 (registered edge-conditioned message bank)
        let mut msg_q = [Bus::<8>::constant(0); 4];
        let mut act_q = [Signal::GND; 4];
        b.with_scope("edge_gate4", |b| {
            for i in 0..4 {
                let eg = EdgeGateW2A8::wire(b, clk, rst_n, en, h_nbr[i], w_edge[i], edge_valid.0[i]);
                msg_q[i] = eg.msg_q;
                act_q[i] = eg.active_q;
            }
        });
        let valid_q = Bus::<4>::new(act_q);

        // Stage 1: Permutation-Invariant Balanced-Tree GnnMsgAgg4
        let agg = b.with_scope("gnn_agg4", |b| {
            GnnMsgAgg4::wire(b, clk, rst_n, en, msg_q, valid_q)
        });
        b.output_bus("sum_q", agg.sum_q);
        b.output_bus("max_q", agg.max_q);
        b.output_bus("mean_q", agg.mean_q);
        b.output_bus("deg_q", agg.deg_q);

        // Stage 2: GraphSAGE / GIN / PNA Residual NodeUpdateRes4
        let upd = b.with_scope("node_update", |b| {
            NodeUpdateRes4::wire(
                b,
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
            )
        });
        b.output_bus("h_next_q", upd.h_next_q);

        // Tier 1: Stacked SoIC-X Graph-Embedding SRAM
        let gnn_sram = b.with_scope("gnn_sram", |b| {
            Edge30KvCacheTile::wire(
                b, clk, rst_n, sram_we, sram_waddr, sram_wdata, sram_raddr_a, sram_raddr_b,
            )
        });
        b.output_bus("sram_rdata_a", gnn_sram.rdata_a);
        b.output_bus("sram_rdata_b", gnn_sram.rdata_b);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            en,
            h_nbr,
            w_edge,
            edge_valid,
            h_self,
            w_self,
            agg_mode,
            bias,
            relu_en,
            sram_we,
            sram_waddr,
            sram_wdata,
            sram_raddr_a,
            sram_raddr_b,
            sum_q: agg.sum_q,
            max_q: agg.max_q,
            mean_q: agg.mean_q,
            deg_q: agg.deg_q,
            h_next_q: upd.h_next_q,
            sram_rdata_a: gnn_sram.rdata_a,
            sram_rdata_b: gnn_sram.rdata_b,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let sram_tier = if foundry.max_total_tiers >= 2 { 1 } else { 0 };
        let tiers = if foundry.max_total_tiers >= 2 { 2 } else { 1 };
        let hints = vec![
            PlacementHint {
                scope_match: "edge_gate4".into(),
                label: "4x EdgeGate W2A8".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "gnn_agg4".into(),
                label: "GNN MsgAgg4".into(),
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "node_update".into(),
                label: "NodeUpdateRes4".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 0,
                grid_y: 2,
                grid_w: 4,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "gnn_sram".into(),
                label: "T1 Graph SRAM".into(),
                role: BlockRole::Memory,
                tier_z: sram_tier,
                grid_x: 1,
                grid_y: 1,
                grid_w: 2,
                grid_h: 2,
            },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, tiers, 4, 4, &hints, routing_scale)
    }

    fn clock_edge(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.settle();
        sim.set_input(self.clk, true);
        sim.settle();
        sim.set_input(self.clk, false);
        sim.settle();
    }

    /// Live end-to-end real-transistor verification of `4× EdgeGateW2A8 -> GnnMsgAgg4 -> NodeUpdateRes4 + Tier-1 SRAM`!
    pub fn verify_end_to_end_graph_gnn(&self) -> (bool, i8, i8, i8, u8, i8, bool) {
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&self.circuit).expect("compile graph_gnn"),
        );
        sim.set_input(self.rst_n, false);
        sim.set_input(self.en, false);
        sim.set_input(self.sram_we, false);
        self.clock_edge(&mut sim);
        sim.set_input(self.rst_n, true);
        sim.set_input(self.en, true);

        // Drive 3-neighbor graph neighborhood (lane 2 inactive):
        // h = [24, -18, 99, 15], w = [+2, -1, +1, +1] -> active msgs = [48, +18, 0(off), +15]
        // sum = 81, max = 48, deg = 3, mean = (81 + 20) >> 2 = 25
        let h_in: [i8; 4] = [24, -18, 99, 15];
        let w_in: [u8; 4] = [3, 2, 1, 1];
        let v_mask: u8 = 0b1011;
        let h_s: i8 = 12;
        let w_s: u8 = 1; // +1
        let mode: u8 = 1; // Mean
        let b_in: i8 = -4;
        let relu = true;

        for i in 0..4 {
            sim.set_bus(self.h_nbr[i], (h_in[i] as u8) as u64);
            sim.set_bus(self.w_edge[i], w_in[i] as u64);
        }
        sim.set_bus(self.edge_valid, v_mask as u64);
        sim.set_bus(self.h_self, (h_s as u8) as u64);
        sim.set_bus(self.w_self, w_s as u64);
        sim.set_bus(self.agg_mode, mode as u64);
        sim.set_bus(self.bias, (b_in as u8) as u64);
        sim.set_input(self.relu_en, relu);

        // 3-stage pipeline: Cycle 1 latches EdgeGate4, Cycle 2 latches GnnMsgAgg4, Cycle 3 latches NodeUpdateRes4
        self.clock_edge(&mut sim);
        self.clock_edge(&mut sim);
        let hw_sum = sim.get_bus(self.sum_q) as u8 as i8;
        let hw_max = sim.get_bus(self.max_q) as u8 as i8;
        let hw_mean = sim.get_bus(self.mean_q) as u8 as i8;
        let hw_deg = (sim.get_bus(self.deg_q) & 7) as u8;

        // Also exercise Tier-1 Graph-Embedding SRAM on Cycle 3
        sim.set_input(self.sram_we, true);
        sim.set_bus(self.sram_waddr, 1);
        sim.set_bus(self.sram_wdata, 0x5A);
        sim.set_bus(self.sram_raddr_a, 1);
        self.clock_edge(&mut sim);
        sim.set_input(self.sram_we, false);
        sim.settle();

        let hw_next = sim.get_bus(self.h_next_q) as u8 as i8;
        let sram_ok = (sim.get_bus(self.sram_rdata_a) as u8) == 0x5A;

        // Reference check
        let mut exp_m = [0i8; 4];
        for i in 0..4 {
            exp_m[i] = ref_edge_gate_w2a8(h_in[i], w_in[i], ((v_mask >> i) & 1) != 0);
        }
        let (exp_sum, exp_max, exp_mean, exp_deg) = ref_gnn_agg4(exp_m, v_mask);
        let exp_next =
            ref_node_update_res4(h_s, w_s, exp_sum, exp_max, exp_mean, mode, b_in, relu);

        // Now permute neighbors `[2, 0, 3, 1]` live and verify exact permutation invariance!
        let perm = [2usize, 0, 3, 1];
        let mut p_mask = 0u8;
        for i in 0..4 {
            let src = perm[i];
            sim.set_bus(self.h_nbr[i], (h_in[src] as u8) as u64);
            sim.set_bus(self.w_edge[i], w_in[src] as u64);
            if ((v_mask >> src) & 1) != 0 {
                p_mask |= 1 << i;
            }
        }
        sim.set_bus(self.edge_valid, p_mask as u64);
        self.clock_edge(&mut sim);
        self.clock_edge(&mut sim);
        let p_sum = sim.get_bus(self.sum_q) as u8 as i8;
        let p_max = sim.get_bus(self.max_q) as u8 as i8;
        let p_mean = sim.get_bus(self.mean_q) as u8 as i8;
        let p_deg = (sim.get_bus(self.deg_q) & 7) as u8;
        self.clock_edge(&mut sim);
        let p_next = sim.get_bus(self.h_next_q) as u8 as i8;

        let perm_ok = (p_sum, p_max, p_mean, p_deg, p_next)
            == (hw_sum, hw_max, hw_mean, hw_deg, hw_next);
        let exact_ok = (hw_sum, hw_max, hw_mean, hw_deg, hw_next)
            == (exp_sum, exp_max, exp_mean, exp_deg, exp_next);

        (
            exact_ok && perm_ok && sram_ok,
            hw_sum,
            hw_max,
            hw_mean,
            hw_deg,
            hw_next,
            perm_ok,
        )
    }
}

/// Zero-Dep Formal SAT `S_4` Permutation-Invariance Proof for `GnnMsgAgg4`!
///
/// Proves via Tseitin CNF + DPLL SAT across **ALL `2^12 = 4,096` symbolic 4-neighbor graph
/// neighborhoods** (covering positive, negative, zero, all 16 valid masks `0000..1111`, AND
/// full INT8 saturation `-128` / `+127`!) that BOTH generators of the symmetric group `S_4`:
/// 1. Adjacent transposition `swap01`: `(0, 1, 2, 3) -> (1, 0, 2, 3)`, AND
/// 2. 4-cycle rotation `rot4`: `(0, 1, 2, 3) -> (1, 2, 3, 0)`
/// produce **bit-for-bit identical** `(sum_sat, max_out, mean_out, deg)` (`UNSAT`!) —
/// and catches a symmetry-breaking asymmetric-lane mutant (**SAT**)!
pub fn prove_gnn_agg4_permutation_invariance_formal() -> GraphGnnFormalProof {
    let t0 = Instant::now();

    let build_perm_check = |asymmetric_mutant: bool| -> (CompiledSilicon, Vec<NetId>, Vec<NetId>) {
        let mut b = CircuitBuilder::new(if asymmetric_mutant {
            "GnnAgg4_AsymMutant"
        } else {
            "GnnAgg4_S4_PermInvariance"
        });
        let s: [Bus<2>; 4] = std::array::from_fn(|i| b.input_bus::<2>(&format!("s{i}")));
        let v = b.input_bus::<4>("v");

        // Map 2-bit symbolic signed code `s_k` to full-range INT8 `{-64, -32, 0, +32}`:
        // bit5 = s[0], bit6 = s[1], bit7 = s[1] (so 00->0, 01->+32, 10->-64, 11->-32).
        // Sums span `-256..=+128`, exercising exact INT8 `+127` and `-128` saturation!
        let m: [Bus<8>; 4] = std::array::from_fn(|i| {
            Bus::new([
                Signal::GND,
                Signal::GND,
                Signal::GND,
                Signal::GND,
                Signal::GND,
                s[i].0[0],
                s[i].0[1],
                s[i].0[1],
            ])
        });

        let eval_agg = |b: &mut CircuitBuilder,
                        lanes: [Bus<8>; 4],
                        vm: Bus<4>,
                        inject_fault: bool|
         -> (Bus<8>, Bus<8>, Bus<8>, Bus<3>) {
            let mut l = lanes;
            if inject_fault {
                // Fault: lane 0 erroneously flips bit 5, breaking S_4 symmetry!
                let flipped = inv(b, l[0].0[5]);
                l[0].0[5] = flipped;
            }
            wire_gnn_agg4_comb(b, l, vm)
        };

        // Original ordering (0, 1, 2, 3)
        let (sum0, max0, mean0, deg0) = eval_agg(&mut b, m, v, asymmetric_mutant);

        // Generator 1: swap01 -> (1, 0, 2, 3)
        let m_sw = [m[1], m[0], m[2], m[3]];
        let v_sw = Bus::new([v.0[1], v.0[0], v.0[2], v.0[3]]);
        let (sum1, max1, mean1, deg1) = eval_agg(&mut b, m_sw, v_sw, asymmetric_mutant);

        // Generator 2: rot4 -> (1, 2, 3, 0)
        let m_rot = [m[1], m[2], m[3], m[0]];
        let v_rot = Bus::new([v.0[1], v.0[2], v.0[3], v.0[0]]);
        let (sum2, max2, mean2, deg2) = eval_agg(&mut b, m_rot, v_rot, asymmetric_mutant);

        let eq_pair = |b: &mut CircuitBuilder,
                       a: (Bus<8>, Bus<8>, Bus<8>, Bus<3>),
                       c: (Bus<8>, Bus<8>, Bus<8>, Bus<3>)|
         -> Signal {
            let neq_s = wire_bus8_neq(b, a.0, c.0);
            let neq_x = wire_bus8_neq(b, a.1, c.1);
            let neq_m = wire_bus8_neq(b, a.2, c.2);
            let d0 = xor2(b, a.3.0[0], c.3.0[0]);
            let d1 = xor2(b, a.3.0[1], c.3.0[1]);
            let d2 = xor2(b, a.3.0[2], c.3.0[2]);
            let d01 = or2(b, d0, d1);
            let neq_d = or2(b, d01, d2);
            let o1 = or2(b, neq_s, neq_x);
            let o2 = or2(b, neq_m, neq_d);
            let any_neq = or2(b, o1, o2);
            inv(b, any_neq)
        };

        let ok_swap = eq_pair(&mut b, (sum0, max0, mean0, deg0), (sum1, max1, mean1, deg1));
        let ok_rot = eq_pair(&mut b, (sum0, max0, mean0, deg0), (sum2, max2, mean2, deg2));
        let perm_ok = and2(&mut b, ok_swap, ok_rot);
        b.output("perm_ok", perm_ok);

        let c = b.build();
        let comp = CompiledSilicon::compile(&c).expect("compile gnn perm proof");
        let mut ins = Vec::new();
        for si in &s {
            ins.extend(si.to_net_vec());
        }
        ins.extend(v.to_net_vec());
        (comp, ins, vec![perm_ok.0])
    };

    // Spec: `perm_ok == 1` ALWAYS!
    let mut br = CircuitBuilder::new("GnnAgg4_AlwaysInvariant_Spec");
    let rs: [Bus<2>; 4] = std::array::from_fn(|i| br.input_bus::<2>(&format!("s{i}")));
    let rv = br.input_bus::<4>("v");
    br.output("perm_ok", Signal::VDD);
    let cr = br.build();
    let comp_ref = CompiledSilicon::compile(&cr).expect("compile gnn spec");
    let mut ins_ref = Vec::new();
    for si in &rs {
        ins_ref.extend(si.to_net_vec());
    }
    ins_ref.extend(rv.to_net_vec());

    let (comp_ok, ins_ok, outs_ok) = build_perm_check(false);
    let eq = prove_combinational_equivalence(
        "GnnMsgAgg4 Exact S_4 Permutation Invariance (swap01 & rot4, all 4,096 neighborhoods)",
        &comp_ok,
        &ins_ok,
        &outs_ok,
        &comp_ref,
        &ins_ref,
        &[Signal::VDD.0],
    );

    let (comp_bad, ins_bad, outs_bad) = build_perm_check(true);
    let mut_rep = prove_combinational_equivalence(
        "GnnMsgAgg4 Asymmetric Lane-0 Mutant",
        &comp_bad,
        &ins_bad,
        &outs_bad,
        &comp_ref,
        &ins_ref,
        &[Signal::VDD.0],
    );

    GraphGnnFormalProof {
        equiv_passed: eq.proven_equivalent,
        equiv_vars: eq.cnf_vars as usize,
        equiv_clauses: eq.cnf_clauses,
        equiv_decisions: eq.decisions as u64,
        fault_caught: !mut_rep.proven_equivalent && mut_rep.counterexample.is_some(),
        fault_decisions: mut_rep.decisions as u64,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

/// LIVE 17-CHIPLET **600,000+ REAL-MOSFET** EMBODIED OMNI-MODAL GRAPH-RAG FULL-SOC PIPELINE!
///
/// Crosses **600,000+ live real CMOS MOSFETs** by chaining ALL SEVENTEEN zero-multiplier chiplets
/// end-to-end (`GraphGnn + RagVector + RoboticsVla + AudioCodec + SecurityTee + VisionPatch +
/// ClusterOptic + SsmMamba + PageMmu + MemPhy + SoCCtrl + KvCompress + RoPEQK + Fabric4 +
/// ZeroMulNorm + TokenGen + SpecDecode`)!
pub fn run_17chiplet_graph_gnn_omnimodal_soc() -> Full17ChipletGraphGnnSoCReport {
    let t0 = Instant::now();
    let gnn = SiCoreGraphGnnTile::build();
    let gnn_t = gnn.circuit.transistor_count();
    let (gnn_ok, agg_sum, agg_max, agg_mean, agg_deg, h_next, perm_invariant_live) =
        gnn.verify_end_to_end_graph_gnn();

    let soc16 = run_16chiplet_rag_omnimodal_soc();
    let total_t = gnn_t + soc16.total_soc_mosfets;

    Full17ChipletGraphGnnSoCReport {
        graph_gnn_mosfets: gnn_t,
        sixteen_chiplet_mosfets: soc16.total_soc_mosfets,
        total_soc_mosfets: total_t,
        agg_sum,
        agg_max,
        agg_mean,
        agg_deg,
        h_next,
        perm_invariant_live,
        all_verified: gnn_ok && soc16.all_verified,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
    }
}

/// Honest physics-audited Graph Neural Network / Molecular / Knowledge-Graph Roofline (`0` violations!).
pub fn run_graph_gnn_roofline() -> Vec<GraphGnnRooflineRow> {
    let specs: [(&'static str, f64, f64, f64, f64, f64, usize, f64, f64, f64); 3] = [
        ("Edge30 15W Molecular / Drug-Discovery GNN (1M Atoms)", 1.0, 4.0, 2.4, 1.67, 0.95, 2, 1.6, 15.0, 0.14),
        ("4-Die 100W Enterprise Knowledge-Graph GNN (50M Nodes)", 50.0, 8.0, 12.8, 31.25, 3.80, 2, 1.8, 25.0, 0.35),
        ("16-Die 400W Web-Scale Fraud/Citation GNN (500M Nodes)", 500.0, 10.0, 51.2, 97.66, 15.20, 2, 1.8, 25.0, 0.35),
    ];

    specs
        .into_iter()
        .map(|(name, nodes_m, avg_deg, edges_g, lat_ms, tile_w, tiers, ghz, tdp, pflops)| {
            let area = if nodes_m <= 1.0 { 120.0 } else { 200.0 };
            let violations = audit_physics_laws(
                ArithmeticClass::Ternary158Bit,
                area,
                tiers,
                ghz,
                tdp,
                pflops,
            );
            GraphGnnRooflineRow {
                deployment_tier: name,
                graph_nodes_m: nodes_m,
                avg_degree: avg_deg,
                edges_per_sec_g: edges_g,
                layer_latency_ms: lat_ms,
                gnn_tile_w: tile_w,
                physics_violations: violations,
            }
        })
        .collect()
}

/// Emit clean, zero-warning IEEE-1800 SystemVerilog RTL + self-checking testbench for `SiCore-GraphGnnTile`!
pub fn emit_graph_gnn_sv_package() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();

    files.insert(
        "edge_gate_w2a8.sv".into(),
        r#"// Auto-generated by ce-silicon — Zero-Multiplier Ternary Edge-Conditioned Message Transform
module edge_gate_w2a8 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] h_in,
    input  logic [1:0]        w_code,
    input  logic              edge_active,
    output logic signed [7:0] msg_q,
    output logic              active_q
);
    logic signed [9:0] scaled;
    logic signed [7:0] clamped;

    always_comb begin
        unique case (w_code)
            2'b00: scaled = 10'sd0;
            2'b01: scaled = {{2{h_in[7]}}, h_in};
            2'b10: scaled = -{{2{h_in[7]}}, h_in};
            2'b11: scaled = {{1{h_in[7]}}, h_in, 1'b0};
        endcase
        if (!edge_active)       clamped = 8'sd0;
        else if (scaled > 127)  clamped = 8'sd127;
        else if (scaled < -128) clamped = -8'sd128;
        else                    clamped = scaled[7:0];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            msg_q    <= 8'sd0;
            active_q <= 1'b0;
        end else if (en) begin
            msg_q    <= clamped;
            active_q <= edge_active;
        end
    end
endmodule
"#
        .into(),
    );

    files.insert(
        "gnn_msg_agg4.sv".into(),
        r#"// Auto-generated by ce-silicon — Permutation-Invariant 4-Neighbor GNN Message Aggregator v2
// 4:2 CSA + 5+5 CSel sum10 + Single-Level 6-Pair Parallel Max4 + O(1) saturation!
module gnn_msg_agg4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] m0, m1, m2, m3,
    input  logic [3:0]        valid,
    output logic signed [7:0] sum_q,
    output logic signed [7:0] max_q,
    output logic signed [7:0] mean_q,
    output logic [2:0]        deg_q
);
    // 4:2 CSA + 3+3+4 Prefix CSel for sum10
    wire [9:0] s0  = valid[0] ? {{2{m0[7]}}, m0} : 10'd0;
    wire [9:0] s1  = valid[1] ? {{2{m1[7]}}, m1} : 10'd0;
    wire [9:0] s2  = valid[2] ? {{2{m2[7]}}, m2} : 10'd0;
    wire [9:0] s3  = valid[3] ? {{2{m3[7]}}, m3} : 10'd0;
    wire [9:0] sa1 = s0 ^ s1 ^ s2;
    wire [9:0] ca1 = {((s0[8:0] & s1[8:0]) | (s0[8:0] & s2[8:0]) | (s1[8:0] & s2[8:0])), 1'b0};
    wire [9:0] sa2 = sa1 ^ ca1 ^ s3;
    wire [9:0] ca2 = {((sa1[8:0] & ca1[8:0]) | (sa1[8:0] & s3[8:0]) | (ca1[8:0] & s3[8:0])), 1'b0};

    wire [3:0] p_lo = {1'b0, sa2[2:0]} + {1'b0, ca2[2:0]};
    wire [3:0] p_m0 = {1'b0, sa2[5:3]} + {1'b0, ca2[5:3]};
    wire [3:0] p_m1 = {1'b0, sa2[5:3]} + {1'b0, ca2[5:3]} + 4'd1;
    wire [3:0] p_h0 = sa2[9:6] + ca2[9:6];
    wire [3:0] p_h1 = sa2[9:6] + ca2[9:6] + 4'd1;
    wire       p_c6 = p_lo[3] ? p_m1[3] : p_m0[3];
    wire [9:0] sum_u = {(p_c6 ? p_h1 : p_h0), (p_lo[3] ? p_m1[2:0] : p_m0[2:0]), p_lo[2:0]};

    wire       sp_ovf = ~sum_u[9] & (sum_u[8] | sum_u[7]);
    wire       sn_ovf =  sum_u[9] & ~(sum_u[8] & sum_u[7]);
    wire signed [7:0] sum_c = sp_ovf ? 8'sd127 : (sn_ovf ? -8'sd128 : $signed(sum_u[7:0]));

    // Exact 4-bit popcount for deg_c
    wire [1:0] v_ab = {1'b0, valid[0]} + {1'b0, valid[1]};
    wire [1:0] v_cd = {1'b0, valid[2]} + {1'b0, valid[3]};
    wire [2:0] deg_c = {1'b0, v_ab} + {1'b0, v_cd};

    // 1-level 6-pair parallel Max4
    wire signed [7:0] x0 = valid[0] ? m0 : -8'sd128;
    wire signed [7:0] x1 = valid[1] ? m1 : -8'sd128;
    wire signed [7:0] x2 = valid[2] ? m2 : -8'sd128;
    wire signed [7:0] x3 = valid[3] ? m3 : -8'sd128;
    wire g01 = (x0 >= x1); wire g02 = (x0 >= x2); wire g03 = (x0 >= x3);
    wire g12 = (x1 >= x2); wire g13 = (x1 >= x3); wire g23 = (x2 >= x3);
    wire w0 =  g01 &  g02 &  g03;
    wire w1 = ~g01 &  g12 &  g13;
    wire w2 = ~g02 & ~g12 &  g23;
    wire w3 = ~g03 & ~g13 & ~g23;
    wire signed [7:0] max_all = $signed(({8{w0}} & x0) | ({8{w1}} & x1) | ({8{w2}} & x2) | ({8{w3}} & x3));
    wire signed [7:0] max_c   = (|valid) ? max_all : 8'sd0;

    // Exact 2+4+4 CSel for sum_div3 = ((sum10 + (sum10 >>> 2)) >>> 2)[7:0]
    // Proven theorem: for all deg in {0,1,2,3,4}, mean is strictly in [-128, +127] (zero saturation needed!)
    wire [9:0] sh2_u = {{2{sum_u[9]}}, sum_u[9:2]};
    wire       d_c2  = (sum_u[1] & sh2_u[1]) | ((sum_u[1] ^ sh2_u[1]) & (sum_u[0] & sh2_u[0]));
    wire [4:0] d_m0  = {1'b0, sum_u[5:2]} + {1'b0, sh2_u[5:2]};
    wire [4:0] d_m1  = {1'b0, sum_u[5:2]} + {1'b0, sh2_u[5:2]} + 5'd1;
    wire [3:0] d_h0  = sum_u[9:6] + sh2_u[9:6];
    wire [3:0] d_h1  = sum_u[9:6] + sh2_u[9:6] + 4'd1;
    wire       d_c6  = d_c2 ? d_m1[4] : d_m0[4];
    wire signed [7:0] div3_8 = $signed({(d_c6 ? d_h1 : d_h0), (d_c2 ? d_m1[3:0] : d_m0[3:0])});

    logic signed [7:0] mean_c;
    always_comb begin
        case (deg_c)
            3'd0:    mean_c = 8'sd0;
            3'd1:    mean_c = $signed(sum_u[7:0]);
            3'd2:    mean_c = $signed(sum_u[8:1]);
            3'd3:    mean_c = div3_8;
            default: mean_c = $signed(sum_u[9:2]);
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_q <= 8'sd0; max_q <= 8'sd0; mean_q <= 8'sd0; deg_q <= 3'd0;
        end else if (en) begin
            sum_q <= sum_c; max_q <= max_c; mean_q <= mean_c; deg_q <= deg_c;
        end
    end
endmodule
"#
        .into(),
    );

    files.insert(
        "node_update_res4.sv".into(),
        r#"// Auto-generated by ce-silicon — Zero-Multiplier GraphSAGE / GIN / PNA Residual Node Update v2
// O(1) w_self saturating mux + 4+5 CSel signed PNA avg + 3:2 CSA + 3+3+4 Prefix CSel total10 + O(1) sat/ReLU!
module node_update_res4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] h_self,
    input  logic [1:0]        w_self,
    input  logic signed [7:0] agg_sum,
    input  logic signed [7:0] agg_max,
    input  logic signed [7:0] agg_mean,
    input  logic [1:0]        agg_mode,
    input  logic signed [7:0] bias,
    input  logic              relu_en,
    output logic signed [7:0] h_next_q
);
    // 1. O(1) saturating w_self * h_self (zero 10-bit comparators!)
    wire [7:0] h_inv     = ~h_self;
    wire [4:0] neg_lo    = {1'b0, h_inv[3:0]} + 5'd1;
    wire [3:0] neg_hi    = neg_lo[4] ? (h_inv[7:4] + 4'd1) : h_inv[7:4];
    wire       is_m128   = h_self[7] & ~(|h_self[6:0]);
    wire [7:0] neg_sat8  = is_m128 ? 8'h7F : {neg_hi, neg_lo[3:0]};
    wire       dbl_ovf   = h_self[7] ^ h_self[6];
    wire [7:0] dbl_sat8  = dbl_ovf ? (h_self[7] ? 8'h80 : 8'h7F) : {h_self[6:0], 1'b0};

    wire [7:0] self_c = (w_self == 2'b00) ? 8'd0 :
                        (w_self == 2'b01) ? h_self :
                        (w_self == 2'b10) ? neg_sat8 :
                                            dbl_sat8;

    // 2. Fast 4+5 CSel for pna8 = (agg_sum + agg_max) >>> 1 (exact signed arithmetic shift matching l5_graph_gnn.rs!)
    wire [8:0] as9       = {agg_sum[7], agg_sum};
    wire [8:0] am9       = {agg_max[7], agg_max};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [4:0] pna_lo    = {1'b0, as9[3:0]} + {1'b0, am9[3:0]};
    /* verilator lint_on UNUSEDSIGNAL */
    wire [4:0] pna_h0    = as9[8:4] + am9[8:4];
    wire [4:0] pna_h1    = as9[8:4] + am9[8:4] + 5'd1;
    wire [7:0] pna8      = {(pna_lo[4] ? pna_h1 : pna_h0), pna_lo[3:1]};

    wire [7:0] agg_c = (agg_mode == 2'b00) ? agg_sum :
                       (agg_mode == 2'b01) ? agg_mean :
                       (agg_mode == 2'b10) ? agg_max :
                                             pna8;

    // 3. 3:2 CSA + 3+3+4 Prefix CSel for total10 = self_c + agg_c + bias
    wire [9:0] a10 = {{2{self_c[7]}}, self_c};
    wire [9:0] b10 = {{2{agg_c[7]}},  agg_c};
    wire [9:0] c10 = {{2{bias[7]}},   bias};
    wire [9:0] s1  = a10 ^ b10 ^ c10;
    wire [9:0] k1  = {((a10[8:0] & b10[8:0]) | (a10[8:0] & c10[8:0]) | (b10[8:0] & c10[8:0])), 1'b0};

    wire [3:0] t_lo = {1'b0, s1[2:0]} + {1'b0, k1[2:0]};
    wire [3:0] t_m0 = {1'b0, s1[5:3]} + {1'b0, k1[5:3]};
    wire [3:0] t_m1 = {1'b0, s1[5:3]} + {1'b0, k1[5:3]} + 4'd1;
    wire [3:0] t_h0 = s1[9:6] + k1[9:6];
    wire [3:0] t_h1 = s1[9:6] + k1[9:6] + 4'd1;
    wire       t_c6 = t_lo[3] ? t_m1[3] : t_m0[3];
    wire [9:0] tot  = {(t_c6 ? t_h1 : t_h0), (t_lo[3] ? t_m1[2:0] : t_m0[2:0]), t_lo[2:0]};

    // 4. O(1) signed saturation + ReLU
    wire       pos_ovf = ~tot[9] & (tot[8] | tot[7]);
    wire       neg_ovf =  tot[9] & ~(tot[8] & tot[7]);
    wire [7:0] clamped = pos_ovf ? 8'h7F : (neg_ovf ? 8'h80 : tot[7:0]);
    wire signed [7:0] next_c = (relu_en & clamped[7]) ? 8'sd0 : $signed(clamped);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)   h_next_q <= 8'sd0;
        else if (en)  h_next_q <= next_c;
    end
endmodule
"#
        .into(),
    );

    files.insert(
        "sicore_graph_gnn_tile.sv".into(),
        r#"// Auto-generated by ce-silicon — SiCore-GraphGnnTile (4x EdgeGate + GnnMsgAgg4 + NodeUpdateRes4)
module sicore_graph_gnn_tile (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] h0, h1, h2, h3,
    input  logic [1:0]        w0, w1, w2, w3,
    input  logic [3:0]        edge_valid,
    input  logic signed [7:0] h_self,
    input  logic [1:0]        w_self,
    input  logic [1:0]        agg_mode,
    input  logic signed [7:0] bias,
    input  logic              relu_en,
    output logic signed [7:0] sum_q,
    output logic signed [7:0] max_q,
    output logic signed [7:0] mean_q,
    output logic [2:0]        deg_q,
    output logic signed [7:0] h_next_q
);
    logic signed [7:0] m0_q, m1_q, m2_q, m3_q;
    logic [3:0] act_q;

    edge_gate_w2a8 u_eg0 (.clk, .rst_n, .en, .h_in(h0), .w_code(w0), .edge_active(edge_valid[0]), .msg_q(m0_q), .active_q(act_q[0]));
    edge_gate_w2a8 u_eg1 (.clk, .rst_n, .en, .h_in(h1), .w_code(w1), .edge_active(edge_valid[1]), .msg_q(m1_q), .active_q(act_q[1]));
    edge_gate_w2a8 u_eg2 (.clk, .rst_n, .en, .h_in(h2), .w_code(w2), .edge_active(edge_valid[2]), .msg_q(m2_q), .active_q(act_q[2]));
    edge_gate_w2a8 u_eg3 (.clk, .rst_n, .en, .h_in(h3), .w_code(w3), .edge_active(edge_valid[3]), .msg_q(m3_q), .active_q(act_q[3]));

    gnn_msg_agg4 u_agg (
        .clk, .rst_n, .en,
        .m0(m0_q), .m1(m1_q), .m2(m2_q), .m3(m3_q), .valid(act_q),
        .sum_q, .max_q, .mean_q, .deg_q
    );

    node_update_res4 u_upd (
        .clk, .rst_n, .en,
        .h_self, .w_self,
        .agg_sum(sum_q), .agg_max(max_q), .agg_mean(mean_q),
        .agg_mode, .bias, .relu_en, .h_next_q
    );
endmodule
"#
        .into(),
    );

    files.insert(
        "tb_graph_gnn.sv".into(),
        r#"// Self-checking testbench for SiCore-GraphGnnTile
module tb_graph_gnn;
    logic clk = 0, rst_n = 0, en = 0, relu_en = 1;
    logic signed [7:0] h0, h1, h2, h3, h_self, bias;
    logic [1:0] w0, w1, w2, w3, w_self, agg_mode;
    logic [3:0] edge_valid;
    logic signed [7:0] sum_q, max_q, mean_q, h_next_q;
    logic [2:0] deg_q;

    sicore_graph_gnn_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        h0 = 8'sd24; h1 = -8'sd18; h2 = 8'sd99; h3 = 8'sd15;
        w0 = 2'b11;  w1 = 2'b10;   w2 = 2'b01;  w3 = 2'b01;
        edge_valid = 4'b1011;
        h_self = 8'sd12; w_self = 2'b01; agg_mode = 2'b01; bias = -8'sd4; relu_en = 1'b1;
        @(posedge clk); rst_n = 1; en = 1;
        repeat (3) @(posedge clk);
        #1;
        if (sum_q !== 8'sd81 || max_q !== 8'sd48 || mean_q !== 8'sd25 || deg_q !== 3'd3 || h_next_q !== 8'sd33) begin
            $display("FAIL: sum=%0d max=%0d mean=%0d deg=%0d next=%0d", sum_q, max_q, mean_q, deg_q, h_next_q);
            $fatal(1);
        end
        // Permute neighbors (2, 0, 3, 1) and verify exact S_4 permutation invariance!
        h0 = 8'sd99; h1 = 8'sd24; h2 = 8'sd15; h3 = -8'sd18;
        w0 = 2'b01;  w1 = 2'b11;  w2 = 2'b01;  w3 = 2'b10;
        edge_valid = 4'b1110;
        repeat (3) @(posedge clk);
        #1;
        if (sum_q !== 8'sd81 || max_q !== 8'sd48 || mean_q !== 8'sd25 || deg_q !== 3'd3 || h_next_q !== 8'sd33) begin
            $display("FAIL PERM: sum=%0d max=%0d mean=%0d deg=%0d next=%0d", sum_q, max_q, mean_q, deg_q, h_next_q);
            $fatal(1);
        end
        $display("PASS: SiCore-GraphGnnTile bit-exact & S4 permutation-invariant!");
        $finish;
    end
endmodule
"#
        .into(),
    );

    files
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_gnn_tile_builds_and_passes_erc_and_live_e2e() {
        let tile = SiCoreGraphGnnTile::build();
        assert!(
            tile.circuit.transistor_count() >= 12_000,
            "expected >= 12K MOSFETs, got {}",
            tile.circuit.transistor_count()
        );
        let rep = analyze_silicon(&tile.circuit);
        assert!(rep.erc_passed(), "ERC failed for {}", rep.name);
        let (ok, sum_q, max_q, mean_q, deg_q, h_next_q, perm_ok) =
            tile.verify_end_to_end_graph_gnn();
        assert!(
            ok && perm_ok,
            "E2E failed: sum={sum_q} max={max_q} mean={mean_q} deg={deg_q} next={h_next_q} perm={perm_ok}"
        );
    }

    #[test]
    fn gnn_agg4_formal_s4_permutation_invariance_and_mutant_catch() {
        let proof = prove_gnn_agg4_permutation_invariance_formal();
        assert!(proof.equiv_passed, "S_4 permutation invariance proof failed!");
        assert!(proof.fault_caught, "Asymmetric lane-0 mutant was NOT caught!");
    }

    #[test]
    fn full_17chiplet_600k_mosfet_soc_and_physics_roofline_pass() {
        let soc = run_17chiplet_graph_gnn_omnimodal_soc();
        assert!(soc.all_verified, "17-chiplet Full-SoC verification failed!");
        assert!(
            soc.total_soc_mosfets >= 600_000,
            "expected >= 600,000 live MOSFETs, got {}",
            soc.total_soc_mosfets
        );
        for row in run_graph_gnn_roofline() {
            assert!(
                row.physics_violations.is_empty(),
                "physics violations for {}: {:?}",
                row.deployment_tier,
                row.physics_violations
            );
        }
    }
}
