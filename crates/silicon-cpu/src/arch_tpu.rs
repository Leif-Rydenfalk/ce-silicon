//! Real-Transistor 8-bit Weight-Stationary Systolic Array + 4-Tier 3D Cerebras-Style LLM Accelerator (`MiniTpu3D`).
//!
//! Architecture (100% static NMOS/PMOS CMOS transistors, zero external dependencies):
//! - **4 stacked 3D wafer tiers** (`tier 0..4`), each laid out on a `3x2` physical grid:
//!   - Column 0 (`t{z}_sram`): Local Activation SRAM / Systolic Skew-Deskew Buffer + Local PE Weight Decoder
//!   - Columns 1..2 (`t{z}_pe_{r}_{c}`): 2x2 Weight-Stationary INT8 Systolic MAC Array (16 PEs total across 4 tiers)
//! - **Intra-tier systolic dataflow**:
//!   - Stationary 8-bit weights held in local `RegWe<8>` flip-flops (loaded once via `load_w`, never move during inference).
//!   - Activations stream strictly one-way West -> East (`t{z}_sram -> pe[r][0] -> pe[r][1]`).
//!   - Partial sums accumulate strictly one-way North -> South (`pe[0][c] -> pe[1][c]`) via real CMOS
//!     `ArrayMultiplierLow<8>` + `RippleAdder<8>` (`psum_out = psum_in + act_in * weight` mod 256).
//! - **Inter-tier 3D SoIC-X vertical streaming**:
//!   - Tier `z`'s bottom output vector (`pe[1][0].psum_out`, `pe[1][1].psum_out`) already emerges with the exact
//!     1-cycle systolic wavefront skew required by Tier `z+1`, streaming vertically UP via SoIC-X Cu-Cu hybrid bonds
//!     into Tier `z+1`'s local activation SRAM buffer (`t{z+1}_sram`) and West PE inputs.
//!   - Forms a true 4-layer pipelined INT8 neural network / Tiny-LLM forward pass (`Y = X * W0 * W1 * W2 * W3 mod 256`)
//!     sustaining 1 full 4-layer matrix-vector output per clock cycle (16 MACs/cycle = 32 INT8 ops/cycle).

use silicon_core::prelude::*;
use silicon_std::prelude::*;

/// Number of vertical 3D stacked silicon tiers (LLM layers).
pub const TPU_NUM_TIERS: usize = 4;
/// Systolic array dimension per tier (`2x2` = 4 PEs per tier, 16 PEs total).
pub const TPU_ARRAY_DIM: usize = 2;
/// Total number of real CMOS INT8 MAC processing elements across the 3D stack.
pub const TPU_NUM_PES: usize = TPU_NUM_TIERS * TPU_ARRAY_DIM * TPU_ARRAY_DIM;
/// Exact clock-cycle latency from presenting `act_in` on Tier 0 to receiving aligned `logits` from Tier 3.
pub const TPU_PIPELINE_LATENCY: usize = 13;

/// Real 4T-per-bit static CMOS non-inverting buffer (`BUFX1` = dual inverter) for hold-time safety
/// between back-to-back flip-flop pipeline stages.
#[inline]
fn buf_bus<const W: usize>(b: &mut CircuitBuilder, bus: Bus<W>) -> Bus<W> {
    bus.map(|bit| {
        let n = inv(b, bit);
        inv(b, n)
    })
}

silicon_module! {
    /// Real Static CMOS 8-bit Weight-Stationary Systolic Processing Element (`SystolicPE`).
    ///
    /// Built entirely from NMOS/PMOS transistors:
    /// - `RegWe<8>`: stationary INT8 weight register (loaded when `load_w = 1`)
    /// - `ArrayMultiplierLow<8>`: 8x8 -> 8 combinational CMOS array multiplier (`act * weight`)
    /// - `RippleAdder<8>`: 8-bit 28T Mirror Full Adder (`psum_in + prod`)
    /// - `Reg<8>` (`act_out`): West -> East activation pipeline register (with hold buffer)
    /// - `Reg<8>` (`psum_out`): North -> South accumulated partial-sum pipeline register
    pub module SystolicPE (name = "systolic_pe") {
        inputs SystolicPeIn {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            w_in: Bus<8>,
            act_in: Bus<8>,
            psum_in: Bus<8>,
        }
        outputs SystolicPeOut {
            act_out: Bus<8>,
            psum_out: Bus<8>,
            weight_q: Bus<8>,
        }
        build(cir, inp) {
            let weight_q = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.load_w, inp.w_in).q;
            let prod = ArrayMultiplierLow::<8>::wire(cir, inp.act_in, weight_q).prod;
            let mac_sum = RippleAdder::<8>::wire(cir, inp.psum_in, prod, Signal::GND).sum;

            let act_d = buf_bus(cir, inp.act_in);
            let act_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, act_d).q;
            let psum_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, mac_sum).q;

            SystolicPeOut {
                act_out,
                psum_out,
                weight_q,
            }
        }
    }
}

/// Complete 4-Tier 3D Stacked Real-Transistor 8-bit Weight-Stationary Mini-TPU (`MiniTpu3D`).
pub struct MiniTpu3D {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub load_w: Signal,
    pub w_addr: Bus<4>,
    pub w_data: Bus<8>,
    pub act_in: [Bus<8>; 2],
    pub logits: [Bus<8>; 2],
    pub pe_psum: [[[Bus<8>; 2]; 2]; 4],
    pub pe_act: [[[Bus<8>; 2]; 2]; 4],
    pub pe_weight: [[[Bus<8>; 2]; 2]; 4],
    pub tier_sram_out: [[Bus<8>; 2]; 4],
}

impl MiniTpu3D {
    /// Construct the full 4-tier 3D transistor netlist (`4 SRAMs + 16 SystolicPEs`, ~35K CMOS transistors).
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("MiniTpu3D");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let load_w = b.input("load_w");
        let w_addr = b.input_bus::<4>("w_addr");
        let w_data = b.input_bus::<8>("w_data");
        let act_in = [b.input_bus::<8>("act_in_0"), b.input_bus::<8>("act_in_1")];

        let mut pe_psum = [[[Bus::<8>::constant(0); 2]; 2]; 4];
        let mut pe_act = [[[Bus::<8>::constant(0); 2]; 2]; 4];
        let mut pe_weight = [[[Bus::<8>::constant(0); 2]; 2]; 4];
        let mut tier_sram_out = [[Bus::<8>::constant(0); 2]; 4];

        let mut prev_tier_out = act_in;

        for tier in 0..TPU_NUM_TIERS {
            let sram_scope = format!("t{tier}_sram");

            // Local Activation SRAM Buffer + Local Weight Address Decoder on Tier `tier` (Grid Col 0).
            // Tier 0 performs hardware systolic wavefront skewing (row 0 = 1 cycle, row 1 = 2 cycles).
            // Tiers 1..3 receive Tier (z-1)'s already-skewed bottom outputs via SoIC-X vertical 3D bonds
            // and stage both channels symmetrically by 1 cycle.
            let (row_acts, pe_we) = b.with_scope(&sram_scope, |b| {
                let t0 = w_addr.bit::<2>();
                let t1 = w_addr.bit::<3>();
                let m0 = if (tier & 1) != 0 { t0 } else { inv(b, t0) };
                let m1 = if (tier & 2) != 0 { t1 } else { inv(b, t1) };
                let tier_hit = and2(b, m0, m1);
                let tier_load = and2(b, load_w, tier_hit);

                let local_dec = Decoder2::wire(b, w_addr.slice::<0, 2>()).one_hot;
                let we = [
                    [
                        and2(b, tier_load, local_dec.bit::<0>()),
                        and2(b, tier_load, local_dec.bit::<1>()),
                    ],
                    [
                        and2(b, tier_load, local_dec.bit::<2>()),
                        and2(b, tier_load, local_dec.bit::<3>()),
                    ],
                ];

                let (r0_act, r1_act) = if tier == 0 {
                    let r0 = Reg::<8>::wire(b, clk, rst_n, prev_tier_out[0]).q;
                    let r1_d1 = Reg::<8>::wire(b, clk, rst_n, prev_tier_out[1]).q;
                    let r1_buf = buf_bus(b, r1_d1);
                    let r1 = Reg::<8>::wire(b, clk, rst_n, r1_buf).q;
                    (r0, r1)
                } else {
                    let in0_buf = buf_bus(b, prev_tier_out[0]);
                    let in1_buf = buf_bus(b, prev_tier_out[1]);
                    let r0 = Reg::<8>::wire(b, clk, rst_n, in0_buf).q;
                    let r1 = Reg::<8>::wire(b, clk, rst_n, in1_buf).q;
                    (r0, r1)
                };

                ([r0_act, r1_act], we)
            });

            tier_sram_out[tier] = row_acts;

            // 2x2 Weight-Stationary Systolic Array on Tier `tier` (Grid Cols 1..2):
            //   - Row 0 receives `psum_in = 0` from North.
            //   - Row 1 receives `pe[0][c].psum_out` from North.
            //   - Col 0 receives `row_acts[r]` from West (`t{tier}_sram`).
            //   - Col 1 receives `pe[r][0].act_out` from West.
            let pe00 = b.with_scope(&format!("t{tier}_pe_0_0"), |b| {
                SystolicPE::wire(
                    b,
                    clk,
                    rst_n,
                    pe_we[0][0],
                    w_data,
                    row_acts[0],
                    Bus::<8>::constant(0),
                )
            });

            let pe01 = b.with_scope(&format!("t{tier}_pe_0_1"), |b| {
                SystolicPE::wire(
                    b,
                    clk,
                    rst_n,
                    pe_we[0][1],
                    w_data,
                    pe00.act_out,
                    Bus::<8>::constant(0),
                )
            });

            let pe10 = b.with_scope(&format!("t{tier}_pe_1_0"), |b| {
                SystolicPE::wire(
                    b,
                    clk,
                    rst_n,
                    pe_we[1][0],
                    w_data,
                    row_acts[1],
                    pe00.psum_out,
                )
            });

            let pe11 = b.with_scope(&format!("t{tier}_pe_1_1"), |b| {
                SystolicPE::wire(
                    b,
                    clk,
                    rst_n,
                    pe_we[1][1],
                    w_data,
                    pe10.act_out,
                    pe01.psum_out,
                )
            });

            pe_psum[tier] = [[pe00.psum_out, pe01.psum_out], [pe10.psum_out, pe11.psum_out]];
            pe_act[tier] = [[pe00.act_out, pe01.act_out], [pe10.act_out, pe11.act_out]];
            pe_weight[tier] = [
                [pe00.weight_q, pe01.weight_q],
                [pe10.weight_q, pe11.weight_q],
            ];

            // Vertical 3D SoIC-X stream: bottom row of Tier `tier` feeds Tier `tier + 1`!
            prev_tier_out = [pe10.psum_out, pe11.psum_out];
        }

        // Deskew Tier 3's column-0 output by 1 cycle inside `t3_sram` so `logits[0]` and `logits[1]`
        // emerge perfectly time-aligned for the same input token on every clock edge.
        let logit0_aligned = b.with_scope("t3_sram", |b| {
            let d = buf_bus(b, pe_psum[3][1][0]);
            Reg::<8>::wire(b, clk, rst_n, d).q
        });
        let logits = [logit0_aligned, pe_psum[3][1][1]];

        b.output_bus("logit_0", logits[0]);
        b.output_bus("logit_1", logits[1]);

        for tier in 0..TPU_NUM_TIERS {
            b.probe_bus(&format!("t{tier}_sram_r0"), tier_sram_out[tier][0]);
            b.probe_bus(&format!("t{tier}_sram_r1"), tier_sram_out[tier][1]);
            for r in 0..TPU_ARRAY_DIM {
                for c in 0..TPU_ARRAY_DIM {
                    b.probe_bus(&format!("t{tier}_pe_{r}_{c}_psum"), pe_psum[tier][r][c]);
                    b.probe_bus(&format!("t{tier}_pe_{r}_{c}_w"), pe_weight[tier][r][c]);
                }
            }
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            load_w,
            w_addr,
            w_data,
            act_in,
            logits,
            pe_psum,
            pe_act,
            pe_weight,
            tier_sram_out,
        }
    }

    /// Build the physical 4-tier 3D silicon topology (`3x2` grid per tier: Col 0 = local SRAM/buffer,
    /// Cols 1..2 = 2x2 Systolic PEs) with real extracted horizontal metal & vertical SoIC-X 3D links.
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(TPU_NUM_TIERS * 5);
        for tier in 0..TPU_NUM_TIERS {
            hints.push(PlacementHint {
                scope_match: format!("t{tier}_sram"),
                label: format!("T{tier} Act-SRAM"),
                role: BlockRole::Memory,
                tier_z: tier,
                grid_x: 0,
                grid_y: 0,
                grid_w: 1,
                grid_h: 2,
            });
            for r in 0..TPU_ARRAY_DIM {
                for c in 0..TPU_ARRAY_DIM {
                    hints.push(PlacementHint {
                        scope_match: format!("t{tier}_pe_{r}_{c}"),
                        label: format!("T{tier} PE[{r},{c}]"),
                        role: BlockRole::SystolicPE,
                        tier_z: tier,
                        grid_x: 1 + c,
                        grid_y: r,
                        grid_w: 1,
                        grid_h: 1,
                    });
                }
            }
        }

        Topology3D::build_from_grid(
            &self.circuit,
            foundry,
            TPU_NUM_TIERS,
            3,
            2,
            &hints,
            routing_scale,
        )
    }

    /// Asynchronously reset all flip-flops and load all 16 stationary INT8 weight registers
    /// (`weights[tier][row][col]`) across the 4 stacked 3D tiers.
    pub fn reset_and_load_weights(
        &self,
        sim: &mut FastSiliconSim,
        weights: &[[[u8; 2]; 2]; 4],
    ) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.load_w, false);
        sim.set_bus(self.w_addr, 0);
        sim.set_bus(self.w_data, 0);
        sim.set_bus(self.act_in[0], 0);
        sim.set_bus(self.act_in[1], 0);
        sim.settle();

        sim.set_input(self.rst_n, true);
        sim.settle();

        // Stream all 16 stationary weights into their respective PE `RegWe<8>` flip-flops.
        // Because `act_in` stays [0, 0], all activation & partial-sum pipelines remain cleanly 0.
        sim.set_input(self.load_w, true);
        for (tier, layer_w) in weights.iter().enumerate() {
            for (r, row_w) in layer_w.iter().enumerate() {
                for (c, &w_val) in row_w.iter().enumerate() {
                    let addr = (tier << 2) | (r << 1) | c;
                    sim.set_bus(self.w_addr, addr as u64);
                    sim.set_bus(self.w_data, w_val as u64);
                    sim.settle();
                    sim.clock_tick(self.clk);
                }
            }
        }

        sim.set_input(self.load_w, false);
        sim.set_bus(self.w_addr, 0);
        sim.set_bus(self.w_data, 0);
        sim.settle();
    }

    /// Clock 1 systolic inference cycle through all 4 vertical 3D tiers and return Tier 3's
    /// time-aligned output logits `[logit_0, logit_1]`.
    #[inline]
    pub fn step_inference(
        &self,
        sim: &mut FastSiliconSim,
        act_in: [u8; 2],
        instrumented: bool,
    ) -> [u8; 2] {
        sim.set_input(self.load_w, false);
        sim.set_bus(self.act_in[0], act_in[0] as u64);
        sim.set_bus(self.act_in[1], act_in[1] as u64);
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        [
            sim.get_bus(self.logits[0]) as u8,
            sim.get_bus(self.logits[1]) as u8,
        ]
    }

    /// Read all 16 live systolic PE partial-sum accumulator outputs (`[tier][row][col]`) for visualization.
    pub fn pe_outputs(&self, sim: &FastSiliconSim) -> [[[u8; 2]; 2]; 4] {
        std::array::from_fn(|t| {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| sim.get_bus(self.pe_psum[t][r][c]) as u8)
            })
        })
    }

    /// Read all 16 loaded stationary weight registers (`[tier][row][col]`).
    pub fn pe_weights(&self, sim: &FastSiliconSim) -> [[[u8; 2]; 2]; 4] {
        std::array::from_fn(|t| {
            std::array::from_fn(|r| {
                std::array::from_fn(|c| sim.get_bus(self.pe_weight[t][r][c]) as u8)
            })
        })
    }

    /// Verify exact bit-accurate 4-layer INT8 systolic matrix multiplication on real compiled
    /// NMOS/PMOS transistors against the software reference, plus Electrical Rule Check (ERC)
    /// and 3D physical timing analysis.
    ///
    /// Returns `Ok((total_transistors, fmax_mhz, peak_gops))` where
    /// `peak_gops = 16 PEs * 2 ops/MAC * fmax_mhz / 1000.0`.
    pub fn verify_gemm_exact(&self) -> Result<(usize, f64, f64), String> {
        let report = analyze_silicon(&self.circuit);
        if !report.erc_passed() {
            return Err(format!(
                "MiniTpu3D ERC failed: shorted={}, floating_gates={}, undriven_outputs={}",
                report.shorted_transistors,
                report.floating_gates.len(),
                report.undriven_outputs.len()
            ));
        }

        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let topo = self.topology3d(foundry, 2.0);
        let fmax_mhz = report.estimated_fmax_mhz(foundry.process_node, topo.critical_wire_delay_ps());
        let peak_gops = (TPU_NUM_PES as f64) * 2.0 * fmax_mhz / 1000.0;

        let compiled = CompiledSilicon::compile_with_blocks(
            &self.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )?;
        let mut sim = FastSiliconSim::from_compiled(compiled);

        // 4-layer INT8 weight matrices exercising odd/even, carries, and full 8-bit wrap-around.
        let weights: [[[u8; 2]; 2]; 4] = [
            [[3, 5], [7, 2]],
            [[4, 1], [6, 9]],
            [[11, 3], [2, 13]],
            [[5, 17], [19, 7]],
        ];

        self.reset_and_load_weights(&mut sim, &weights);

        let loaded = self.pe_weights(&sim);
        if loaded != weights {
            return Err(format!(
                "Weight load mismatch: expected {weights:?}, got {loaded:?}"
            ));
        }

        // Stream 8 diverse activation vectors back-to-back (1 vector/cycle) through all 4 3D tiers!
        let inputs: [[u8; 2]; 8] = [
            [1, 0],
            [0, 1],
            [2, 3],
            [11, 19],
            [25, 42],
            [100, 77],
            [255, 128],
            [173, 211],
        ];

        let sw_forward = |x: [u8; 2]| -> [u8; 2] {
            let mut v = x;
            for w in &weights {
                v = [
                    v[0].wrapping_mul(w[0][0])
                        .wrapping_add(v[1].wrapping_mul(w[1][0])),
                    v[0].wrapping_mul(w[0][1])
                        .wrapping_add(v[1].wrapping_mul(w[1][1])),
                ];
            }
            v
        };

        let total_cycles = inputs.len() + TPU_PIPELINE_LATENCY - 1;
        let mut observed = Vec::with_capacity(inputs.len());

        for cyc in 0..total_cycles {
            let act = if cyc < inputs.len() {
                inputs[cyc]
            } else {
                [0, 0]
            };
            let out = self.step_inference(&mut sim, act, cyc == 0);
            if cyc + 1 >= TPU_PIPELINE_LATENCY {
                observed.push(out);
            }
        }

        for (idx, (&inp_vec, &hw_out)) in inputs.iter().zip(observed.iter()).enumerate() {
            let expected = sw_forward(inp_vec);
            if hw_out != expected {
                return Err(format!(
                    "Systolic GEMM mismatch at token {idx} (in={inp_vec:?}): expected {expected:?}, got {hw_out:?}"
                ));
            }
        }

        Ok((report.total_transistors, fmax_mhz, peak_gops))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mini_tpu_3d_exact_gemm_and_topology() {
        let tpu = MiniTpu3D::build();
        let (transistors, fmax_mhz, peak_gops) = tpu
            .verify_gemm_exact()
            .expect("MiniTpu3D exact 4-layer INT8 GEMM verification failed");

        assert!(transistors > 30_000, "Expected >30K real CMOS transistors, got {transistors}");
        assert!(fmax_mhz > 100.0, "Unexpected fmax_mhz={fmax_mhz}");
        assert!(peak_gops > 1.0, "Unexpected peak_gops={peak_gops}");

        let topo = tpu.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        assert_eq!(topo.num_tiers, 4);
        assert_eq!(topo.blocks.len(), 20);
        assert!(
            topo.vertical_3d_wire_count >= 48,
            "Expected >=48 SoIC-X vertical 3D wires across 4 tiers, got {}",
            topo.vertical_3d_wire_count
        );
    }
}
