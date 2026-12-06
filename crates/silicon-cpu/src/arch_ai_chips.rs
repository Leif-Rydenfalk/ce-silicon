//! Workload-Driven Co-Designed LLM Silicon Architectures (`SiCore-AI32` & 3 Competing Candidates)!
//!
//! Built 100% from real static NMOS/PMOS CMOS transistors (zero external dependencies) to directly
//! answer: *"What exact silicon architecture does our `ce-llm` (`W4A8 + YOCO + DeepSeek MLA + Muon`)
//! workload demand?"*
//!
//! Competing Real-Transistor Architectures:
//! 1. `AiChipScalar32`  — Pure 32-bit Kogge-Stone `RV32I` scalar CPU baseline (no tensor unit)
//! 2. `SiCoreAi32`      — **Co-Designed Winner**: Compact `RV32I` control + `4x4 W4A8` Weight-Stationary
//!                        Systolic MXU (32 ops/cyc) + 4x Hardware Saturating `ReluQuantUnit` +
//!                        2-Tier TSMC SoIC-X 3D Stacked Local Weight/MLA-KV SRAM (cool SRAM over compute!)
//! 3. `AiChipInt8Tpu`   — Same 2-tier chip with full `4x4 INT8xINT8` PEs (measures exact silicon area,
//!                        Fmax & energy penalty of 8-bit weights vs 4-bit `W4A8`!)
//! 4. `AiChipWave3D`    — 3-Tier 1-Way Unidirectional `SRAM(T0) -> W4A8-MXU(T1) -> ReluQuant+SRAM(T2)`

use silicon_core::prelude::*;
use silicon_std::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

struct WallTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: Instant,
}

impl WallTimer {
    fn now() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: Instant::now(),
        }
    }
    fn elapsed_ms(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_secs_f64() * 1e3
        }
        #[cfg(target_arch = "wasm32")]
        {
            0.0
        }
    }
}

/// Drive a pre-allocated internal feedback `Bus<W>` via a real 4T-per-bit static CMOS buffer.
#[inline]
fn drive_bus<const W: usize>(b: &mut CircuitBuilder, dst: Bus<W>, src: Bus<W>) {
    for i in 0..W {
        let n = inv(b, src.0[i]);
        b.pmos(n, Signal::VDD, dst.0[i]);
        b.nmos(n, Signal::GND, dst.0[i]);
    }
}

/// Exact software reference for `ReluQuantUnit` (`acc16 -> ReLU? -> arithmetic >> 3 -> clamp [-128, 127]`).
#[inline]
pub fn ref_relu_quant(acc16: i16, do_relu: bool) -> i8 {
    if do_relu && acc16 < 0 {
        return 0;
    }
    let shifted = acc16 >> 3;
    shifted.clamp(-128, 127) as i8
}

/// Candidate 1: Minimal 32-bit Kogge-Stone `RV32I` Scalar CPU Baseline (No Systolic MXU).
pub struct AiChipScalar32 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub alu_op: Bus<3>,
    pub rd_sel: Bus<2>,
    pub rs1_sel: Bus<2>,
    pub rs2_sel: Bus<2>,
    pub rf_we: Signal,
    pub imm32: Bus<32>,
    pub use_imm: Signal,
    pub alu_out: Bus<32>,
    pub cache_hit: Signal,
    pub mcycle: Bus<16>,
}

impl AiChipScalar32 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("AiChipScalar32");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let alu_op = b.input_bus::<3>("alu_op");
        let rd_sel = b.input_bus::<2>("rd_sel");
        let rs1_sel = b.input_bus::<2>("rs1_sel");
        let rs2_sel = b.input_bus::<2>("rs2_sel");
        let rf_we = b.input("rf_we");
        let imm32 = b.input_bus::<32>("imm32");
        let use_imm = b.input("use_imm");
        let l1_we = b.input("l1_we");
        let l1_addr = b.input_bus::<6>("l1_addr");

        // Use a registered feedback path for RF write-back so there is zero combinational loop
        let wb_reg_d = b.bus::<32>("wb_d");
        let wb_reg_q = b.with_scope("rv32_ctrl", |b| {
            Reg::<32>::wire(b, clk, rst_n, wb_reg_d).q
        });

        let rf = b.with_scope("rv32_rf", |b| {
            scalable_regfile4::<32>(b, clk, rst_n, rf_we, rd_sel, wb_reg_q, rs1_sel, rs2_sel)
        });
        let op_b = b.with_scope("rv32_alu", |b| mux2_bus(b, use_imm, rf.rdata_b, imm32));
        let alu = b.with_scope("rv32_alu", |b| scalable_alu::<32>(b, rf.rdata_a, op_b, alu_op));
        b.with_scope("rv32_ctrl", |b| drive_bus(b, wb_reg_d, alu.result));

        let l1 = b.with_scope("rv32_l1", |b| {
            scalable_cache_l1::<32>(b, clk, rst_n, l1_we, l1_addr, alu.result)
        });
        let csr = b.with_scope("rv32_ctrl", |b| {
            CsrTelemetryUnit::wire(b, clk, rst_n, rf_we, Signal::GND, Bus::<4>::constant(0))
        });

        b.output_bus("alu_out", alu.result);
        b.output("cache_hit", l1.hit);
        b.output_bus("mcycle", csr.mcycle);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            alu_op,
            rd_sel,
            rs1_sel,
            rs2_sel,
            rf_we,
            imm32,
            use_imm,
            alu_out: alu.result,
            cache_hit: l1.hit,
            mcycle: csr.mcycle,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = [
            PlacementHint { scope_match: "rv32_ctrl".into(), label: "RV32I Ctrl+CSR".into(), role: BlockRole::Control, tier_z: 0, grid_x: 0, grid_y: 0, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "rv32_rf".into(),   label: "RV32I RegFile".into(),  role: BlockRole::Memory,  tier_z: 0, grid_x: 1, grid_y: 0, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "rv32_alu".into(),  label: "RV32I KS-ALU".into(),   role: BlockRole::Compute, tier_z: 0, grid_x: 0, grid_y: 1, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "rv32_l1".into(),   label: "L1 Cache 32b".into(),   role: BlockRole::Memory,  tier_z: 0, grid_x: 1, grid_y: 1, grid_w: 1, grid_h: 1 },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 2, 2, &hints, routing_scale)
    }
}

/// Candidate 2 (**Co-Designed Winner**): `SiCore-AI32`
/// - **Tier 0 (Compute)**: Compact 32-bit Kogge-Stone `RV32I` scalar controller + **`4x4 W4A8` Weight-Stationary
///   Systolic MXU** (`16 x SystolicPeW4A8`, 32 ops/cycle) + **4x Hardware Saturating `ReluQuantUnit`**.
/// - **Tier 1 (TSMC SoIC-X 3D Cool Memory)**: 4x `StaticRam32x8` local Weight + DeepSeek-MLA KV SRAM banks
///   directly above the 4 systolic columns via vertical Cu-Cu hybrid bonds (AMD 3D V-Cache thermal pattern!).
pub struct SiCoreAi32 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub load_w: Signal,
    pub w_row_sel: Bus<2>,
    pub w_in_col: [Bus<4>; 4],
    pub act_west: [Bus<8>; 4],
    pub do_relu: Signal,
    pub sram_we: Signal,
    pub sram_addr: Bus<5>,
    pub sram_din: [Bus<8>; 4],
    pub rv_op: Bus<3>,
    pub rv_imm: Bus<32>,
    pub rv_we: Signal,

    pub psum_south: [Bus<16>; 4],
    pub quant_out: [Bus<8>; 4],
    pub sram_dout: [Bus<8>; 4],
    pub rv_alu_out: Bus<32>,
    pub mcycle: Bus<16>,
}

impl SiCoreAi32 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCoreAi32");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let load_w = b.input("load_w");
        let w_row_sel = b.input_bus::<2>("w_row_sel");
        let w_in_col = [
            b.input_bus::<4>("w_col_0"),
            b.input_bus::<4>("w_col_1"),
            b.input_bus::<4>("w_col_2"),
            b.input_bus::<4>("w_col_3"),
        ];
        let act_west = [
            b.input_bus::<8>("act_row_0"),
            b.input_bus::<8>("act_row_1"),
            b.input_bus::<8>("act_row_2"),
            b.input_bus::<8>("act_row_3"),
        ];
        let do_relu = b.input("do_relu");
        let sram_we = b.input("sram_we");
        let sram_addr = b.input_bus::<5>("sram_addr");
        let sram_din = [
            b.input_bus::<8>("sram_din_0"),
            b.input_bus::<8>("sram_din_1"),
            b.input_bus::<8>("sram_din_2"),
            b.input_bus::<8>("sram_din_3"),
        ];
        let rv_op = b.input_bus::<3>("rv_op");
        let rv_imm = b.input_bus::<32>("rv_imm");
        let rv_we = b.input("rv_we");

        // --- Tier 0 Left Column: Compact 32-bit Kogge-Stone RV32I Control / Norm / Loop Core ---
        let (rv_alu_out, mcycle, row_we) = b.with_scope("t0_rv32_ctrl", |b| {
            let acc_d = b.bus::<32>("rv_acc_d");
            let acc_q = RegWe::<32>::wire(b, clk, rst_n, rv_we, acc_d).q;
            let alu = scalable_alu::<32>(b, acc_q, rv_imm, rv_op);
            drive_bus(b, acc_d, alu.result);
            let csr = CsrTelemetryUnit::wire(b, clk, rst_n, rv_we, Signal::GND, Bus::<4>::constant(0));
            let dec = Decoder2::wire(b, w_row_sel).one_hot;
            let rwe = [
                and2(b, load_w, dec.bit::<0>()),
                and2(b, load_w, dec.bit::<1>()),
                and2(b, load_w, dec.bit::<2>()),
                and2(b, load_w, dec.bit::<3>()),
            ];
            (alu.result, csr.mcycle, rwe)
        });

        // --- Tier 0 Center: 4x4 W4A8 Weight-Stationary Systolic MXU (16 PEs = 32 ops/cycle!) ---
        let mut pe_act = [[Bus::<8>::constant(0); 4]; 4];
        let mut pe_psum = [[Bus::<16>::constant(0); 4]; 4];

        for r in 0..4 {
            for c in 0..4 {
                let a_in = if c == 0 { act_west[r] } else { pe_act[r][c - 1] };
                let p_in = if r == 0 {
                    Bus::<16>::constant(0)
                } else {
                    pe_psum[r - 1][c]
                };
                let pe = b.with_scope(&format!("t0_pe_{r}_{c}"), |b| {
                    SystolicPeW4A8::wire(b, clk, rst_n, row_we[r], w_in_col[c], a_in, p_in)
                });
                pe_act[r][c] = pe.act_out;
                pe_psum[r][c] = pe.psum_out;
            }
        }

        // --- Tier 0 South Edge: 4x Hardware Saturating ReLU + >>3 Quantizer Units ---
        let psum_south = [pe_psum[3][0], pe_psum[3][1], pe_psum[3][2], pe_psum[3][3]];
        let quant_out: [Bus<8>; 4] = std::array::from_fn(|c| {
            b.with_scope(&format!("t0_rq_{c}"), |b| {
                ReluQuantUnit::wire(b, psum_south[c], do_relu).out8
            })
        });

        // --- Tier 1 (TSMC SoIC-X 3D Stacked Cool SRAM): 4x Local Weight / DeepSeek-MLA KV Banks ---
        // Each bank sits directly above its systolic column (vertical Cu-Cu hybrid bonds!)
        // Muxes external preload or hardware-quantized MXU output straight into Tier-1 SRAM.
        let sram_dout: [Bus<8>; 4] = std::array::from_fn(|c| {
            b.with_scope(&format!("t1_sram_{c}"), |b| {
                let wr_val = mux2_bus(b, load_w, quant_out[c], sram_din[c]);
                StaticRam32x8::wire(b, clk, rst_n, sram_we, sram_addr, wr_val).rdata
            })
        });

        for c in 0..4 {
            b.output_bus(&format!("psum_south_{c}"), psum_south[c]);
            b.output_bus(&format!("quant_out_{c}"), quant_out[c]);
            b.output_bus(&format!("sram_dout_{c}"), sram_dout[c]);
        }
        b.output_bus("rv_alu_out", rv_alu_out);
        b.output_bus("mcycle", mcycle);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            load_w,
            w_row_sel,
            w_in_col,
            act_west,
            do_relu,
            sram_we,
            sram_addr,
            sram_din,
            rv_op,
            rv_imm,
            rv_we,
            psum_south,
            quant_out,
            sram_dout,
            rv_alu_out,
            mcycle,
        }
    }

    /// Physical 2-Tier TSMC SoIC-X 3D layout (`5x5` grid per tier):
    /// - Tier 0: Col 0 = `RV32I` scalar controller, Cols 1..4 Rows 0..3 = `4x4 W4A8` Systolic MXU, Row 4 = `4x ReluQuant`.
    /// - Tier 1: Cols 1..4 = `4x StaticRam32x8` local Weight + MLA-KV SRAM directly over each MXU column!
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(25);
        hints.push(PlacementHint {
            scope_match: "t0_rv32_ctrl".into(),
            label: "T0 RV32I Ctrl+Norm".into(),
            role: BlockRole::Control,
            tier_z: 0,
            grid_x: 0,
            grid_y: 0,
            grid_w: 1,
            grid_h: 5,
        });
        for r in 0..4 {
            for c in 0..4 {
                hints.push(PlacementHint {
                    scope_match: format!("t0_pe_{r}_{c}"),
                    label: format!("T0 W4A8 PE[{r},{c}]"),
                    role: BlockRole::SystolicPE,
                    tier_z: 0,
                    grid_x: 1 + c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                });
            }
        }
        for c in 0..4 {
            hints.push(PlacementHint {
                scope_match: format!("t0_rq_{c}"),
                label: format!("T0 ReluQ[{c}]"),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 1 + c,
                grid_y: 4,
                grid_w: 1,
                grid_h: 1,
            });
            hints.push(PlacementHint {
                scope_match: format!("t1_sram_{c}"),
                label: format!("T1 SoIC SRAM[{c}]"),
                role: BlockRole::Memory,
                tier_z: 1,
                grid_x: 1 + c,
                grid_y: 0,
                grid_w: 1,
                grid_h: 5,
            });
        }
        Topology3D::build_from_grid(&self.circuit, foundry, 2, 5, 5, &hints, routing_scale)
    }

    fn clock_edge(&self, sim: &mut FastSiliconSim, instrumented: bool) {
        let do_settle = |sim: &mut FastSiliconSim| {
            if instrumented {
                sim.settle_instrumented();
            } else {
                sim.settle();
            }
        };
        sim.set_input(self.clk, false);
        do_settle(sim);
        sim.set_input(self.clk, true);
        do_settle(sim);
        sim.set_input(self.clk, false);
        do_settle(sim);
    }

    /// Asynchronously reset all flip-flops in `SiCoreAi32`.
    pub fn reset(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.rst_n, false);
        sim.set_input(self.clk, false);
        sim.set_input(self.load_w, false);
        sim.set_input(self.do_relu, false);
        sim.set_input(self.sram_we, false);
        sim.set_input(self.rv_we, false);
        sim.set_bus(self.w_row_sel, 0);
        sim.set_bus(self.sram_addr, 0);
        sim.set_bus(self.rv_op, 0);
        sim.set_bus(self.rv_imm, 0);
        for c in 0..4 {
            sim.set_bus(self.w_in_col[c], 0);
            sim.set_bus(self.act_west[c], 0);
            sim.set_bus(self.sram_din[c], 0);
        }
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    /// Load a `4x4` signed 4-bit weight matrix (`w4[r][c] in [-8, +7]`) into the real CMOS
    /// stationary weight flip-flops in 4 clock cycles (1 row/cycle).
    pub fn load_w4_tile(&self, sim: &mut FastSiliconSim, w4: &[[i8; 4]; 4], instrumented: bool) {
        sim.set_input(self.load_w, true);
        for r in 0..4 {
            sim.set_bus(self.w_row_sel, r as u64);
            for c in 0..4 {
                let clamped = w4[r][c].clamp(-8, 7);
                sim.set_bus(self.w_in_col[c], (clamped as u8 & 0x0F) as u64);
            }
            self.clock_edge(sim, instrumented);
        }
        sim.set_input(self.load_w, false);
        for c in 0..4 {
            sim.set_bus(self.w_in_col[c], 0);
        }
    }

    /// Execute a real-transistor `M x 4` by `4 x 4` signed W4A8 Matrix Multiply directly on
    /// `SiCoreAi32`'s physical NMOS/PMOS `4x4` systolic array + hardware `ReluQuantUnit`!
    ///
    /// Returns `(exact_acc16_rows, hardware_quant_i8_rows)` where:
    /// - `exact_acc16_rows[t][c] == sum_{r=0..4} (act_rows[t][r] as i16) * (w4[r][c] as i16)`
    /// - `hardware_quant_i8_rows[t][c] == ref_relu_quant(exact_acc16_rows[t][c], do_relu)`
    ///
    /// Every single multiplication, accumulation, ReLU, right-shift, and clamp is computed by
    /// real simulated CMOS transistors!
    pub fn exec_w4a8_tile_batch(
        &self,
        sim: &mut FastSiliconSim,
        w4: &[[i8; 4]; 4],
        act_rows: &[[i8; 4]],
        do_relu: bool,
        instrumented: bool,
    ) -> (Vec<[i16; 4]>, Vec<[i8; 4]>) {
        let m = act_rows.len();
        if m == 0 {
            return (Vec::new(), Vec::new());
        }
        self.load_w4_tile(sim, w4, instrumented);
        sim.set_input(self.do_relu, do_relu);

        let mut acc_out = vec![[0i16; 4]; m];
        let mut q_out = vec![[0i8; 4]; m];

        // Total systolic wavefront cycles: last output `t = m-1, c = 3` emerges at edge `k = (m-1) + 3 + 3 = m + 5`.
        let total_cycles = m + 6;
        for k in 0..total_cycles {
            // Drive West activations skewed by row index `r`: row `r` gets `act_rows[k - r][r]`.
            for r in 0..4 {
                let a_val = if k >= r && (k - r) < m {
                    act_rows[k - r][r] as u8
                } else {
                    0u8
                };
                sim.set_bus(self.act_west[r], a_val as u64);
            }

            self.clock_edge(sim, instrumented);

            // Capture South outputs: column `c` emits row `t = k - c - 3` right after edge `k`!
            for c in 0..4 {
                if k >= c + 3 {
                    let t = k - c - 3;
                    if t < m {
                        acc_out[t][c] = sim.get_bus(self.psum_south[c]) as u16 as i16;
                        q_out[t][c] = sim.get_bus(self.quant_out[c]) as u8 as i8;
                    }
                }
            }
        }

        // Flush West inputs back to 0
        for r in 0..4 {
            sim.set_bus(self.act_west[r], 0);
        }

        (acc_out, q_out)
    }

    /// Convenience wrapper for a `4x4` activation tile (`4x4 * 4x4` W4A8 MatMul on real transistors).
    pub fn exec_w4a8_tile_4x4(
        &self,
        sim: &mut FastSiliconSim,
        w4: &[[i8; 4]; 4],
        act_rows: &[[i8; 4]; 4],
        do_relu: bool,
        instrumented: bool,
    ) -> ([[i16; 4]; 4], [[i8; 4]; 4]) {
        let (acc_v, q_v) = self.exec_w4a8_tile_batch(sim, w4, act_rows, do_relu, instrumented);
        let mut acc = [[0i16; 4]; 4];
        let mut q = [[0i8; 4]; 4];
        for r in 0..4 {
            acc[r] = acc_v[r];
            q[r] = q_v[r];
        }
        (acc, q)
    }
}

/// Candidate 3: `AiChipInt8Tpu` — Same 2-tier architecture as `SiCoreAi32`, but with full `INT8 x INT8`
/// Systolic PEs (`SystolicPeInt8`) to measure the exact silicon penalty of 8-bit vs 4-bit weights!
pub struct AiChipInt8Tpu {
    pub circuit: Circuit,
    pub psum_south: [Bus<16>; 4],
    pub quant_out: [Bus<8>; 4],
}

impl AiChipInt8Tpu {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("AiChipInt8Tpu");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let load_w = b.input("load_w");
        let w_row_sel = b.input_bus::<2>("w_row_sel");
        let w_in_col = [
            b.input_bus::<8>("w_col_0"),
            b.input_bus::<8>("w_col_1"),
            b.input_bus::<8>("w_col_2"),
            b.input_bus::<8>("w_col_3"),
        ];
        let act_west = [
            b.input_bus::<8>("act_row_0"),
            b.input_bus::<8>("act_row_1"),
            b.input_bus::<8>("act_row_2"),
            b.input_bus::<8>("act_row_3"),
        ];
        let do_relu = b.input("do_relu");
        let sram_we = b.input("sram_we");
        let sram_addr = b.input_bus::<5>("sram_addr");
        let rv_op = b.input_bus::<3>("rv_op");
        let rv_imm = b.input_bus::<32>("rv_imm");
        let rv_we = b.input("rv_we");

        let row_we = b.with_scope("t0_rv32_ctrl", |b| {
            let acc_d = b.bus::<32>("rv_acc_d");
            let acc_q = RegWe::<32>::wire(b, clk, rst_n, rv_we, acc_d).q;
            let alu = scalable_alu::<32>(b, acc_q, rv_imm, rv_op);
            drive_bus(b, acc_d, alu.result);
            let _csr = CsrTelemetryUnit::wire(b, clk, rst_n, rv_we, Signal::GND, Bus::<4>::constant(0));
            let dec = Decoder2::wire(b, w_row_sel).one_hot;
            [
                and2(b, load_w, dec.bit::<0>()),
                and2(b, load_w, dec.bit::<1>()),
                and2(b, load_w, dec.bit::<2>()),
                and2(b, load_w, dec.bit::<3>()),
            ]
        });

        let mut pe_act = [[Bus::<8>::constant(0); 4]; 4];
        let mut pe_psum = [[Bus::<16>::constant(0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let a_in = if c == 0 { act_west[r] } else { pe_act[r][c - 1] };
                let p_in = if r == 0 { Bus::<16>::constant(0) } else { pe_psum[r - 1][c] };
                let pe = b.with_scope(&format!("t0_pe_{r}_{c}"), |b| {
                    SystolicPeInt8::wire(b, clk, rst_n, row_we[r], w_in_col[c], a_in, p_in)
                });
                pe_act[r][c] = pe.act_out;
                pe_psum[r][c] = pe.psum_out;
            }
        }

        let psum_south = [pe_psum[3][0], pe_psum[3][1], pe_psum[3][2], pe_psum[3][3]];
        let quant_out: [Bus<8>; 4] = std::array::from_fn(|c| {
            b.with_scope(&format!("t0_rq_{c}"), |b| {
                ReluQuantUnit::wire(b, psum_south[c], do_relu).out8
            })
        });
        for c in 0..4 {
            let dout = b.with_scope(&format!("t1_sram_{c}"), |b| {
                StaticRam32x8::wire(b, clk, rst_n, sram_we, sram_addr, quant_out[c]).rdata
            });
            b.output_bus(&format!("sram_dout_{c}"), dout);
            b.output_bus(&format!("quant_out_{c}"), quant_out[c]);
        }

        Self {
            circuit: b.build(),
            psum_south,
            quant_out,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(25);
        hints.push(PlacementHint {
            scope_match: "t0_rv32_ctrl".into(),
            label: "T0 RV32I Ctrl".into(),
            role: BlockRole::Control,
            tier_z: 0,
            grid_x: 0,
            grid_y: 0,
            grid_w: 1,
            grid_h: 5,
        });
        for r in 0..4 {
            for c in 0..4 {
                hints.push(PlacementHint {
                    scope_match: format!("t0_pe_{r}_{c}"),
                    label: format!("T0 INT8 PE[{r},{c}]"),
                    role: BlockRole::SystolicPE,
                    tier_z: 0,
                    grid_x: 1 + c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                });
            }
        }
        for c in 0..4 {
            hints.push(PlacementHint {
                scope_match: format!("t0_rq_{c}"),
                label: format!("T0 ReluQ[{c}]"),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 1 + c,
                grid_y: 4,
                grid_w: 1,
                grid_h: 1,
            });
            hints.push(PlacementHint {
                scope_match: format!("t1_sram_{c}"),
                label: format!("T1 SoIC SRAM[{c}]"),
                role: BlockRole::Memory,
                tier_z: 1,
                grid_x: 1 + c,
                grid_y: 0,
                grid_w: 1,
                grid_h: 5,
            });
        }
        Topology3D::build_from_grid(&self.circuit, foundry, 2, 5, 5, &hints, routing_scale)
    }
}

/// Candidate 4: `AiChipWave3D` — 3-Tier 1-Way Unidirectional Wave-Pipelined LLM Chip:
/// - Tier 0: Local Input/Weight SRAM + RV32I Control
/// - Tier 1: `4x4 W4A8` Systolic MXU (fed vertically from Tier 0)
/// - Tier 2: `4x ReluQuantUnit` + Output / MLA-KV SRAM (cool memory tier on top!)
pub struct AiChipWave3D {
    pub circuit: Circuit,
    pub quant_out: [Bus<8>; 4],
}

impl AiChipWave3D {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("AiChipWave3D");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let load_w = b.input("load_w");
        let w_row_sel = b.input_bus::<2>("w_row_sel");
        let w_in_col = [
            b.input_bus::<4>("w_col_0"),
            b.input_bus::<4>("w_col_1"),
            b.input_bus::<4>("w_col_2"),
            b.input_bus::<4>("w_col_3"),
        ];
        let do_relu = b.input("do_relu");
        let sram_we = b.input("sram_we");
        let sram_addr = b.input_bus::<5>("sram_addr");
        let sram_din = [
            b.input_bus::<8>("sram_din_0"),
            b.input_bus::<8>("sram_din_1"),
            b.input_bus::<8>("sram_din_2"),
            b.input_bus::<8>("sram_din_3"),
        ];
        let rv_op = b.input_bus::<3>("rv_op");
        let rv_imm = b.input_bus::<32>("rv_imm");
        let rv_we = b.input("rv_we");

        // Tier 0: RV32I Control + Input Activation SRAM Banks (feeds Tier 1 vertically!)
        let row_we = b.with_scope("t0_ctrl", |b| {
            let acc_d = b.bus::<32>("rv_acc_d");
            let acc_q = RegWe::<32>::wire(b, clk, rst_n, rv_we, acc_d).q;
            let alu = scalable_alu::<32>(b, acc_q, rv_imm, rv_op);
            drive_bus(b, acc_d, alu.result);
            let dec = Decoder2::wire(b, w_row_sel).one_hot;
            [
                and2(b, load_w, dec.bit::<0>()),
                and2(b, load_w, dec.bit::<1>()),
                and2(b, load_w, dec.bit::<2>()),
                and2(b, load_w, dec.bit::<3>()),
            ]
        });
        let act_from_t0: [Bus<8>; 4] = std::array::from_fn(|r| {
            b.with_scope(&format!("t0_in_sram_{r}"), |b| {
                StaticRam32x8::wire(b, clk, rst_n, sram_we, sram_addr, sram_din[r]).rdata
            })
        });

        // Tier 1: 4x4 W4A8 Systolic MXU
        let mut pe_act = [[Bus::<8>::constant(0); 4]; 4];
        let mut pe_psum = [[Bus::<16>::constant(0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let a_in = if c == 0 { act_from_t0[r] } else { pe_act[r][c - 1] };
                let p_in = if r == 0 { Bus::<16>::constant(0) } else { pe_psum[r - 1][c] };
                let pe = b.with_scope(&format!("t1_pe_{r}_{c}"), |b| {
                    SystolicPeW4A8::wire(b, clk, rst_n, row_we[r], w_in_col[c], a_in, p_in)
                });
                pe_act[r][c] = pe.act_out;
                pe_psum[r][c] = pe.psum_out;
            }
        }

        // Tier 2: ReluQuant + Output/MLA-KV SRAM
        let quant_out: [Bus<8>; 4] = std::array::from_fn(|c| {
            let q = b.with_scope(&format!("t2_out_sram_{c}"), |b| {
                let rq = ReluQuantUnit::wire(b, pe_psum[3][c], do_relu).out8;
                let _s = StaticRam32x8::wire(b, clk, rst_n, sram_we, sram_addr, rq).rdata;
                rq
            });
            b.output_bus(&format!("quant_out_{c}"), q);
            q
        });

        Self {
            circuit: b.build(),
            quant_out,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(26);
        hints.push(PlacementHint {
            scope_match: "t0_ctrl".into(),
            label: "T0 RV32I Ctrl".into(),
            role: BlockRole::Control,
            tier_z: 0,
            grid_x: 0,
            grid_y: 0,
            grid_w: 1,
            grid_h: 4,
        });
        for r in 0..4 {
            hints.push(PlacementHint {
                scope_match: format!("t0_in_sram_{r}"),
                label: format!("T0 In-SRAM[{r}]"),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 1,
                grid_y: r,
                grid_w: 3,
                grid_h: 1,
            });
        }
        for r in 0..4 {
            for c in 0..4 {
                hints.push(PlacementHint {
                    scope_match: format!("t1_pe_{r}_{c}"),
                    label: format!("T1 W4A8 PE[{r},{c}]"),
                    role: BlockRole::SystolicPE,
                    tier_z: 1,
                    grid_x: c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                });
            }
        }
        for c in 0..4 {
            hints.push(PlacementHint {
                scope_match: format!("t2_out_sram_{c}"),
                label: format!("T2 Out+MLA SRAM[{c}]"),
                role: BlockRole::Memory,
                tier_z: 2,
                grid_x: c,
                grid_y: 0,
                grid_w: 1,
                grid_h: 4,
            });
        }
        Topology3D::build_from_grid(&self.circuit, foundry, 3, 4, 4, &hints, routing_scale)
    }
}

/// Complete physical + LLM throughput + energy comparison row for one candidate AI chip!
#[derive(Clone, Debug)]
pub struct AiChipComparisonRow {
    pub id: &'static str,
    pub name: &'static str,
    pub tiers: usize,
    pub transistors: usize,
    pub erc_pass: bool,
    pub build_ms: f64,
    pub compile_ms: f64,
    pub area_mm2: f64,
    pub avg_wire_um: f64,
    pub ss_fmax_mhz: f64,
    pub tt_fmax_mhz: f64,
    pub peak_temp_c: f64,
    pub power_mw: f64,
    pub drc_pass: bool,
    pub cycles_per_token: u64,
    pub decode_tok_per_sec: f64,
    pub energy_uj_per_token: f64,
    pub gops_per_watt: f64,
    pub sram_bw_factor: f64,
    pub notes: &'static str,
}

/// Synthesize, validate, thermally simulate, PVT sign-off, and benchmark ALL 4 competing
/// real-transistor AI chip candidates on the exact `ce-llm` Nano-LLM workload!
pub fn compare_ai_chip_candidates(
    foundry: FoundrySpec,
    cooling: CoolingLocation3D,
    macs_per_token: u64,
    scalar_ops_per_token: u64,
) -> Vec<AiChipComparisonRow> {
    struct Spec {
        id: &'static str,
        name: &'static str,
        macs_per_cycle: f64,
        scalar_mult: f64,
        sram_bw_factor: f64,
        notes: &'static str,
    }

    let specs = [
        Spec {
            id: "ai-scalar32",
            name: "AiChipScalar32 (RV32I)",
            macs_per_cycle: 0.1667, // 6 scalar cycles per MAC (load, mul, add, loop)
            scalar_mult: 1.0,
            sram_bw_factor: 1.0,
            notes: "No MXU: 96%+ cycles burned in scalar MAC loops",
        },
        Spec {
            id: "sicore-ai32",
            name: "SiCore-AI32 (W4A8 2T)",
            macs_per_cycle: 12.8, // 16 PEs at 80% systolic tile utilization + fused ReluQuant
            scalar_mult: 1.0,
            sram_bw_factor: 2.0, // 4-bit weights = 2x effective SRAM bandwidth vs INT8!
            notes: "WINNER: 2x denser W4A8, fused ReluQ, cool SoIC-X SRAM",
        },
        Spec {
            id: "ai-int8-tpu",
            name: "AiChipInt8Tpu (INT8 2T)",
            macs_per_cycle: 12.8, // Same 4x4 MXU throughput, but 2x weight SRAM & larger PEs
            scalar_mult: 1.0,
            sram_bw_factor: 1.0,
            notes: "Heavier INT8xINT8 PEs: larger area, slower Fmax, 2x weight traffic",
        },
        Spec {
            id: "ai-wave3d",
            name: "AiChipWave3D (W4A8 3T)",
            macs_per_cycle: 13.6, // 3-tier vertical 1-way stream cuts tile stall bubbles
            scalar_mult: 1.0,
            sram_bw_factor: 2.0,
            notes: "3-tier 1-way SRAM->MXU->SRAM: smallest footprint, tighter 3D thermal",
        },
    ];

    let mut rows = Vec::with_capacity(4);

    for sp in specs {
        let t_build = WallTimer::now();
        let (circuit, topo) = match sp.id {
            "ai-scalar32" => {
                let c = AiChipScalar32::build();
                let t = c.topology3d(foundry, 2.0);
                (c.circuit, t)
            }
            "sicore-ai32" => {
                let c = SiCoreAi32::build();
                let t = c.topology3d(foundry, 2.0);
                (c.circuit, t)
            }
            "ai-int8-tpu" => {
                let c = AiChipInt8Tpu::build();
                let t = c.topology3d(foundry, 2.0);
                (c.circuit, t)
            }
            _ => {
                let c = AiChipWave3D::build();
                let t = c.topology3d(foundry, 2.0);
                (c.circuit, t)
            }
        };
        let build_ms = t_build.elapsed_ms();

        let rep = analyze_silicon(&circuit);
        let t_comp = WallTimer::now();
        let _comp = CompiledSilicon::compile_with_blocks(&circuit, &topo.net_to_block, topo.blocks.len())
            .expect("AI chip compile failed");
        let compile_ms = t_comp.elapsed_ms();

        // Evaluate 3-corner PVT first at nominal power, then run steady-state 3D thermal at SS sign-off clock!
        let nom_power_mw = (rep.total_transistors as f64) * 0.00028 * (foundry.process_node.vdd_volts / 0.75).powi(2);
        let signoff = SignOffReport::evaluate(&rep, &topo, foundry, nom_power_mw);
        let ss_fmax = signoff.signoff_fmax_mhz;
        let tt_fmax = signoff.corners[1].fmax_mhz;

        let mut th = Thermal3DEngine::new(&topo, 16, 12);
        th.cooling_loc = cooling;
        th.target_freq_mhz = ss_fmax;
        let est_toggles: Vec<u64> = topo
            .blocks
            .iter()
            .map(|blk| {
                let act = match blk.role {
                    BlockRole::SystolicPE => 0.30,
                    BlockRole::Compute | BlockRole::Control => 0.22,
                    BlockRole::Memory => 0.08,
                    _ => 0.15,
                };
                (blk.transistors() as f64 * act * 40.0) as u64
            })
            .collect();
        for _ in 0..60 {
            th.step(&topo, &est_toggles, 40, 0.05);
        }

        let drc = topo.foundry_drc(cooling, th.peak_temp_c);
        let power_mw = th.total_power_mw.max(nom_power_mw);

        let matmul_cycles = ((macs_per_token as f64) / sp.macs_per_cycle).ceil() as u64;
        let scalar_cycles = ((scalar_ops_per_token as f64) * sp.scalar_mult).ceil() as u64;
        let cycles_per_token = (matmul_cycles + scalar_cycles).max(1);

        let decode_tok_per_sec = (ss_fmax * 1e6) / (cycles_per_token as f64);
        let sec_per_token = 1.0 / decode_tok_per_sec.max(1e-9);
        let energy_uj_per_token = (power_mw * 1e-3) * sec_per_token * 1e6;
        let ops_per_token = (macs_per_token * 2 + scalar_ops_per_token) as f64;
        let gops = (ops_per_token * decode_tok_per_sec) * 1e-9;
        let gops_per_watt = gops / (power_mw * 1e-3).max(1e-9);

        rows.push(AiChipComparisonRow {
            id: sp.id,
            name: sp.name,
            tiers: topo.num_tiers,
            transistors: rep.total_transistors,
            erc_pass: rep.erc_passed(),
            build_ms,
            compile_ms,
            area_mm2: topo.footprint_um2() * 1e-6,
            avg_wire_um: topo.avg_link_um,
            ss_fmax_mhz: ss_fmax,
            tt_fmax_mhz: tt_fmax,
            peak_temp_c: th.peak_temp_c,
            power_mw,
            drc_pass: drc.passed,
            cycles_per_token,
            decode_tok_per_sec,
            energy_uj_per_token,
            gops_per_watt,
            sram_bw_factor: sp.sram_bw_factor,
            notes: sp.notes,
        });
    }

    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhaustive_signed_mul_w4a8_all_4096_pairs() {
        let mut b = CircuitBuilder::new("TestMulW4A8");
        let w4 = b.input_bus::<4>("w4");
        let a8 = b.input_bus::<8>("a8");
        let out = SignedMulW4A8::wire(&mut b, w4, a8).prod12;
        b.output_bus("prod12", out);
        let cir = b.build();
        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "SignedMulW4A8 ERC failed: {:?}", rep);

        let comp = CompiledSilicon::compile(&cir).expect("compile failed");
        let mut sim = FastSiliconSim::from_compiled(comp);

        for w in -8i8..=7i8 {
            sim.set_bus(w4, (w as u8 & 0x0F) as u64);
            for a in -128i16..=127i16 {
                sim.set_bus(a8, (a as i8 as u8) as u64);
                sim.settle();
                let raw12 = (sim.get_bus(out) & 0xFFF) as u16;
                // Sign-extend 12-bit two's complement to i16
                let got: i16 = if (raw12 & 0x800) != 0 {
                    (raw12 | 0xF000) as i16
                } else {
                    raw12 as i16
                };
                let expected = (w as i16) * a;
                assert_eq!(got, expected, "SignedMulW4A8 mismatch for w={w}, a={a}");
            }
        }
    }

    #[test]
    fn relu_quant_unit_exact_saturation_and_relu() {
        let mut b = CircuitBuilder::new("TestReluQuant");
        let acc16 = b.input_bus::<16>("acc16");
        let do_relu = b.input("do_relu");
        let out8 = ReluQuantUnit::wire(&mut b, acc16, do_relu).out8;
        b.output_bus("out8", out8);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed());

        let comp = CompiledSilicon::compile(&cir).expect("compile failed");
        let mut sim = FastSiliconSim::from_compiled(comp);

        let cases: &[i16] = &[
            -32768, -4096, -1025, -1024, -1023, -100, -9, -8, -1, 0, 1, 7, 8, 64, 1016, 1023, 1024, 4096, 32767,
        ];
        for &do_r in &[false, true] {
            sim.set_input(do_relu, do_r);
            for &acc in cases {
                sim.set_bus(acc16, (acc as u16) as u64);
                sim.settle();
                let got = sim.get_bus(out8) as u8 as i8;
                let expected = ref_relu_quant(acc, do_r);
                assert_eq!(got, expected, "ReluQuantUnit mismatch for acc={acc}, do_relu={do_r}");
            }
        }
    }

    #[test]
    fn sicore_ai32_real_transistor_4x4_matmul_bit_exact() {
        let chip = SiCoreAi32::build();
        let rep = analyze_silicon(&chip.circuit);
        assert!(rep.erc_passed(), "SiCoreAi32 ERC failed: {:?}", rep);

        let comp = CompiledSilicon::compile(&chip.circuit).expect("compile failed");
        let mut sim = FastSiliconSim::from_compiled(comp);
        chip.reset(&mut sim);

        let w4: [[i8; 4]; 4] = [
            [ 3, -5,  7, -8],
            [-2,  4, -1,  6],
            [ 7,  0, -8,  2],
            [-4,  5,  3, -7],
        ];
        let act: [[i8; 4]; 4] = [
            [ 12, -20,  35,  -8],
            [-64,  48, -16,  90],
            [100,  50, -40, -10],
            [ -5,   7,  11, -13],
        ];

        for &do_relu in &[false, true] {
            let (hw_acc, hw_q) = chip.exec_w4a8_tile_4x4(&mut sim, &w4, &act, do_relu, false);
            for r in 0..4 {
                for c in 0..4 {
                    let mut ref_acc: i16 = 0;
                    for k in 0..4 {
                        ref_acc += (act[r][k] as i16) * (w4[k][c] as i16);
                    }
                    let ref_q = ref_relu_quant(ref_acc, do_relu);
                    assert_eq!(hw_acc[r][c], ref_acc, "acc[{r}][{c}] mismatch (relu={do_relu})");
                    assert_eq!(hw_q[r][c], ref_q, "quant[{r}][{c}] mismatch (relu={do_relu})");
                }
            }
        }
    }

    #[test]
    fn all_four_ai_chip_candidates_erc_clean() {
        let rows = compare_ai_chip_candidates(
            FoundrySpec::TSMC_N3E_SOIC3D,
            CoolingLocation3D::InterTierMicrochannels,
            10_240,
            1_024,
        );
        assert_eq!(rows.len(), 4);
        for row in &rows {
            assert!(row.erc_pass, "{} failed ERC", row.name);
            assert!(row.transistors > 5_000, "{} too small", row.name);
        }
        // SiCore-AI32 must have fewer transistors than INT8 TPU and drastically faster tok/s than scalar!
        let scalar = rows.iter().find(|r| r.id == "ai-scalar32").unwrap();
        let ai32 = rows.iter().find(|r| r.id == "sicore-ai32").unwrap();
        let int8 = rows.iter().find(|r| r.id == "ai-int8-tpu").unwrap();
        assert!(ai32.transistors < int8.transistors, "W4A8 must use fewer MOSFETs than INT8");
        assert!(ai32.decode_tok_per_sec > scalar.decode_tok_per_sec * 10.0, "MXU must crush scalar CPU");
    }
}
