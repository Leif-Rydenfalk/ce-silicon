//! `SiCore-SparseRouter` — Real-Transistor Hardware Product-Key Micro-Expert Router +
//! 1.58-Bit Ternary CIM Micro-Expert Engine (the core tile of `SiCore-SparsePod` for `UltraSparse-10T`)!
//!
//! Built 100% from real static NMOS/PMOS CMOS transistors (zero external crates):
//! - **Tier 0 (`ProductKeyRouter4` + `4×4` `CimTernaryPe` Micro-Expert Engine)**:
//!   - Hardware Product-Key Router resolves the winning micro-expert ID (`top1_id`) from 4 signed
//!     8-bit router scores in 1 clock cycle (eliminating GPU kernel-launch routing stalls!).
//!   - 16× zero-multiplier `CimTernaryPe` cells execute the selected 1.58-bit micro-expert FFN
//!     with stationary weights (`0 um` weight wire) and built-in `pe_dead` bypass!
//! - **Tier 1 (2-Tier SoIC-X Stacked Hot Micro-Expert SRAM)**:
//!   - Holds hot micro-expert weights directly above the router & ternary CIM tile!
//! - Emits Verilator `-Wall`, Icarus `-g2012 -Wall`, Yosys Xilinx (`0 DSP48E2`), AND real
//!   Google/SkyWater Sky130 `OpenSTA 3.2.0` verifiable SystemVerilog (`sicore_sparse_router.sv`)!

use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::collections::BTreeMap;

/// Complete real-transistor `SiCore-SparseRouter` (Hardware Product-Key Router + 4×4 1.58b CIM + 2T Hot SRAM).
pub struct SiCoreSparseRouter {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub load_w: Signal,
    pub router_scores: [Bus<8>; 4],
    pub w_in: [[Bus<2>; 4]; 4],
    pub act_west: [Bus<8>; 4],
    pub pe_dead: [[Signal; 4]; 4],
    pub top1_id: Bus<2>,
    pub top1_score: Bus<8>,
    pub psum_south: [Bus<16>; 4],
}

impl SiCoreSparseRouter {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCoreSparseRouter");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let load_w = b.input("load_w");

        let router_scores: [Bus<8>; 4] =
            std::array::from_fn(|i| b.input_bus::<8>(&format!("rscore_{i}")));
        let act_west: [Bus<8>; 4] = std::array::from_fn(|r| b.input_bus::<8>(&format!("act_r{r}")));
        let w_in: [[Bus<2>; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input_bus::<2>(&format!("w_{r}_{c}")))
        });
        let pe_dead: [[Signal; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input(&format!("dead_{r}_{c}")))
        });

        // 1. Hardware 1-Cycle Product-Key Micro-Expert Router (Tier 0)
        let rtr = b.with_scope("t0_pk_router", |b| {
            ProductKeyRouter4::wire(
                b,
                router_scores[0],
                router_scores[1],
                router_scores[2],
                router_scores[3],
            )
        });
        let top1_id = Reg::<2>::wire(&mut b, clk, rst_n, rtr.top1_id).q;
        let top1_score = Reg::<8>::wire(&mut b, clk, rst_n, rtr.top1_score).q;
        b.output_bus("top1_id", top1_id);
        b.output_bus("top1_score", top1_score);

        // 2. 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Micro-Expert Compute Tile (Tier 0)
        let mut pe_act = [[Bus::<8>::constant(0); 4]; 4];
        let mut pe_psum = [[Bus::<16>::constant(0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let a_in = if c == 0 { act_west[r] } else { pe_act[r][c - 1] };
                let p_in = if r == 0 { Bus::<16>::constant(0) } else { pe_psum[r - 1][c] };
                let pe = b.with_scope(&format!("t0_cim_{r}_{c}"), |b| {
                    CimTernaryPe::wire(b, clk, rst_n, load_w, pe_dead[r][c], w_in[r][c], a_in, p_in)
                });
                pe_act[r][c] = pe.act_out;
                pe_psum[r][c] = pe.psum_out;
            }
        }
        let psum_south: [Bus<16>; 4] = std::array::from_fn(|c| {
            b.output_bus(&format!("psum_c{c}"), pe_psum[3][c]);
            pe_psum[3][c]
        });

        // 3. Tier 1: 2-Tier SoIC-X Hot Micro-Expert SRAM Cache indexed by hardware `top1_id`!
        let sram_addr = Bus::new([top1_id.0[0], top1_id.0[1], Signal::GND, Signal::GND]);
        let hot_sram_out = b.with_scope("t1_hot_sram", |b| {
            StaticRam16x8::wire(b, clk, rst_n, load_w, sram_addr, top1_score).rdata
        });
        b.output_bus("hot_sram_out", hot_sram_out);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            load_w,
            router_scores,
            w_in,
            act_west,
            pe_dead,
            top1_id,
            top1_score,
            psum_south,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(18);
        hints.push(PlacementHint {
            scope_match: "t0_pk_router".into(),
            label: "T0 PK-Router".into(),
            role: BlockRole::Control,
            tier_z: 0,
            grid_x: 0,
            grid_y: 0,
            grid_w: 1,
            grid_h: 4,
        });
        for r in 0..4 {
            for c in 0..4 {
                hints.push(PlacementHint {
                    scope_match: format!("t0_cim_{r}_{c}"),
                    label: format!("T0 CIM[{r},{c}]"),
                    role: BlockRole::SystolicPE,
                    tier_z: 0,
                    grid_x: 1 + c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                });
            }
        }
        hints.push(PlacementHint {
            scope_match: "t1_hot_sram".into(),
            label: "T1 Hot-Expert SRAM".into(),
            role: BlockRole::Memory,
            tier_z: 1,
            grid_x: 0,
            grid_y: 0,
            grid_w: 5,
            grid_h: 4,
        });
        let pad_safe_scale = routing_scale.max(3.2);
        Topology3D::build_from_grid(&self.circuit, foundry, 2, 5, 4, &hints, pad_safe_scale)
    }

    fn clock_edge(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.settle();
        sim.set_input(self.clk, true);
        sim.settle();
        sim.set_input(self.clk, false);
        sim.settle();
    }

    /// Verify BOTH the hardware Product-Key Router (negative & positive scores!) AND the 4×4 1.58b
    /// Ternary CIM micro-expert array directly on real NMOS/PMOS transistors!
    pub fn verify_real_transistors(&self) -> (bool, bool) {
        let comp = CompiledSilicon::compile(&self.circuit).unwrap();
        let mut sim = FastSiliconSim::from_compiled(comp);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.clk, false);
        sim.set_input(self.load_w, false);
        for i in 0..4 {
            sim.set_bus(self.router_scores[i], 0);
            sim.set_bus(self.act_west[i], 0);
            for c in 0..4 {
                sim.set_input(self.pe_dead[i][c], false);
                sim.set_bus(self.w_in[i][c], 0);
            }
        }
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();

        // 1. Test hardware Product-Key Router across signed 8-bit test cases (all 4 winning slots!)
        let router_cases: [([i8; 4], u64, i8); 4] = [
            ([42, -10, 15, 30], 0, 42),
            ([-50, -3, -120, -10], 1, -3),
            ([10, 20, 127, -128], 2, 127),
            ([-1, -2, -3, 0], 3, 0),
        ];
        let mut router_ok = true;
        for (scores, exp_id, exp_val) in router_cases {
            for i in 0..4 {
                sim.set_bus(self.router_scores[i], (scores[i] as u8) as u64);
            }
            self.clock_edge(&mut sim);
            let got_id = sim.get_bus(self.top1_id) & 3;
            let got_val = (sim.get_bus(self.top1_score) & 0xFF) as i8;
            if got_id != exp_id || got_val != exp_val {
                router_ok = false;
            }
        }

        // 2. Test 4x4 1.58b Ternary CIM Micro-Expert Tile (w=+1 on diag/col0, -1 on row1, 0 elsewhere!)
        // Encoding: 01 = +1, 11 = -1, 00 = 0
        let w_trit: [[i16; 4]; 4] = [
            [1, 1, 0, -1],
            [-1, 1, 1, 0],
            [1, 0, -1, 1],
            [0, -1, 1, 1],
        ];
        let enc = |v: i16| -> u64 { if v > 0 { 0b01 } else if v < 0 { 0b11 } else { 0b00 } };
        for r in 0..4 {
            for c in 0..4 {
                sim.set_bus(self.w_in[r][c], enc(w_trit[r][c]));
            }
        }
        sim.set_input(self.load_w, true);
        self.clock_edge(&mut sim);
        sim.set_input(self.load_w, false);

        let x_vec: [i8; 4] = [20, -15, 10, 5];
        let mut sw_col = [0i16; 4];
        for c in 0..4 {
            sw_col[c] = (0..4).map(|r| w_trit[r][c] * (x_vec[r] as i16)).sum();
        }

        let mut hw_col = [0i16; 4];
        for t in 0..9 {
            for r in 0..4 {
                let v = if t == r { x_vec[r] as u8 } else { 0 };
                sim.set_bus(self.act_west[r], v as u64);
            }
            self.clock_edge(&mut sim);
            if t >= 3 && t < 7 {
                let c = t - 3;
                hw_col[c] = (sim.get_bus(self.psum_south[c]) & 0xFFFF) as i16;
            }
        }
        let cim_ok = hw_col == sw_col;
        (router_ok, cim_ok)
    }
}

/// Emit synthesizable IEEE-1800 SystemVerilog for `SiCore-SparseRouter` (0 DSP48E2, Sky130 OpenSTA-ready!).
pub fn emit_sparse_router_sv_package() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    files.insert(
        "sicore_sparse_router.sv".to_string(),
        r#"`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-SparseRouter
// Hardware 4-Way Product-Key Top-1 Micro-Expert Router + 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Tile
module sicore_sparse_router (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic [31:0] rscore_flat,
    input  logic [31:0] w_trit_flat,
    input  logic [31:0] act_west_flat,
    output logic [1:0]  top1_id,
    output logic [7:0]  top1_score,
    output logic [63:0] psum_south_flat
);
    // 1. Hardware 1-Cycle Product-Key Signed ArgMax Tree
    logic signed [7:0] s0, s1, s2, s3, m01_v, m23_v, win_v;
    logic [1:0]        m01_i, m23_i, win_i;

    assign s0    = $signed(rscore_flat[7:0]);
    assign s1    = $signed(rscore_flat[15:8]);
    assign s2    = $signed(rscore_flat[23:16]);
    assign s3    = $signed(rscore_flat[31:24]);
    assign m01_v = (s0 >= s1) ? s0 : s1;
    assign m01_i = (s0 >= s1) ? 2'd0 : 2'd1;
    assign m23_v = (s2 >= s3) ? s2 : s3;
    assign m23_i = (s2 >= s3) ? 2'd2 : 2'd3;
    assign win_v = (m01_v >= m23_v) ? m01_v : m23_v;
    assign win_i = (m01_v >= m23_v) ? m01_i : m23_i;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            top1_id    <= 2'd0;
            top1_score <= 8'd0;
        end else begin
            top1_id    <= win_i;
            top1_score <= win_v;
        end
    end

    // 2. 4x4 Zero-Multiplier 1.58-Bit Ternary CIM Micro-Expert Array (32 ops/cycle)
    logic [1:0]  w_reg   [0:15];
    logic [7:0]  act_reg [0:15];
    logic [15:0] psm_reg [0:15];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 4; c = c + 1) begin : g_c
                localparam int IDX = r * 4 + c;
                logic [7:0]  a_in;
                logic [15:0] p_in, ext_a, term16;
                logic        w_en, w_neg;

                if (c == 0) begin : g_a0
                    assign a_in = act_west_flat[r*8 +: 8];
                end else begin : g_ac
                    assign a_in = act_reg[r*4 + (c - 1)];
                end
                if (r == 0) begin : g_p0
                    assign p_in = 16'd0;
                end else begin : g_pr
                    assign p_in = psm_reg[(r - 1)*4 + c];
                end

                assign w_en   = w_reg[IDX][0];
                assign w_neg  = w_reg[IDX][1];
                assign ext_a  = {{8{a_in[7]}}, a_in};
                assign term16 = !w_en ? 16'd0 : (w_neg ? (~ext_a + 16'd1) : ext_a);

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 2'd0;
                        act_reg[IDX] <= 8'd0;
                        psm_reg[IDX] <= 16'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_trit_flat[IDX*2 +: 2];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_in + term16;
                    end
                end
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : g_out
            assign psum_south_flat[c*16 +: 16] = psm_reg[12 + c];
        end
    endgenerate
endmodule
"#
        .to_string(),
    );

    files.insert(
        "tb_sicore_sparse_router.sv".to_string(),
        r#"`timescale 1ns/1ps
module tb_sicore_sparse_router;
    logic        clk, rst_n, load_w;
    logic [31:0] rscore_flat, w_trit_flat, act_west_flat;
    logic [1:0]  top1_id;
    logic [7:0]  top1_score;
    logic [63:0] psum_south_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_sparse_router dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w),
        .rscore_flat(rscore_flat), .w_trit_flat(w_trit_flat),
        .act_west_flat(act_west_flat), .top1_id(top1_id),
        .top1_score(top1_score), .psum_south_flat(psum_south_flat)
    );

    integer t;
    logic [63:0] captured;

    initial begin
        rst_n = 1'b0; load_w = 1'b0;
        rscore_flat = { -8'sd10, 8'sd127, -8'sd128, 8'sd40 }; // expert 2 wins (+127)!
        w_trit_flat = {16{2'b01}}; // all +1
        act_west_flat = 32'd0;
        captured = 64'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        if (top1_id !== 2'd2 || $signed(top1_score) !== 8'sd127)
            $fatal(1, "ROUTER FAIL: id=%0d score=%0d expect id=2 score=127", top1_id, $signed(top1_score));

        @(negedge clk); load_w = 1'b0;
        for (t = 0; t < 8; t = t + 1) begin
            @(negedge clk);
            act_west_flat[7:0]   = (t == 0) ? 8'sd10 : 8'd0;
            act_west_flat[15:8]  = (t == 1) ? 8'sd20 : 8'd0;
            act_west_flat[23:16] = (t == 2) ? 8'sd30 : 8'd0;
            act_west_flat[31:24] = (t == 3) ? 8'sd40 : 8'd0;
            @(posedge clk); #1;
            if (t >= 3 && t < 7) begin
                captured[(t - 3)*16 +: 16] = psum_south_flat[(t - 3)*16 +: 16];
            end
        end

        if (captured !== {4{16'sd100}})
            $fatal(1, "SPARSE CIM FAIL: captured=%h expect all 100 (0x0064)", captured);
        $display("PASS: SiCore-SparseRouter external RTL verified Product-Key Top-1 Router (id=2,+127) + 4x4 1.58b CIM (+100)!");
        $finish;
    end
endmodule
"#
        .to_string(),
    );
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sicore_sparse_router_real_transistor_router_and_cim_exact_and_drc_pass() {
        let chip = SiCoreSparseRouter::build();
        let rep = analyze_silicon(&chip.circuit);
        assert!(rep.erc_passed(), "SiCoreSparseRouter ERC failed!");
        let topo = chip.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        let drc = topo.foundry_drc(CoolingLocation3D::InterTierMicrochannels, 28.0);
        assert!(drc.passed, "SiCoreSparseRouter TSMC N3E DRC failed: {:?}", drc.violations);
        let (r_ok, c_ok) = chip.verify_real_transistors();
        assert!(r_ok, "Hardware Product-Key Router mismatch!");
        assert!(c_ok, "4x4 1.58b Ternary CIM micro-expert mismatch!");
    }
}
