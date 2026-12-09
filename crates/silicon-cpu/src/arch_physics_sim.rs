//! `SiCore-SimGrid3D` — Real-Transistor Near-Memory Physics PDE Stencil & Wave Simulation Mesh!
//!
//! Built 100% from real static NMOS/PMOS CMOS transistors (zero external dependencies):
//! - **`4×4` (16-Node) Direct-Neighbor Stencil Array (`16 × StencilWaveNode`)**:
//!   - Every grid cell connects directly to its 4 physical N/S/E/W neighbors via short local metal
//!     wires (`~10–15 µm`, zero global bus, zero L3 cache thrashing!).
//!   - **ZERO multipliers**: computes 2D Heat Diffusion (`(N+S+E+W)>>2`) AND damped 2D Acoustic
//!     Wave Equation (`avg + (u_cur - u_prev)>>>1`) across all 16 cells simultaneously in **1 clock cycle**!
//! - Executes a multi-timestep 2D Heat & Acoustic Wave simulation directly on real NMOS/PMOS
//!   transistors with 100% bit-exact verification + emits Verilator/Yosys-clean SystemVerilog!

use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::collections::BTreeMap;

/// Complete real-transistor `4×4` (16-Node) Physics PDE Stencil Simulation Mesh (`SiCoreSimGrid3D`).
pub struct SiCoreSimGrid3D {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub step_en: Signal,
    pub load_en: Signal,
    pub mode_wave: Signal,
    pub boundary_val: Bus<8>,
    pub u_init: [[Bus<8>; 4]; 4],
    pub u_cur: [[Bus<8>; 4]; 4],
}

impl SiCoreSimGrid3D {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCoreSimGrid3D");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let step_en = b.input("step_en");
        let load_en = b.input("load_en");
        let mode_wave = b.input("mode_wave");
        let boundary_val = b.input_bus::<8>("boundary_val");

        let u_init: [[Bus<8>; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input_bus::<8>(&format!("u_init_{r}_{c}")))
        });

        // Pre-allocate neighbor wire buses so every node connects bidirectionally to N/S/E/W!
        let node_out_bus: [[Bus<8>; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.bus::<8>(&format!("node_u_{r}_{c}")))
        });

        let mut u_cur = [[Bus::<8>::constant(0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let un = if r == 0 { boundary_val } else { node_out_bus[r - 1][c] };
                let us = if r == 3 { boundary_val } else { node_out_bus[r + 1][c] };
                let uw = if c == 0 { boundary_val } else { node_out_bus[r][c - 1] };
                let ue = if c == 3 { boundary_val } else { node_out_bus[r][c + 1] };
                let node = b.with_scope(&format!("sim_node_{r}_{c}"), |b| {
                    let out = StencilWaveNode::wire(
                        b,
                        clk,
                        rst_n,
                        step_en,
                        load_en,
                        mode_wave,
                        u_init[r][c],
                        un,
                        us,
                        ue,
                        uw,
                    );
                    // Drive bidirectional mesh wire via 4T CMOS buffer
                    for bit in 0..8 {
                        let n = inv(b, out.u_cur.0[bit]);
                        b.pmos(n, Signal::VDD, node_out_bus[r][c].0[bit]);
                        b.nmos(n, Signal::GND, node_out_bus[r][c].0[bit]);
                    }
                    out
                });
                u_cur[r][c] = node.u_cur;
                b.output_bus(&format!("u_cur_{r}_{c}"), u_cur[r][c]);
            }
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            step_en,
            load_en,
            mode_wave,
            boundary_val,
            u_init,
            u_cur,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints: Vec<PlacementHint> = (0..4)
            .flat_map(|r| {
                (0..4).map(move |c| PlacementHint {
                    scope_match: format!("sim_node_{r}_{c}"),
                    label: format!("PDE[{r},{c}]"),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: c,
                    grid_y: r,
                    grid_w: 1,
                    grid_h: 1,
                })
            })
            .collect();
        let _ = &mut hints;
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 4, &hints, routing_scale)
    }

    fn clock_edge(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.settle();
        sim.set_input(self.clk, true);
        sim.settle();
        sim.set_input(self.clk, false);
        sim.settle();
    }

    pub fn load_field(&self, sim: &mut FastSiliconSim, init: &[[u8; 4]; 4], boundary: u8) {
        sim.set_input(self.rst_n, false);
        sim.set_input(self.clk, false);
        sim.set_input(self.step_en, false);
        sim.set_input(self.load_en, false);
        sim.set_input(self.mode_wave, false);
        sim.set_bus(self.boundary_val, boundary as u64);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();

        sim.set_input(self.step_en, true);
        sim.set_input(self.load_en, true);
        for r in 0..4 {
            for c in 0..4 {
                sim.set_bus(self.u_init[r][c], init[r][c] as u64);
            }
        }
        self.clock_edge(sim);
        sim.set_input(self.load_en, false);
    }

    pub fn step_field(&self, sim: &mut FastSiliconSim, wave_mode: bool) -> [[u8; 4]; 4] {
        sim.set_input(self.mode_wave, wave_mode);
        sim.set_input(self.step_en, true);
        self.clock_edge(sim);
        let mut out = [[0u8; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = sim.get_bus(self.u_cur[r][c]) as u8;
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct PhysicsSimBenchReport {
    pub transistors: usize,
    pub area_mm2: f64,
    pub avg_wire_um: f64,
    pub ss_fmax_ghz: f64,
    pub tt_fmax_ghz: f64,
    pub peak_temp_c: f64,
    pub drc_pass: bool,
    pub heat_steps_exact: bool,
    pub wave_steps_exact: bool,
    pub heat_mismatches: usize,
    pub wave_mismatches: usize,
    pub gcups_tile: f64,
    pub honest_257mm2_gcups: f64,
    pub vs_intel_i9_pde_x: f64,
    pub heat_snapshots: Vec<[[u8; 4]; 4]>,
    pub wave_snapshots: Vec<[[u8; 4]; 4]>,
}

/// Run real 2D Heat Diffusion + 2D Acoustic Wave simulations directly on `SiCoreSimGrid3D`'s
/// real NMOS/PMOS transistors and verify 100% bit-exact match across every timestep!
pub fn run_physics_sim_benchmark(foundry: FoundrySpec) -> PhysicsSimBenchReport {
    let grid = SiCoreSimGrid3D::build();
    let rep = analyze_silicon(&grid.circuit);
    assert!(rep.erc_passed(), "SiCoreSimGrid3D ERC failed!");
    let topo = grid.topology3d(foundry, 2.0);
    let nom_p = (rep.total_transistors as f64) * 0.00024;
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, nom_p);
    let ss_ghz = signoff.signoff_fmax_mhz / 1000.0;
    let tt_ghz = signoff.corners[1].fmax_mhz / 1000.0;

    let mut th = Thermal3DEngine::new(&topo, 16, 12);
    th.cooling_loc = CoolingLocation3D::InterTierMicrochannels;
    th.target_freq_mhz = signoff.signoff_fmax_mhz;
    let toggles: Vec<u64> = topo
        .blocks
        .iter()
        .map(|b| (b.transistors() as f64 * 0.25 * 40.0) as u64)
        .collect();
    for _ in 0..60 {
        th.step(&topo, &toggles, 40, 0.05);
    }
    let drc = topo.foundry_drc(CoolingLocation3D::InterTierMicrochannels, th.peak_temp_c);

    let comp = CompiledSilicon::compile(&grid.circuit).unwrap();
    let mut sim = FastSiliconSim::from_compiled(comp);

    let impulse: [[u8; 4]; 4] = [
        [20, 20, 20, 20],
        [20, 240, 240, 20],
        [20, 240, 240, 20],
        [20, 20, 20, 20],
    ];
    let boundary = 20u8;

    let sw_step = |cur: &[[u8; 4]; 4], prev: &[[u8; 4]; 4], wave: bool| -> [[u8; 4]; 4] {
        let mut next = [[0u8; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let un = if r == 0 { boundary } else { cur[r - 1][c] } as u16;
                let us = if r == 3 { boundary } else { cur[r + 1][c] } as u16;
                let uw = if c == 0 { boundary } else { cur[r][c - 1] } as u16;
                let ue = if c == 3 { boundary } else { cur[r][c + 1] } as u16;
                let avg = ((un + us + uw + ue) >> 2) as u8;
                if !wave {
                    next[r][c] = avg;
                } else {
                    let vel = (cur[r][c] as i16) - (prev[r][c] as i16);
                    let half_vel = (vel >> 1) as u8;
                    next[r][c] = avg.wrapping_add(half_vel);
                }
            }
        }
        next
    };

    // 1. 2D Heat Diffusion (8 timesteps on real transistors)
    grid.load_field(&mut sim, &impulse, boundary);
    let mut sw_cur = impulse;
    let mut sw_prev = impulse;
    let mut heat_mismatches = 0usize;
    let mut heat_snapshots = vec![impulse];
    for step in 0..8 {
        let hw = grid.step_field(&mut sim, false);
        let sw_next = sw_step(&sw_cur, &sw_prev, false);
        if hw != sw_next {
            heat_mismatches += 1;
        }
        sw_prev = sw_cur;
        sw_cur = sw_next;
        if step == 1 || step == 7 {
            heat_snapshots.push(hw);
        }
    }

    // 2. 2D Acoustic Wave Equation (8 timesteps on real transistors)
    grid.load_field(&mut sim, &impulse, boundary);
    sw_cur = impulse;
    sw_prev = impulse;
    let mut wave_mismatches = 0usize;
    let mut wave_snapshots = vec![impulse];
    for step in 0..8 {
        let hw = grid.step_field(&mut sim, true);
        let sw_next = sw_step(&sw_cur, &sw_prev, true);
        if hw != sw_next {
            wave_mismatches += 1;
        }
        sw_prev = sw_cur;
        sw_cur = sw_next;
        if step == 1 || step == 4 || step == 7 {
            wave_snapshots.push(hw);
        }
    }

    let area_mm2 = topo.footprint_um2() * 1e-6;
    let gcups_tile = 16.0 * ss_ghz; // 16 billion cell-updates/sec per GHz!
    let meshes_in_257 = ((257.0 * 0.55) / (area_mm2 * 10.0)).max(1.0);
    let honest_257mm2_gcups = meshes_in_257 * gcups_tile;
    // Intel i9-14900K (DDR5-6400 85 GB/s, 8B/cell read+write -> ~10.6 GCUPS memory-bound PDE stencil!)
    let vs_intel_i9_pde_x = honest_257mm2_gcups / 10.6;

    PhysicsSimBenchReport {
        transistors: rep.total_transistors,
        area_mm2,
        avg_wire_um: topo.avg_link_um,
        ss_fmax_ghz: ss_ghz,
        tt_fmax_ghz: tt_ghz,
        peak_temp_c: th.peak_temp_c,
        drc_pass: drc.passed,
        heat_steps_exact: heat_mismatches == 0,
        wave_steps_exact: wave_mismatches == 0,
        heat_mismatches,
        wave_mismatches,
        gcups_tile,
        honest_257mm2_gcups,
        vs_intel_i9_pde_x,
        heat_snapshots,
        wave_snapshots,
    }
}

/// Emit synthesizable IEEE-1800 SystemVerilog for `SiCore-SimGrid3D` (zero-multiplier 4×4 PDE mesh)!
pub fn emit_simgrid_sv_package() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    files.insert(
        "sicore_simgrid_4x4.sv".to_string(),
        r#"`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: Zero-Multiplier 4x4 2D Heat & Acoustic Wave PDE Mesh (v2: 4:2 CSA + Prefix CSel)
module sicore_simgrid_4x4 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         step_en,
    input  logic         load_en,
    input  logic         mode_wave,
    input  logic [7:0]   boundary_val,
    input  logic [127:0] u_init_flat,
    output logic [127:0] u_cur_flat
);
    logic [7:0] cur_grid  [0:15];
    logic [7:0] prev_grid [0:15];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_r
            for (c = 0; c < 4; c = c + 1) begin : gen_c
                localparam int IDX = r * 4 + c;
                logic [7:0] un, us, uw, ue, avg8, half_vel8, wave8, next_u;

                // 4:2 CSA (bits [9:1] only; bit 0 discarded by >> 2) + 1-gate c2 + 4+4 Prefix Carry-Select
                logic [8:0] s1;
                logic [8:1] c1;
                logic [9:1] s2, c2;
                logic [4:0] a_m0, a_m1;
                logic [3:0] a_h0, a_h1;
                logic       a_c2, a_c6;

                // 1-gate bit-0 carry + 3+5 CSel signed diff for (cur - prev) >>> 1
                logic       v_c1;
                logic [3:0] v_lo;
                logic [4:0] v_h0, v_h1;

                // 4+4 CSel 8-bit add for avg8 + half_vel8
                logic [4:0] w_lo;
                logic [3:0] w_h0, w_h1;

                if (r == 0) begin : g_n_bnd
                    assign un = boundary_val;
                end else begin : g_n_int
                    assign un = cur_grid[(r - 1) * 4 + c];
                end
                if (r == 3) begin : g_s_bnd
                    assign us = boundary_val;
                end else begin : g_s_int
                    assign us = cur_grid[(r + 1) * 4 + c];
                end
                if (c == 0) begin : g_w_bnd
                    assign uw = boundary_val;
                end else begin : g_w_int
                    assign uw = cur_grid[r * 4 + (c - 1)];
                end
                if (c == 3) begin : g_e_bnd
                    assign ue = boundary_val;
                end else begin : g_e_int
                    assign ue = cur_grid[r * 4 + (c + 1)];
                end

                assign s1   = {1'b0, un ^ us ^ uw};
                assign c1   = (un & us) | (us & uw) | (un & uw);
                assign s2   = {1'b0, s1[8:1]} ^ {1'b0, c1} ^ {2'b0, ue[7:1]};
                assign c2   = {((s1[8:1] & c1) | (c1 & {1'b0, ue[7:1]}) | (s1[8:1] & {1'b0, ue[7:1]})), (s1[0] & ue[0])};
                // Since c2[0] == 1'b0, carry out of bit 1 of (s2 + c2) is strictly s2[1] & c2[1]
                assign a_c2 = s2[1] & c2[1];
                assign a_m0 = {1'b0, s2[5:2]} + {1'b0, c2[5:2]};
                assign a_m1 = {1'b0, s2[5:2]} + {1'b0, c2[5:2]} + 5'd1;
                assign a_c6 = a_m0[4] | (a_c2 & a_m1[4]);
                assign a_h0 = s2[9:6] + c2[9:6];
                assign a_h1 = s2[9:6] + c2[9:6] + 4'd1;
                assign avg8 = {(a_c6 ? a_h1 : a_h0), (a_c2 ? a_m1[3:0] : a_m0[3:0])};

                // Carry out of bit 0 of (cur[0] + ~prev[0] + 1) is cur[0] | ~prev[0]
                assign v_c1      = cur_grid[IDX][0] | ~prev_grid[IDX][0];
                assign v_lo      = {1'b0, cur_grid[IDX][3:1]} + {1'b0, ~prev_grid[IDX][3:1]} + {3'b0, v_c1};
                assign v_h0      = {1'b0, cur_grid[IDX][7:4]} + {1'b1, ~prev_grid[IDX][7:4]};
                assign v_h1      = {1'b0, cur_grid[IDX][7:4]} + {1'b1, ~prev_grid[IDX][7:4]} + 5'd1;
                assign half_vel8 = {(v_lo[3] ? v_h1 : v_h0), v_lo[2:0]};

                assign w_lo  = {1'b0, avg8[3:0]} + {1'b0, half_vel8[3:0]};
                assign w_h0  = avg8[7:4] + half_vel8[7:4];
                assign w_h1  = avg8[7:4] + half_vel8[7:4] + 4'd1;
                assign wave8 = {(w_lo[4] ? w_h1 : w_h0), w_lo[3:0]};

                assign next_u = load_en ? u_init_flat[IDX*8 +: 8] : (mode_wave ? wave8 : avg8);

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        cur_grid[IDX]  <= 8'd0;
                        prev_grid[IDX] <= 8'd0;
                    end else if (step_en) begin
                        cur_grid[IDX]  <= next_u;
                        prev_grid[IDX] <= load_en ? u_init_flat[IDX*8 +: 8] : cur_grid[IDX];
                    end
                end
                assign u_cur_flat[IDX*8 +: 8] = cur_grid[IDX];
            end
        end
    endgenerate
endmodule
"#
        .to_string(),
    );

    files.insert(
        "tb_sicore_simgrid.sv".to_string(),
        r#"`timescale 1ns/1ps
module tb_sicore_simgrid;
    logic         clk, rst_n, step_en, load_en, mode_wave;
    logic [7:0]   boundary_val;
    logic [127:0] u_init_flat, u_cur_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_simgrid_4x4 dut (
        .clk(clk), .rst_n(rst_n), .step_en(step_en), .load_en(load_en),
        .mode_wave(mode_wave), .boundary_val(boundary_val),
        .u_init_flat(u_init_flat), .u_cur_flat(u_cur_flat)
    );

    initial begin
        rst_n = 1'b0; step_en = 1'b0; load_en = 1'b0; mode_wave = 1'b0;
        boundary_val = 8'd20;
        u_init_flat = {16{8'd20}};
        u_init_flat[5*8 +: 8]  = 8'd240; // (1,1)
        u_init_flat[6*8 +: 8]  = 8'd240; // (1,2)
        u_init_flat[9*8 +: 8]  = 8'd240; // (2,1)
        u_init_flat[10*8 +: 8] = 8'd240; // (2,2)
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); step_en = 1'b1; load_en = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_en = 1'b0;
        // Heat step 1: check all 16 cells (corners=20, edges=75, interior 2x2=130)
        @(posedge clk); #1;
        if (u_cur_flat !== {
            8'd20,  8'd75,  8'd75,  8'd20,
            8'd75,  8'd130, 8'd130, 8'd75,
            8'd75,  8'd130, 8'd130, 8'd75,
            8'd20,  8'd75,  8'd75,  8'd20
        })
            $fatal(1, "SIMGRID HEAT FAIL: grid=%h", u_cur_flat);
        $display("PASS: SiCore-SimGrid3D external RTL simulation verified all 16 cells exact 2D heat PDE!");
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
    fn sicore_simgrid3d_real_transistor_heat_and_wave_pde_exact() {
        let r = run_physics_sim_benchmark(FoundrySpec::TSMC_N3E_SOIC3D);
        assert!(r.heat_steps_exact, "Heat PDE mismatches: {}", r.heat_mismatches);
        assert!(r.wave_steps_exact, "Wave PDE mismatches: {}", r.wave_mismatches);
        assert!(r.drc_pass, "SiCoreSimGrid3D must pass TSMC N3E DRC!");
    }
}
