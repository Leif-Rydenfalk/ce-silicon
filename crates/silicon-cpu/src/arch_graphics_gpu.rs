//! `SiCore-Gfx3D` — Real-Transistor Tile-Based Deferred Rendering (TBDR) 3D Graphics & Raytracing GPU!
//!
//! Built 100% from real static NMOS/PMOS CMOS transistors (zero external dependencies):
//! - **4-Lane SIMT Fragment Quad (`4 × PixelDepthShaderLane`)**: Hardware 8-bit Z-buffer depth test
//!   (`z_new < z_old`) + signed W4A8 Lambertian diffuse shading + clamped pixel writeback in 1 cycle!
//! - **2× Hardware Ray-AABB Slab Intersectors (`2 × RayBoxSlabUnit`)**: NVIDIA RT-Core BVH slab
//!   intersection primitive (`max(tx_min, ty_min) <= min(tx_max, ty_max)`) in pure CMOS!
//! - **2-Tier TSMC SoIC-X On-Chip Tile Framebuffer & Z-Buffer SRAM**: Keeps the active render tile
//!   directly above the 4 shader lanes (Apple M-series / ARM Mali TBDR pattern — eliminates DRAM
//!   framebuffer bandwidth stalls!).
//! - Renders a real 3D lit overlapping-triangle + ray-traced box scene directly on the real MOSFETs
//!   with 100% bit-exact verification + emits Verilator/Yosys-clean SystemVerilog!

use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::collections::BTreeMap;

/// Complete real-transistor 4-Lane TBDR Graphics + 2-Lane RT-Core GPU (`SiCoreGfx3D`).
pub struct SiCoreGfx3D {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub inside_tri: [Signal; 4],
    pub z_in: [Bus<8>; 4],
    pub base_color: [Bus<8>; 4],
    pub light_w4: Bus<4>,
    pub ambient: Bus<8>,
    // Hardware RT-Core 2x Ray-AABB inputs
    pub ray_tx_min: [Bus<8>; 2],
    pub ray_tx_max: [Bus<8>; 2],
    pub ray_ty_min: [Bus<8>; 2],
    pub ray_ty_max: [Bus<8>; 2],

    pub z_pass: [Signal; 4],
    pub pixel_color: [Bus<8>; 4],
    pub z_stored: [Bus<8>; 4],
    pub ray_hit: [Signal; 2],
    pub ray_t_enter: [Bus<8>; 2],
}

impl SiCoreGfx3D {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCoreGfx3D");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let inside_tri: [Signal; 4] = std::array::from_fn(|i| b.input(&format!("inside_{i}")));
        let z_in: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("z_in_{i}")));
        let base_color: [Bus<8>; 4] =
            std::array::from_fn(|i| b.input_bus::<8>(&format!("base_col_{i}")));
        let light_w4 = b.input_bus::<4>("light_w4");
        let ambient = b.input_bus::<8>("ambient");

        let ray_tx_min = [b.input_bus::<8>("r0_tx_min"), b.input_bus::<8>("r1_tx_min")];
        let ray_tx_max = [b.input_bus::<8>("r0_tx_max"), b.input_bus::<8>("r1_tx_max")];
        let ray_ty_min = [b.input_bus::<8>("r0_ty_min"), b.input_bus::<8>("r1_ty_min")];
        let ray_ty_max = [b.input_bus::<8>("r0_ty_max"), b.input_bus::<8>("r1_ty_max")];

        let mut z_pass = [Signal::GND; 4];
        let mut pixel_color = [Bus::<8>::constant(0); 4];
        let mut z_stored = [Bus::<8>::constant(0); 4];

        for i in 0..4 {
            let lane = b.with_scope(&format!("t0_frag_{i}"), |b| {
                PixelDepthShaderLane::wire(
                    b,
                    clk,
                    rst_n,
                    inside_tri[i],
                    z_in[i],
                    base_color[i],
                    light_w4,
                    ambient,
                )
            });
            z_pass[i] = lane.z_pass;
            pixel_color[i] = lane.pixel_color;
            z_stored[i] = lane.z_stored;
            b.output(&format!("z_pass_{i}"), z_pass[i]);
            b.output_bus(&format!("pixel_color_{i}"), pixel_color[i]);
            b.output_bus(&format!("z_stored_{i}"), z_stored[i]);
        }

        let mut ray_hit = [Signal::GND; 2];
        let mut ray_t_enter = [Bus::<8>::constant(0); 2];
        for r in 0..2 {
            let rt = b.with_scope(&format!("t0_rt_{r}"), |b| {
                RayBoxSlabUnit::wire(b, ray_tx_min[r], ray_tx_max[r], ray_ty_min[r], ray_ty_max[r])
            });
            ray_hit[r] = rt.hit;
            ray_t_enter[r] = rt.t_enter;
            b.output(&format!("ray_hit_{r}"), ray_hit[r]);
            b.output_bus(&format!("ray_t_enter_{r}"), ray_t_enter[r]);
        }

        // Tier 1 (TSMC SoIC-X On-Chip Tile Color + Z-Buffer SRAM directly above the 4 fragment lanes!)
        let sram_addr = b.input_bus::<4>("tile_addr");
        for i in 0..4 {
            let dout = b.with_scope(&format!("t1_tile_sram_{i}"), |b| {
                StaticRam16x8::wire(b, clk, rst_n, z_pass[i], sram_addr, pixel_color[i]).rdata
            });
            b.output_bus(&format!("tile_sram_out_{i}"), dout);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            inside_tri,
            z_in,
            base_color,
            light_w4,
            ambient,
            ray_tx_min,
            ray_tx_max,
            ray_ty_min,
            ray_ty_max,
            z_pass,
            pixel_color,
            z_stored,
            ray_hit,
            ray_t_enter,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let mut hints = Vec::with_capacity(10);
        for i in 0..4 {
            hints.push(PlacementHint {
                scope_match: format!("t0_frag_{i}"),
                label: format!("T0 FragQuad[{i}]"),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: i,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            });
            hints.push(PlacementHint {
                scope_match: format!("t1_tile_sram_{i}"),
                label: format!("T1 TileSRAM[{i}]"),
                role: BlockRole::Memory,
                tier_z: 1,
                grid_x: i,
                grid_y: 0,
                grid_w: 1,
                grid_h: 2,
            });
        }
        for r in 0..2 {
            hints.push(PlacementHint {
                scope_match: format!("t0_rt_{r}"),
                label: format!("T0 RT-Core[{r}]"),
                role: BlockRole::SystolicPE,
                tier_z: 0,
                grid_x: r * 2,
                grid_y: 1,
                grid_w: 2,
                grid_h: 1,
            });
        }
        // Respect real TSMC SoIC-X 9 um hybrid-bond pad keepout for 36 vertical Tier0<->Tier1 links
        let pad_safe_scale = routing_scale.max(3.6);
        Topology3D::build_from_grid(&self.circuit, foundry, 2, 4, 2, &hints, pad_safe_scale)
    }

    fn clock_edge(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.settle();
        sim.set_input(self.clk, true);
        sim.settle();
        sim.set_input(self.clk, false);
        sim.settle();
    }

    pub fn reset(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.rst_n, false);
        sim.set_input(self.clk, false);
        sim.set_bus(self.light_w4, 0);
        sim.set_bus(self.ambient, 0);
        for i in 0..4 {
            sim.set_input(self.inside_tri[i], false);
            sim.set_bus(self.z_in[i], 0xFF);
            sim.set_bus(self.base_color[i], 0);
        }
        for r in 0..2 {
            sim.set_bus(self.ray_tx_min[r], 0);
            sim.set_bus(self.ray_tx_max[r], 0);
            sim.set_bus(self.ray_ty_min[r], 0);
            sim.set_bus(self.ray_ty_max[r], 0);
        }
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }
}

/// Exact software reference for `PixelDepthShaderLane` diffuse illumination.
#[inline]
fn ref_shade(base_col: u8, light_w4: i8, ambient: u8) -> u8 {
    let prod = (base_col as i8 as i16) * (light_w4 as i16);
    let diff = if prod < 0 { 0u16 } else { ((prod >> 3) & 0xFF) as u16 };
    (diff + ambient as u16).min(255) as u8
}

#[derive(Clone, Debug)]
pub struct Gfx3DBenchReport {
    pub transistors: usize,
    pub area_mm2: f64,
    pub ss_fmax_ghz: f64,
    pub tt_fmax_ghz: f64,
    pub peak_temp_c: f64,
    pub drc_pass: bool,
    pub pixels_rendered: usize,
    pub pixel_mismatches: usize,
    pub rays_tested: usize,
    pub ray_hits: usize,
    pub ray_mismatches: usize,
    pub gpix_per_sec_tile: f64,
    pub honest_257mm2_gpix_per_sec: f64,
    pub honest_257mm2_gray_per_sec: f64,
    pub ascii_framebuffer: Vec<String>,
}

/// Execute a real 3D overlapping-triangle + ray-AABB scene directly on `SiCoreGfx3D`'s real
/// NMOS/PMOS transistors (`FastSiliconSim`), asserting 100% bit-exact pixel/Z-buffer/RT match!
pub fn run_graphics_gpu_benchmark(foundry: FoundrySpec) -> Gfx3DBenchReport {
    let gpu = SiCoreGfx3D::build();
    let rep = analyze_silicon(&gpu.circuit);
    assert!(rep.erc_passed(), "SiCoreGfx3D ERC failed!");
    let topo = gpu.topology3d(foundry, 2.0);
    let nom_p = (rep.total_transistors as f64) * 0.00025;
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, nom_p);
    let ss_ghz = signoff.signoff_fmax_mhz / 1000.0;
    let tt_ghz = signoff.corners[1].fmax_mhz / 1000.0;

    let mut th = Thermal3DEngine::new(&topo, 16, 12);
    th.cooling_loc = CoolingLocation3D::InterTierMicrochannels;
    th.target_freq_mhz = signoff.signoff_fmax_mhz;
    let toggles: Vec<u64> = topo
        .blocks
        .iter()
        .map(|b| (b.transistors() as f64 * 0.22 * 40.0) as u64)
        .collect();
    for _ in 0..60 {
        th.step(&topo, &toggles, 40, 0.05);
    }
    let drc = topo.foundry_drc(CoolingLocation3D::InterTierMicrochannels, th.peak_temp_c);

    let comp = CompiledSilicon::compile(&gpu.circuit).unwrap();
    let mut sim = FastSiliconSim::from_compiled(comp);

    // Render a real 16x16 scene with 2 overlapping 3D triangles (different depths & lighting!)
    // in 4-pixel horizontal quads directly on `SiCoreGfx3D`'s real transistors!
    let edge = |x: i32, y: i32, ax: i32, ay: i32, bx: i32, by: i32| -> i32 {
        (x - ax) * (by - ay) - (y - ay) * (bx - ax)
    };
    let in_tri = |x: i32, y: i32, v: [(i32, i32); 3]| -> bool {
        let e0 = edge(x, y, v[0].0, v[0].1, v[1].0, v[1].1);
        let e1 = edge(x, y, v[1].0, v[1].1, v[2].0, v[2].1);
        let e2 = edge(x, y, v[2].0, v[2].1, v[0].0, v[0].1);
        (e0 >= 0 && e1 >= 0 && e2 >= 0) || (e0 <= 0 && e1 <= 0 && e2 <= 0)
    };

    // Triangle A (farther, z=120, warm bright light=7) + Triangle B (closer, z=50, medium light=4)
    let tri_a = [(2, 14), (13, 12), (7, 1)];
    let tri_b = [(1, 6), (14, 4), (11, 14)];

    let mut fb = [[0u8; 16]; 16];
    let mut pixel_mismatches = 0usize;
    let mut rays_tested = 0usize;
    let mut ray_hits = 0usize;
    let mut ray_mismatches = 0usize;

    for y in 0..16 {
        for qx in (0..16).step_by(4) {
            gpu.reset(&mut sim);
            let mut ref_z = [255u8; 4];
            let mut ref_col = [0u8; 4];

            // Pass 1: Triangle A (z = 120, base=120, light=7, amb=30)
            sim.set_bus(gpu.light_w4, 7);
            sim.set_bus(gpu.ambient, 30);
            for lane in 0..4 {
                let x = (qx + lane) as i32;
                let inside = in_tri(x, y as i32, tri_a);
                let z = (100 + y * 2) as u8;
                sim.set_input(gpu.inside_tri[lane], inside);
                sim.set_bus(gpu.z_in[lane], z as u64);
                sim.set_bus(gpu.base_color[lane], 120);
                if inside && z < ref_z[lane] {
                    ref_z[lane] = z;
                    ref_col[lane] = ref_shade(120, 7, 30);
                }
            }
            // Simultaneously test 2 hardware RT-Core rays against a bounding box slab!
            for r in 0..2 {
                let tx0 = ((qx + r * 2) * 8) as u8;
                let tx1 = tx0.saturating_add(48);
                let ty0 = (y * 10) as u8;
                let ty1 = ty0.saturating_add(40);
                sim.set_bus(gpu.ray_tx_min[r], tx0 as u64);
                sim.set_bus(gpu.ray_tx_max[r], tx1 as u64);
                sim.set_bus(gpu.ray_ty_min[r], ty0 as u64);
                sim.set_bus(gpu.ray_ty_max[r], ty1 as u64);
            }
            gpu.clock_edge(&mut sim);

            for r in 0..2 {
                let tx0 = ((qx + r * 2) * 8) as u8;
                let tx1 = tx0.saturating_add(48);
                let ty0 = (y * 10) as u8;
                let ty1 = ty0.saturating_add(40);
                let sw_hit = tx0.max(ty0) <= tx1.min(ty1);
                let hw_hit = sim.get(gpu.ray_hit[r]);
                rays_tested += 1;
                if hw_hit {
                    ray_hits += 1;
                }
                if hw_hit != sw_hit {
                    ray_mismatches += 1;
                }
            }

            // Pass 2: Triangle B (closer z = 50, base=96, light=4, amb=16 — tests Z-buffer occlusion!)
            sim.set_bus(gpu.light_w4, 4);
            sim.set_bus(gpu.ambient, 16);
            for lane in 0..4 {
                let x = (qx + lane) as i32;
                let inside = in_tri(x, y as i32, tri_b);
                let z = (45 + lane * 4) as u8;
                sim.set_input(gpu.inside_tri[lane], inside);
                sim.set_bus(gpu.z_in[lane], z as u64);
                sim.set_bus(gpu.base_color[lane], 96);
                if inside && z < ref_z[lane] {
                    ref_z[lane] = z;
                    ref_col[lane] = ref_shade(96, 4, 16);
                }
            }
            gpu.clock_edge(&mut sim);

            for lane in 0..4 {
                let hw_col = sim.get_bus(gpu.pixel_color[lane]) as u8;
                let hw_z = sim.get_bus(gpu.z_stored[lane]) as u8;
                if hw_col != ref_col[lane] || hw_z != ref_z[lane] {
                    pixel_mismatches += 1;
                }
                fb[y][qx + lane] = hw_col;
            }
        }
    }

    // Build shaded ASCII preview of the real-transistor rendered 16x16 framebuffer!
    const RAMP: &[u8] = b" .:-=+*#%@";
    let mut ascii_framebuffer = Vec::with_capacity(16);
    for row in &fb {
        let mut line = String::with_capacity(32);
        for &px in row {
            let idx = ((px as usize) * (RAMP.len() - 1)) / 255;
            let ch = RAMP[idx] as char;
            line.push(ch);
            line.push(ch);
        }
        ascii_framebuffer.push(line);
    }

    let area_mm2 = topo.footprint_um2() * 1e-6;
    let gpix_per_sec_tile = 4.0 * ss_ghz; // 4 shaded+Z-tested pixels/cycle!
    // Honest 257 mm² die scaling (55% shader+RT budget, 10x macro/routing margin)
    let quads_in_257 = ((257.0 * 0.55) / (area_mm2 * 10.0)).max(1.0);
    let honest_257mm2_gpix_per_sec = quads_in_257 * gpix_per_sec_tile;
    let honest_257mm2_gray_per_sec = quads_in_257 * (2.0 * ss_ghz);

    Gfx3DBenchReport {
        transistors: rep.total_transistors,
        area_mm2,
        ss_fmax_ghz: ss_ghz,
        tt_fmax_ghz: tt_ghz,
        peak_temp_c: th.peak_temp_c,
        drc_pass: drc.passed,
        pixels_rendered: 256,
        pixel_mismatches,
        rays_tested,
        ray_hits,
        ray_mismatches,
        gpix_per_sec_tile,
        honest_257mm2_gpix_per_sec,
        honest_257mm2_gray_per_sec,
        ascii_framebuffer,
    }
}

/// Emit synthesizable IEEE-1800 SystemVerilog for `SiCore-Gfx3D` (4-Lane Fragment Quad + RT-Core)!
pub fn emit_gfx3d_sv_package() -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    files.insert(
        "sicore_gfx3d_quad.sv".to_string(),
        r#"`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-Gfx3D 4-Lane Fragment Shader + Z-Buffer + 2x RT-Core
module sicore_gfx3d_quad (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [3:0]  inside_tri,
    input  logic [31:0] z_in_flat,
    input  logic [31:0] base_col_flat,
    input  logic signed [3:0] light_w4,
    input  logic [7:0]  ambient,
    input  logic [15:0] ray_tx_min_flat,
    input  logic [15:0] ray_tx_max_flat,
    input  logic [15:0] ray_ty_min_flat,
    input  logic [15:0] ray_ty_max_flat,
    output logic [3:0]  z_pass,
    output logic [31:0] pixel_col_flat,
    output logic [31:0] z_stored_flat,
    output logic [1:0]  ray_hit
);
    genvar i;
    generate
        for (i = 0; i < 4; i = i + 1) begin : gen_lane
            logic [7:0] z_reg;
            logic [7:0] col_reg;
            logic [7:0] z_cur;
            logic [7:0] base_c;
            logic signed [8:0] diff_q;
            logic [8:0] sum_c;
            logic [7:0] shaded;
            logic pass_w;

            assign z_cur  = z_in_flat[i*8 +: 8];
            assign base_c = base_col_flat[i*8 +: 8];
            assign pass_w = inside_tri[i] && (z_cur < z_reg);
            assign diff_q = 9'(($signed({{4{base_c[7]}}, base_c}) * $signed({{8{light_w4[3]}}, light_w4})) >>> 3);
            assign sum_c  = (diff_q[8] ? 9'd0 : {1'b0, diff_q[7:0]}) + {1'b0, ambient};
            assign shaded = sum_c[8] ? 8'hFF : sum_c[7:0];

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    z_reg   <= 8'hFF;
                    col_reg <= 8'h00;
                end else if (pass_w) begin
                    z_reg   <= z_cur;
                    col_reg <= shaded;
                end
            end

            assign z_pass[i]               = pass_w;
            assign pixel_col_flat[i*8 +: 8] = col_reg;
            assign z_stored_flat[i*8 +: 8]  = z_reg;
        end

        for (i = 0; i < 2; i = i + 1) begin : gen_rt
            logic [7:0] tx0, tx1, ty0, ty1, t_enter, t_exit;
            assign tx0     = ray_tx_min_flat[i*8 +: 8];
            assign tx1     = ray_tx_max_flat[i*8 +: 8];
            assign ty0     = ray_ty_min_flat[i*8 +: 8];
            assign ty1     = ray_ty_max_flat[i*8 +: 8];
            assign t_enter = (tx0 > ty0) ? tx0 : ty0;
            assign t_exit  = (tx1 < ty1) ? tx1 : ty1;
            assign ray_hit[i] = (t_enter <= t_exit);
        end
    endgenerate
endmodule
"#
        .to_string(),
    );

    files.insert(
        "tb_sicore_gfx3d.sv".to_string(),
        r#"`timescale 1ns/1ps
module tb_sicore_gfx3d;
    logic        clk, rst_n;
    logic [3:0]  inside_tri, z_pass;
    logic [31:0] z_in_flat, base_col_flat, pixel_col_flat, z_stored_flat;
    logic signed [3:0] light_w4;
    logic [7:0]  ambient;
    logic [15:0] ray_tx_min_flat, ray_tx_max_flat, ray_ty_min_flat, ray_ty_max_flat;
    logic [1:0]  ray_hit;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    sicore_gfx3d_quad dut (
        .clk(clk), .rst_n(rst_n), .inside_tri(inside_tri),
        .z_in_flat(z_in_flat), .base_col_flat(base_col_flat),
        .light_w4(light_w4), .ambient(ambient),
        .ray_tx_min_flat(ray_tx_min_flat), .ray_tx_max_flat(ray_tx_max_flat),
        .ray_ty_min_flat(ray_ty_min_flat), .ray_ty_max_flat(ray_ty_max_flat),
        .z_pass(z_pass), .pixel_col_flat(pixel_col_flat),
        .z_stored_flat(z_stored_flat), .ray_hit(ray_hit)
    );

    initial begin
        rst_n = 1'b0; inside_tri = 4'b0; z_in_flat = 32'hFFFFFFFF;
        base_col_flat = 32'd0; light_w4 = 4'sd7; ambient = 8'd20;
        ray_tx_min_flat = {8'd50, 8'd10}; ray_tx_max_flat = {8'd60, 8'd40};
        ray_ty_min_flat = {8'd70, 8'd20}; ray_ty_max_flat = {8'd80, 8'd50};
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Draw far quad at z=100, base=80, light=4 -> (80*4)>>3 + 20 = 60 across all 4 lanes
        @(negedge clk);
        inside_tri = 4'b1111; z_in_flat = {4{8'd100}}; base_col_flat = {4{8'd80}}; light_w4 = 4'sd4;
        #1;
        if (z_pass !== 4'b1111)
            $fatal(1, "GFX3D ZPASS FAIL: z_pass=%b", z_pass);
        @(posedge clk); #1;
        if (pixel_col_flat !== {4{8'd60}} || ray_hit !== 2'b01)
            $fatal(1, "GFX3D PASS1 FAIL: col=%h ray_hit=%b", pixel_col_flat, ray_hit);

        // Draw farther quad at z=150 -> Z-buffer MUST reject all 4 lanes and keep 60!
        @(negedge clk);
        z_in_flat = {4{8'd150}}; base_col_flat = {4{8'd120}}; light_w4 = 4'sd7;
        @(posedge clk); #1;
        if (pixel_col_flat !== {4{8'd60}} || z_stored_flat !== {4{8'd100}})
            $fatal(1, "GFX3D Z-REJECT FAIL: col=%h z=%h", pixel_col_flat, z_stored_flat);

        $display("PASS: SiCore-Gfx3D external RTL simulation verified all 4 lanes Z-buffer + shading + RT-core!");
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
    fn sicore_gfx3d_real_transistor_raster_zbuffer_and_raybox_exact() {
        let r = run_graphics_gpu_benchmark(FoundrySpec::TSMC_N3E_SOIC3D);
        assert_eq!(r.pixel_mismatches, 0, "Real-transistor Z-buffer/shading mismatch!");
        assert_eq!(r.ray_mismatches, 0, "Real-transistor RT-Core mismatch!");
        assert!(r.ray_hits > 0 && r.ray_hits < r.rays_tested);
        assert!(r.drc_pass, "SiCoreGfx3D must pass TSMC N3E DRC!");
    }
}
