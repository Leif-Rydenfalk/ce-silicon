//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) bridge for the live Silicon Visualizer
//! & Real-Time Browser Game (`Silicon Pong` on the real NMOS/PMOS `SiCore-8` microprocessor!).

use silicon_core::prelude::*;
use silicon_cpu::{
    disassemble, program_collatz, program_factorial_and_sum, program_fibonacci,
    program_silicon_pong, SiCore8,
};
use std::cell::RefCell;
use std::fmt::Write as _;

const THERMAL_W: usize = 28;
const THERMAL_H: usize = 22;

struct WasmSiliconApp {
    cpu: SiCore8,
    report: SiliconReport,
    topo: DieTopology,
    sim: FastSiliconSim,
    thermal: ThermalEngine,
    rom: Vec<u16>,
    program_id: u32,
    buttons: u8,
    routing_scale: f64,
    total_cycles: u64,
    // Zero-copy live buffers exposed to JS via WASM linear memory pointers
    ram_buf: [u8; 16],
    regs_buf: [u8; 8],
    metrics_buf: [f32; 16],
    block_activity: Vec<f32>,
    meta_json: Vec<u8>,
}

impl WasmSiliconApp {
    fn new() -> Self {
        let cpu = SiCore8::build();
        let report = analyze_silicon(&cpu.circuit);
        let node = ProcessNode::FINFET_7NM;
        let routing_scale = 2.0;
        let topo = DieTopology::build(&cpu.circuit, node, 1, routing_scale);
        let compiled = CompiledSilicon::compile_with_blocks(
            &cpu.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("SiCore8 compile failed");
        let mut sim = FastSiliconSim::from_compiled(compiled);
        cpu.reset_fast(&mut sim);
        let thermal = ThermalEngine::new(&topo, THERMAL_W, THERMAL_H);
        let rom = program_silicon_pong();
        let block_activity = vec![0.0f32; topo.blocks.len()];

        let mut app = Self {
            cpu,
            report,
            topo,
            sim,
            thermal,
            rom,
            program_id: 0,
            buttons: silicon_cpu::BTN_AI_AUTO, // Start in AI Auto-Pilot so game plays immediately on load!
            routing_scale,
            total_cycles: 0,
            ram_buf: [0; 16],
            regs_buf: [0; 8],
            metrics_buf: [0.0; 16],
            block_activity,
            meta_json: Vec::new(),
        };
        app.rebuild_meta_json();
        app.sync_live_buffers(0);
        app
    }

    fn load_program(&mut self, id: u32) {
        self.program_id = id;
        self.rom = match id {
            0 => program_silicon_pong(),
            1 => program_fibonacci(),
            2 => program_factorial_and_sum(),
            _ => program_collatz(19),
        };
        self.reset();
        self.rebuild_meta_json();
    }

    fn reset(&mut self) {
        self.cpu.reset_fast(&mut self.sim);
        self.sim.clear_block_toggles();
        self.sim.total_toggles = 0;
        self.total_cycles = 0;
        self.block_activity.fill(0.0);
        self.sync_live_buffers(0);
    }

    fn rebuild_topology(&mut self, node: ProcessNode, routing_scale: f64) {
        self.routing_scale = routing_scale.clamp(1.0, 50.0);
        self.topo = DieTopology::build(&self.cpu.circuit, node, 1, self.routing_scale);
        let compiled = CompiledSilicon::compile_with_blocks(
            &self.cpu.circuit,
            &self.topo.net_to_block,
            self.topo.blocks.len(),
        )
        .expect("SiCore8 recompile failed");
        // Preserve architectural silicon state only on reset; rebind cleanly
        let old_vals = self.sim.vals.clone();
        self.sim = FastSiliconSim::from_compiled(compiled);
        if old_vals.len() == self.sim.vals.len() {
            self.sim.vals = old_vals;
        }
        self.thermal.rebind_topology(&self.topo);
        self.block_activity.resize(self.topo.blocks.len(), 0.0);
        self.rebuild_meta_json();
        self.sync_live_buffers(0);
    }

    fn step_frame(&mut self, cycles: u32, dt_s: f32) {
        let cyc = cycles.min(20_000);
        self.sim.clear_block_toggles();
        let before_toggles = self.sim.total_toggles;

        for _ in 0..cyc {
            self.cpu
                .step_fast_instrumented(&mut self.sim, &self.rom, self.buttons);
            self.total_cycles += 1;
        }
        let frame_toggles = self.sim.total_toggles.saturating_sub(before_toggles);

        // Update smoothed per-block switching activity (0..1) for live glowing die & wire pulses
        let cyc_f = (cyc.max(1)) as f64;
        for (i, blk) in self.topo.blocks.iter().enumerate() {
            let t_per_cyc = self.sim.block_toggles[i] as f64 / cyc_f;
            let norm = (t_per_cyc / (blk.transistors().max(1) as f64 * 0.45)).clamp(0.0, 1.0) as f32;
            self.block_activity[i] = self.block_activity[i] * 0.65 + norm * 0.35;
        }

        // Advance real 2D silicon die thermal diffusion & cooling model
        self.thermal
            .step(&self.topo, &self.sim.block_toggles, cyc as u64, dt_s as f64);

        self.sync_live_buffers(frame_toggles);
    }

    fn sync_live_buffers(&mut self, frame_toggles: u64) {
        let snap = self.cpu.snapshot_fast(&self.sim);
        self.ram_buf = snap.ram;
        self.regs_buf[0] = snap.regs[0];
        self.regs_buf[1] = snap.regs[1];
        self.regs_buf[2] = snap.regs[2];
        self.regs_buf[3] = snap.regs[3];
        self.regs_buf[4] = snap.pc;
        self.regs_buf[5] = snap.halted as u8;
        self.regs_buf[6] = (snap.flags.0 as u8)
            | ((snap.flags.1 as u8) << 1)
            | ((snap.flags.2 as u8) << 2)
            | ((snap.flags.3 as u8) << 3);
        let cur_word = self.rom.get(snap.pc as usize).copied().unwrap_or(0xF000);
        self.regs_buf[7] = ((cur_word >> 12) & 0xF) as u8;

        let gate_ps = self.report.gate_delay_ps(self.topo.node);
        let wire_ps = self.topo.critical_wire_delay_ps();
        let fmax = self.report.estimated_fmax_mhz(self.topo.node, wire_ps);

        self.metrics_buf[0] = self.total_cycles as f32;
        self.metrics_buf[1] = (self.sim.total_toggles as f64 / 1e6) as f32;
        self.metrics_buf[2] = self.thermal.peak_temp_c as f32;
        self.metrics_buf[3] = self.thermal.avg_temp_c as f32;
        self.metrics_buf[4] = self.thermal.dynamic_power_mw as f32;
        self.metrics_buf[5] = self.thermal.leakage_power_mw as f32;
        self.metrics_buf[6] = self.thermal.total_power_mw as f32;
        self.metrics_buf[7] = self.thermal.effective_freq_mhz as f32;
        self.metrics_buf[8] = if self.thermal.throttled { 1.0 } else { 0.0 };
        self.metrics_buf[9] = self.thermal.peak_power_density_w_cm2 as f32;
        self.metrics_buf[10] = gate_ps as f32;
        self.metrics_buf[11] = self.topo.max_lightspeed_ps as f32;
        self.metrics_buf[12] = self.topo.max_rc_wire_ps as f32;
        self.metrics_buf[13] = fmax as f32;
        self.metrics_buf[14] = self.topo.node.lightspeed_um_per_ps() as f32;
        self.metrics_buf[15] = frame_toggles as f32;
    }

    fn rebuild_meta_json(&mut self) {
        let mut j = String::with_capacity(8192);
        let _ = write!(
            j,
            "{{\"name\":\"{}\",\"node\":\"{}\",\"node_id\":{},\"feature_nm\":{:.1},\"transistors\":{},\"pmos\":{},\"nmos\":{},\"nets\":{},\"cccs\":{},\"latches\":{},\"erc_pass\":{},\"critical_stages\":{},\"die_w_um\":{:.2},\"die_h_um\":{:.2},\"area_um2\":{:.2},\"longest_wire_um\":{:.2},\"total_wire_um\":{:.1},\"lightspeed_um_ps\":{:.2},\"lightspeed_horizon_1ghz_mm\":{:.2},\"program_id\":{},",
            self.cpu.circuit.name,
            self.topo.node.name,
            self.topo.node.id,
            self.topo.node.feature_nm,
            self.report.total_transistors,
            self.report.pmos_count,
            self.report.nmos_count,
            self.report.total_nets,
            self.report.ccc_count,
            self.report.stateful_scc_count,
            self.report.erc_passed(),
            self.report.critical_depth_stages,
            self.topo.die_w_um,
            self.topo.die_h_um,
            self.topo.total_area_um2,
            self.topo.longest_wire_um,
            self.topo.total_wire_length_um,
            self.topo.node.lightspeed_um_per_ps(),
            self.topo.lightspeed_horizon_1ghz_mm,
            self.program_id,
        );

        j.push_str("\"blocks\":[");
        for (i, b) in self.topo.blocks.iter().enumerate() {
            if i > 0 {
                j.push(',');
            }
            let _ = write!(
                j,
                "{{\"id\":{},\"name\":\"{}\",\"pmos\":{},\"nmos\":{},\"x\":{:.3},\"y\":{:.3},\"w\":{:.3},\"h\":{:.3},\"area\":{:.2}}}",
                b.id, b.name, b.pmos, b.nmos, b.x_um, b.y_um, b.w_um, b.h_um, b.area_um2
            );
        }

        j.push_str("],\"links\":[");
        for (i, l) in self.topo.links.iter().enumerate() {
            if i > 0 {
                j.push(',');
            }
            let _ = write!(
                j,
                "{{\"src\":{},\"dst\":{},\"wires\":{},\"len_um\":{:.2},\"c_ps\":{:.4},\"rc_ps\":{:.4},\"tot_ps\":{:.4}}}",
                l.src_block, l.dst_block, l.wire_count, l.manhattan_um, l.lightspeed_ps, l.rc_delay_ps, l.total_delay_ps
            );
        }

        j.push_str("],\"rom\":[");
        for (i, &w) in self.rom.iter().enumerate() {
            if i > 0 {
                j.push(',');
            }
            let _ = write!(j, "\"{:02}: {}\"", i, disassemble(w));
        }
        j.push_str("]}");

        self.meta_json = j.into_bytes();
    }
}

thread_local! {
    static APP: RefCell<Option<WasmSiliconApp>> = const { RefCell::new(None) };
}

fn with_app<R>(f: impl FnOnce(&mut WasmSiliconApp) -> R) -> R {
    APP.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let app = borrow.get_or_insert_with(WasmSiliconApp::new);
        f(app)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_init() {
    with_app(|_| {});
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_load_program(program_id: u32) {
    with_app(|a| a.load_program(program_id));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_reset() {
    with_app(|a| a.reset());
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_buttons(mask: u32) {
    with_app(|a| a.buttons = mask as u8);
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_process_node(node_id: u32) {
    with_app(|a| {
        let scale = a.routing_scale;
        a.rebuild_topology(ProcessNode::from_id(node_id as u8), scale);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_routing_scale(scale: f32) {
    with_app(|a| {
        let node = a.topo.node;
        a.rebuild_topology(node, scale as f64);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_cooling(cooling_id: u32) {
    with_app(|a| a.thermal.cooling = CoolingSystem::from_id(cooling_id as u8));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_target_freq_mhz(mhz: f32) {
    with_app(|a| a.thermal.target_freq_mhz = (mhz as f64).clamp(10.0, 8000.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_ambient_c(c: f32) {
    with_app(|a| a.thermal.ambient_c = (c as f64).clamp(-40.0, 75.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_step_frame(cycles: u32, dt_s: f32) {
    with_app(|a| a.step_frame(cycles, dt_s));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_meta_json_ptr() -> *const u8 {
    with_app(|a| a.meta_json.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_meta_json_len() -> u32 {
    with_app(|a| a.meta_json.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_thermal_ptr() -> *const f32 {
    with_app(|a| a.thermal.temp_c.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_thermal_w() -> u32 {
    THERMAL_W as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_thermal_h() -> u32 {
    THERMAL_H as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_block_activity_ptr() -> *const f32 {
    with_app(|a| a.block_activity.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_block_count() -> u32 {
    with_app(|a| a.block_activity.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_ram_ptr() -> *const u8 {
    with_app(|a| a.ram_buf.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_regs_ptr() -> *const u8 {
    with_app(|a| a.regs_buf.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_metrics_ptr() -> *const f32 {
    with_app(|a| a.metrics_buf.as_ptr())
}
