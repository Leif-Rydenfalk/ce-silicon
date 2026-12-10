//! Zero-dependency WebAssembly (`wasm32-unknown-unknown`) Sign-Off & 3D Architecture Engine.
//! Runs ALL 5 real-transistor architectures live in the browser with 3D multi-tier thermal physics,
//! physical cooling topology, ASML UV/EUV lithography, PVT + IR-Drop sign-off, SAT formal proof,
//! Monte Carlo defect harvesting, and industry hardware comparisons!

use silicon_core::prelude::*;
use silicon_cpu::{
    program_fibonacci, Brain3DCheckerboard, CenterMemChip, MiniGpu64, MiniIntelCore, MiniNvidiaSm,
    MiniTpu3D, SiCore64, SiCore8, SiCoreAttnCore, SiCoreAudioCodecTile, SiCoreBioBciTile, SiCoreClusterOpticTile,
    SiCoreCompressLzTile, SiCoreEdge30,
    SiCoreDspRadarTile, SiCoreEvMotorFocTile, SiCoreFinHftTile, SiCoreGenomeAlignTile, SiCoreGraphGnnTile, SiCoreKvCompressTile, SiCoreMemPhyTile, SiCoreNetPacketTile, SiCorePageMmuTile, SiCorePqcKyberTile, SiCoreQuantumQecTile, SiCoreRagVectorTile,
    SiCoreRoboticsSlamTile, SiCoreRoboticsVlaTile, SiCoreRoPEQKTile, SiCoreSatGnssTile,
    SiCoreSecurityTeeTile, SiCoreSoCCtrlTile, SiCoreSpecDecodeTile, SiCoreSqlOlapsTile, SiCoreSsmMambaTile,
    SiCoreTokenGenTile, SiCoreTransformerTile, SiCoreVideoCodecTile, SiCoreVisionPatchTile, SiCoreZeroMulFabric4,
    SiCoreZeroMulNormBlock, SiCoreZeroMulTrainTile, WavePipeChip,
};
use silicon_std::prelude::{HalfAdder, RippleAdder, or2};
use std::cell::RefCell;
use std::fmt::Write as _;

const GRID_W: usize = 16;
const GRID_H: usize = 12;

enum ActiveChip {
    Brain(Brain3DCheckerboard),
    Tpu(MiniTpu3D),
    Wave(WavePipeChip),
    Center(CenterMemChip),
    Cpu(SiCore8, Vec<u16>),
    IntelVCache(MiniIntelCore),
    NvidiaSm(MiniNvidiaSm),
    Cpu64(SiCore64),
    Gpu64(MiniGpu64),
    Edge30(SiCoreEdge30),
    AttnCore(SiCoreAttnCore),
    TransformerTile(SiCoreTransformerTile),
    RopeQkTile(SiCoreRoPEQKTile),
    ZeroMulNorm(SiCoreZeroMulNormBlock),
    ZeroMulTrain(SiCoreZeroMulTrainTile),
    TokenGen(SiCoreTokenGenTile),
    ZeroMulFabric4(SiCoreZeroMulFabric4),
    SpecDecode(SiCoreSpecDecodeTile),
    KvCompress(SiCoreKvCompressTile),
    SoCCtrl(SiCoreSoCCtrlTile),
    MemPhy(SiCoreMemPhyTile),
    PageMmu(SiCorePageMmuTile),
    SsmMamba(SiCoreSsmMambaTile),
    ClusterOptic(SiCoreClusterOpticTile),
    VisionPatch(SiCoreVisionPatchTile),
    SecurityTee(SiCoreSecurityTeeTile),
    AudioCodec(SiCoreAudioCodecTile),
    RoboticsVla(SiCoreRoboticsVlaTile),
    RagVector(SiCoreRagVectorTile),
    GraphGnn(SiCoreGraphGnnTile),
    DspRadar(SiCoreDspRadarTile),
    GenomeAlign(SiCoreGenomeAlignTile),
    PqcKyber(SiCorePqcKyberTile),
    VideoCodec(SiCoreVideoCodecTile),
    FinHft(SiCoreFinHftTile),
    CompressLz(SiCoreCompressLzTile),
    RoboticsSlam(SiCoreRoboticsSlamTile),
    NetPacket(SiCoreNetPacketTile),
    SqlOlap(SiCoreSqlOlapsTile),
    QuantumQec(SiCoreQuantumQecTile),
    BioBci(SiCoreBioBciTile),
    SatGnss(SiCoreSatGnssTile),
    EvMotorFoc(SiCoreEvMotorFocTile),
}

struct SignOffWasmApp {
    arch_id: u32,
    chip: ActiveChip,
    report: SiliconReport,
    foundry: FoundrySpec,
    scanner: LithographyScanner,
    cooling_loc: CoolingLocation3D,
    routing_scale: f64,
    topo: Topology3D,
    sim: FastSiliconSim,
    thermal: Thermal3DEngine,
    sat_proof: FormalEquivReport,
    defects: DefectCampaignReport,
    total_cycles: u64,
    step_seed: u8,
    block_activity: Vec<f32>,
    metrics_buf: [f32; 16],
    meta_json: Vec<u8>,
}

impl SignOffWasmApp {
    fn new() -> Self {
        let sat_proof = run_quick_sat_proof();
        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let scanner = LithographyScanner::ASML_NXE_3800E_EUV;
        let cooling_loc = CoolingLocation3D::InterTierMicrochannels;
        Self::build_for(0, foundry, scanner, cooling_loc, 2.0, 1800.0, 25.0, sat_proof)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_for(
        arch_id: u32,
        foundry: FoundrySpec,
        scanner: LithographyScanner,
        cooling_loc: CoolingLocation3D,
        routing_scale: f64,
        target_mhz: f64,
        ambient_c: f64,
        sat_proof: FormalEquivReport,
    ) -> Self {
        let chip = match arch_id {
            0 => ActiveChip::Brain(Brain3DCheckerboard::build()),
            1 => ActiveChip::Tpu(MiniTpu3D::build()),
            2 => ActiveChip::Wave(WavePipeChip::build()),
            3 => ActiveChip::Center(CenterMemChip::build()),
            4 => ActiveChip::Cpu(SiCore8::build(), program_fibonacci()),
            5 => ActiveChip::IntelVCache(MiniIntelCore::build()),
            6 => ActiveChip::NvidiaSm(MiniNvidiaSm::build()),
            7 => ActiveChip::Cpu64(SiCore64::build()),
            8 => ActiveChip::Gpu64(MiniGpu64::build()),
            9 => ActiveChip::Edge30(SiCoreEdge30::build()),
            10 => ActiveChip::AttnCore(SiCoreAttnCore::build()),
            11 => ActiveChip::TransformerTile(SiCoreTransformerTile::build()),
            12 => ActiveChip::RopeQkTile(SiCoreRoPEQKTile::build()),
            13 => ActiveChip::ZeroMulNorm(SiCoreZeroMulNormBlock::build()),
            14 => ActiveChip::ZeroMulTrain(SiCoreZeroMulTrainTile::build()),
            15 => ActiveChip::TokenGen(SiCoreTokenGenTile::build()),
            16 => ActiveChip::ZeroMulFabric4(SiCoreZeroMulFabric4::build()),
            17 => ActiveChip::SpecDecode(SiCoreSpecDecodeTile::build()),
            18 => ActiveChip::KvCompress(SiCoreKvCompressTile::build()),
            19 => ActiveChip::SoCCtrl(SiCoreSoCCtrlTile::build()),
            20 => ActiveChip::MemPhy(SiCoreMemPhyTile::build()),
            21 => ActiveChip::PageMmu(SiCorePageMmuTile::build()),
            22 => ActiveChip::SsmMamba(SiCoreSsmMambaTile::build()),
            23 => ActiveChip::ClusterOptic(SiCoreClusterOpticTile::build()),
            24 => ActiveChip::VisionPatch(SiCoreVisionPatchTile::build()),
            25 => ActiveChip::SecurityTee(SiCoreSecurityTeeTile::build()),
            26 => ActiveChip::AudioCodec(SiCoreAudioCodecTile::build()),
            27 => ActiveChip::RoboticsVla(SiCoreRoboticsVlaTile::build()),
            28 => ActiveChip::RagVector(SiCoreRagVectorTile::build()),
            29 => ActiveChip::GraphGnn(SiCoreGraphGnnTile::build()),
            30 => ActiveChip::DspRadar(SiCoreDspRadarTile::build()),
            31 => ActiveChip::GenomeAlign(SiCoreGenomeAlignTile::build()),
            32 => ActiveChip::PqcKyber(SiCorePqcKyberTile::build()),
            33 => ActiveChip::VideoCodec(SiCoreVideoCodecTile::build()),
            34 => ActiveChip::FinHft(SiCoreFinHftTile::build()),
            35 => ActiveChip::CompressLz(SiCoreCompressLzTile::build()),
            36 => ActiveChip::RoboticsSlam(SiCoreRoboticsSlamTile::build()),
            37 => ActiveChip::NetPacket(SiCoreNetPacketTile::build()),
            38 => ActiveChip::SqlOlap(SiCoreSqlOlapsTile::build()),
            39 => ActiveChip::QuantumQec(SiCoreQuantumQecTile::build()),
            40 => ActiveChip::BioBci(SiCoreBioBciTile::build()),
            41 => ActiveChip::SatGnss(SiCoreSatGnssTile::build()),
            _ => ActiveChip::EvMotorFoc(SiCoreEvMotorFocTile::build()),
        };

        let (circuit, topo, spare_budget) = match &chip {
            ActiveChip::Brain(b) => (&b.circuit, b.topology3d(foundry, routing_scale), 20.0),
            ActiveChip::Tpu(t) => (&t.circuit, t.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::Wave(w) => (&w.circuit, w.topology3d(foundry, routing_scale), 16.0),
            ActiveChip::Center(c) => (&c.circuit, c.topology3d(foundry, routing_scale), 0.0),
            ActiveChip::Cpu(c, _) => (&c.circuit, c.topology3d(foundry, routing_scale), 0.0),
            ActiveChip::IntelVCache(i) => (&i.circuit, i.topology3d_vcache(foundry, routing_scale), 0.0),
            ActiveChip::NvidiaSm(n) => (&n.circuit, n.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::Cpu64(c) => (&c.circuit, c.topology3d(foundry, routing_scale), 0.0),
            ActiveChip::Gpu64(g) => (&g.circuit, g.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::Edge30(e) => (&e.circuit, e.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::AttnCore(a) => (&a.circuit, a.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::TransformerTile(t) => (&t.circuit, t.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::RopeQkTile(r) => (&r.circuit, r.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::ZeroMulNorm(z) => (&z.circuit, z.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::ZeroMulTrain(z) => (&z.circuit, z.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::TokenGen(t) => (&t.circuit, t.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::ZeroMulFabric4(f) => (&f.circuit, f.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SpecDecode(s) => (&s.circuit, s.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::KvCompress(k) => (&k.circuit, k.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SoCCtrl(c) => (&c.circuit, c.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::MemPhy(m) => (&m.circuit, m.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::PageMmu(p) => (&p.circuit, p.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SsmMamba(s) => (&s.circuit, s.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::ClusterOptic(c) => (&c.circuit, c.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::VisionPatch(v) => (&v.circuit, v.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SecurityTee(s) => (&s.circuit, s.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::AudioCodec(a) => (&a.circuit, a.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::RoboticsVla(r) => (&r.circuit, r.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::RagVector(g) => (&g.circuit, g.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::GraphGnn(g) => (&g.circuit, g.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::DspRadar(d) => (&d.circuit, d.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::GenomeAlign(g) => (&g.circuit, g.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::PqcKyber(p) => (&p.circuit, p.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::VideoCodec(v) => (&v.circuit, v.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::FinHft(h) => (&h.circuit, h.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::CompressLz(c) => (&c.circuit, c.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::RoboticsSlam(r) => (&r.circuit, r.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::NetPacket(n) => (&n.circuit, n.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SqlOlap(q) => (&q.circuit, q.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::QuantumQec(q) => (&q.circuit, q.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::BioBci(b) => (&b.circuit, b.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::SatGnss(g) => (&g.circuit, g.topology3d(foundry, routing_scale), 12.5),
            ActiveChip::EvMotorFoc(f) => (&f.circuit, f.topology3d(foundry, routing_scale), 12.5),
        };

        let report = analyze_silicon(circuit);
        let compiled = CompiledSilicon::compile_with_blocks(
            circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("Compile failed");

        // Fast browser-side Monte Carlo defect & NVIDIA-style tile-harvesting study (120 scenarios!)
        let defects = run_defect_campaign(&report.name, &compiled, spare_budget, |_f, per_blk| {
            let exact = per_blk.iter().all(|&c| c == 0);
            let good = per_blk.iter().filter(|&&c| c == 0).count();
            (exact, good as f64 / per_blk.len().max(1) as f64)
        });

        let mut sim = FastSiliconSim::from_compiled(compiled);
        init_chip_sim(&chip, &mut sim);

        let mut thermal = Thermal3DEngine::new(&topo, GRID_W, GRID_H);
        thermal.cooling_loc = cooling_loc;
        thermal.target_freq_mhz = target_mhz;
        thermal.effective_freq_mhz = target_mhz;
        thermal.ambient_c = ambient_c;

        let block_activity = vec![0.0f32; topo.blocks.len()];
        let mut app = Self {
            arch_id,
            chip,
            report,
            foundry,
            scanner,
            cooling_loc,
            routing_scale,
            topo,
            sim,
            thermal,
            sat_proof,
            defects,
            total_cycles: 0,
            step_seed: 1,
            block_activity,
            metrics_buf: [0.0; 16],
            meta_json: Vec::new(),
        };
        app.step_frame(12, 0.05);
        app.rebuild_meta_json();
        app
    }

    fn circuit_ref(&self) -> &Circuit {
        match &self.chip {
            ActiveChip::Brain(b) => &b.circuit,
            ActiveChip::Tpu(t) => &t.circuit,
            ActiveChip::Wave(w) => &w.circuit,
            ActiveChip::Center(c) => &c.circuit,
            ActiveChip::Cpu(c, _) => &c.circuit,
            ActiveChip::IntelVCache(i) => &i.circuit,
            ActiveChip::NvidiaSm(n) => &n.circuit,
            ActiveChip::Cpu64(c) => &c.circuit,
            ActiveChip::Gpu64(g) => &g.circuit,
            ActiveChip::Edge30(e) => &e.circuit,
            ActiveChip::AttnCore(a) => &a.circuit,
            ActiveChip::TransformerTile(t) => &t.circuit,
            ActiveChip::RopeQkTile(r) => &r.circuit,
            ActiveChip::ZeroMulNorm(z) => &z.circuit,
            ActiveChip::ZeroMulTrain(z) => &z.circuit,
            ActiveChip::TokenGen(t) => &t.circuit,
            ActiveChip::ZeroMulFabric4(f) => &f.circuit,
            ActiveChip::SpecDecode(s) => &s.circuit,
            ActiveChip::KvCompress(k) => &k.circuit,
            ActiveChip::SoCCtrl(c) => &c.circuit,
            ActiveChip::MemPhy(m) => &m.circuit,
            ActiveChip::PageMmu(p) => &p.circuit,
            ActiveChip::SsmMamba(s) => &s.circuit,
            ActiveChip::ClusterOptic(c) => &c.circuit,
            ActiveChip::VisionPatch(v) => &v.circuit,
            ActiveChip::SecurityTee(s) => &s.circuit,
            ActiveChip::AudioCodec(a) => &a.circuit,
            ActiveChip::RoboticsVla(r) => &r.circuit,
            ActiveChip::RagVector(g) => &g.circuit,
            ActiveChip::GraphGnn(g) => &g.circuit,
            ActiveChip::DspRadar(d) => &d.circuit,
            ActiveChip::GenomeAlign(g) => &g.circuit,
            ActiveChip::PqcKyber(p) => &p.circuit,
            ActiveChip::VideoCodec(v) => &v.circuit,
            ActiveChip::FinHft(h) => &h.circuit,
            ActiveChip::CompressLz(c) => &c.circuit,
            ActiveChip::RoboticsSlam(r) => &r.circuit,
            ActiveChip::NetPacket(n) => &n.circuit,
            ActiveChip::SqlOlap(q) => &q.circuit,
            ActiveChip::QuantumQec(q) => &q.circuit,
            ActiveChip::BioBci(b) => &b.circuit,
            ActiveChip::SatGnss(g) => &g.circuit,
            ActiveChip::EvMotorFoc(f) => &f.circuit,
        }
    }

    fn step_frame(&mut self, cycles: u32, dt_s: f32) {
        let cyc = cycles.clamp(1, 200);
        self.sim.clear_block_toggles();
        let before = self.sim.total_toggles;

        for _ in 0..cyc {
            self.step_seed = self.step_seed.wrapping_add(7);
            let s = self.step_seed;
            match &self.chip {
                ActiveChip::Brain(b) => {
                    let stim = 0x55u8.rotate_left((s & 7) as u32) | 0x0F;
                    let _ = b.step_brain(&mut self.sim, stim, s & 63, 10 + (s & 5), true);
                }
                ActiveChip::Tpu(t) => {
                    let _ = t.step_inference(
                        &mut self.sim,
                        [s.wrapping_mul(3) & 15, (s ^ 0x5A) & 15],
                        true,
                    );
                }
                ActiveChip::Wave(w) => {
                    let _ = w.step_wave(&mut self.sim, s, true);
                }
                ActiveChip::Center(c) => {
                    let _ = c.step_fast(&mut self.sim, s & 15, (s & 1) != 0, (s & 2) != 0, s, (s >> 2) & 3, true);
                }
                ActiveChip::Cpu(c, rom) => {
                    if self.sim.get(c.halted) {
                        c.reset_fast(&mut self.sim);
                    }
                    c.step_fast_instrumented(&mut self.sim, rom, 0);
                }
                ActiveChip::IntelVCache(i) => {
                    self.sim.set_bus(i.simd_a0, s as u64);
                    self.sim.set_bus(i.simd_b0, s.wrapping_mul(3) as u64);
                    self.sim.set_bus(i.simd_a1, (s ^ 0x55) as u64);
                    self.sim.set_bus(i.simd_b1, (s.wrapping_add(11)) as u64);
                    self.sim.set_bus(i.alu_op, (s & 7) as u64);
                    self.sim.set_bus(i.mem_addr, (s & 63) as u64);
                    self.sim.set_bus(i.cache_wdata, s as u64);
                    self.sim.set_input(i.l1_we, (s & 1) != 0);
                    self.sim.set_input(i.l2_we, (s & 3) == 0);
                    self.sim.set_input(i.l3_we, (s & 7) == 0);
                    self.sim.set_input(i.bpu_update_en, true);
                    self.sim.set_input(i.bpu_actual_taken, (s & 2) != 0);
                    self.sim.set_bus(i.noc_inject_en, 0b0101);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(i.clk);
                }
                ActiveChip::NvidiaSm(n) => {
                    let _ = n.step_warp(
                        &mut self.sim,
                        silicon_cpu::SM_OP_ADD,
                        0b1111,
                        [s, s.wrapping_add(1), s.wrapping_add(2), s.wrapping_add(3)],
                        true,
                        true,
                    );
                }
                ActiveChip::Cpu64(c) => {
                    self.sim.set_bus(c.instr, silicon_cpu::enc64(silicon_cpu::Op64::Add, 0, 1, 0) as u64);
                    self.sim.set_bus(c.fp8_a, 0x3C);
                    self.sim.set_bus(c.fp8_b, 0x40);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(c.clk);
                }
                ActiveChip::Gpu64(g) => {
                    self.sim.set_bus(g.op, (s & 7) as u64);
                    self.sim.set_bus(g.warp_mask, 0b11);
                    self.sim.set_input(g.load_b, (s & 3) == 0);
                    self.sim.set_bus(g.in_lanes[0], (s as u64) << 32 | (s as u64));
                    self.sim.set_bus(g.in_lanes[1], (s as u64) << 24 | 0x55);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(g.clk);
                }
                ActiveChip::Edge30(e) => {
                    for i in 0..4 {
                        self.sim.set_bus(e.act_west[i], s.wrapping_add((i as u8) * 19) as u64);
                        self.sim.set_bus(e.router_scores[i], (s.wrapping_mul((i as u8) + 3)) as u64);
                    }
                    self.sim.set_input(e.kv_we, (s & 3) == 0);
                    self.sim.set_bus(e.kv_waddr, (s & 3) as u64);
                    self.sim.set_bus(e.kv_wdata, s as u64);
                    self.sim.set_bus(e.kv_raddr_a, ((s >> 1) & 3) as u64);
                    self.sim.set_bus(e.kv_raddr_b, ((s >> 2) & 3) as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(e.clk);
                }
                ActiveChip::AttnCore(a) => {
                    self.sim.set_bus(a.causal_mask, 0b0111 | (((s & 1) as u64) << 3));
                    for k in 0..4 {
                        self.sim.set_bus(a.scores[k], s.wrapping_add((k as u8) * 11) as u64);
                        for d in 0..4 {
                            self.sim.set_bus(a.v_in[d][k], s.wrapping_mul((d as u8) + 2).wrapping_add(k as u8) as u64);
                        }
                    }
                    self.sim.set_input(a.kv_we, (s & 3) == 0);
                    self.sim.set_bus(a.kv_waddr, (s & 3) as u64);
                    self.sim.set_bus(a.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(a.clk);
                }
                ActiveChip::TransformerTile(t) => {
                    self.sim.set_bus(t.causal_mask, 0b0111);
                    for i in 0..4 {
                        self.sim.set_bus(t.x_in[i], s.wrapping_add((i as u8) * 7) as u64);
                        self.sim.set_bus(t.attn_scores[i], s.wrapping_add((i as u8) * 9) as u64);
                        self.sim.set_bus(t.moe_scores[i], s.wrapping_mul((i as u8) + 5) as u64);
                        for k in 0..4 {
                            self.sim.set_bus(t.v_in[i][k], s.wrapping_add((i as u8 * 4 + k as u8) * 3) as u64);
                        }
                    }
                    self.sim.set_input(t.kv_we, (s & 3) == 0);
                    self.sim.set_bus(t.kv_waddr, (s & 3) as u64);
                    self.sim.set_bus(t.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(t.clk);
                }
                ActiveChip::RopeQkTile(r) => {
                    let is_k = (s & 3) == 0;
                    self.sim.set_input(r.k_we, is_k);
                    self.sim.set_bus(r.k_waddr, ((s >> 2) & 3) as u64);
                    self.sim.set_bus(r.pos_q_lo, (s & 31) as u64);
                    self.sim.set_bus(r.pos_q_hi, (s.wrapping_add(7) & 31) as u64);
                    self.sim.set_bus(r.pos_k_lo, (s.wrapping_add(3) & 31) as u64);
                    self.sim.set_bus(r.pos_k_hi, (s.wrapping_add(11) & 31) as u64);
                    self.sim.set_bus(r.causal_mask, 0b0111);
                    for d in 0..4 {
                        self.sim.set_bus(r.q_in[d], s.wrapping_add((d as u8) * 17) as u64);
                        self.sim.set_bus(r.k_in[d], s.wrapping_add((d as u8) * 13) as u64);
                        self.sim.set_bus(r.x_in[d], s.wrapping_add((d as u8) * 5) as u64);
                        for k in 0..4 {
                            self.sim.set_bus(r.v_in[d][k], s.wrapping_add((d as u8 * 4 + k as u8) * 3) as u64);
                        }
                    }
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(r.clk);
                }
                ActiveChip::ZeroMulNorm(z) => {
                    for i in 0..4 {
                        self.sim.set_bus(z.x_in[i], s.wrapping_add((i as u8) * 19) as u64);
                        self.sim.set_bus(z.moe_scores[i], s.wrapping_mul((i as u8) + 3) as u64);
                    }
                    self.sim.set_input(z.kv_we, (s & 3) == 0);
                    self.sim.set_bus(z.kv_waddr, (s & 3) as u64);
                    self.sim.set_bus(z.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(z.clk);
                }
                ActiveChip::ZeroMulTrain(z) => {
                    let do_upd = (s & 7) == 0;
                    self.sim.set_input(z.bwd_mode, do_upd);
                    self.sim.set_input(z.update_en, do_upd);
                    for i in 0..4 {
                        self.sim.set_bus(z.x_in[i], s.wrapping_add((i as u8) * 17) as u64);
                        self.sim.set_bus(z.dy_in[i], s.wrapping_add((i as u8) * 11) as u64);
                    }
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(z.clk);
                }
                ActiveChip::TokenGen(t) => {
                    for i in 0..4 {
                        self.sim.set_bus(t.h_in[i], s.wrapping_add((i as u8) * 23) as u64);
                    }
                    self.sim.set_bus(t.temp_sel, (s & 3) as u64);
                    self.sim.set_input(t.step_tok, (s & 3) == 0);
                    self.sim.set_input(t.kv_we, (s & 3) == 0);
                    self.sim.set_bus(t.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(t.clk);
                }
                ActiveChip::ZeroMulFabric4(f) => {
                    for r in 0..4 {
                        self.sim.set_input(f.tile_req[r], ((s >> r) & 1) != 0);
                        self.sim.set_input(f.ring_fwd_en[r], true);
                        self.sim.set_input(f.diag_fwd_en[r], (s & 2) != 0);
                        self.sim.set_bus(f.tile_dst[r], ((r as u8 + s) & 3) as u64);
                        for i in 0..4 {
                            self.sim.set_bus(f.tile_in[r][i], s.wrapping_add((r as u8) * 19 + (i as u8) * 7) as u64);
                        }
                    }
                    self.sim.set_input(f.all_reduce_en, (s & 4) != 0);
                    self.sim.set_input(f.step_tok, (s & 7) == 0);
                    self.sim.set_bus(f.win_tok_id, (s & 1) as u64);
                    self.sim.set_input(f.sram_we, (s & 3) == 0);
                    self.sim.set_bus(f.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(f.clk);
                }
                ActiveChip::SpecDecode(sp) => {
                    for i in 0..4 {
                        self.sim.set_bus(sp.h_in[i], s.wrapping_add((i as u8) * 17) as u64);
                        self.sim.set_bus(sp.draft_tok[i], ((s + i as u8) & 7) as u64);
                        self.sim.set_bus(sp.target_tok[i], ((s + i as u8) & 7) as u64);
                        self.sim.set_bus(sp.target_logit[i], s.wrapping_add(16) as u64);
                    }
                    self.sim.set_input(sp.strict_mode, (s & 1) != 0);
                    self.sim.set_input(sp.spec_step_en, (s & 3) != 0);
                    self.sim.set_input(sp.commit_en, (s & 3) == 0);
                    self.sim.set_bus(sp.bonus_tok, (s & 7) as u64);
                    self.sim.set_input(sp.kv_we, (s & 3) == 0);
                    self.sim.set_bus(sp.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sp.clk);
                }
                ActiveChip::KvCompress(kv) => {
                    for i in 0..4 {
                        self.sim.set_bus(kv.kv_in[i], s.wrapping_add((i as u8) * 29) as u64);
                        self.sim.set_bus(kv.attn_hit[i], ((s + i as u8) & 15) as u64);
                    }
                    self.sim.set_input(kv.sink_lock, true);
                    self.sim.set_input(kv.use_evict_slot, true);
                    self.sim.set_input(kv.kv_push, (s & 3) == 0);
                    self.sim.set_input(kv.attn_update, (s & 1) != 0);
                    self.sim.set_bus(kv.rslot, (s & 3) as u64);
                    self.sim.set_bus(kv.init_imp, 16);
                    self.sim.set_input(kv.meta_we, (s & 3) == 0);
                    self.sim.set_bus(kv.meta_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(kv.clk);
                }
                ActiveChip::SoCCtrl(sc) => {
                    self.sim.set_input(sc.cmd_enq, (s & 3) == 0);
                    self.sim.set_input(sc.cmd_deq, (s & 3) == 2);
                    self.sim.set_bus(sc.cmd_in, ((s as u64) << 8) | (s.wrapping_mul(5) as u64));
                    self.sim.set_input(sc.dma_start, (s & 7) == 0);
                    self.sim.set_bus(sc.dma_base, ((s as u64) & 0xF) << 8);
                    self.sim.set_bus(sc.dma_stride, 0x20);
                    self.sim.set_bus(sc.dma_burst_len, 4);
                    self.sim.set_bus(sc.tile_done, (1u64 << (s & 3)) | 1);
                    self.sim.set_bus(sc.fault_mask, 0b1000);
                    self.sim.set_bus(sc.tmr_a, s as u64);
                    self.sim.set_bus(sc.tmr_b, s.wrapping_add(17) as u64);
                    self.sim.set_input(sc.tmr_sub, (s & 4) != 0);
                    self.sim.set_input(sc.tmr_f0, (s & 8) != 0);
                    self.sim.set_input(sc.desc_we, (s & 3) == 0);
                    self.sim.set_bus(sc.desc_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sc.clk);
                }
                ActiveChip::MemPhy(mp) => {
                    self.sim.set_bus(mp.tx_data, s as u64);
                    let fault = if (s & 3) == 0 { 1u64 << ((s >> 2) % 13) } else { 0 };
                    self.sim.set_bus(mp.wire_fault_mask, fault);
                    self.sim.set_bus(mp.ucie_flit, ((s as u64) << 8) | (s.wrapping_mul(7) as u64));
                    self.sim.set_bus(mp.ucie_rx_crc, s as u64);
                    self.sim.set_input(mp.req_valid, true);
                    self.sim.set_bus(mp.bank_sel, (s & 3) as u64);
                    self.sim.set_bus(mp.req_row, ((s >> 2) & 15) as u64);
                    self.sim.set_input(mp.temp_hot, false);
                    self.sim.set_input(mp.sram_we, (s & 3) == 0);
                    self.sim.set_bus(mp.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(mp.clk);
                }
                ActiveChip::PageMmu(pm) => {
                    self.sim.set_bus(pm.x_in[0], s as u64);
                    self.sim.set_bus(pm.x_in[1], if (s & 1) != 0 { 0 } else { s.wrapping_add(11) as u64 });
                    self.sim.set_bus(pm.x_in[2], s.wrapping_mul(3) as u64);
                    self.sim.set_bus(pm.x_in[3], if (s & 2) != 0 { 0 } else { s.wrapping_add(23) as u64 });
                    self.sim.set_input(pm.cam_insert_en, (s & 7) == 0);
                    self.sim.set_bus(pm.cam_insert_slot, ((s >> 3) & 3) as u64);
                    self.sim.set_bus(pm.cam_insert_hash, s as u64);
                    self.sim.set_bus(pm.cam_insert_page, (s & 63) as u64);
                    self.sim.set_bus(pm.cam_lookup_hash, s as u64);
                    self.sim.set_input(pm.admit_en, (s & 3) == 0);
                    self.sim.set_input(pm.admit_is_prefill, (s & 4) != 0);
                    self.sim.set_bus(pm.admit_len, 3);
                    self.sim.set_input(pm.step_done, (s & 1) != 0);
                    self.sim.set_input(pm.pt_we, (s & 3) == 0);
                    self.sim.set_bus(pm.pt_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(pm.clk);
                }
                ActiveChip::SsmMamba(sm) => {
                    for i in 0..4 {
                        self.sim.set_bus(sm.x_in[i], s.wrapping_add((i as u8) * 19) as u64);
                        self.sim.set_bus(sm.attn_in[i], s.wrapping_mul((i as u8) + 2) as u64);
                    }
                    self.sim.set_input(sm.step_en, true);
                    self.sim.set_bus(sm.alpha_sel, (s & 3) as u64);
                    self.sim.set_input(sm.st_we, (s & 3) == 0);
                    self.sim.set_bus(sm.st_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sm.clk);
                }
                ActiveChip::ClusterOptic(co) => {
                    for i in 0..4 {
                        self.sim.set_bus(co.g_in[i], s.wrapping_add((i as u8) * 7) as u64);
                        self.sim.set_bus(co.loc_in[i], s.wrapping_mul((i as u8) + 3) as u64);
                        self.sim.set_bus(co.q_rem[i], ((s + i as u8) & 3) as u64);
                    }
                    self.sim.set_input(co.step_en, true);
                    self.sim.set_bus(co.sh_sel, 2);
                    self.sim.set_input(co.tx_send, (s & 1) != 0);
                    self.sim.set_bus(co.tx_vc, (s & 3) as u64);
                    self.sim.set_input(co.rx_credit_ret, (s & 1) == 0);
                    self.sim.set_bus(co.rx_vc, (s & 3) as u64);
                    self.sim.set_input(co.pkt_we, (s & 3) == 0);
                    self.sim.set_bus(co.pkt_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(co.clk);
                }
                ActiveChip::VisionPatch(vp) => {
                    for i in 0..4 {
                        self.sim.set_bus(vp.p[i], s.wrapping_add((i as u8) * 29) as u64);
                        self.sim.set_bus(vp.w_ch0[i], ((s + i as u8) & 3) as u64);
                        self.sim.set_bus(vp.w_ch1[i], ((s.wrapping_mul(3) + i as u8) & 3) as u64);
                    }
                    self.sim.set_input(vp.en, true);
                    self.sim.set_bus(vp.bias0, 8);
                    self.sim.set_bus(vp.bias1, (-4i8) as u8 as u64);
                    self.sim.set_bus(vp.sh_out, 2);
                    self.sim.set_bus(vp.oct0, (s & 7) as u64);
                    self.sim.set_bus(vp.aux_x, s as u64);
                    self.sim.set_bus(vp.aux_y, s.wrapping_mul(5) as u64);
                    self.sim.set_bus(vp.oct1, ((s >> 1) & 7) as u64);
                    self.sim.set_bus(vp.sal_thresh, 24);
                    self.sim.set_input(vp.sram_we, (s & 3) == 0);
                    self.sim.set_bus(vp.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(vp.clk);
                }
                ActiveChip::SecurityTee(st) => {
                    let s16 = ((s as u16) << 8) | (s.wrapping_mul(37) as u16);
                    self.sim.set_input(st.en, true);
                    self.sim.set_input(st.loopback_en, true);
                    self.sim.set_bus(st.pt_x, s16 as u64);
                    self.sim.set_bus(st.pt_y, s16.rotate_left(5) as u64);
                    self.sim.set_bus(st.k0, 0x1918);
                    self.sim.set_bus(st.k1, 0x1110);
                    self.sim.set_input(st.mac_step, true);
                    self.sim.set_bus(st.mac_key, 0xCAFE);
                    self.sim.set_input(st.req_valid, true);
                    self.sim.set_bus(st.req_tenant, 0);
                    self.sim.set_bus(st.req_addr, 0x40 | ((s & 15) as u64));
                    self.sim.set_input(st.req_is_write, false);
                    self.sim.set_input(st.kv_we, (s & 3) == 0);
                    self.sim.set_bus(st.kv_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(st.clk);
                }
                ActiveChip::AudioCodec(ac) => {
                    for i in 0..4 {
                        self.sim.set_bus(ac.x[i], s.wrapping_add((i as u8) * 37) as u64);
                    }
                    self.sim.set_input(ac.en, true);
                    self.sim.set_input(ac.pre_emph_en, (s & 1) != 0);
                    self.sim.set_bus(ac.vad_thresh, 24);
                    self.sim.set_input(ac.sram_we, (s & 3) == 0);
                    self.sim.set_bus(ac.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(ac.clk);
                }
                ActiveChip::RoboticsVla(rv) => {
                    for j in 0..4 {
                        self.sim.set_bus(rv.v_in[j], s.wrapping_add((j as u8) * 19) as u64);
                        self.sim.set_bus(rv.meas[j], s.wrapping_mul((j as u8) + 2) as u64);
                    }
                    self.sim.set_input(rv.step_en, true);
                    self.sim.set_bus(rv.dt_sh, 1);
                    self.sim.set_bus(rv.kp_sh, 1);
                    self.sim.set_bus(rv.kd_sh, 1);
                    self.sim.set_bus(rv.max_torque, 50);
                    self.sim.set_input(rv.estop_n, true);
                    self.sim.set_input(rv.sram_we, (s & 3) == 0);
                    self.sim.set_bus(rv.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(rv.clk);
                }
                ActiveChip::RagVector(rg) => {
                    let s16 = ((s as u16) << 8) | (s.wrapping_mul(53) as u16);
                    self.sim.set_input(rg.en, true);
                    self.sim.set_bus(rg.q_bits, s16 as u64);
                    self.sim.set_input(rg.bloom_ins, (s & 7) == 0);
                    self.sim.set_bus(rg.doc_id, s16 as u64);
                    self.sim.set_input(rg.sram_we, (s & 3) == 0);
                    self.sim.set_bus(rg.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(rg.clk);
                }
                ActiveChip::GraphGnn(gg) => {
                    self.sim.set_input(gg.en, true);
                    for i in 0..4 {
                        let hv = s.wrapping_mul((i as u8) * 19 + 11) ^ 0x35;
                        self.sim.set_bus(gg.h_nbr[i], hv as u64);
                        self.sim.set_bus(gg.w_edge[i], ((s.wrapping_add(i as u8)) & 3) as u64);
                    }
                    self.sim.set_bus(gg.edge_valid, (0x0B ^ (s & 5)) as u64);
                    self.sim.set_bus(gg.h_self, s as u64);
                    self.sim.set_bus(gg.w_self, ((s >> 2) & 3) as u64);
                    self.sim.set_bus(gg.agg_mode, ((s >> 4) & 3) as u64);
                    self.sim.set_bus(gg.bias, (s.wrapping_mul(3) & 0x1F) as u64);
                    self.sim.set_input(gg.relu_en, (s & 1) != 0);
                    self.sim.set_input(gg.sram_we, (s & 3) == 0);
                    self.sim.set_bus(gg.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(gg.clk);
                }
                ActiveChip::DspRadar(dr) => {
                    self.sim.set_input(dr.en, true);
                    for k in 0..4 {
                        self.sim.set_bus(dr.s_i[k], (s.wrapping_mul((k as u8) * 13 + 7)) as u64);
                        self.sim.set_bus(dr.s_q[k], (s.wrapping_mul((k as u8) * 17 + 11) ^ 0x55) as u64);
                        self.sim.set_bus(dr.coeff[k], ((s.wrapping_add(k as u8)) & 3) as u64);
                        self.sim.set_bus(dr.ref_cells[k], (12 + ((s.wrapping_add(k as u8 * 5)) & 31)) as u64);
                    }
                    self.sim.set_bus(dr.sh_out, ((s >> 3) & 3) as u64);
                    self.sim.set_bus(dr.alpha_sel, ((s >> 1) & 3) as u64);
                    self.sim.set_bus(dr.noise_floor, 12);
                    self.sim.set_input(dr.sram_we, (s & 3) == 0);
                    self.sim.set_bus(dr.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(dr.clk);
                }
                ActiveChip::GenomeAlign(ga) => {
                    self.sim.set_input(ga.en, true);
                    self.sim.set_bus(ga.kmer_in, (s.wrapping_mul(37) ^ 0xA5) as u64);
                    for k in 0..4 {
                        self.sim.set_bus(ga.q_bases[k], ((s.wrapping_add(k as u8)) & 3) as u64);
                        self.sim.set_bus(ga.r_bases[k], (((s >> 1).wrapping_add(k as u8)) & 3) as u64);
                        self.sim.set_bus(ga.h_diag[k], ((s.wrapping_mul(3) + k as u8 * 7) & 63) as u64);
                        self.sim.set_bus(ga.h_up[k], ((s.wrapping_mul(5) + k as u8 * 3) & 63) as u64);
                        self.sim.set_bus(ga.h_left[k], ((s.wrapping_mul(7) + k as u8 * 5) & 63) as u64);
                        self.sim.set_bus(ga.phred[k], (16 + ((s.wrapping_add(k as u8 * 9)) & 31)) as u64);
                    }
                    self.sim.set_bus(ga.match_sc, 4);
                    self.sim.set_bus(ga.mismatch_pen, 3);
                    self.sim.set_bus(ga.gap_pen, 2);
                    self.sim.set_bus(ga.q_thresh, 20);
                    self.sim.set_input(ga.sram_we, (s & 3) == 0);
                    self.sim.set_bus(ga.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(ga.clk);
                }
                ActiveChip::PqcKyber(pq) => {
                    let s9 = (s as u64) & 0xFF;
                    self.sim.set_input(pq.en, true);
                    self.sim.set_bus(pq.u0, s9);
                    self.sim.set_bus(pq.v0, (s9 ^ 0x5A) & 0xFF);
                    self.sim.set_bus(pq.tw0, (s & 7) as u64);
                    self.sim.set_bus(pq.u1, (s9.wrapping_add(37)) & 0xFF);
                    self.sim.set_bus(pq.v1, (s9.wrapping_mul(3)) & 0xFF);
                    self.sim.set_bus(pq.tw1, ((s >> 2) & 7) as u64);
                    self.sim.set_input(pq.inv_mode, (s & 1) != 0);
                    self.sim.set_bus(pq.rand16, (((s as u16) << 8) | (s.wrapping_mul(29) as u16)) as u64);
                    self.sim.set_bus(pq.msg_bits, (s & 0xF) as u64);
                    for k in 0..4 {
                        self.sim.set_bus(pq.noisy_c[k], ((s.wrapping_mul((k as u8) * 17 + 13)) as u64) & 0xFF);
                    }
                    self.sim.set_input(pq.sram_we, (s & 3) == 0);
                    self.sim.set_bus(pq.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(pq.clk);
                }
                ActiveChip::VideoCodec(vc) => {
                    self.sim.set_input(vc.en, true);
                    for k in 0..4 {
                        self.sim.set_bus(vc.cur_px[k], (96 + ((s.wrapping_add(k as u8 * 7)) & 31)) as u64);
                    }
                    self.sim.set_bus(vc.q_sh, ((s >> 2) & 3) as u64);
                    self.sim.set_bus(vc.p1, 90);
                    self.sim.set_bus(vc.p0, (92 + (s & 15)) as u64);
                    self.sim.set_bus(vc.q0, (112 + ((s >> 1) & 15)) as u64);
                    self.sim.set_bus(vc.q1, 122);
                    self.sim.set_bus(vc.beta, 32);
                    self.sim.set_input(vc.sram_we, (s & 3) == 0);
                    self.sim.set_bus(vc.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(vc.clk);
                }
                ActiveChip::FinHft(hf) => {
                    self.sim.set_input(hf.en, true);
                    self.sim.set_input(hf.ema_init_en, false);
                    self.sim.set_bus(hf.bid_price, 10000 + ((s & 63) as u64));
                    self.sim.set_bus(hf.bid_qty, (5 + (s & 31)) as u64);
                    self.sim.set_bus(hf.mid_price, 10000 + (((s.wrapping_mul(3)) & 63) as u64));
                    self.sim.set_bus(hf.cur_pos, (s & 63) as u64);
                    self.sim.set_input(hf.is_sell, (s & 2) != 0);
                    self.sim.set_input(hf.kill_n, (s & 15) != 0);
                    self.sim.set_input(hf.sram_we, (s & 3) == 0);
                    self.sim.set_bus(hf.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(hf.clk);
                }
                ActiveChip::CompressLz(clz) => {
                    self.sim.set_input(clz.en, true);
                    self.sim.set_input(clz.dict_we, false);
                    self.sim.set_bus(clz.sym_in, if (s & 1) == 0 { 0xCAFE } else { 0x4142 });
                    self.sim.set_bus(clz.prev0, 100);
                    for k in 0..4 {
                        self.sim.set_bus(clz.x_in[k], (98 + ((s.wrapping_add(k as u8)) & 7)) as u64);
                    }
                    self.sim.set_input(clz.crc_clear, (s & 7) == 0);
                    self.sim.set_bus(clz.data_byte, (0x41 + (s & 15)) as u64);
                    self.sim.set_input(clz.sram_we, (s & 3) == 0);
                    self.sim.set_bus(clz.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(clz.clk);
                }
                ActiveChip::RoboticsSlam(sl) => {
                    self.sim.set_input(sl.en, true);
                    self.sim.set_input(sl.bank_we, false);
                    for k in 0..8 {
                        self.sim.set_bus(sl.pa[k], (60 + ((s.wrapping_add((k as u8) * 19)) & 127)) as u64);
                        self.sim.set_bus(sl.pb[k], (60 + ((s.wrapping_add((k as u8) * 31)) & 127)) as u64);
                    }
                    self.sim.set_bus(sl.hx, 11);
                    self.sim.set_bus(sl.hy, (-6i8) as u8 as u64);
                    self.sim.set_input(sl.sram_we, (s & 3) == 0);
                    self.sim.set_bus(sl.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sl.clk);
                }
                ActiveChip::NetPacket(np) => {
                    self.sim.set_input(np.en, true);
                    self.sim.set_input(np.rule_we, false);
                    self.sim.set_input(np.tb_init_en, false);
                    self.sim.set_bus(np.dst_ip, 0x0A00 | (s as u64));
                    self.sim.set_bus(np.hdr_w[0], 0x4500);
                    self.sim.set_bus(np.hdr_w[1], (s as u64) << 4);
                    self.sim.set_bus(np.hdr_w[2], 0x1C46);
                    self.sim.set_bus(np.hdr_w[3], 0x9E7D);
                    self.sim.set_bus(np.pkt_len, (8 + (s & 31)) as u64);
                    self.sim.set_input(np.sram_we, (s & 3) == 0);
                    self.sim.set_bus(np.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(np.clk);
                }
                ActiveChip::SqlOlap(sq) => {
                    self.sim.set_input(sq.en, true);
                    for k in 0..4 {
                        self.sim.set_bus(sq.col_x[k], (s.wrapping_add((k as u8) * 53)) as u64);
                        self.sim.set_bus(sq.val_in[k], (s.wrapping_mul(3).wrapping_add((k as u8) * 29)) as u64);
                    }
                    self.sim.set_input(sq.sram_we, (s & 3) == 0);
                    self.sim.set_bus(sq.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sq.clk);
                }
                ActiveChip::QuantumQec(qq) => {
                    self.sim.set_input(qq.en, true);
                    let q0_err = 1u64 << ((s as u32) % 9);
                    let q1_err = 1u64 << (((s as u32) + 4) % 9);
                    self.sim.set_bus(qq.q0_data_x, q0_err);
                    self.sim.set_bus(qq.q0_data_z, q1_err);
                    self.sim.set_bus(qq.q1_data_x, q1_err);
                    self.sim.set_bus(qq.q1_data_z, q0_err);
                    let sz0 = (s & 0xF) as u64;
                    self.sim.set_bus(qq.q0_sz_r1, sz0);
                    self.sim.set_bus(qq.q0_sz_r2, sz0);
                    self.sim.set_bus(qq.q1_sz_r1, sz0 ^ 3);
                    self.sim.set_bus(qq.q1_sz_r2, sz0 ^ 3);
                    self.sim.set_input(qq.q0_t_meas, (s & 1) != 0);
                    self.sim.set_input(qq.sram_we, (s & 3) == 0);
                    self.sim.set_bus(qq.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(qq.clk);
                }
                ActiveChip::BioBci(bb) => {
                    self.sim.set_input(bb.en, true);
                    for k in 0..4 {
                        let v = if ((s as usize + k) & 3) == 0 { 90i8 } else { 20i8 };
                        self.sim.set_bus(bb.haar_x[k], (v as u8) as u64);
                        self.sim.set_bus(bb.ch_x[k], (v as u8) as u64);
                    }
                    self.sim.set_input(bb.sram_we, (s & 3) == 0);
                    self.sim.set_bus(bb.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(bb.clk);
                }
                ActiveChip::SatGnss(sg) => {
                    self.sim.set_input(sg.en, true);
                    for k in 0..8 {
                        let v: i8 = if (((s ^ 0xB2) >> k) & 1) != 0 { -20 } else { 20 };
                        self.sim.set_bus(sg.rx[k], (v as u8) as u64);
                    }
                    self.sim.set_bus(sg.iv, (if (s & 1) == 0 { 60i8 } else { -60i8 } as u8) as u64);
                    self.sim.set_bus(sg.qv, (((s & 15) as i8 - 8) as u8) as u64);
                    self.sim.set_input(sg.vit_init_en, (s & 7) == 0);
                    self.sim.set_bus(sg.vit_rx0, (s & 15) as u64);
                    self.sim.set_bus(sg.vit_rx1, ((s >> 2) & 15) as u64);
                    self.sim.set_input(sg.sram_we, (s & 3) == 0);
                    self.sim.set_bus(sg.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(sg.clk);
                }
                ActiveChip::EvMotorFoc(ev) => {
                    self.sim.set_input(ev.en, true);
                    self.sim.set_bus(ev.ia, (40u8.wrapping_add(s & 15)) as u64);
                    self.sim.set_bus(ev.ib, (20u8.wrapping_add((s >> 2) & 15)) as u64);
                    self.sim.set_bus(ev.oct, (s & 7) as u64);
                    self.sim.set_bus(ev.pwm_cnt, (s.wrapping_mul(17)) as u64);
                    self.sim.set_input(ev.sram_we, (s & 3) == 0);
                    self.sim.set_bus(ev.sram_wdata, s as u64);
                    self.sim.settle_instrumented();
                    self.sim.clock_tick_instrumented(ev.clk);
                }
            }
            self.total_cycles += 1;
        }
        let frame_toggles = self.sim.total_toggles.saturating_sub(before);

        let cyc_f = cyc as f64;
        for (i, blk) in self.topo.blocks.iter().enumerate() {
            let t_per_c = self.sim.block_toggles[i] as f64 / cyc_f;
            let norm = (t_per_c / (blk.transistors().max(1) as f64 * 0.40)).clamp(0.0, 1.0) as f32;
            self.block_activity[i] = self.block_activity[i] * 0.60 + norm * 0.40;
        }

        self.thermal
            .step(&self.topo, &self.sim.block_toggles, cyc as u64, dt_s as f64);

        let gate_ps = self.report.gate_delay_ps(self.foundry.process_node);
        let wire_ps = self.topo.critical_wire_delay_ps();
        let fmax = self.report.estimated_fmax_mhz(self.foundry.process_node, wire_ps);
        let ops_per_cyc = match self.arch_id {
            0 => 64.0,
            1 => 32.0,
            2 => 6.0,
            3 => 4.0,
            4 => 1.0,
            5 => 2.0,  // 2-lane SIMD Intel/AMD core
            6 => 20.0, // 4 CUDA + 16 Tensor ops/cycle
            7 => 2.0,  // 64-bit CPU + FP8 unit
            8 => 3.0,  // 2x 64-bit CUDA + FP8
            9 => 32.0, // SiCore-Edge30 4x4 W2A8/1.58b Sparse MoE
            10 => 24.0, // SiCore-AttnCore 0-Mul FlashAttention
            11 => 56.0, // SiCore-TransformerTile Full Transformer Layer
            12 => 48.0, // SiCore-RoPEQKTile CORDIC RoPE + CSD Q*K^T + FlashAttn
            13 => 40.0, // SiCore-ZeroMulNormBlock L1ShiftNorm4 + MoE W2A8
            14 => 48.0, // SiCore-ZeroMulTrainTile 0-Mul On-Chip Self-Training
            15 => 40.0, // SiCore-TokenGenTile 0-Mul LM-Head + Sampler + AutoRegFSM
            16 => 64.0, // SiCore-ZeroMulFabric4 2x2 Torus NoC + SHARP All-Reduce
            17 => 48.0, // SiCore-SpecDecodeTile K=4 Speculative Decode + Paged KV Rollback
            18 => 32.0, // SiCore-KvCompressTile 4-Bit Shift-Scale KV Quant + H2O Sink Evict
            19 => 16.0, // SiCore-SoCCtrlTile Autonomous CmdFIFO + 2D DMA + Fault-Tolerant Barrier + TMR
            20 => 24.0, // SiCore-MemPhyTile SEC-DED ECC + UCIe CRC-8 + 4-Bank HBM/LPDDR Row Scheduler
            21 => 32.0, // SiCore-PageMmuTile Radix Prefix CAM + Zero-Skip Compactor + Cont-Batch Sched
            22 => 48.0, // SiCore-SsmMambaTile 0-Mul Shift-Decay SSM + 4-Tap Conv1D + Hybrid Blend
            23 => 32.0, // SiCore-ClusterOpticTile EF21 8x Grad Compressor + RedScat4 + 4-VC Credit Flow
            24 => 40.0, // SiCore-VisionPatchTile 0-Mul 2x2 PatchConv + 2D-RoPE + SpatialPool2x2
            25 => 32.0, // SiCore-SecurityTeeTile Constant-Time Speck-32 ARX + ARX-MAC + 4-Tenant FW
            26 => 40.0, // SiCore-AudioCodecTile 0-Mul WHT-4 + RVQ Search4 + VAD/ZCR
            27 => 32.0, // SiCore-RoboticsVlaTile 0-Mul VLA Flow-Denoise + 1kHz PD + ISO Safety Guard
            28 => 64.0, // SiCore-RagVectorTile 0-Mul Binary Hamming + Top-2 Rerank + 3-Hash Bloom32
            29 => 48.0, // SiCore-GraphGnnTile 0-Mul EdgeGate + S4-Invariant Agg4 + NodeUpdateRes4
            30 => 56.0, // SiCore-DspRadarTile 0-Mul 2xDopplerFIR4 + D4 IQ Envelope + CA-CFAR4
            31 => 64.0, // SiCore-GenomeAlignTile 0-Mul DNA k-mer + Smith-Waterman4 + Phred4
            32 => 48.0, // SiCore-PqcKyberTile 0-Mul Fermat Z_257 NTT/INTT + CBD2 + PolyComp1b
            33 => 64.0, // SiCore-VideoCodecTile 0-Mul SAD ME4 + H264/AV1 C4 DCT + Deblock4
            34 => 56.0, // SiCore-FinHftTile 0-Mul LOB Match4 + SEC 15c3-5 Risk + EMA Quote
            35 => 48.0, // SiCore-CompressLzTile 0-Mul LZ77 Match4 + Delta-ZigZag4 + CRC16-GF2
            36 => 56.0, // SiCore-RoboticsSlamTile 0-Mul BRIEF8 + ORB Hamming4 + RANSAC4
            37 => 64.0, // SiCore-NetPacketTile 0-Mul 800GbE TCAM LPM4 + RFC1071 CSUM + TokenBucket
            38 => 56.0, // SiCore-SqlOlapsTile 0-Mul SQL Filter4 + BitonicSort4 + GroupByAgg4
            39 => 64.0, // SiCore-QuantumQecTile 0-Mul Dual [[9,1,3]] Surface-Code QEC + Lattice Surgery
            40 => 48.0, // SiCore-BioBciTile 0-Mul HaarLift4 + 4-ch NEO-L1 Spike + 2D Motor-Intent BCI
            41 => 64.0, // SiCore-SatGnssTile 0-Mul PRN Gold-Code8 + Costas PLL + 4-State Viterbi ACS
            _ => 56.0,  // SiCore-EvMotorFocTile 0-Mul Clarke/Park + PI + SVPWM + ISO-26262 Safety
        };
        let eff_gops = (self.thermal.effective_freq_mhz.min(fmax) / 1000.0) * ops_per_cyc;

        self.metrics_buf[0] = self.total_cycles as f32;
        self.metrics_buf[1] = (self.sim.total_toggles as f64 / 1e6) as f32;
        self.metrics_buf[2] = self.thermal.peak_temp_c as f32;
        self.metrics_buf[3] = self.thermal.avg_temp_c as f32;
        self.metrics_buf[4] = self.thermal.dynamic_power_mw as f32;
        self.metrics_buf[5] = self.thermal.leakage_power_mw as f32;
        self.metrics_buf[6] = self.thermal.total_power_mw as f32;
        self.metrics_buf[7] = self.thermal.effective_freq_mhz as f32;
        self.metrics_buf[8] = if self.thermal.throttled { 1.0 } else { 0.0 };
        self.metrics_buf[9] = eff_gops as f32;
        self.metrics_buf[10] = gate_ps as f32;
        self.metrics_buf[11] = self.topo.max_lightspeed_ps as f32;
        self.metrics_buf[12] = self.topo.max_rc_ps as f32;
        self.metrics_buf[13] = fmax as f32;
        self.metrics_buf[14] = self.foundry.process_node.lightspeed_um_per_ps() as f32;
        self.metrics_buf[15] = frame_toggles as f32;
    }

    fn rebuild_meta_json(&mut self) {
        let drc = self.topo.foundry_drc(self.cooling_loc, self.thermal.peak_temp_c);
        let signoff = SignOffReport::evaluate(
            &self.report,
            &self.topo,
            self.foundry,
            self.thermal.total_power_mw.max(2.0),
        );
        let litho = LithographyReport::analyze(
            self.circuit_ref(),
            self.foundry.process_node.feature_nm,
            self.scanner,
        );

        let mut j = String::with_capacity(20_000);
        let _ = write!(
            j,
            "{{\"arch_id\":{},\"name\":\"{}\",\"foundry\":\"{}\",\"foundry_id\":{},\"cooling_id\":{},\"cooling_name\":\"{}\",\"num_tiers\":{},\"tier_z_um\":{:.1},\"transistors\":{},\"pmos\":{},\"nmos\":{},\"nets\":{},\"cccs\":{},\"erc_pass\":{},\"crit_stages\":{},\"die_w_um\":{:.2},\"die_h_um\":{:.2},\"footprint_mm2\":{:.6},\"avg_wire_um\":{:.2},\"longest_wire_um\":{:.2},\"vert_wires\":{},\"c_si_um_ps\":{:.2},",
            self.arch_id,
            self.report.name,
            self.foundry.name,
            self.foundry.id,
            self.cooling_loc as u8,
            self.cooling_loc.name(),
            self.topo.num_tiers,
            self.topo.tier_thickness_um,
            self.report.total_transistors,
            self.report.pmos_count,
            self.report.nmos_count,
            self.report.total_nets,
            self.report.ccc_count,
            self.report.erc_passed(),
            self.report.critical_depth_stages,
            self.topo.die_w_um,
            self.topo.die_h_um,
            self.topo.footprint_um2() * 1e-6,
            self.topo.avg_link_um,
            self.topo.longest_link_um,
            self.topo.vertical_3d_wire_count,
            self.foundry.process_node.lightspeed_um_per_ps(),
        );

        // Blocks
        j.push_str("\"blocks\":[");
        for (i, b) in self.topo.blocks.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(
                j,
                "{{\"id\":{},\"name\":\"{}\",\"role\":{},\"z\":{},\"pmos\":{},\"nmos\":{},\"x\":{:.2},\"y\":{:.2},\"w\":{:.2},\"h\":{:.2}}}",
                b.id, b.name, b.role as u8, b.tier_z, b.pmos, b.nmos, b.x_um, b.y_um, b.w_um, b.h_um
            );
        }

        // Links
        j.push_str("],\"links\":[");
        for (i, l) in self.topo.links.iter().take(64).enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(
                j,
                "{{\"src\":{},\"dst\":{},\"sz\":{},\"dz\":{},\"wires\":{},\"len\":{:.2},\"c_ps\":{:.4},\"rc_ps\":{:.3},\"vert\":{},\"long\":{}}}",
                l.src_block, l.dst_block, l.src_tier, l.dst_tier, l.wire_count, l.total_len_um, l.lightspeed_ps, l.rc_delay_ps, l.is_vertical_3d, l.is_long_range
            );
        }

        // Foundry DRC & Process Flow
        let _ = write!(
            j,
            "],\"drc\":{{\"passed\":{},\"yield_pct\":{:.2},\"good_dies\":{},\"cost_usd\":{:.3},\"vert_dens\":{:.1},\"max_vert_dens\":{:.1},\"tsv_koz_pct\":{:.2},\"violations\":[",
            drc.passed, drc.yield_pct, drc.good_dies_per_wafer, drc.est_cost_per_good_die_usd, drc.vertical_density_per_mm2, drc.max_vertical_density_per_mm2, drc.tsv_area_overhead_pct
        );
        for (i, v) in drc.violations.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(j, "\"{}\"", v.replace('"', "'"));
        }
        j.push_str("],\"flow\":[");
        for (i, step) in self.foundry.process_flow.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(j, "\"{}\"", step);
        }

        // PVT Sign-Off & IR-Drop
        let _ = write!(
            j,
            "]}},\"pvt\":{{\"signoff_fmax\":{:.1},\"all_pass\":{},\"pdn\":\"{}\",\"ir_mv\":{:.2},\"ir_pct\":{:.2},\"ir_pass\":{},\"corners\":[",
            signoff.signoff_fmax_mhz, signoff.all_corners_pass, signoff.ir_drop.pdn_type, signoff.ir_drop.ir_drop_mv, signoff.ir_drop.ir_drop_pct_vdd, signoff.ir_drop.passed
        );
        for (i, c) in signoff.corners.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(
                j,
                "{{\"name\":\"{}\",\"t\":{:.0},\"vdd\":{:.2},\"gate_ps\":{:.1},\"wire_ps\":{:.2},\"fmax\":{:.1},\"hold_ps\":{:.2},\"hold_ok\":{}}}",
                c.corner_name, c.temp_c, c.vdd_volts, c.gate_delay_ps, c.wire_delay_ps, c.fmax_mhz, c.hold_slack_ps, c.hold_pass
            );
        }

        // Lithography
        let _ = write!(
            j,
            "]}},\"litho\":{{\"scanner\":\"{}\",\"lambda\":{:.1},\"cd_min\":{:.2},\"dof\":{:.1},\"gate_nm\":{:.1},\"pitch_nm\":{:.1},\"passes\":{},\"epe_pct\":{:.1},\"ok\":{},\"notes\":\"{}\"}}",
            litho.scanner_name, litho.wavelength_nm, litho.rayleigh_cd_min_nm, litho.depth_of_focus_nm, litho.design_min_gate_nm, litho.design_min_pitch_nm, litho.patterning_passes_needed, litho.epe_margin_pct, litho.resolvable, litho.notes.replace('"', "'")
        );

        // SAT Formal Proof
        let _ = write!(
            j,
            ",\"sat\":{{\"label\":\"{}\",\"vars\":{},\"clauses\":{},\"decisions\":{},\"proven\":{}}}",
            self.sat_proof.label, self.sat_proof.cnf_vars, self.sat_proof.cnf_clauses, self.sat_proof.decisions, self.sat_proof.proven_equivalent
        );

        // 120-Scenario Monte Carlo Defects
        let _ = write!(
            j,
            ",\"defects\":{{\"scenarios\":{},\"spare_pct\":{:.1},\"regimes\":[",
            self.defects.total_scenarios, self.defects.spare_tile_budget_pct
        );
        for (i, r) in self.defects.regimes.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(
                j,
                "{{\"label\":\"{}\",\"p_pct\":{:.4},\"broken\":{:.1},\"raw\":{:.1},\"harv\":{:.1},\"live\":{:.1}}}",
                r.label, r.transistor_fail_rate_pct, r.avg_broken_gates, r.raw_yield_pct(), r.harvested_yield_pct(), r.avg_functional_tiles_pct
            );
        }

        // Industry Hardware Reference Benchmarks
        j.push_str("]},\"industry\":[");
        for (i, r) in ReferenceHardware::INDUSTRY_REFS.iter().enumerate() {
            if i > 0 { j.push(','); }
            let _ = write!(
                j,
                "{{\"name\":\"{}\",\"node\":\"{}\",\"t_b\":{:.1},\"area\":{:.1},\"ghz\":{:.2},\"w\":{:.0},\"mt_mm2\":{:.1},\"gops_mm2\":{:.1},\"gops_w\":{:.1},\"harv\":{:.1}}}",
                r.name, r.fab_node, r.transistors_billions, r.die_area_mm2, r.clock_ghz, r.tdp_watts, r.mt_per_mm2(), r.gops_per_mm2(), r.gops_per_watt(), r.active_tile_harvest_pct
            );
        }
        j.push_str("]}");

        self.meta_json = j.into_bytes();
    }
}

fn init_chip_sim(chip: &ActiveChip, sim: &mut FastSiliconSim) {
    match chip {
        ActiveChip::Brain(b) => b.reset_and_program(sim),
        ActiveChip::Tpu(t) => {
            let w = [[[1, 2], [3, 1]], [[2, 1], [1, 2]], [[1, 3], [2, 1]], [[1, 1], [2, 3]]];
            t.reset_and_load_weights(sim, &w);
        }
        ActiveChip::Wave(w) => w.reset_fast(sim),
        ActiveChip::Center(c) => c.reset_fast(sim),
        ActiveChip::Cpu(c, _) => c.reset_fast(sim),
        ActiveChip::IntelVCache(i) => {
            sim.set_input(i.clk, false);
            sim.set_input(i.rst_n, false);
            sim.settle();
            sim.set_input(i.rst_n, true);
            sim.settle();
        }
        ActiveChip::NvidiaSm(n) => n.reset_fast(sim),
        ActiveChip::Cpu64(c) => c.reset_fast(sim),
        ActiveChip::Gpu64(g) => {
            sim.set_input(g.clk, false);
            sim.set_input(g.rst_n, false);
            sim.set_bus(g.lane_fuse_ok, 0b11);
            sim.set_bus(g.warp_mask, 0b11);
            sim.settle();
            sim.set_input(g.rst_n, true);
            sim.settle();
        }
        ActiveChip::Edge30(e) => {
            sim.set_input(e.clk, false);
            sim.set_input(e.rst_n, false);
            sim.set_input(e.w2_mode, true);
            sim.set_input(e.do_relu, true);
            sim.set_input(e.override_dense, false);
            sim.settle();
            sim.clock_tick(e.clk);
            sim.set_input(e.rst_n, true);
            sim.set_input(e.load_w, true);
            for r in 0..4 {
                sim.set_bus(e.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(e.w_in_col[c], if (r + c) % 2 == 0 { 1 } else { 2 });
                }
                sim.clock_tick(e.clk);
            }
            sim.set_input(e.load_w, false);
            sim.settle();
        }
        ActiveChip::AttnCore(a) => {
            sim.set_input(a.clk, false);
            sim.set_input(a.rst_n, false);
            sim.set_bus(a.causal_mask, 0b0111);
            sim.settle();
            sim.clock_tick(a.clk);
            sim.set_input(a.rst_n, true);
            sim.settle();
        }
        ActiveChip::TransformerTile(t) => {
            sim.set_input(t.clk, false);
            sim.set_input(t.rst_n, false);
            sim.set_input(t.w2_mode, true);
            sim.set_input(t.do_relu, true);
            sim.set_input(t.override_dense, false);
            sim.settle();
            sim.clock_tick(t.clk);
            sim.set_input(t.rst_n, true);
            sim.set_input(t.load_w, true);
            for r in 0..4 {
                sim.set_bus(t.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(t.w_in_col[c], if r % 2 == 0 { 1 } else { 2 });
                }
                sim.clock_tick(t.clk);
            }
            sim.set_input(t.load_w, false);
            sim.settle();
        }
        ActiveChip::RopeQkTile(r) => {
            sim.set_input(r.clk, false);
            sim.set_input(r.rst_n, false);
            sim.set_input(r.k_we, false);
            sim.set_bus(r.causal_mask, 0b0111);
            sim.settle();
            sim.clock_tick(r.clk);
            sim.set_input(r.rst_n, true);
            sim.settle();
        }
        ActiveChip::ZeroMulNorm(z) => {
            sim.set_input(z.clk, false);
            sim.set_input(z.rst_n, false);
            sim.set_input(z.w2_mode, true);
            sim.set_input(z.do_relu, true);
            sim.settle();
            sim.clock_tick(z.clk);
            sim.set_input(z.rst_n, true);
            sim.set_input(z.load_w, true);
            for r in 0..4 {
                sim.set_bus(z.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(z.w_in_col[c], if r % 2 == 0 { 1 } else { 2 });
                }
                sim.clock_tick(z.clk);
            }
            sim.set_input(z.load_w, false);
            sim.settle();
        }
        ActiveChip::ZeroMulTrain(z) => {
            sim.set_input(z.clk, false);
            sim.set_input(z.rst_n, false);
            sim.set_input(z.do_relu, true);
            sim.settle();
            sim.clock_tick(z.clk);
            sim.set_input(z.rst_n, true);
            sim.set_input(z.load_w, true);
            for r in 0..4 {
                sim.set_bus(z.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(z.w_master_col[c], if r == 0 { 4050 } else { 5000 });
                }
                sim.clock_tick(z.clk);
            }
            sim.set_input(z.load_w, false);
            sim.settle();
        }
        ActiveChip::TokenGen(t) => {
            sim.set_input(t.clk, false);
            sim.set_input(t.rst_n, false);
            sim.set_input(t.w2_mode, true);
            sim.set_bus(t.eos_id, 3);
            sim.settle();
            sim.clock_tick(t.clk);
            sim.set_input(t.rst_n, true);
            sim.set_input(t.load_w, true);
            for r in 0..4 {
                sim.set_bus(t.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(t.w_in_col[c], if (r + c) % 2 == 0 { 1 } else { 2 });
                }
                sim.clock_tick(t.clk);
            }
            sim.set_input(t.load_w, false);
            sim.settle();
        }
        ActiveChip::ZeroMulFabric4(f) => {
            sim.set_input(f.clk, false);
            sim.set_input(f.rst_n, false);
            sim.set_input(f.all_reduce_en, false);
            sim.set_bus(f.eos_id, 3);
            for r in 0..4 {
                sim.set_input(f.tile_req[r], false);
                sim.set_input(f.ring_fwd_en[r], false);
                sim.set_input(f.diag_fwd_en[r], false);
                sim.set_input(f.bcast_req[r], false);
            }
            sim.settle();
            sim.clock_tick(f.clk);
            sim.set_input(f.rst_n, true);
            sim.settle();
        }
        ActiveChip::SpecDecode(sp) => {
            sim.set_input(sp.clk, false);
            sim.set_input(sp.rst_n, false);
            sim.set_input(sp.w2_mode, true);
            sim.set_input(sp.strict_mode, true);
            sim.set_bus(sp.eos_tok, 15);
            sim.settle();
            sim.clock_tick(sp.clk);
            sim.set_input(sp.rst_n, true);
            sim.set_input(sp.load_w, true);
            for r in 0..4 {
                sim.set_bus(sp.w_row_sel, r as u64);
                for c in 0..4 {
                    sim.set_bus(sp.w_in_col[c], if (r + c) % 2 == 0 { 1 } else { 2 });
                }
                sim.clock_tick(sp.clk);
            }
            sim.set_input(sp.load_w, false);
            sim.settle();
        }
        ActiveChip::KvCompress(kv) => {
            sim.set_input(kv.clk, false);
            sim.set_input(kv.rst_n, false);
            sim.set_input(kv.sink_lock, true);
            sim.set_input(kv.kv_push, false);
            sim.set_input(kv.attn_update, false);
            sim.set_bus(kv.init_imp, 16);
            sim.settle();
            sim.clock_tick(kv.clk);
            sim.set_input(kv.rst_n, true);
            sim.settle();
        }
        ActiveChip::SoCCtrl(sc) => {
            sim.set_input(sc.clk, false);
            sim.set_input(sc.rst_n, false);
            sim.set_input(sc.cmd_enq, false);
            sim.set_input(sc.cmd_deq, false);
            sim.set_input(sc.dma_start, false);
            sim.set_bus(sc.fault_mask, 0b1000);
            sim.set_input(sc.tmr_f0, false);
            sim.set_input(sc.tmr_f1, false);
            sim.settle();
            sim.clock_tick(sc.clk);
            sim.set_input(sc.rst_n, true);
            sim.settle();
        }
        ActiveChip::MemPhy(mp) => {
            sim.set_input(mp.clk, false);
            sim.set_input(mp.rst_n, false);
            sim.set_input(mp.req_valid, false);
            sim.set_input(mp.temp_hot, false);
            sim.set_input(mp.sram_we, false);
            sim.set_bus(mp.wire_fault_mask, 0);
            sim.settle();
            sim.clock_tick(mp.clk);
            sim.set_input(mp.rst_n, true);
            sim.settle();
        }
        ActiveChip::PageMmu(pm) => {
            sim.set_input(pm.clk, false);
            sim.set_input(pm.rst_n, false);
            sim.set_input(pm.cam_insert_en, false);
            sim.set_input(pm.admit_en, false);
            sim.set_input(pm.step_done, false);
            sim.set_input(pm.pt_we, false);
            sim.settle();
            sim.clock_tick(pm.clk);
            sim.set_input(pm.rst_n, true);
            sim.settle();
        }
        ActiveChip::SsmMamba(sm) => {
            sim.set_input(sm.clk, false);
            sim.set_input(sm.rst_n, false);
            sim.set_input(sm.step_en, false);
            sim.set_input(sm.st_we, false);
            for i in 0..4 {
                sim.set_bus(sm.conv_w[i], [2, 1, 3, 1][i]);
                sim.set_bus(sm.decay_k[i], [3, 2, 1, 3][i]);
                sim.set_bus(sm.b_code[i], 2);
                sim.set_bus(sm.c_code[i], 2);
            }
            sim.settle();
            sim.clock_tick(sm.clk);
            sim.set_input(sm.rst_n, true);
            sim.settle();
        }
        ActiveChip::ClusterOptic(co) => {
            sim.set_input(co.clk, false);
            sim.set_input(co.rst_n, false);
            sim.set_input(co.step_en, false);
            sim.set_input(co.cred_init_load, false);
            sim.set_input(co.tx_send, false);
            sim.set_input(co.rx_credit_ret, false);
            sim.set_input(co.pkt_we, false);
            sim.settle();
            sim.clock_tick(co.clk);
            sim.set_input(co.rst_n, true);
            sim.set_input(co.cred_init_load, true);
            sim.clock_tick(co.clk);
            sim.set_input(co.cred_init_load, false);
            sim.settle();
        }
        ActiveChip::VisionPatch(vp) => {
            sim.set_input(vp.clk, false);
            sim.set_input(vp.rst_n, false);
            sim.set_input(vp.en, false);
            sim.set_input(vp.sram_we, false);
            sim.settle();
            sim.clock_tick(vp.clk);
            sim.set_input(vp.rst_n, true);
            sim.set_input(vp.en, true);
            sim.settle();
        }
        ActiveChip::SecurityTee(st) => {
            sim.set_input(st.clk, false);
            sim.set_input(st.rst_n, false);
            sim.set_input(st.en, false);
            sim.set_input(st.loopback_en, true);
            sim.set_input(st.mac_clear, false);
            sim.set_input(st.mac_step, false);
            sim.set_input(st.verify_en, false);
            sim.set_input(st.cfg_we, false);
            sim.set_input(st.req_valid, false);
            sim.set_input(st.kv_we, false);
            sim.settle();
            sim.clock_tick(st.clk);
            sim.set_input(st.rst_n, true);
            sim.set_input(st.cfg_we, true);
            sim.set_bus(st.cfg_tenant, 0);
            sim.set_bus(st.cfg_base, 0x40);
            sim.set_bus(st.cfg_mask, 0xF0);
            sim.set_input(st.cfg_wperm, false);
            sim.clock_tick(st.clk);
            sim.set_input(st.cfg_we, false);
            sim.settle();
        }
        ActiveChip::AudioCodec(ac) => {
            sim.set_input(ac.clk, false);
            sim.set_input(ac.rst_n, false);
            sim.set_input(ac.en, false);
            sim.set_input(ac.pre_emph_en, false);
            sim.set_input(ac.cb_we, false);
            sim.set_input(ac.sram_we, false);
            sim.settle();
            sim.clock_tick(ac.clk);
            sim.set_input(ac.rst_n, true);
            sim.set_input(ac.cb_we, true);
            let cb = [[80i8, 0, 0, 0], [0, 80, 0, 0], [0, 0, 80, 0], [-60, 40, -20, 10]];
            for k in 0..4 {
                sim.set_bus(ac.cb_addr, k as u64);
                for i in 0..4 {
                    sim.set_bus(ac.cb_v[i], cb[k][i] as u8 as u64);
                }
                sim.clock_tick(ac.clk);
            }
            sim.set_input(ac.cb_we, false);
            sim.set_input(ac.en, true);
            sim.settle();
        }
        ActiveChip::RoboticsVla(rv) => {
            sim.set_input(rv.clk, false);
            sim.set_input(rv.rst_n, false);
            sim.set_input(rv.init_load, false);
            sim.set_input(rv.step_en, false);
            sim.set_input(rv.estop_n, true);
            sim.set_input(rv.sram_we, false);
            sim.settle();
            sim.clock_tick(rv.clk);
            sim.set_input(rv.rst_n, true);
            sim.set_input(rv.init_load, true);
            for j in 0..4 {
                sim.set_bus(rv.a_init[j], [20i8, -30, 50, -60][j] as u8 as u64);
            }
            sim.clock_tick(rv.clk);
            sim.set_input(rv.init_load, false);
            sim.set_input(rv.step_en, true);
            sim.settle();
        }
        ActiveChip::RagVector(rg) => {
            sim.set_input(rg.clk, false);
            sim.set_input(rg.rst_n, false);
            sim.set_input(rg.en, false);
            sim.set_input(rg.sig_we, false);
            sim.set_input(rg.bloom_clear, false);
            sim.set_input(rg.bloom_ins, false);
            sim.set_input(rg.sram_we, false);
            sim.settle();
            sim.clock_tick(rg.clk);
            sim.set_input(rg.rst_n, true);
            sim.set_input(rg.sig_we, true);
            for (k, &sig) in [0xFFFFu16, 0xA5A5, 0xA5A4, 0x0000].iter().enumerate() {
                sim.set_bus(rg.sig_addr, k as u64);
                sim.set_bus(rg.sig_in, sig as u64);
                sim.clock_tick(rg.clk);
            }
            sim.set_input(rg.sig_we, false);
            sim.set_input(rg.en, true);
            sim.settle();
        }
        ActiveChip::GraphGnn(gg) => {
            sim.set_input(gg.clk, false);
            sim.set_input(gg.rst_n, false);
            sim.set_input(gg.en, false);
            sim.set_input(gg.sram_we, false);
            sim.settle();
            sim.clock_tick(gg.clk);
            sim.set_input(gg.rst_n, true);
            sim.set_input(gg.en, true);
            sim.set_bus(gg.edge_valid, 0b1011);
            sim.set_bus(gg.w_self, 1);
            sim.set_bus(gg.agg_mode, 1);
            sim.set_input(gg.relu_en, true);
            sim.settle();
        }
        ActiveChip::DspRadar(dr) => {
            sim.set_input(dr.clk, false);
            sim.set_input(dr.rst_n, false);
            sim.set_input(dr.en, false);
            sim.set_input(dr.sram_we, false);
            sim.settle();
            sim.clock_tick(dr.clk);
            sim.set_input(dr.rst_n, true);
            sim.set_input(dr.en, true);
            sim.set_bus(dr.alpha_sel, 2);
            sim.set_bus(dr.noise_floor, 10);
            sim.settle();
        }
        ActiveChip::GenomeAlign(ga) => {
            sim.set_input(ga.clk, false);
            sim.set_input(ga.rst_n, false);
            sim.set_input(ga.en, false);
            sim.set_input(ga.sram_we, false);
            sim.settle();
            sim.clock_tick(ga.clk);
            sim.set_input(ga.rst_n, true);
            sim.set_input(ga.en, true);
            sim.set_bus(ga.match_sc, 4);
            sim.set_bus(ga.mismatch_pen, 3);
            sim.set_bus(ga.gap_pen, 2);
            sim.set_bus(ga.q_thresh, 20);
            sim.settle();
        }
        ActiveChip::PqcKyber(pq) => {
            sim.set_input(pq.clk, false);
            sim.set_input(pq.rst_n, false);
            sim.set_input(pq.en, false);
            sim.set_input(pq.sram_we, false);
            sim.settle();
            sim.clock_tick(pq.clk);
            sim.set_input(pq.rst_n, true);
            sim.set_input(pq.en, true);
            sim.set_input(pq.inv_mode, false);
            sim.settle();
        }
        ActiveChip::VideoCodec(vc) => {
            sim.set_input(vc.clk, false);
            sim.set_input(vc.rst_n, false);
            sim.set_input(vc.en, false);
            sim.set_input(vc.ref_we, false);
            sim.set_input(vc.sram_we, false);
            sim.settle();
            sim.clock_tick(vc.clk);
            sim.set_input(vc.rst_n, true);
            sim.set_input(vc.ref_we, true);
            for (slot, row) in [[10u8, 20, 30, 40], [100, 110, 120, 130], [98, 115, 118, 132], [200, 210, 220, 230]].iter().enumerate() {
                sim.set_bus(vc.ref_slot, slot as u64);
                for k in 0..4 {
                    sim.set_bus(vc.ref_in[k], row[k] as u64);
                }
                sim.clock_tick(vc.clk);
            }
            sim.set_input(vc.ref_we, false);
            sim.set_input(vc.en, true);
            sim.settle();
        }
        ActiveChip::FinHft(hf) => {
            sim.set_input(hf.clk, false);
            sim.set_input(hf.rst_n, false);
            sim.set_input(hf.en, false);
            sim.set_input(hf.book_we, false);
            sim.set_input(hf.sram_we, false);
            sim.settle();
            sim.clock_tick(hf.clk);
            sim.set_input(hf.rst_n, true);
            sim.set_input(hf.book_we, true);
            for (slot, &(p, q)) in [(10050u16, 50u8), (10020, 30), (10020, 80), (10100, 40)].iter().enumerate() {
                sim.set_bus(hf.book_slot, slot as u64);
                sim.set_bus(hf.book_price, p as u64);
                sim.set_bus(hf.book_qty, q as u64);
                sim.set_input(hf.book_valid, true);
                sim.clock_tick(hf.clk);
            }
            sim.set_input(hf.book_we, false);
            sim.set_bus(hf.min_price, 9900);
            sim.set_bus(hf.max_price, 10200);
            sim.set_bus(hf.max_order_qty, 100);
            sim.set_bus(hf.max_pos, 200);
            sim.set_input(hf.kill_n, true);
            sim.set_input(hf.ema_init_en, true);
            sim.set_bus(hf.mid_price, 10000);
            sim.set_bus(hf.alpha_k, 1);
            sim.set_bus(hf.half_spread, 5);
            sim.set_input(hf.en, true);
            sim.clock_tick(hf.clk);
            sim.set_input(hf.ema_init_en, false);
            sim.settle();
        }
        ActiveChip::CompressLz(clz) => {
            sim.set_input(clz.clk, false);
            sim.set_input(clz.rst_n, false);
            sim.set_input(clz.en, false);
            sim.set_input(clz.dict_we, false);
            sim.set_input(clz.sram_we, false);
            sim.settle();
            sim.clock_tick(clz.clk);
            sim.set_input(clz.rst_n, true);
            sim.set_input(clz.dict_we, true);
            for (slot, &sym) in [0x4142u16, 0xCAFE, 0xCAFE, 0x1234].iter().enumerate() {
                sim.set_bus(clz.dict_slot, slot as u64);
                sim.set_bus(clz.dict_sym, sym as u64);
                sim.set_input(clz.dict_valid, true);
                sim.clock_tick(clz.clk);
            }
            sim.set_input(clz.dict_we, false);
            sim.set_input(clz.en, true);
            sim.settle();
        }
        ActiveChip::RoboticsSlam(sl) => {
            sim.set_input(sl.clk, false);
            sim.set_input(sl.rst_n, false);
            sim.set_input(sl.en, false);
            sim.set_input(sl.bank_we, false);
            sim.set_input(sl.sram_we, false);
            sim.settle();
            sim.clock_tick(sl.clk);
            sim.set_input(sl.rst_n, true);
            sim.set_input(sl.bank_we, true);
            for (slot, &d) in [0x00u8, 0xA4, 0xFF, 0x55].iter().enumerate() {
                sim.set_bus(sl.bank_slot, slot as u64);
                sim.set_bus(sl.bank_desc, d as u64);
                sim.clock_tick(sl.clk);
            }
            sim.set_input(sl.bank_we, false);
            sim.set_bus(sl.contrast_thresh, 40);
            sim.set_bus(sl.ratio_margin, 2);
            sim.set_bus(sl.tol, 4);
            sim.set_input(sl.en, true);
            sim.settle();
        }
        ActiveChip::NetPacket(np) => {
            sim.set_input(np.clk, false);
            sim.set_input(np.rst_n, false);
            sim.set_input(np.en, false);
            sim.set_input(np.rule_we, false);
            sim.set_input(np.sram_we, false);
            sim.settle();
            sim.clock_tick(np.clk);
            sim.set_input(np.rst_n, true);
            sim.set_input(np.rule_we, true);
            for (slot, &(p, m, nh)) in [(0x0A14u16, 0xFFFFu16, 3u8), (0x0A10, 0xFFF0, 2), (0x0A00, 0xFF00, 1), (0x0000, 0x0000, 0)].iter().enumerate() {
                sim.set_bus(np.rule_slot, slot as u64);
                sim.set_bus(np.rule_prefix, p as u64);
                sim.set_bus(np.rule_mask, m as u64);
                sim.set_bus(np.rule_nhop, nh as u64);
                sim.set_input(np.rule_valid, true);
                sim.clock_tick(np.clk);
            }
            sim.set_input(np.rule_we, false);
            sim.set_bus(np.refill, 10);
            sim.set_bus(np.burst_cap, 60);
            sim.set_input(np.tb_init_en, true);
            sim.set_input(np.en, true);
            sim.clock_tick(np.clk);
            sim.set_input(np.tb_init_en, false);
            sim.settle();
        }
        ActiveChip::SqlOlap(sq) => {
            sim.set_input(sq.clk, false);
            sim.set_input(sq.rst_n, false);
            sim.set_input(sq.en, false);
            sim.set_input(sq.sram_we, false);
            sim.settle();
            sim.clock_tick(sq.clk);
            sim.set_input(sq.rst_n, true);
            sim.set_bus(sq.pred_lo, 40);
            sim.set_bus(sq.pred_hi, 150);
            sim.set_input(sq.en, true);
            sim.settle();
        }
        ActiveChip::QuantumQec(qq) => {
            sim.set_input(qq.clk, false);
            sim.set_input(qq.rst_n, false);
            sim.set_input(qq.en, false);
            sim.set_input(qq.sram_we, false);
            sim.settle();
            sim.clock_tick(qq.clk);
            sim.set_input(qq.rst_n, true);
            sim.set_input(qq.en, true);
            sim.settle();
        }
        ActiveChip::BioBci(bb) => {
            sim.set_input(bb.clk, false);
            sim.set_input(bb.rst_n, false);
            sim.set_input(bb.en, false);
            sim.set_input(bb.sram_we, false);
            sim.settle();
            sim.clock_tick(bb.clk);
            sim.set_input(bb.rst_n, true);
            sim.set_bus(bb.haar_thr, 30);
            sim.set_bus(bb.spike_thr, 80);
            sim.set_bus(bb.click_thr, 2);
            sim.set_bus(bb.wx[0], 1);
            sim.set_bus(bb.wy[2], 1);
            sim.set_input(bb.en, true);
            sim.settle();
        }
        ActiveChip::SatGnss(sg) => {
            sim.set_input(sg.clk, false);
            sim.set_input(sg.rst_n, false);
            sim.set_input(sg.en, false);
            sim.set_input(sg.sram_we, false);
            sim.settle();
            sim.clock_tick(sg.clk);
            sim.set_input(sg.rst_n, true);
            sim.set_bus(sg.prn_p, 0xB2);
            sim.set_bus(sg.prn_e, 0x65);
            sim.set_bus(sg.prn_l, 0x59);
            sim.set_bus(sg.lock_thr, 100);
            sim.set_input(sg.vit_init_en, true);
            sim.set_input(sg.en, true);
            sim.settle();
        }
        ActiveChip::EvMotorFoc(ev) => {
            sim.set_input(ev.clk, false);
            sim.set_input(ev.rst_n, false);
            sim.set_input(ev.en, false);
            sim.set_input(ev.sram_we, false);
            sim.settle();
            sim.clock_tick(ev.clk);
            sim.set_input(ev.rst_n, true);
            sim.set_bus(ev.id_ref, 0);
            sim.set_bus(ev.iq_ref, 60);
            sim.set_bus(ev.i_max, 90);
            sim.set_input(ev.desat_trip_n, true);
            sim.set_input(ev.en, true);
            sim.settle();
        }
    }
}

fn run_quick_sat_proof() -> FormalEquivReport {
    let mut b1 = CircuitBuilder::new("MirrorFA_Ripple4");
    let a1 = b1.input_bus::<4>("a");
    let c1 = b1.input_bus::<4>("b");
    let cin1 = b1.input("cin");
    let r1 = RippleAdder::<4>::wire(&mut b1, a1, c1, cin1);
    b1.output_bus("s", r1.sum);
    b1.output("co", r1.cout);
    let comp1 = CompiledSilicon::compile(&b1.build()).unwrap();

    let mut b2 = CircuitBuilder::new("HalfAdder_Ref4");
    let a2 = b2.input_bus::<4>("a");
    let c2 = b2.input_bus::<4>("b");
    let cin2 = b2.input("cin");
    let mut sum2 = [Signal::GND; 4];
    let mut carry = cin2;
    for i in 0..4 {
        let ha1 = HalfAdder::wire(&mut b2, a2.0[i], c2.0[i]);
        let ha2 = HalfAdder::wire(&mut b2, ha1.sum, carry);
        sum2[i] = ha2.sum;
        carry = or2(&mut b2, ha1.carry, ha2.carry);
    }
    b2.output_bus("s", Bus::new(sum2));
    b2.output("co", carry);
    let comp2 = CompiledSilicon::compile(&b2.build()).unwrap();

    let in1: Vec<NetId> = a1.to_net_vec().into_iter().chain(c1.to_net_vec()).chain([cin1.0]).collect();
    let out1: Vec<NetId> = r1.sum.to_net_vec().into_iter().chain([r1.cout.0]).collect();
    let in2: Vec<NetId> = a2.to_net_vec().into_iter().chain(c2.to_net_vec()).chain([cin2.0]).collect();
    let out2: Vec<NetId> = Bus::new(sum2).to_net_vec().into_iter().chain([carry.0]).collect();

    prove_combinational_equivalence(
        "28T-Mirror-Adder<4> == Dual-HA<4> (All 512 states)",
        &comp1,
        &in1,
        &out1,
        &comp2,
        &in2,
        &out2,
    )
}

thread_local! {
    static APP: RefCell<Option<SignOffWasmApp>> = const { RefCell::new(None) };
}

fn with_app<R>(f: impl FnOnce(&mut SignOffWasmApp) -> R) -> R {
    APP.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let app = borrow.get_or_insert_with(SignOffWasmApp::new);
        f(app)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_init() {
    with_app(|_| {});
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_select_arch(arch_id: u32) {
    with_app(|a| {
        let sat = a.sat_proof.clone();
        *a = SignOffWasmApp::build_for(
            arch_id,
            a.foundry,
            a.scanner,
            a.cooling_loc,
            a.routing_scale,
            a.thermal.target_freq_mhz,
            a.thermal.ambient_c,
            sat,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_foundry(foundry_id: u32) {
    with_app(|a| {
        let sat = a.sat_proof.clone();
        *a = SignOffWasmApp::build_for(
            a.arch_id,
            FoundrySpec::from_id(foundry_id as u8),
            a.scanner,
            a.cooling_loc,
            a.routing_scale,
            a.thermal.target_freq_mhz,
            a.thermal.ambient_c,
            sat,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_cooling_loc(loc_id: u32) {
    with_app(|a| {
        a.cooling_loc = CoolingLocation3D::from_id(loc_id as u8);
        a.thermal.cooling_loc = a.cooling_loc;
        a.rebuild_meta_json();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_scanner(scanner_id: u32) {
    with_app(|a| {
        a.scanner = LithographyScanner::from_id(scanner_id as u8);
        a.rebuild_meta_json();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_routing_scale(scale: f32) {
    with_app(|a| {
        let sat = a.sat_proof.clone();
        *a = SignOffWasmApp::build_for(
            a.arch_id,
            a.foundry,
            a.scanner,
            a.cooling_loc,
            (scale as f64).clamp(1.0, 25.0),
            a.thermal.target_freq_mhz,
            a.thermal.ambient_c,
            sat,
        );
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_target_freq_mhz(mhz: f32) {
    with_app(|a| a.thermal.target_freq_mhz = (mhz as f64).clamp(100.0, 8000.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_set_ambient_c(c: f32) {
    with_app(|a| a.thermal.ambient_c = (c as f64).clamp(-40.0, 65.0));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_step_frame(cycles: u32, dt_s: f32) {
    with_app(|a| a.step_frame(cycles, dt_s));
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_refresh_meta() {
    with_app(|a| a.rebuild_meta_json());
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
pub extern "C" fn wasm_thermal3d_ptr() -> *const f32 {
    with_app(|a| a.thermal.temp_c.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_thermal_w() -> u32 {
    GRID_W as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_thermal_h() -> u32 {
    GRID_H as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_num_tiers() -> u32 {
    with_app(|a| a.topo.num_tiers as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_tier_peaks_ptr() -> *const f32 {
    with_app(|a| a.thermal.tier_peak_c.as_ptr())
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
pub extern "C" fn wasm_metrics_ptr() -> *const f32 {
    with_app(|a| a.metrics_buf.as_ptr())
}
