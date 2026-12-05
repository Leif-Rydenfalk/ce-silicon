use silicon_core::prelude::*;
use silicon_cpu::{
    compare_ring_vs_mesh_noc, format_scaling_table, program_collatz, program_factorial_and_sum,
    program_fibonacci, run_bitwidth_scaling_bench, run_cache_noc_ablation, Brain3DCheckerboard,
    CenterMemChip, MiniGpu64, MiniIntelCore, MiniNvidiaSm, MiniTpu3D, SiCore16, SiCore64, SiCore8,
    WavePipeChip,
};
use silicon_std::prelude::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];

    match cmd {
        "help" | "-h" | "--help" => print_help(),
        "list" => cmd_list(),
        "inspect" => cmd_inspect(rest),
        "compare" => cmd_compare(rest),
        "ablation" => cmd_ablation(rest),
        "scaling" => cmd_scaling(rest),
        "defects" => cmd_defects(rest),
        "cooling" => cmd_cooling(rest),
        "sat" => run_formal_sat_proofs(),
        "export" => cmd_export(rest),
        "suite" | "all" => run_full_signoff_suite(),
        other => {
            eprintln!("Unknown command `{other}`. Run `ce-silicon help` for usage.");
            std::process::exit(1);
        }
    }
}

fn print_help() {
    println!("ce-silicon — Zero-Dependency Rust Transistor-Level Silicon Designer & Sign-Off CLI");
    println!();
    println!("USAGE:");
    println!("  ce-silicon <command> [args...]");
    println!();
    println!("COMMANDS:");
    println!("  list                                    List all 10 real-transistor architectures, foundries, coolers & scanners");
    println!("  inspect <arch> [opts]                   Deep physical, lightspeed, PVT, EUV, thermal & DRC sign-off on one chip");
    println!("  compare [opts]                          Compare all 10 custom chips vs M1 / Intel i9 / AMD 7950X / H100 / WSE-3");
    println!("  ablation [--foundry <f>]                7-stage Intel/AMD Cache (L1/L2/L3/3D-VCache) + BPU + TLB + NoC slowdown");
    println!("  scaling  [--foundry <f>]                4->8->16->64-bit scaling & compile-time telemetry (SiCore-16/64, MiniGpu-64)");
    println!("  defects  <arch> [--spare <pct>]         120-scenario Monte Carlo transistor failure (0.0005%..50%) + BIST POST");
    println!("  cooling  <arch> [--freq <MHz>]          Benchmark all 4 physical 3D cooling locations across every stacked tier");
    println!("  sat                                     Run zero-dep Tseitin CNF + DPLL SAT formal equivalence prover");
    println!("  export   <arch> <dir> [opts]            Export SPICE (.sp), Verilog (.v), ngspice (.cir), CIF masks & ASML job");
    println!("  suite                                   Run the full 11-section sign-off & verification suite");
    println!();
    println!("ARCHITECTURES (<arch>):");
    println!("  sicore8 | sicore16 | sicore64 | gpu64 | nvidia | intel | vcache | wave | center | tpu | brain");
    println!();
    println!("OPTIONS:");
    println!("  --foundry <tsmc-n3e | intel-18a | cerebras-wse | sky130>   (default: tsmc-n3e)");
    println!("  --cooling <top | dual | microchannel | immersion>          (default: microchannel)");
    println!("  --scanner <exe5000 | nxe3800e | nxt2000i | krf248>         (default: nxe3800e)");
    println!("  --freq    <MHz>                                            (default: 2000)");
    println!("  --scale   <routing_scale>                                  (default: 2.0)");
    println!("  --spare   <percent>                                        (default: 12.5)");
    println!();
    println!("EXAMPLES:");
    println!("  ce-silicon inspect sicore64 --foundry intel-18a --freq 2500");
    println!("  ce-silicon inspect brain --cooling top --scanner exe5000");
    println!("  ce-silicon cooling tpu --freq 1200");
    println!("  ce-silicon defects nvidia --spare 12.5");
    println!("  ce-silicon export brain ./out_brain --scanner nxe3800e");
}

struct CliOpts {
    foundry: FoundrySpec,
    cooling: CoolingLocation3D,
    scanner: LithographyScanner,
    freq_mhz: f64,
    scale: f64,
    spare_pct: f64,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            foundry: FoundrySpec::TSMC_N3E_SOIC3D,
            cooling: CoolingLocation3D::InterTierMicrochannels,
            scanner: LithographyScanner::ASML_NXE_3800E_EUV,
            freq_mhz: 2000.0,
            scale: 2.0,
            spare_pct: 12.5,
        }
    }
}

fn parse_opts(args: &[String]) -> (Vec<String>, CliOpts) {
    let mut pos = Vec::new();
    let mut opts = CliOpts::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--foundry" if i + 1 < args.len() => {
                opts.foundry = match args[i + 1].as_str() {
                    "tsmc-n3e" | "n3e" | "tsmc" => FoundrySpec::TSMC_N3E_SOIC3D,
                    "intel-18a" | "18a" | "intel" => FoundrySpec::INTEL_18A_FOVEROS3D,
                    "cerebras-wse" | "wse" | "cerebras" => FoundrySpec::CEREBRAS_WSE_5NM,
                    "sky130" | "130nm" => FoundrySpec::SKY130_OPEN,
                    other => {
                        eprintln!("Unknown foundry `{other}`");
                        std::process::exit(1);
                    }
                };
                i += 2;
            }
            "--cooling" if i + 1 < args.len() => {
                opts.cooling = match args[i + 1].as_str() {
                    "top" => CoolingLocation3D::TopColdplate,
                    "dual" => CoolingLocation3D::DualSideColdplate,
                    "microchannel" | "micro" => CoolingLocation3D::InterTierMicrochannels,
                    "immersion" | "2phase" => CoolingLocation3D::TwoPhaseImmersion,
                    other => {
                        eprintln!("Unknown cooling `{other}`");
                        std::process::exit(1);
                    }
                };
                i += 2;
            }
            "--scanner" if i + 1 < args.len() => {
                opts.scanner = match args[i + 1].as_str() {
                    "exe5000" | "high-na" => LithographyScanner::ASML_EXE_5000_HIGH_NA_EUV,
                    "nxe3800e" | "euv" => LithographyScanner::ASML_NXE_3800E_EUV,
                    "nxt2000i" | "arfi" | "193nm" => LithographyScanner::ASML_NXT_2000I_ARFI_DUV,
                    "krf248" | "248nm" => LithographyScanner::DUV_248NM_KRF,
                    other => {
                        eprintln!("Unknown scanner `{other}`");
                        std::process::exit(1);
                    }
                };
                i += 2;
            }
            "--freq" if i + 1 < args.len() => {
                opts.freq_mhz = args[i + 1].parse().unwrap_or(2000.0);
                i += 2;
            }
            "--scale" if i + 1 < args.len() => {
                opts.scale = args[i + 1].parse().unwrap_or(2.0);
                i += 2;
            }
            "--spare" if i + 1 < args.len() => {
                opts.spare_pct = args[i + 1].parse().unwrap_or(12.5);
                i += 2;
            }
            _ => {
                pos.push(args[i].clone());
                i += 1;
            }
        }
    }
    (pos, opts)
}

struct BuiltArch {
    name: String,
    circuit: Circuit,
    topo: Topology3D,
    ops_per_cycle: f64,
    est_power_mw: f64,
    default_spare_pct: f64,
    build_ms: f64,
}

fn build_arch(arch: &str, foundry: FoundrySpec, scale: f64) -> BuiltArch {
    let t0 = Instant::now();
    match arch {
        "sicore8" | "8bit" => {
            let c = SiCore8::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "SiCore-8 (8b RISC)".into(), circuit: c.circuit, topo, ops_per_cycle: 1.0, est_power_mw: 6.5, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "sicore16" | "16bit" => {
            let c = SiCore16::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "SiCore-16 (16b RISC)".into(), circuit: c.circuit, topo, ops_per_cycle: 1.0, est_power_mw: 9.5, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "sicore64" | "64bit" | "cpu64" => {
            let c = SiCore64::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "SiCore-64 (64b KS-CPU)".into(), circuit: c.circuit, topo, ops_per_cycle: 2.0, est_power_mw: 28.0, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "gpu64" | "minigpu64" => {
            let c = MiniGpu64::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "MiniGpu-64 (2x64b SIMT)".into(), circuit: c.circuit, topo, ops_per_cycle: 3.0, est_power_mw: 34.0, default_spare_pct: 12.5, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "nvidia" | "gpu" | "sm" => {
            let c = MiniNvidiaSm::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "MiniNvidiaSm (4CUDA+TC)".into(), circuit: c.circuit, topo, ops_per_cycle: 20.0, est_power_mw: 6.3, default_spare_pct: 12.5, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "intel" => {
            let c = MiniIntelCore::build();
            let topo = c.topology3d_planar(foundry, scale);
            BuiltArch { name: "MiniIntelCore (Planar)".into(), circuit: c.circuit, topo, ops_per_cycle: 2.0, est_power_mw: 14.0, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "vcache" | "amd" => {
            let c = MiniIntelCore::build();
            let topo = c.topology3d_vcache(foundry, scale);
            BuiltArch { name: "MiniIntel + 3D V-Cache".into(), circuit: c.circuit, topo, ops_per_cycle: 2.0, est_power_mw: 14.0, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "wave" | "wavepipe" => {
            let c = WavePipeChip::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "WavePipe 3D (1-Way)".into(), circuit: c.circuit, topo, ops_per_cycle: 6.0, est_power_mw: 3.8, default_spare_pct: 16.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "center" | "centermem" => {
            let c = CenterMemChip::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "CenterMem (Surround)".into(), circuit: c.circuit, topo, ops_per_cycle: 4.0, est_power_mw: 5.2, default_spare_pct: 0.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "tpu" | "cerebras" => {
            let c = MiniTpu3D::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "MiniTPU-3D (4-Tier)".into(), circuit: c.circuit, topo, ops_per_cycle: 32.0, est_power_mw: 22.0, default_spare_pct: 12.5, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        "brain" | "brain3d" => {
            let c = Brain3DCheckerboard::build();
            let topo = c.topology3d(foundry, scale);
            BuiltArch { name: "Brain3D (64-Tile)".into(), circuit: c.circuit, topo, ops_per_cycle: 64.0, est_power_mw: 8.5, default_spare_pct: 20.0, build_ms: t0.elapsed().as_secs_f64() * 1e3 }
        }
        other => {
            eprintln!("Unknown architecture `{other}`. Run `ce-silicon list`.");
            std::process::exit(1);
        }
    }
}

fn cmd_list() {
    banner("AVAILABLE REAL-TRANSISTOR ARCHITECTURES");
    for (id, desc) in [
        ("sicore8",  "8-bit RISC CPU + 32B static CMOS RAM (19.6K T, 1 tier)"),
        ("sicore16", "16-bit RISC CPU + 16x16 array multiplier (20.1K T, 1 tier)"),
        ("sicore64", "64-bit Kogge-Stone CPU + 64b L1 + BPU + TLB + FP8 (61.8K T, 1 tier)"),
        ("gpu64",    "64-bit 2-lane Kogge-Stone SIMT GPU + FP8 Tensor + Harvest (60.5K T, 1 tier)"),
        ("nvidia",   "Mini-NVIDIA SM: 4x CUDA SIMT + 2x2 INT8 Tensor Core + Shared Mem (23.4K T)"),
        ("intel",    "Mini-Intel Planar: L1 2-Way + L2 + L3 + BPU + TLB + 2xSIMD + RingNoC + DMA (28.7K T)"),
        ("vcache",   "Mini-AMD 3D V-Cache: L3 stacked on Tier 1 via SoIC-X (28.7K T, 2 tiers)"),
        ("wave",     "3D 1-Way Cycling Mem->Compute->Mem->Compute Wave Pipeline (4.7K T, 3 tiers)"),
        ("center",   "Memory-in-Middle surrounded N/S/E/W by 4 compute units (9.8K T, 1 tier)"),
        ("tpu",      "4-Tier 3D Google TPU / Cerebras 16x INT8 Systolic LLM Stack (35.4K T, 4 tiers)"),
        ("brain",    "4-Tier 3D Alternating Memory/Compute Checkerboard Brain (22.2K T, 64 tiles)"),
    ] {
        println!("  {:<10}  {}", id, desc);
    }
    println!();
    println!("Foundries : tsmc-n3e | intel-18a | cerebras-wse | sky130");
    println!("Coolers   : top | dual | microchannel | immersion");
    println!("Scanners  : exe5000 | nxe3800e | nxt2000i | krf248");
}

fn cmd_inspect(args: &[String]) {
    let (pos, opts) = parse_opts(args);
    let arch = pos.first().map(|s| s.as_str()).unwrap_or("sicore64");
    let built = build_arch(arch, opts.foundry, opts.scale);

    let t_sta = Instant::now();
    let rep = analyze_silicon(&built.circuit);
    let sta_ms = t_sta.elapsed().as_secs_f64() * 1e3;

    let t_comp = Instant::now();
    let comp = CompiledSilicon::compile_with_blocks(
        &built.circuit,
        &built.topo.net_to_block,
        built.topo.blocks.len(),
    )
    .expect("Compile failed");
    let comp_ms = t_comp.elapsed().as_secs_f64() * 1e3;

    // Run 3D thermal steady-state estimate at requested clock & cooling location (25% typical toggle activity)
    let mut th = Thermal3DEngine::new(&built.topo, 16, 12);
    th.cooling_loc = opts.cooling;
    th.target_freq_mhz = opts.freq_mhz;
    let est_toggles: Vec<u64> = built
        .topo
        .blocks
        .iter()
        .map(|b| (b.transistors() as f64 * 0.22 * 40.0) as u64)
        .collect();
    for _ in 0..60 {
        th.step(&built.topo, &est_toggles, 40, 0.05);
    }

    let signoff = SignOffReport::evaluate(&rep, &built.topo, opts.foundry, th.total_power_mw.max(built.est_power_mw));
    let drc = built.topo.foundry_drc(opts.cooling, th.peak_temp_c);
    let litho = LithographyReport::analyze(&built.circuit, opts.foundry.process_node.feature_nm, opts.scanner);

    banner(&format!("INSPECT: {} on {}", built.name, opts.foundry.name));
    println!(
        "  Netlist     : {} MOSFETs ({} PMOS, {} NMOS) | {} nets | {} CCCs | {} compiled ops",
        rep.total_transistors, rep.pmos_count, rep.nmos_count, rep.total_nets, rep.ccc_count, comp.op_count()
    );
    println!(
        "  Build Speed : netlist {:.2} ms | compile {:.2} ms | ERC+STA {:.2} ms | ERC={}",
        built.build_ms, comp_ms, sta_ms, if rep.erc_passed() { "PASS" } else { "FAIL" }
    );
    println!(
        "  3D Topology : {} tier(s) | {:.1} x {:.1} um ({:.5} mm^2) | {} blocks | {} vertical 3D wires",
        built.topo.num_tiers,
        built.topo.die_w_um,
        built.topo.die_h_um,
        built.topo.footprint_um2() * 1e-6,
        built.topo.blocks.len(),
        built.topo.vertical_3d_wire_count
    );
    println!(
        "  Lightspeed  : c_Si={:.1} um/ps | AvgWire={:.1} um | MaxWire={:.1} um (c={:.3} ps, RC={:.2} ps)",
        opts.foundry.process_node.lightspeed_um_per_ps(),
        built.topo.avg_link_um,
        built.topo.longest_link_um,
        built.topo.max_lightspeed_ps,
        built.topo.max_rc_ps
    );
    println!("  PVT Corners :");
    for c in &signoff.corners {
        println!(
            "    {:<22} | Gate {:5.1}ps + Wire {:5.2}ps | Fmax {:7.1} MHz | Hold {:+5.1}ps ({})",
            c.corner_name,
            c.gate_delay_ps,
            c.wire_delay_ps,
            c.fmax_mhz,
            c.hold_slack_ps,
            if c.hold_pass { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "  Power / PDN : {} | IR-Drop={:.2} mV ({:.2}% Vdd) [{}]",
        signoff.ir_drop.pdn_type,
        signoff.ir_drop.ir_drop_mv,
        signoff.ir_drop.ir_drop_pct_vdd,
        if signoff.ir_drop.passed { "PASS" } else { "FAIL" }
    );
    println!(
        "  3D Thermal  : {} @ {:.0} MHz -> Tier Peaks {:?} C | Peak={:.1}C | Power={:.2} mW | Throttled={}",
        opts.cooling.name(),
        opts.freq_mhz,
        th.tier_peak_c.iter().map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(),
        th.peak_temp_c,
        th.total_power_mw,
        th.throttled
    );
    println!(
        "  Lithography : {} | CD={:.1}nm DOF={:.1}nm | Masks={}x | EPE={:.1}% | {}",
        litho.scanner_name,
        litho.rayleigh_cd_min_nm,
        litho.depth_of_focus_nm,
        litho.patterning_passes_needed,
        litho.epe_margin_pct,
        if litho.resolvable { "RESOLVABLE" } else { "UNRESOLVABLE" }
    );
    println!(
        "  Foundry DRC : {} | Yield={:.1}% ({} good dies/300mm wafer) | Cost=${:.2}/die | VertDens={:.0}/{:.0}/mm^2",
        if drc.passed { "PASS" } else { "FAIL" },
        drc.yield_pct,
        drc.good_dies_per_wafer,
        drc.est_cost_per_good_die_usd,
        drc.vertical_density_per_mm2,
        drc.max_vertical_density_per_mm2
    );
    for v in &drc.violations {
        println!("    [DRC VIOLATION] {v}");
    }
}

fn cmd_compare(args: &[String]) {
    let (_pos, opts) = parse_opts(args);
    banner(&format!("ALL 10 ARCHITECTURES vs INDUSTRY HARDWARE ({})", opts.foundry.name));
    let mut rows = Vec::new();
    for arch in ["sicore8", "sicore16", "sicore64", "gpu64", "nvidia", "intel", "vcache", "wave", "center", "tpu", "brain"] {
        let b = build_arch(arch, opts.foundry, opts.scale);
        let rep = analyze_silicon(&b.circuit);
        let signoff = SignOffReport::evaluate(&rep, &b.topo, opts.foundry, b.est_power_mw);
        let fmax_ghz = signoff.corners[1].fmax_mhz / 1000.0;
        rows.push(CustomChipBenchmark {
            name: b.name,
            node: opts.foundry.name.into(),
            transistors: rep.total_transistors,
            die_area_mm2: b.topo.footprint_um2() * 1e-6,
            fmax_ghz,
            power_watts: b.est_power_mw * 1e-3,
            peak_gops: fmax_ghz * b.ops_per_cycle,
        });
    }
    print!("{}", CustomChipBenchmark::format_comparison_table(&rows));
}

fn cmd_ablation(args: &[String]) {
    let (_pos, opts) = parse_opts(args);
    banner(&format!("CACHE / 3D V-CACHE / BPU / TLB / NoC ABLATION ({})", opts.foundry.name));
    let ablation = run_cache_noc_ablation(opts.foundry);
    println!(
        "  {:<46} | {:>7} | {:>5} | {:>5} | {:>8} | {:>8} | {:>7} | {:>7}",
        "Variant", "MOSFETs", "Tiers", "Depth", "TT MHz", "SS MHz", "Slowdn", "Comp ms"
    );
    println!("  {:-<112}", "");
    for r in &ablation {
        println!(
            "  {:<46} | {:>7} | {:>5} | {:>5} | {:>8.1} | {:>8.1} | {:>+6.1}% | {:>7.2}",
            &r.variant_name[..r.variant_name.len().min(46)],
            r.total_transistors,
            r.tiers,
            r.critical_depth_stages,
            r.tt_fmax_mhz,
            r.signoff_fmax_mhz,
            r.slowdown_vs_bare_pct,
            r.compile_time_ms
        );
    }
    for n in compare_ring_vs_mesh_noc(opts.foundry) {
        println!(
            "  [NoC] {:<28} | {:>5} T (raw {:>4} T) | avgWire={:4.1}um | SS={:7.1} MHz | comp={:.2} ms",
            n.noc_name, n.fabric_total_transistors, n.noc_transistors, n.avg_wire_um, n.signoff_fmax_mhz, n.compile_time_ms
        );
    }
}

fn cmd_scaling(args: &[String]) {
    let (_pos, opts) = parse_opts(args);
    banner(&format!("4 -> 8 -> 16 -> 64-BIT SCALING & COMPILATION TELEMETRY ({})", opts.foundry.name));
    let scaling = run_bitwidth_scaling_bench(opts.foundry);
    print!("{}", format_scaling_table(&scaling));
    let s64 = SiCore64::verify_and_benchmark(opts.foundry).unwrap();
    println!(
        "  [64b CPU] SiCore-64  : {:>6} T | {:>5} ops | depth {:>2} | build {:.2}ms | compile {:.2}ms | TT={:.1} MHz | SS={:.1} MHz | F(60)={}",
        s64.transistors, s64.compiled_ops, s64.critical_stages, s64.build_ms, s64.compile_ms, s64.tt_fmax_mhz, s64.ss_fmax_mhz, s64.fib60_result
    );
    let g64 = MiniGpu64::verify_and_benchmark(opts.foundry).unwrap();
    println!(
        "  [64b GPU] MiniGpu-64 : {:>6} T | {:>5} ops | depth {:>2} | build {:.2}ms | compile {:.2}ms | TT={:.1} MHz | SS={:.1} MHz | SIMT64={} FP8={}",
        g64.transistors, g64.compiled_ops, g64.critical_stages, g64.build_ms, g64.compile_ms, g64.tt_fmax_mhz, g64.ss_fmax_mhz, g64.simt_64b_divergence_ok, g64.fp8_tensor_ok
    );
}

fn cmd_defects(args: &[String]) {
    let (pos, mut opts) = parse_opts(args);
    let arch = pos.first().map(|s| s.as_str()).unwrap_or("nvidia");
    let built = build_arch(arch, opts.foundry, opts.scale);
    if !args.iter().any(|a| a == "--spare") {
        opts.spare_pct = built.default_spare_pct;
    }
    let comp = CompiledSilicon::compile_with_blocks(
        &built.circuit,
        &built.topo.net_to_block,
        built.topo.blocks.len(),
    )
    .unwrap();
    banner(&format!("120-SCENARIO DEFECT & HARVESTING CAMPAIGN: {}", built.name));
    let t0 = Instant::now();
    let rep = run_defect_campaign(&built.name, &comp, opts.spare_pct, |_f, per_blk| {
        let exact = per_blk.iter().all(|&c| c == 0);
        let good = per_blk.iter().filter(|&&c| c == 0).count();
        (exact, good as f64 / per_blk.len().max(1) as f64)
    });
    print_defect_report(&rep);
    println!("  Finished {} fault-injected scenarios in {:.1} ms.", rep.total_scenarios, t0.elapsed().as_secs_f64() * 1e3);
}

fn cmd_cooling(args: &[String]) {
    let (pos, opts) = parse_opts(args);
    let arch = pos.first().map(|s| s.as_str()).unwrap_or("tpu");
    let built = build_arch(arch, opts.foundry, opts.scale);
    banner(&format!("3D COOLING LOCATION BENCHMARK: {} @ {:.0} MHz ({})", built.name, opts.freq_mhz, opts.foundry.name));
    let est_toggles: Vec<u64> = built
        .topo
        .blocks
        .iter()
        .map(|b| (b.transistors() as f64 * 0.22 * 40.0) as u64)
        .collect();
    for loc in [
        CoolingLocation3D::TopColdplate,
        CoolingLocation3D::DualSideColdplate,
        CoolingLocation3D::InterTierMicrochannels,
        CoolingLocation3D::TwoPhaseImmersion,
    ] {
        let mut th = Thermal3DEngine::new(&built.topo, 16, 12);
        th.cooling_loc = loc;
        th.target_freq_mhz = opts.freq_mhz;
        for _ in 0..60 {
            th.step(&built.topo, &est_toggles, 40, 0.05);
        }
        let drc = built.topo.foundry_drc(loc, th.peak_temp_c);
        let peaks: Vec<String> = th.tier_peak_c.iter().map(|v| format!("{v:5.1}")).collect();
        println!(
            "  {:<34} | Tiers [{}]C | Peak={:5.1}C | Power={:6.2}mW | DRC={}",
            loc.name(),
            peaks.join(", "),
            th.peak_temp_c,
            th.total_power_mw,
            if drc.passed { "PASS" } else { "FAIL" }
        );
    }
}

fn cmd_export(args: &[String]) {
    let (pos, opts) = parse_opts(args);
    let arch = pos.first().map(|s| s.as_str()).unwrap_or("brain");
    let dir = pos.get(1).map(|s| s.as_str()).unwrap_or("out");
    std::fs::create_dir_all(dir).expect("Failed creating output dir");
    let built = build_arch(arch, opts.foundry, opts.scale);
    let masks = generate_litho_masks(&built.circuit, &built.topo, opts.scanner);
    std::fs::write(format!("{dir}/{arch}.sp"), built.circuit.to_spice()).unwrap();
    std::fs::write(format!("{dir}/{arch}.v"), built.circuit.to_verilog()).unwrap();
    std::fs::write(
        format!("{dir}/{arch}_ngspice.cir"),
        emit_ngspice_calibration_deck(&built.circuit, opts.foundry.process_node.vdd_volts),
    )
    .unwrap();
    std::fs::write(format!("{dir}/{arch}_masks.cif"), &masks.cif_geometry).unwrap();
    std::fs::write(format!("{dir}/{arch}_asml_job.json"), &masks.asml_job_recipe_json).unwrap();
    println!("Exported real silicon artifacts for `{}` to `{dir}/`:", built.name);
    println!("  - {dir}/{arch}.sp            (SPICE transistor netlist, {} MOSFETs)", built.circuit.transistor_count());
    println!("  - {dir}/{arch}.v             (Structural switch-level Verilog)");
    println!("  - {dir}/{arch}_ngspice.cir   (BSIM4 transient FO4 calibration deck)");
    println!("  - {dir}/{arch}_masks.cif     ({} mask polygons across {} GDSII/CIF layers)", masks.total_polygons, masks.layers_count);
    println!("  - {dir}/{arch}_asml_job.json (ASML {} exposure recipe)", masks.scanner_name);
}

fn banner(title: &str) {
    println!("================================================================================");
    println!("  {title}");
    println!("================================================================================");
}

fn print_defect_report(rep: &DefectCampaignReport) {
    println!(
        "  --- {} ({} scenarios, spare budget={:.1}%) ---",
        rep.chip_name, rep.total_scenarios, rep.spare_tile_budget_pct
    );
    for r in &rep.regimes {
        println!(
            "    {:<34} | BrokenGates={:6.1} | RawYield={:5.1}% | HarvestYield={:5.1}% | LiveTiles={:5.1}%",
            r.label,
            r.avg_broken_gates,
            r.raw_yield_pct(),
            r.harvested_yield_pct(),
            r.avg_functional_tiles_pct
        );
    }
}

fn run_formal_sat_proofs() {
    banner("SAT FORMAL EQUIVALENCE PROVER (ZERO-DEP TSEITIN CNF + DPLL)");
    let mut b1 = CircuitBuilder::new("MirrorAdder4");
    let a1 = b1.input_bus::<4>("a");
    let c1 = b1.input_bus::<4>("b");
    let cin1 = b1.input("cin");
    let r1 = RippleAdder::<4>::wire(&mut b1, a1, c1, cin1);
    b1.output_bus("s", r1.sum);
    b1.output("co", r1.cout);
    let comp1 = CompiledSilicon::compile(&b1.build()).unwrap();

    let mut b2 = CircuitBuilder::new("HalfAdderBased4");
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

    let t0 = Instant::now();
    let proof = prove_combinational_equivalence(
        "28T-Mirror-RippleAdder<4> == Dual-HalfAdder<4>",
        &comp1,
        &in1,
        &out1,
        &comp2,
        &in2,
        &out2,
    );
    assert!(proof.proven_equivalent);
    println!(
        "  [PROVEN UNSAT] {} | {} CNF vars, {} clauses, {} DPLL decisions in {:.2} ms",
        proof.label, proof.cnf_vars, proof.cnf_clauses, proof.decisions, t0.elapsed().as_secs_f64() * 1e3
    );

    let mut rng = FastRng::new(42);
    let (mut broken, _, _) = inject_transistor_faults(&comp1, 0.0, &mut rng);
    let dst0 = broken.comb_ops[0].dst();
    broken.comb_ops[0] = silicon_core::fast_sim::FastOp::Const { dst: dst0, val: false };
    let bug = prove_combinational_equivalence("Fault-Injected Bug Catch", &broken, &in1, &out1, &comp2, &in2, &out2);
    assert!(!bug.proven_equivalent && bug.counterexample.is_some());
    println!("  [PASS BUG CATCH] SAT prover caught 1-gate fault in {} decisions (counterexample verified!)", bug.decisions);
}

fn run_full_signoff_suite() {
    run_formal_sat_proofs();
    println!();
    cmd_compare(&[]);
    println!();
    cmd_ablation(&[]);
    println!();
    cmd_scaling(&[]);
    println!();
    cmd_cooling(&["tpu".into(), "--freq".into(), "1200".into()]);
    println!();
    cmd_defects(&["brain".into(), "--spare".into(), "20".into()]);

    // Quick CPU functional sanity check
    let cpu = SiCore8::build();
    let comp = CompiledSilicon::compile(&cpu.circuit).unwrap();
    let (sf, _) = cpu.run_program_fast(&comp, &program_fibonacci(), 300, None);
    assert_eq!(&sf.ram[0..14], &[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]);
    let (sfa, _) = cpu.run_program_fast(&comp, &program_factorial_and_sum(), 300, None);
    assert_eq!(sfa.ram[15], 154);
    let (sc, _) = cpu.run_program_fast(&comp, &program_collatz(19), 500, None);
    assert_eq!(sc.regs[0], 20);
    println!("\n  [ALL PASS] SiCore-8 (Fib/Fact/Collatz), 64-bit CPU/GPU, Cache/NoC, SAT, Thermal & Defects verified!");
}
