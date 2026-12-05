use silicon_core::prelude::*;
use silicon_cpu::{
    program_collatz, program_factorial_and_sum, program_fibonacci, program_silicon_pong, SiCore8,
    BTN_AI_AUTO, BTN_LEFT, BTN_RIGHT,
};
use silicon_std::prelude::*;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");

    match mode {
        "validate" => run_validation(),
        "bench" => run_benchmarks(),
        "export" => run_exports(args.get(2).map(|s| s.as_str()).unwrap_or("out")),
        _ => {
            run_validation();
            println!();
            run_benchmarks();
        }
    }
}

fn banner(title: &str) {
    println!("================================================================================");
    println!("  {title}");
    println!("================================================================================");
}

fn run_validation() {
    banner("1. LAYER 0-2: STANDARD CELLS & EXHAUSTIVE MATH VALIDATION (64-WAY SIMD)");
    validate_math_exhaustive();

    banner("2. LAYER 3: REAL 6T SRAM 16x8 MACRO (BRYANT PHYSICS + MARCH C- TEST)");
    validate_sram6t();

    banner("3. LAYER 4: SiCore-8 CPU + LIGHTSPEED TOPOLOGY + THERMAL + CROSS-VALIDATION");
    validate_cpu_topology_thermal_and_pong();
}

fn validate_math_exhaustive() {
    // 8-bit Add/Sub exhaustive (131,072 vectors)
    let mut b = CircuitBuilder::new("AddSub8");
    let a = b.input_bus::<8>("a");
    let bb = b.input_bus::<8>("b");
    let sub = b.input("sub");
    let out = AddSub::<8>::wire(&mut b, a, bb, sub);
    b.output_bus("result", out.result);
    b.output("carry", out.carry);
    b.output("overflow", out.overflow);
    let circ = b.build();
    let rep = analyze_silicon(&circ);
    assert!(rep.erc_passed());
    let t0 = Instant::now();
    let mut simd = Simd64SiliconSim::new(&circ).unwrap();
    let mut n = 0usize;
    for is_sub in [false, true] {
        simd.set_input_all(sub, is_sub);
        for va in 0..256u64 {
            simd.set_bus_all(a, va);
            for b0 in (0..256u64).step_by(64) {
                let bl: [u64; 64] = std::array::from_fn(|i| b0 + i as u64);
                simd.set_bus_lanes(bb, &bl);
                simd.eval_comb();
                let res = simd.get_bus_lanes(out.result);
                for lane in 0..64 {
                    let vb = bl[lane];
                    let exp = if !is_sub {
                        (va + vb) & 0xFF
                    } else {
                        va.wrapping_sub(vb) & 0xFF
                    };
                    assert_eq!(res[lane], exp);
                    n += 1;
                }
            }
        }
    }
    println!(
        "  [PASS] AddSub<8>: ALL {n} vectors verified in {:.2} ms ({} T, depth {} stages)",
        t0.elapsed().as_secs_f64() * 1000.0,
        circ.transistor_count(),
        rep.critical_depth_stages
    );

    // 8x8 -> 16-bit Full CMOS Array Multiplier exhaustive (65,536 vectors)
    let mut b = CircuitBuilder::new("Mul8x8Full");
    let a = b.input_bus::<8>("a");
    let bb = b.input_bus::<8>("b");
    let prod = ArrayMultiplier8x8Full::wire(&mut b, a, bb).prod;
    b.output_bus("prod", prod);
    let circ = b.build();
    let rep = analyze_silicon(&circ);
    assert!(rep.erc_passed());
    let t0 = Instant::now();
    let mut simd = Simd64SiliconSim::new(&circ).unwrap();
    for va in 0..256u64 {
        simd.set_bus_all(a, va);
        for b0 in (0..256u64).step_by(64) {
            let bl: [u64; 64] = std::array::from_fn(|i| b0 + i as u64);
            simd.set_bus_lanes(bb, &bl);
            simd.eval_comb();
            let res = simd.get_bus_lanes(prod);
            for lane in 0..64 {
                assert_eq!(res[lane], va * bl[lane]);
            }
        }
    }
    println!(
        "  [PASS] ArrayMultiplier8x8Full: ALL 65536 pairs verified in {:.2} ms ({} T, depth {} stages)",
        t0.elapsed().as_secs_f64() * 1000.0,
        circ.transistor_count(),
        rep.critical_depth_stages
    );

    // 8-bit CMOS Restoring Divider exhaustive (65,536 vectors)
    let mut b = CircuitBuilder::new("Div8");
    let a = b.input_bus::<8>("dividend");
    let bb = b.input_bus::<8>("divisor");
    let div = RestoringDivider8::wire(&mut b, a, bb);
    b.output_bus("quot", div.quotient);
    b.output_bus("rem", div.remainder);
    b.output("div0", div.div_by_zero);
    let circ = b.build();
    let rep = analyze_silicon(&circ);
    assert!(rep.erc_passed());
    let t0 = Instant::now();
    let mut simd = Simd64SiliconSim::new(&circ).unwrap();
    for va in 0..256u64 {
        simd.set_bus_all(a, va);
        for b0 in (0..256u64).step_by(64) {
            let bl: [u64; 64] = std::array::from_fn(|i| b0 + i as u64);
            simd.set_bus_lanes(bb, &bl);
            simd.eval_comb();
            let qs = simd.get_bus_lanes(div.quotient);
            let rs = simd.get_bus_lanes(div.remainder);
            for lane in 0..64 {
                let vb = bl[lane];
                if vb == 0 {
                    assert!(simd.get_lane(div.div_by_zero, lane));
                } else {
                    assert_eq!(qs[lane], va / vb);
                    assert_eq!(rs[lane], va % vb);
                }
            }
        }
    }
    println!(
        "  [PASS] RestoringDivider8: ALL 65536 pairs verified in {:.2} ms ({} T, depth {} stages)",
        t0.elapsed().as_secs_f64() * 1000.0,
        circ.transistor_count(),
        rep.critical_depth_stages
    );

    // Full 8-bit CMOS ALU exhaustive (524,288 vectors across all 8 ops!)
    let mut b = CircuitBuilder::new("Alu8");
    let a = b.input_bus::<8>("a");
    let bb = b.input_bus::<8>("b");
    let op = b.input_bus::<3>("op");
    let alu = Alu8::wire(&mut b, a, bb, op);
    b.output_bus("res", alu.result);
    let circ = b.build();
    let rep = analyze_silicon(&circ);
    assert!(rep.erc_passed());
    let t0 = Instant::now();
    let mut simd = Simd64SiliconSim::new(&circ).unwrap();
    let mut count = 0usize;
    for opcode in 0..8u8 {
        simd.set_bus_all(op, opcode as u64);
        for va in 0..256u64 {
            simd.set_bus_all(a, va);
            for b0 in (0..256u64).step_by(64) {
                let bl: [u64; 64] = std::array::from_fn(|i| b0 + i as u64);
                simd.set_bus_lanes(bb, &bl);
                simd.eval_comb();
                let rs = simd.get_bus_lanes(alu.result);
                for lane in 0..64 {
                    let vb = bl[lane];
                    let exp = match opcode {
                        ALU_ADD => (va + vb) & 0xFF,
                        ALU_SUB => va.wrapping_sub(vb) & 0xFF,
                        ALU_MUL => (va * vb) & 0xFF,
                        ALU_AND => va & vb,
                        ALU_OR => va | vb,
                        ALU_XOR => va ^ vb,
                        ALU_SHL => (va << (vb & 7)) & 0xFF,
                        ALU_SHR => (va >> (vb & 7)) & 0xFF,
                        _ => unreachable!(),
                    };
                    assert_eq!(rs[lane], exp);
                    count += 1;
                }
            }
        }
    }
    println!(
        "  [PASS] Alu8 (all 8 ops): ALL {count} vectors verified in {:.2} ms ({} T, depth {} stages)",
        t0.elapsed().as_secs_f64() * 1000.0,
        circ.transistor_count(),
        rep.critical_depth_stages
    );
}

fn validate_sram6t() {
    let mut b = CircuitBuilder::new("Sram6T_16x8");
    let sram = Sram6TBank16x8::build(&mut b);
    let circ = b.build();
    let rep = analyze_silicon(&circ);
    assert!(rep.erc_passed());

    let mut sw = SwitchSim::new(&circ);
    for r in 0..16 {
        for c in 0..8 {
            sw.force_signal(sram.cell_q[r][c], LogicVal::Low);
        }
    }
    sw.set_input(sram.we, false);
    sw.set_input(sram.wl_en, false);
    sw.set_input(sram.pre_n, true);
    sw.enqueue_all();
    sw.settle(200_000);
    sw.reset_telemetry();

    let wr = |sw: &mut SwitchSim, addr: u8, val: u8| {
        sw.set_input(sram.wl_en, false);
        sw.set_input(sram.pre_n, true);
        sw.set_bus(sram.addr, addr as u64);
        sw.set_bus(sram.wdata, val as u64);
        sw.set_input(sram.we, true);
        sw.settle(100_000);
        sw.set_input(sram.wl_en, true);
        sw.settle(100_000);
        sw.set_input(sram.wl_en, false);
        sw.settle(100_000);
        sw.set_input(sram.we, false);
        sw.settle(100_000);
    };
    let rd = |sw: &mut SwitchSim, addr: u8| -> u8 {
        sw.set_input(sram.wl_en, false);
        sw.set_input(sram.we, false);
        sw.set_bus(sram.addr, addr as u64);
        sw.set_input(sram.pre_n, false);
        sw.settle(100_000);
        sw.set_input(sram.pre_n, true);
        sw.settle(100_000);
        sw.set_input(sram.wl_en, true);
        sw.settle(100_000);
        let v = sw.get_bus(sram.rdata).unwrap() as u8;
        sw.set_input(sram.wl_en, false);
        sw.settle(100_000);
        v
    };

    let t0 = Instant::now();
    for a in 0..16u8 { wr(&mut sw, a, 0x00); }
    for a in 0..16u8 { assert_eq!(rd(&mut sw, a), 0x00); wr(&mut sw, a, 0xFF); }
    for a in 0..16u8 { assert_eq!(rd(&mut sw, a), 0xFF); wr(&mut sw, a, 0x00); }
    for a in (0..16u8).rev() { assert_eq!(rd(&mut sw, a), 0x00); wr(&mut sw, a, 0xFF); }
    for a in (0..16u8).rev() { assert_eq!(rd(&mut sw, a), 0xFF); wr(&mut sw, a, 0x00); }
    for a in 0..16u8 { wr(&mut sw, a, if a % 2 == 0 { 0x55 } else { 0xAA }); }
    for a in 0..16u8 { assert_eq!(rd(&mut sw, a), if a % 2 == 0 { 0x55 } else { 0xAA }); }
    assert_eq!(sw.contention_events, 0);
    println!(
        "  [PASS] Sram6TBank16x8 ({} T): March C- + Checkerboard passed in {:.2} ms | {} toggles | 0 contentions",
        circ.transistor_count(),
        t0.elapsed().as_secs_f64() * 1000.0,
        sw.total_toggles
    );
}

fn validate_cpu_topology_thermal_and_pong() {
    let cpu = SiCore8::build();
    let rep = analyze_silicon(&cpu.circuit);
    assert!(rep.erc_passed());
    println!(
        "  SiCore-8: {} transistors ({} PMOS, {} NMOS) | {} nets | {} CCCs | ERC PASS",
        rep.total_transistors, rep.pmos_count, rep.nmos_count, rep.total_nets, rep.ccc_count
    );

    // Physical Die Topology & Speed-of-Light Interconnect Physics across all 3 Process Nodes!
    for node in [ProcessNode::SKY130_130NM, ProcessNode::CMOS_28NM, ProcessNode::FINFET_7NM] {
        let topo = DieTopology::build(&cpu.circuit, node, 1, 1.0);
        let gate_ps = rep.gate_delay_ps(node);
        let wire_ps = topo.critical_wire_delay_ps();
        let fmax = rep.estimated_fmax_mhz(node, wire_ps);
        println!(
            "    [{:<15}] Die: {:.1}x{:.1} um ({:.1} um^2) | c_Si={:.1} um/ps | LongestWire={:.1} um (c={:.3}ps RC={:.3}ps) | Fmax={:.0} MHz",
            node.name,
            topo.die_w_um,
            topo.die_h_um,
            topo.total_area_um2,
            node.lightspeed_um_per_ps(),
            topo.longest_wire_um,
            topo.max_lightspeed_ps,
            topo.max_rc_wire_ps,
            fmax
        );
        let _ = gate_ps;
    }

    let topo = DieTopology::build(&cpu.circuit, ProcessNode::FINFET_7NM, 1, 2.0);
    let compiled = CompiledSilicon::compile_with_blocks(
        &cpu.circuit,
        &topo.net_to_block,
        topo.blocks.len(),
    )
    .expect("SiCore-8 compile failed");

    // Cross-validate SwitchSim vs FastSiliconSim cycle-by-cycle on Fibonacci!
    let fib = program_fibonacci();
    let mut sw = SwitchSim::new(&cpu.circuit);
    let mut fast = FastSiliconSim::from_compiled(compiled.clone());
    cpu.reset_switch(&mut sw);
    cpu.reset_fast(&mut fast);
    let mut cyc = 0;
    loop {
        cpu.step_switch(&mut sw, &fib, 0).unwrap();
        cpu.step_fast(&mut fast, &fib, 0);
        cyc += 1;
        let s1 = cpu.snapshot_switch(&sw).unwrap();
        let s2 = cpu.snapshot_fast(&fast);
        assert_eq!(s1, s2, "SwitchSim != FastSim at cycle {cyc}");
        if s2.halted || cyc >= 200 {
            break;
        }
    }
    assert_eq!(sw.contention_events, 0);
    assert_eq!(
        &cpu.snapshot_fast(&fast).ram[0..14],
        &[0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
    );
    println!("  [PASS] Cross-Validation (SwitchSim == FastSim): {cyc} cycles of Fibonacci bit-exact (0 contentions)");

    // Validate Factorial + Sum and Collatz(19)
    let (s_fact, _) = cpu.run_program_fast(&compiled, &program_factorial_and_sum(), 300, None);
    assert_eq!(&s_fact.ram[0..6], &[1, 1, 2, 6, 24, 120]);
    assert_eq!(s_fact.ram[15], 154);
    let (s_col, _) = cpu.run_program_fast(&compiled, &program_collatz(19), 500, None);
    assert_eq!(s_col.regs[0], 20);
    println!("  [PASS] Factorial 0!..5! (sum=154) & Collatz(19)=20 steps verified!");

    // Validate REAL-TIME SILICON PONG GAME + 2D Thermal & Cooling Physics!
    let pong = program_silicon_pong();
    let mut psim = FastSiliconSim::from_compiled(compiled);
    let mut thermal = ThermalEngine::new(&topo, 28, 22);
    thermal.cooling = CoolingSystem::PassiveHeatsink;
    thermal.target_freq_mhz = 2400.0;
    cpu.reset_fast(&mut psim);

    // Run 3000 cycles in AI Auto-Pilot mode -> ball bounces off paddle & scores >= 2 points!
    for _ in 0..30 {
        psim.clear_block_toggles();
        for _ in 0..100 {
            cpu.step_fast_instrumented(&mut psim, &pong, BTN_AI_AUTO);
        }
        thermal.step(&topo, &psim.block_toggles, 100, 0.05);
    }
    let psnap = cpu.snapshot_fast(&psim);
    assert!(psnap.ram[13] >= 2, "Expected Pong AI to score >= 2, got {}", psnap.ram[13]);
    assert!(psnap.ram[7] != 0, "Expected Pong paddle drawn on framebuffer row 7!");
    let passive_temp = thermal.peak_temp_c;

    // Now test manual LEFT/RIGHT hardware buttons (enough cycles for up to 5 paddle steps!)
    for _ in 0..800 {
        cpu.step_fast_instrumented(&mut psim, &pong, BTN_LEFT);
    }
    assert_eq!(cpu.snapshot_fast(&psim).ram[12], 0, "BTN_LEFT should move paddle to x=0");
    for _ in 0..800 {
        cpu.step_fast_instrumented(&mut psim, &pong, BTN_RIGHT);
    }
    assert_eq!(cpu.snapshot_fast(&psim).ram[12], 5, "BTN_RIGHT should move paddle to x=5");

    // Switch to Liquid Cooling and verify die cools down!
    thermal.cooling = CoolingSystem::LiquidCooler;
    for _ in 0..40 {
        psim.clear_block_toggles();
        for _ in 0..100 {
            cpu.step_fast_instrumented(&mut psim, &pong, BTN_AI_AUTO);
        }
        thermal.step(&topo, &psim.block_toggles, 100, 0.05);
    }
    let liquid_temp = thermal.peak_temp_c;
    assert!(liquid_temp < passive_temp, "Liquid cooling must cool die below passive heatsink!");

    println!(
        "  [PASS] Silicon Pong (real transistor framebuffer + IN buttons): AI score={} high={} | Passive={:.1}C -> Liquid={:.1}C | Power={:.2} mW",
        psnap.ram[13], psnap.ram[15], passive_temp, liquid_temp, thermal.total_power_mw
    );
}

fn run_benchmarks() {
    banner("4. ULTRAFAST SILICON EMULATION BENCHMARKS (SCALAR + 64-WAY SIMD)");
    let cpu = SiCore8::build();
    let cpu_t = cpu.circuit.transistor_count();
    let compiled = CompiledSilicon::compile(&cpu.circuit).unwrap();
    let fib = program_fibonacci();

    // Scalar FastSiliconSim
    let mut fast = FastSiliconSim::from_compiled(compiled.clone());
    cpu.reset_fast(&mut fast);
    let n_fast = 50_000usize;
    let t0 = Instant::now();
    for i in 0..n_fast {
        if i % 120 == 0 {
            cpu.reset_fast(&mut fast);
        }
        cpu.step_fast(&mut fast, &fib, 0);
    }
    let dt_fast = t0.elapsed().as_secs_f64();
    let hz_fast = n_fast as f64 / dt_fast;

    // 64-Way SIMD Silicon Farm (64 independent SiCore-8 transistor CPUs simultaneously!)
    let roms: [Vec<u16>; 64] = std::array::from_fn(|i| program_collatz(((i % 26) + 1) as u8));
    let n_simd = 2_000usize;
    let t0 = Instant::now();
    let out64 = cpu.run_64_parallel(&compiled, &roms, n_simd);
    let dt_simd = t0.elapsed().as_secs_f64();
    let hz_simd = (n_simd * 64) as f64 / dt_simd;

    println!("  SiCore-8 ({cpu_t} real NMOS/PMOS transistors, {} compiled ops):", compiled.op_count());
    println!(
        "    FastSiliconSim (scalar) : {:>8.1} kHz      ({:.2} G transistor-evals/s)",
        hz_fast / 1e3,
        hz_fast * cpu_t as f64 / 1e9
    );
    println!(
        "    Simd64SiliconSim (64x)  : {:>8.2} MHz agg. ({:.2} G transistor-evals/s) | Collatz(1..8)={:?}",
        hz_simd / 1e6,
        hz_simd * cpu_t as f64 / 1e9,
        &out64[0..8]
    );
    let _ = std::hint::black_box(fast.get_bus(cpu.regs[0]));
}

fn run_exports(dir: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let cpu = SiCore8::build();
    let compiled = CompiledSilicon::compile(&cpu.circuit).unwrap();
    std::fs::write(format!("{dir}/sicore8.sp"), cpu.circuit.to_spice()).unwrap();
    std::fs::write(format!("{dir}/sicore8.v"), cpu.circuit.to_verilog()).unwrap();
    let mut vcd = VcdWriter::new("1ns", "SiCore8");
    let (_, cyc) = cpu.run_program_fast(&compiled, &program_fibonacci(), 300, Some(&mut vcd));
    std::fs::write(format!("{dir}/sicore8_fib.vcd"), vcd.finish()).unwrap();
    println!("Exported SPICE, Verilog, and {cyc}-cycle VCD to `{dir}/`.");
}
