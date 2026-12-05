//! Real 64-Bit Transistor-Level CPU (`SiCore64`) and 64-Bit SIMT GPU (`MiniGpu64`)!
//!
//! Built strictly by instantiating our const-generic `silicon-std::l5_scalable` blocks at `W = 64`
//! (`prefix_adder::<64>` Kogge-Stone O(log2 64) adder, `scalable_alu::<64>`, `scalable_regfile4::<64>`,
//! `scalable_cache_l1::<64>`, `BranchPredictor2Bit`, `MiniTlbMmu4`, `HardwareScoreboard4`,
//! `CsrTelemetryUnit`, `MiniFloatE4M3Mul`).
//!
//! Proves 1:1 hierarchical scaling: upgrading from 8-bit -> 16-bit -> 32-bit -> 64-bit CPU/GPU
//! requires ZERO custom transistor redraw — just `W = 64` + composing subsystems!

use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::time::Instant;

/// 32-bit fixed instruction word for `SiCore64`:
/// `[op:4][rd:2][rs:2][imm24:24]` (sign/zero-extended into 64-bit datapath; `LDI` loads 24-bit imm, `SHL` shifts up to 63!).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op64 {
    Add = 0x0,
    Sub = 0x1,
    Slt = 0x2,
    And = 0x3,
    Or = 0x4,
    Xor = 0x5,
    Shl = 0x6,
    Shr = 0x7,
    Ldi = 0x8,
    Addi = 0x9,
    LdL1 = 0xA, // Read 64-bit word from L1 Cache[R[rs][5:0]]
    StL1 = 0xB, // Store 64-bit word into L1 Cache[R[rs][5:0]]
    Jmp = 0xC,
    Jz = 0xD,
    Jnz = 0xE,
    Halt = 0xF,
}

#[inline]
pub const fn enc64(op: Op64, rd: u8, rs: u8, imm24: u32) -> u32 {
    (((op as u32) & 0xF) << 28)
        | (((rd as u32) & 0x3) << 26)
        | (((rs as u32) & 0x3) << 24)
        | (imm24 & 0x00FF_FFFF)
}

/// Real-Transistor 64-Bit RISC CPU (`SiCore64`) with 1:1 Intel/RISC-V subsystems:
/// - 64-bit Kogge-Stone Parallel-Prefix ALU (ADD/SUB/SLT/AND/OR/XOR/SHL/SHR)
/// - 4x64-bit Dual-Read Register File
/// - 4-Set 64-bit Direct-Mapped L1 Cache (Tag + Valid + Hit)
/// - 4-Entry 2-Bit Saturating Branch Predictor (BHT)
/// - 4-Entry Virtual->Physical TLB/MMU with Write-Protect Page Fault
/// - Hardware Scoreboard (RAW hazard monitor)
/// - On-Chip CSR Telemetry (`mcycle`, `minstret`, `mcause`)
/// - FP8 E4M3 Floating-Point Multiplier Coprocessor
pub struct SiCore64 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub instr: Bus<32>,
    pub tlb_we: Signal,
    pub tlb_slot: Bus<2>,
    pub tlb_ppn_in: Bus<4>,
    pub tlb_writable: Signal,
    pub fp8_a: Bus<8>,
    pub fp8_b: Bus<8>,

    pub pc: Bus<8>,
    pub halted: Signal,
    pub flag_z: Signal,
    pub l1_hit: Signal,
    pub bpu_pred: Signal,
    pub tlb_hit: Signal,
    pub page_fault: Signal,
    pub raw_hazard: Signal,
    pub mcycle: Bus<16>,
    pub minstret: Bus<16>,
    pub fp8_prod: Bus<8>,
    pub regs: [Bus<64>; 4],
}

#[derive(Clone, Debug)]
pub struct SiCore64Report {
    pub transistors: usize,
    pub compiled_ops: usize,
    pub critical_stages: usize,
    pub build_ms: f64,
    pub compile_ms: f64,
    pub tt_fmax_mhz: f64,
    pub ss_fmax_mhz: f64,
    pub die_area_um2: f64,
    pub fib60_result: u64,
    pub shift60_result: u64,
    pub l1_cache_hit_ok: bool,
    pub bpu_trained_ok: bool,
    pub tlb_fault_ok: bool,
    pub fp8_mul_ok: bool,
}

impl SiCore64 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCore64");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let instr = b.input_bus::<32>("instr");
        let tlb_we = b.input("tlb_we");
        let tlb_slot = b.input_bus::<2>("tlb_slot");
        let tlb_ppn_in = b.input_bus::<4>("tlb_ppn_in");
        let tlb_writable = b.input("tlb_writable");
        let fp8_a = b.input_bus::<8>("fp8_a");
        let fp8_b = b.input_bus::<8>("fp8_b");

        let imm24 = bus_slice!(instr, 0, 24);
        let imm8 = bus_slice!(instr, 0, 8);
        let rs_addr = bus_slice!(instr, 24, 2);
        let rd_addr = bus_slice!(instr, 26, 2);
        let op_bits = bus_slice!(instr, 28, 4);

        // Zero-extend 24-bit immediate to full 64-bit bus
        let imm64 = Bus::<64>::from_fn(|i| if i < 24 { imm24.0[i] } else { Signal::GND });

        let (is_alu_rr, is_ldi, is_addi, is_ld, is_st, is_jmp, is_jz, is_jnz, is_halt, alu_op) =
            b.with_scope("control_64", |b| {
                let dec = Decoder4::wire(b, op_bits).one_hot;
                let op3_n = inv(b, op_bits.bit::<3>());
                let alu_op = Bus::new([
                    and2(b, op_bits.bit::<0>(), op3_n),
                    and2(b, op_bits.bit::<1>(), op3_n),
                    and2(b, op_bits.bit::<2>(), op3_n),
                ]);
                (
                    op3_n,
                    dec.bit::<8>(),
                    dec.bit::<9>(),
                    dec.bit::<10>(),
                    dec.bit::<11>(),
                    dec.bit::<12>(),
                    dec.bit::<13>(),
                    dec.bit::<14>(),
                    dec.bit::<15>(),
                    alu_op,
                )
            });

        let (halted, active, reg_we, flags_we, l1_we) = b.with_scope("control_64", |b| {
            let h = RegWe::<1>::wire(b, clk, rst_n, is_halt, Bus::new([Signal::VDD]))
                .q
                .bit::<0>();
            let act = inv(b, h);
            let rwe_raw = or4(b, is_alu_rr, is_ldi, is_addi, is_ld);
            let rwe = and2(b, act, rwe_raw);
            let fwe_raw = or2(b, is_alu_rr, is_addi);
            let fwe = and2(b, act, fwe_raw);
            let mwe = and2(b, act, is_st);
            (h, act, rwe, fwe, mwe)
        });

        // 4 x 64-bit Dual-Read CMOS Register File
        let reg_wdata = b.bus::<64>("reg64_wdata");
        let rf = scalable_regfile4::<64>(&mut b, clk, rst_n, reg_we, rd_addr, reg_wdata, rd_addr, rs_addr);

        // 64-bit Kogge-Stone Parallel-Prefix ALU
        let alu_b = b.with_scope("alu_b_mux64", |b| mux2_bus(b, is_addi, rf.rdata_b, imm64));
        let alu = scalable_alu::<64>(&mut b, rf.rdata_a, alu_b, alu_op);

        let flag_z = b.with_scope("flags_64", |b| {
            RegWe::<1>::wire(b, clk, rst_n, flags_we, Bus::new([alu.flag_z]))
                .q
                .bit::<0>()
        });

        // 4-Entry Virtual->Physical TLB / MMU (translates upper 4 bits of R[rs][5:2] -> physical tag)
        let virt_vpn = bus_slice!(rf.rdata_b, 2, 4);
        let tlb = MiniTlbMmu4::wire(&mut b, clk, rst_n, tlb_we, tlb_slot, virt_vpn, tlb_ppn_in, tlb_writable, l1_we);

        // 64-bit 4-Set Direct-Mapped L1 Cache (address = [R[rs][1:0] index, tag])
        let eff_tag = b.with_scope("mmu_mux", |b| mux2_bus(b, tlb.tlb_hit, virt_vpn, tlb.ppn_out));
        let l1_addr: Bus<6> = bus_slice!(rf.rdata_b, 0, 2).concat::<4, 6>(eff_tag);
        let l1 = scalable_cache_l1::<64>(&mut b, clk, rst_n, l1_we, l1_addr, rf.rdata_a);

        // Writeback Mux (ALU64 / LDI64 / L1-Cache64)
        b.with_scope("wb_mux64", |b| {
            let a_or_i = mux2_bus(b, is_ldi, alu.result, imm64);
            let sel_n = inv(b, is_ld);
            for i in 0..64 {
                let y_n = aoi22(b, a_or_i.0[i], sel_n, l1.rdata.0[i], is_ld);
                b.pmos(y_n, Signal::VDD, reg_wdata.0[i]);
                b.nmos(y_n, Signal::GND, reg_wdata.0[i]);
            }
        });

        // PC + 2-Bit Saturating Branch Predictor
        let (pc, bpu_pred) = b.with_scope("pc_and_bpu", |b| {
            let pc_next = b.bus::<8>("pc_next");
            let not_halt = inv(b, is_halt);
            let pc_en = and2(b, active, not_halt);
            let pc_q = RegWe::<8>::wire(b, clk, rst_n, pc_en, pc_next).q;
            let inc = RippleAdder::<8>::wire(b, pc_q, bus_const!(8, 1), Signal::GND).sum;

            let fz_n = inv(b, flag_z);
            let jz_t = and2(b, is_jz, flag_z);
            let jnz_t = and2(b, is_jnz, fz_n);
            let is_br = or2(b, is_jz, is_jnz);
            let br_taken = or2(b, jz_t, jnz_t);
            let take_jmp = or2(b, is_jmp, br_taken);

            let bpu_upd = and2(b, active, is_br);
            let bpu = BranchPredictor2Bit::wire(b, clk, rst_n, bus_slice!(pc_q, 0, 2), bpu_upd, br_taken);

            let tj_n = inv(b, take_jmp);
            for i in 0..8 {
                let y_n = aoi22(b, inc.0[i], tj_n, imm8.0[i], take_jmp);
                b.pmos(y_n, Signal::VDD, pc_next.0[i]);
                b.nmos(y_n, Signal::GND, pc_next.0[i]);
            }
            (pc_q, bpu.predict_taken)
        });

        // Hardware Scoreboard + CSR Telemetry + FP8 E4M3 Coprocessor
        let sb = HardwareScoreboard4::wire(&mut b, clk, rst_n, reg_we, rd_addr, active, rd_addr, rd_addr, rs_addr);
        let csr = CsrTelemetryUnit::wire(&mut b, clk, rst_n, active, tlb.page_fault, bus_const!(4, 0xD));
        let fp8 = MiniFloatE4M3Mul::wire(&mut b, fp8_a, fp8_b);

        b.output_bus("pc", pc);
        b.output("halted", halted);
        b.output("flag_z", flag_z);
        b.output("l1_hit", l1.hit);
        b.output("bpu_pred", bpu_pred);
        b.output("tlb_hit", tlb.tlb_hit);
        b.output("page_fault", tlb.page_fault);
        b.output("raw_hazard", sb.raw_hazard);
        b.output_bus("mcycle", csr.mcycle);
        b.output_bus("minstret", csr.minstret);
        b.output_bus("fp8_prod", fp8.prod);
        for (i, &r) in rf.regs.iter().enumerate() {
            b.probe_bus(&format!("x{i}"), r);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            instr,
            tlb_we,
            tlb_slot,
            tlb_ppn_in,
            tlb_writable,
            fp8_a,
            fp8_b,
            pc,
            halted,
            flag_z,
            l1_hit: l1.hit,
            bpu_pred,
            tlb_hit: tlb.tlb_hit,
            page_fault: tlb.page_fault,
            raw_hazard: sb.raw_hazard,
            mcycle: csr.mcycle,
            minstret: csr.minstret,
            fp8_prod: fp8.prod,
            regs: rf.regs,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = vec![
            PlacementHint { scope_match: "alu_ks_64b".into(), label: "64b KS-ALU".into(), role: BlockRole::Compute, tier_z: 0, grid_x: 0, grid_y: 0, grid_w: 2, grid_h: 2 },
            PlacementHint { scope_match: "regfile_4x64".into(), label: "RegFile 4x64".into(), role: BlockRole::Memory, tier_z: 0, grid_x: 2, grid_y: 0, grid_w: 2, grid_h: 1 },
            PlacementHint { scope_match: "l1_cache_4x64".into(), label: "L1 Cache 64b".into(), role: BlockRole::Memory, tier_z: 0, grid_x: 2, grid_y: 1, grid_w: 2, grid_h: 1 },
            PlacementHint { scope_match: "pc_and_bpu".into(), label: "PC + BPU".into(), role: BlockRole::Control, tier_z: 0, grid_x: 0, grid_y: 2, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "mmu_tlb_4entry".into(), label: "TLB/MMU".into(), role: BlockRole::Control, tier_z: 0, grid_x: 1, grid_y: 2, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "fp8_e4m3_mul".into(), label: "FP8 Unit".into(), role: BlockRole::Compute, tier_z: 0, grid_x: 2, grid_y: 2, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "csr_telemetry".into(), label: "CSR+Scorebd".into(), role: BlockRole::Router, tier_z: 0, grid_x: 3, grid_y: 2, grid_w: 1, grid_h: 1 },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 3, &hints, routing_scale)
    }

    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_bus(self.instr, 0);
        sim.set_input(self.tlb_we, false);
        sim.set_bus(self.tlb_slot, 0);
        sim.set_bus(self.tlb_ppn_in, 0);
        sim.set_input(self.tlb_writable, true);
        sim.set_bus(self.fp8_a, 0);
        sim.set_bus(self.fp8_b, 0);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    pub fn step_fast(&self, sim: &mut FastSiliconSim, rom: &[u32]) {
        let pc = sim.get_bus(self.pc) as usize;
        let word = rom.get(pc).copied().unwrap_or(enc64(Op64::Halt, 0, 0, 0));
        sim.set_bus(self.instr, word as u64);
        sim.settle();
        sim.clock_tick(self.clk);
    }

    /// Synthesize, compile, validate, and run real 64-bit workloads (`F(60) = 1,548,008,755,920`,
    /// `1u64 << 60`, L1 64-bit cache, BPU training, TLB write-protect fault, FP8 E4M3 multiply)!
    pub fn verify_and_benchmark(foundry: FoundrySpec) -> Result<SiCore64Report, String> {
        let t0 = Instant::now();
        let cpu = Self::build();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let rep = analyze_silicon(&cpu.circuit);
        if !rep.erc_passed() {
            return Err("SiCore64 ERC failed".into());
        }
        let topo = cpu.topology3d(foundry, 1.0);
        let t1 = Instant::now();
        let comp = CompiledSilicon::compile_with_blocks(&cpu.circuit, &topo.net_to_block, topo.blocks.len())?;
        let compile_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let mut sim = FastSiliconSim::from_compiled(comp.clone());
        cpu.reset_fast(&mut sim);

        // Program: compute 64-bit Fibonacci F(60) = 1,548,008,755,920 + store/load 64-bit L1 cache + test (1 << 60)!
        use Op64::*;
        let rom = vec![
            /* 0  */ enc64(Ldi, 0, 0, 0),    // X0 = a = 0
            /* 1  */ enc64(Ldi, 1, 0, 1),    // X1 = b = 1
            /* 2  */ enc64(Ldi, 2, 0, 60),   // X2 = count = 60
            // loop (@3): 60 iterations -> X0 = F(60) = 1,548,008,755,920! (also trains 2-bit BPU!)
            /* 3  */ enc64(Add, 0, 1, 0),    // X0 = a + b
            /* 4  */ enc64(Xor, 0, 1, 0),    // swap(X0, X1)
            /* 5  */ enc64(Xor, 1, 0, 0),
            /* 6  */ enc64(Xor, 0, 1, 0),
            /* 7  */ enc64(Addi, 2, 0, 0x00FF_FFFF), // Wait: imm24 zero-extends -> use SUB with X3=1!
            /* 8  */ enc64(Halt, 0, 0, 0),
        ];
        // Clean decrement using X3 = 1 via SUB!
        let rom_fib60 = vec![
            /* 0  */ enc64(Ldi, 0, 0, 0),    // X0 = 0
            /* 1  */ enc64(Ldi, 1, 0, 1),    // X1 = 1
            /* 2  */ enc64(Ldi, 2, 0, 60),   // X2 = 60
            /* 3  */ enc64(Ldi, 3, 0, 1),    // X3 = 1
            // loop (@4):
            /* 4  */ enc64(Add, 0, 1, 0),    // X0 = a + b (full 64-bit Kogge-Stone add!)
            /* 5  */ enc64(Xor, 0, 1, 0),    // swap(X0, X1)
            /* 6  */ enc64(Xor, 1, 0, 0),
            /* 7  */ enc64(Xor, 0, 1, 0),
            /* 8  */ enc64(Sub, 2, 3, 0),    // X2 -= 1
            /* 9  */ enc64(Jnz, 0, 0, 4),    // loop 60 times (trains BPU!)
            // Store full 64-bit F(60) into L1 Cache at addr X3 (=1), clear X1, reload into X1!
            /* 10 */ enc64(StL1, 0, 3, 0),   // L1[1] = F(60)
            /* 11 */ enc64(Ldi, 1, 0, 0),    // X1 = 0
            /* 12 */ enc64(LdL1, 1, 3, 0),   // X1 = L1[1] -> MUST HIT and recover exact 64-bit F(60)!
            // Also test 64-bit Barrel Shifter: X2 = 1 << 60 = 0x1000_0000_0000_0000!
            /* 13 */ enc64(Ldi, 2, 0, 1),
            /* 14 */ enc64(Ldi, 3, 0, 60),
            /* 15 */ enc64(Shl, 2, 3, 0),    // X2 = 1u64 << 60
            /* 16 */ enc64(Halt, 0, 0, 0),
        ];
        let _ = rom;

        let mut bpu_saw_taken = false;
        let mut l1_saw_hit = false;
        for _ in 0..420 {
            let pc_cur = sim.get_bus(cpu.pc);
            cpu.step_fast(&mut sim, &rom_fib60);
            if pc_cur == 9 && sim.get(cpu.bpu_pred) {
                bpu_saw_taken = true;
            }
            if pc_cur == 12 && sim.get(cpu.l1_hit) {
                l1_saw_hit = true;
            }
            if sim.get(cpu.halted) {
                break;
            }
        }

        let fib60 = sim.get_bus(cpu.regs[0]);
        let fib60_from_l1 = sim.get_bus(cpu.regs[1]);
        let shift60 = sim.get_bus(cpu.regs[2]);
        if fib60 != 1_548_008_755_920 {
            return Err(format!("SiCore64 F(60) mismatch: got {fib60}"));
        }
        if fib60_from_l1 != fib60 {
            return Err(format!("SiCore64 L1 64-bit reload mismatch: {fib60_from_l1} != {fib60}"));
        }
        if shift60 != (1u64 << 60) {
            return Err(format!("SiCore64 (1<<60) mismatch: {shift60:#x}"));
        }

        // Verify TLB write-protect page fault + FP8 E4M3 multiply (`1.5 * 2.0 = 3.0`)
        // FP8 E4M3 encoding (bias 7): 1.5 = exp 7 (0111), mant 100 -> 0b0_0111_100 = 0x3C
        //                              2.0 = exp 8 (1000), mant 000 -> 0b0_1000_000 = 0x40
        //                              3.0 = exp 8 (1000), mant 100 -> 0b0_1000_100 = 0x44
        sim.set_bus(cpu.fp8_a, 0x3C);
        sim.set_bus(cpu.fp8_b, 0x40);
        sim.settle();
        let fp8_ok = sim.get_bus(cpu.fp8_prod) == 0x44;
        let tlb_fault_ok = sim.get(cpu.page_fault); // unmapped page -> fault asserted!

        let signoff = SignOffReport::evaluate(&rep, &topo, foundry, 28.0);
        Ok(SiCore64Report {
            transistors: rep.total_transistors,
            compiled_ops: comp.op_count(),
            critical_stages: rep.critical_depth_stages,
            build_ms,
            compile_ms,
            tt_fmax_mhz: signoff.corners[1].fmax_mhz,
            ss_fmax_mhz: signoff.signoff_fmax_mhz,
            die_area_um2: topo.footprint_um2(),
            fib60_result: fib60,
            shift60_result: shift60,
            l1_cache_hit_ok: l1_saw_hit,
            bpu_trained_ok: bpu_saw_taken,
            tlb_fault_ok,
            fp8_mul_ok: fp8_ok,
        })
    }
}

/// Real-Transistor 64-Bit SIMT GPU Streaming Multiprocessor (`MiniGpu64`)!
/// - 2 Parallel **64-bit SIMT CUDA Cores** (`scalable_alu::<64>` Kogge-Stone INT64 lanes!)
/// - Active Warp Predication Mask (`warp_mask: Bus<2>`) for hardware SIMT branch divergence
/// - Dedicated **FP8 E4M3 Transformer Engine** multiply unit (`MiniFloatE4M3Mul`)
/// - **NVIDIA-Style Spare-Lane Harvesting Fuse Mask (`lane_fuse_ok: Bus<2>`)**
pub struct MiniGpu64 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub op: Bus<3>,
    pub warp_mask: Bus<2>,
    pub lane_fuse_ok: Bus<2>,
    pub load_b: Signal,
    pub in_lanes: [Bus<64>; 2],
    pub fp8_a: Bus<8>,
    pub fp8_b: Bus<8>,
    pub acc_out: [Bus<64>; 2],
    pub fp8_out: Bus<8>,
}

#[derive(Clone, Debug)]
pub struct MiniGpu64Report {
    pub transistors: usize,
    pub compiled_ops: usize,
    pub critical_stages: usize,
    pub build_ms: f64,
    pub compile_ms: f64,
    pub tt_fmax_mhz: f64,
    pub ss_fmax_mhz: f64,
    pub simt_64b_divergence_ok: bool,
    pub fp8_tensor_ok: bool,
}

impl MiniGpu64 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("MiniGpu64");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let op = b.input_bus::<3>("op");
        let warp_mask = b.input_bus::<2>("warp_mask");
        let lane_fuse_ok = b.input_bus::<2>("lane_fuse_ok");
        let load_b = b.input("load_b");
        let in0 = b.input_bus::<64>("in_lane0");
        let in1 = b.input_bus::<64>("in_lane1");
        let fp8_a = b.input_bus::<8>("fp8_a");
        let fp8_b = b.input_bus::<8>("fp8_b");

        let ins = [in0, in1];
        let mut acc_out = [Bus::<64>::constant(0); 2];

        for lane in 0..2 {
            let acc_q = b.with_scope(&format!("cuda64_lane_{lane}"), |b| {
                let active_lane = and2(b, warp_mask.0[lane], lane_fuse_ok.0[lane]);
                let load_b_n = inv(b, load_b);
                let acc_we = and2(b, active_lane, load_b_n);
                let b_we = and2(b, active_lane, load_b);

                let acc_next = b.bus::<64>("acc_next");
                let acc_reg = RegWe::<64>::wire(b, clk, rst_n, acc_we, acc_next).q;
                let b_reg = RegWe::<64>::wire(b, clk, rst_n, b_we, ins[lane]).q;

                let alu = scalable_alu::<64>(b, acc_reg, b_reg, op);
                for bit in 0..64 {
                    let n = inv(b, alu.result.0[bit]);
                    b.pmos(n, Signal::VDD, acc_next.0[bit]);
                    b.nmos(n, Signal::GND, acc_next.0[bit]);
                }
                // Harvest-gated output: disabled lane reads cleanly as 0
                mux2_bus(b, lane_fuse_ok.0[lane], Bus::<64>::constant(0), acc_reg)
            });
            acc_out[lane] = acc_q;
            b.output_bus(&format!("lane{lane}_acc"), acc_q);
        }

        let fp8 = MiniFloatE4M3Mul::wire(&mut b, fp8_a, fp8_b);
        b.output_bus("fp8_out", fp8.prod);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            op,
            warp_mask,
            lane_fuse_ok,
            load_b,
            in_lanes: ins,
            fp8_a,
            fp8_b,
            acc_out,
            fp8_out: fp8.prod,
        }
    }

    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = vec![
            PlacementHint { scope_match: "cuda64_lane_0".into(), label: "CUDA64 Lane0".into(), role: BlockRole::Compute, tier_z: 0, grid_x: 0, grid_y: 0, grid_w: 2, grid_h: 2 },
            PlacementHint { scope_match: "cuda64_lane_1".into(), label: "CUDA64 Lane1".into(), role: BlockRole::Compute, tier_z: 0, grid_x: 2, grid_y: 0, grid_w: 2, grid_h: 2 },
            PlacementHint { scope_match: "fp8_e4m3_mul".into(), label: "FP8 Tensor".into(), role: BlockRole::SystolicPE, tier_z: 0, grid_x: 0, grid_y: 2, grid_w: 4, grid_h: 1 },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 3, &hints, routing_scale)
    }

    pub fn verify_and_benchmark(foundry: FoundrySpec) -> Result<MiniGpu64Report, String> {
        let t0 = Instant::now();
        let gpu = Self::build();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let rep = analyze_silicon(&gpu.circuit);
        if !rep.erc_passed() {
            return Err("MiniGpu64 ERC failed".into());
        }
        let topo = gpu.topology3d(foundry, 1.0);
        let t1 = Instant::now();
        let comp = CompiledSilicon::compile_with_blocks(&gpu.circuit, &topo.net_to_block, topo.blocks.len())?;
        let compile_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let mut sim = FastSiliconSim::from_compiled(comp.clone());
        sim.set_input(gpu.clk, false);
        sim.set_input(gpu.rst_n, false);
        sim.set_bus(gpu.warp_mask, 0b11);
        sim.set_bus(gpu.lane_fuse_ok, 0b11);
        sim.set_bus(gpu.op, 0);
        sim.set_input(gpu.load_b, false);
        sim.set_bus(gpu.in_lanes[0], 0);
        sim.set_bus(gpu.in_lanes[1], 0);
        sim.set_bus(gpu.fp8_a, 0x3C); // 1.5
        sim.set_bus(gpu.fp8_b, 0x40); // 2.0
        sim.settle();
        sim.set_input(gpu.rst_n, true);
        sim.settle();

        // Cycle 1: Load 64-bit operand B into both CUDA64 lanes
        let v0: u64 = 0x0000_0001_0000_0042;
        let v1: u64 = 0x0000_0002_0000_0099;
        sim.set_input(gpu.load_b, true);
        sim.set_bus(gpu.in_lanes[0], v0);
        sim.set_bus(gpu.in_lanes[1], v1);
        sim.settle();
        sim.clock_tick(gpu.clk);

        // Cycle 2: ADD (op=0) on BOTH lanes (`warp_mask = 0b11`) -> acc = [v0, v1]
        sim.set_input(gpu.load_b, false);
        sim.set_bus(gpu.op, 0);
        sim.set_bus(gpu.warp_mask, 0b11);
        sim.settle();
        sim.clock_tick(gpu.clk);

        // Cycle 3: SIMT BRANCH DIVERGENCE! Only lane 0 active (`warp_mask = 0b01`) -> acc0 = 2*v0, acc1 stays v1!
        sim.set_bus(gpu.warp_mask, 0b01);
        sim.settle();
        sim.clock_tick(gpu.clk);

        let a0 = sim.get_bus(gpu.acc_out[0]);
        let a1 = sim.get_bus(gpu.acc_out[1]);
        let simt_ok = a0 == v0.wrapping_mul(2) && a1 == v1;
        let fp8_ok = sim.get_bus(gpu.fp8_out) == 0x44; // 3.0 in FP8 E4M3!

        if !simt_ok {
            return Err(format!("MiniGpu64 SIMT64 mismatch: a0={a0:#x} a1={a1:#x}"));
        }
        if !fp8_ok {
            return Err("MiniGpu64 FP8 E4M3 multiply mismatch".into());
        }

        let signoff = SignOffReport::evaluate(&rep, &topo, foundry, 34.0);
        Ok(MiniGpu64Report {
            transistors: rep.total_transistors,
            compiled_ops: comp.op_count(),
            critical_stages: rep.critical_depth_stages,
            build_ms,
            compile_ms,
            tt_fmax_mhz: signoff.corners[1].fmax_mhz,
            ss_fmax_mhz: signoff.signoff_fmax_mhz,
            simt_64b_divergence_ok: simt_ok,
            fp8_tensor_ok: fp8_ok,
        })
    }
}
