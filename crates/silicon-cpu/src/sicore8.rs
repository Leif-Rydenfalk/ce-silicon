use crate::isa::encode_halt;
use silicon_core::prelude::*;
use silicon_std::prelude::*;

/// Complete Layer-4 Real-Transistor Microprocessor (`SiCore-8`):
/// - 8-bit CMOS ALU (28T Mirror Full Adder/Subtractor, 8x8 CMOS Array Multiplier, Barrel Shifter, Bitwise, Flags)
/// - 4x8-bit Dual-Read CMOS Register File (7474 DFFs)
/// - 16x8-bit On-Chip Static CMOS RAM (serves as live 8x8 Pixel Framebuffer `RAM[0..8]` + Game State `RAM[8..16]`!)
/// - 8-bit Hardware I/O Input Port (`io_in` via `IN rd` for real-time keyboard/gamepad input!)
/// - Program Counter with branch/jump/halt control
///
/// 100% built recursively from `silicon-core` + `silicon-std` using compile-time-safe `Bus<W>`!
pub struct SiCore8 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub instr: Bus<16>,
    pub io_in: Bus<8>,
    pub pc: Bus<8>,
    pub halted: Signal,
    pub flag_z: Signal,
    pub flag_c: Signal,
    pub flag_n: Signal,
    pub flag_v: Signal,
    pub regs: [Bus<8>; 4],
    pub ram: [Bus<8>; 32],
    pub alu_res: Bus<8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuSnapshot {
    pub pc: u8,
    pub halted: bool,
    pub flags: (bool, bool, bool, bool),
    pub regs: [u8; 4],
    pub ram: [u8; 32],
}

impl SiCore8 {
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCore8");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let instr = b.input_bus::<16>("instr");
        let io_in = b.input_bus::<8>("io_in");

        let imm8 = bus_slice!(instr, 0, 8);
        let rs_addr = bus_slice!(instr, 8, 2);
        let rd_addr = bus_slice!(instr, 10, 2);
        let op_bits = bus_slice!(instr, 12, 4);

        // 1. Control Unit & Opcode Decoder
        let (
            is_alu_rr,
            is_ldi,
            is_addi,
            is_ld,
            is_st,
            is_jmp,
            is_jz,
            is_jnz,
            is_in,
            is_halt,
            alu_op,
        ) = b.with_scope("control_unit", |b| {
            let dec = Decoder4::wire(b, op_bits).one_hot;
            let op3_n = inv(b, op_bits.bit::<3>());
            let is_alu_rr = op3_n;
            let alu_op = Bus::new([
                and2(b, op_bits.bit::<0>(), op3_n),
                and2(b, op_bits.bit::<1>(), op3_n),
                and2(b, op_bits.bit::<2>(), op3_n),
            ]);
            let is_sys = dec.bit::<15>();
            let i0_n = inv(b, instr.bit::<0>());
            let is_in = and2(b, is_sys, instr.bit::<0>());
            let is_halt = and2(b, is_sys, i0_n);
            (
                is_alu_rr,
                dec.bit::<8>(),
                dec.bit::<9>(),
                dec.bit::<10>(),
                dec.bit::<11>(),
                dec.bit::<12>(),
                dec.bit::<13>(),
                dec.bit::<14>(),
                is_in,
                is_halt,
                alu_op,
            )
        });

        // 2. Halt & Write-Enable Control
        let (halted, active, reg_we, flags_we, ram_we) = b.with_scope("control_unit", |b| {
            let h = RegWe::<1>::wire(b, clk, rst_n, is_halt, Bus::new([Signal::VDD]))
                .q
                .bit::<0>();
            let act = inv(b, h);
            let rwe_a = or4(b, is_alu_rr, is_ldi, is_addi, is_ld);
            let rwe_raw = or2(b, rwe_a, is_in);
            let rwe = and2(b, act, rwe_raw);
            let fwe_raw = or2(b, is_alu_rr, is_addi);
            let fwe = and2(b, act, fwe_raw);
            let mwe = and2(b, act, is_st);
            (h, act, rwe, fwe, mwe)
        });

        // 3. 4x8-bit Dual-Read CMOS Register File
        let reg_wdata_in = b.bus::<8>("reg_wdata_in");
        let regfile = RegFile4x8::wire(
            &mut b,
            clk,
            rst_n,
            reg_we,
            rd_addr,
            reg_wdata_in,
            rd_addr,
            rs_addr,
        );

        // 4. 8-bit CMOS ALU (Add/Sub, 8x8 Array Multiplier, Barrel Shifter, Bitwise, Flags)
        let alu_b = b.with_scope("alu_mux", |b| mux2_bus(b, is_addi, regfile.rdata_b, imm8));
        let alu = Alu8::wire(&mut b, regfile.rdata_a, alu_b, alu_op);

        // 5. Status Flags Register (Z, C, N, V)
        let flags_q = b.with_scope("flags_reg", |b| {
            let flags_in = Bus::new([alu.flag_z, alu.flag_c, alu.flag_n, alu.flag_v]);
            RegWe::<4>::wire(b, clk, rst_n, flags_we, flags_in).q
        });
        let flag_z = flags_q.bit::<0>();
        let flag_c = flags_q.bit::<1>();
        let flag_n = flags_q.bit::<2>();
        let flag_v = flags_q.bit::<3>();

        // 6. On-Chip 32x8 Static CMOS Data RAM (256 real 7474 DFFs: 8x12 Tetris / 8x8 Pong framebuffer + game state!)
        let ram_addr = bus_slice!(regfile.rdata_b, 0, 5);
        let ram = StaticRam32x8::wire(&mut b, clk, rst_n, ram_we, ram_addr, regfile.rdata_a);

        // 7. Writeback Mux (ALU / LDI / LD / Hardware IN port -> `reg_wdata_in`)
        b.with_scope("writeback_mux", |b| {
            let alu_or_imm = mux2_bus(b, is_ldi, alu.result, imm8);
            let with_ld = mux2_bus(b, is_ld, alu_or_imm, ram.rdata);
            let sel_n = inv(b, is_in);
            for i in 0..8 {
                let y_n = aoi22(b, with_ld.0[i], sel_n, io_in.0[i], is_in);
                b.pmos(y_n, Signal::VDD, reg_wdata_in.0[i]);
                b.nmos(y_n, Signal::GND, reg_wdata_in.0[i]);
            }
        });

        // 8. Program Counter (8-bit DFF + 28T Mirror Full Adder Incrementer + Branch/Jump Mux)
        let pc = b.with_scope("program_counter", |b| {
            let pc_next_in = b.bus::<8>("pc_next");
            let not_halt = inv(b, is_halt);
            let pc_en = and2(b, active, not_halt);
            let pc_reg = RegWe::<8>::wire(b, clk, rst_n, pc_en, pc_next_in).q;

            let inc = RippleAdder::<8>::wire(b, pc_reg, bus_const!(8, 1), Signal::GND).sum;
            let fz_n = inv(b, flag_z);
            let jz_taken = and2(b, is_jz, flag_z);
            let jnz_taken = and2(b, is_jnz, fz_n);
            let take_jump = or3(b, is_jmp, jz_taken, jnz_taken);

            let tj_n = inv(b, take_jump);
            for i in 0..8 {
                let y_n = aoi22(b, inc.0[i], tj_n, imm8.0[i], take_jump);
                b.pmos(y_n, Signal::VDD, pc_next_in.0[i]);
                b.nmos(y_n, Signal::GND, pc_next_in.0[i]);
            }
            pc_reg
        });

        b.output_bus("pc", pc);
        b.output("halted", halted);
        b.output("flag_z", flag_z);
        b.output("flag_c", flag_c);
        b.output("flag_n", flag_n);
        b.output("flag_v", flag_v);

        for (i, &r) in regfile.regs.iter().enumerate() {
            b.probe_bus(&format!("r{i}"), r);
        }
        for (i, &w) in ram.words.iter().enumerate() {
            b.probe_bus(&format!("ram_{i}"), w);
        }
        b.probe_bus("alu_res", alu.result);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            instr,
            io_in,
            pc,
            halted,
            flag_z,
            flag_c,
            flag_n,
            flag_v,
            regs: regfile.regs,
            ram: ram.words,
            alu_res: alu.result,
        }
    }

    /// Physical 2D monolithic die topology of `SiCore-8` mapped onto the unified `Topology3D` grid
    /// (1 tier, 4x3 grid placing ALU, Register File, 32x8 On-Chip RAM, Control Unit, PC, Writeback Mux).
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = vec![
            PlacementHint { scope_match: "sram_32x8".into(), label: "SRAM 32x8".into(), role: BlockRole::Memory, tier_z: 0, grid_x: 0, grid_y: 0, grid_w: 2, grid_h: 2 },
            PlacementHint { scope_match: "alu8".into(), label: "ALU8 + Mul".into(), role: BlockRole::Compute, tier_z: 0, grid_x: 2, grid_y: 0, grid_w: 2, grid_h: 1 },
            PlacementHint { scope_match: "regfile_4x8".into(), label: "RegFile 4x8".into(), role: BlockRole::Memory, tier_z: 0, grid_x: 2, grid_y: 1, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "program_counter".into(), label: "PC + Branch".into(), role: BlockRole::Control, tier_z: 0, grid_x: 3, grid_y: 1, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "control_unit".into(), label: "Control Unit".into(), role: BlockRole::Control, tier_z: 0, grid_x: 0, grid_y: 2, grid_w: 2, grid_h: 1 },
            PlacementHint { scope_match: "writeback_mux".into(), label: "WB Mux".into(), role: BlockRole::Router, tier_z: 0, grid_x: 2, grid_y: 2, grid_w: 1, grid_h: 1 },
            PlacementHint { scope_match: "flags_reg".into(), label: "Flags/AluMux".into(), role: BlockRole::Router, tier_z: 0, grid_x: 3, grid_y: 2, grid_w: 1, grid_h: 1 },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 3, &hints, routing_scale)
    }

    pub fn snapshot_fast(&self, sim: &FastSiliconSim) -> CpuSnapshot {
        let regs = std::array::from_fn(|i| sim.get_bus(self.regs[i]) as u8);
        let ram = std::array::from_fn(|i| sim.get_bus(self.ram[i]) as u8);
        CpuSnapshot {
            pc: sim.get_bus(self.pc) as u8,
            halted: sim.get(self.halted),
            flags: (
                sim.get(self.flag_z),
                sim.get(self.flag_c),
                sim.get(self.flag_n),
                sim.get(self.flag_v),
            ),
            regs,
            ram,
        }
    }

    pub fn snapshot_switch(&self, sim: &SwitchSim) -> Result<CpuSnapshot, String> {
        let mut regs = [0u8; 4];
        for i in 0..4 {
            regs[i] = sim.get_bus(self.regs[i])? as u8;
        }
        let mut ram = [0u8; 32];
        for i in 0..32 {
            ram[i] = sim.get_bus(self.ram[i])? as u8;
        }
        Ok(CpuSnapshot {
            pc: sim.get_bus(self.pc)? as u8,
            halted: sim.get_bool(self.halted),
            flags: (
                sim.get_bool(self.flag_z),
                sim.get_bool(self.flag_c),
                sim.get_bool(self.flag_n),
                sim.get_bool(self.flag_v),
            ),
            regs,
            ram,
        })
    }

    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_bus(self.instr, 0);
        sim.set_bus(self.io_in, 0);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    #[inline]
    pub fn step_fast(&self, sim: &mut FastSiliconSim, rom: &[u16], io_buttons: u8) {
        let pc = sim.get_bus(self.pc) as usize;
        let word = rom.get(pc).copied().unwrap_or(encode_halt());
        sim.set_bus(self.io_in, io_buttons as u64);
        sim.set_bus(self.instr, word as u64);
        sim.settle();
        sim.clock_tick(self.clk);
    }

    /// Instrumented clock cycle that counts real per-block transistor toggles for the 2D Thermal Engine!
    #[inline]
    pub fn step_fast_instrumented(&self, sim: &mut FastSiliconSim, rom: &[u16], io_buttons: u8) {
        let pc = sim.get_bus(self.pc) as usize;
        let word = rom.get(pc).copied().unwrap_or(encode_halt());
        sim.set_bus(self.io_in, io_buttons as u64);
        sim.set_bus(self.instr, word as u64);
        sim.settle_instrumented();
        sim.clock_tick_instrumented(self.clk);
    }

    pub fn reset_switch(&self, sim: &mut SwitchSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_bus(self.instr, 0);
        sim.set_bus(self.io_in, 0);
        sim.enqueue_all();
        sim.settle(500_000);
        sim.set_input(self.rst_n, true);
        sim.settle(500_000);
        sim.reset_telemetry();
    }

    pub fn step_switch(
        &self,
        sim: &mut SwitchSim,
        rom: &[u16],
        io_buttons: u8,
    ) -> Result<(), String> {
        let pc = sim.get_bus(self.pc)? as usize;
        let word = rom.get(pc).copied().unwrap_or(encode_halt());
        sim.set_bus(self.io_in, io_buttons as u64);
        sim.set_bus(self.instr, word as u64);
        sim.settle(500_000);
        sim.set_input(self.clk, true);
        sim.settle(500_000);
        sim.set_input(self.clk, false);
        sim.settle(500_000);
        Ok(())
    }

    pub fn run_program_fast(
        &self,
        compiled: &CompiledSilicon,
        rom: &[u16],
        max_cycles: usize,
        mut vcd: Option<&mut VcdWriter>,
    ) -> (CpuSnapshot, usize) {
        let mut sim = FastSiliconSim::from_compiled(compiled.clone());
        self.reset_fast(&mut sim);

        let vcd_sigs = vcd.as_mut().map(|w| {
            let s_clk = w.add_signal("clk", 1);
            let s_pc = w.add_signal("pc", 8);
            let s_instr = w.add_signal("instr", 16);
            let s_r0 = w.add_signal("r0", 8);
            let s_r1 = w.add_signal("r1", 8);
            let s_r2 = w.add_signal("r2", 8);
            let s_r3 = w.add_signal("r3", 8);
            let s_halted = w.add_signal("halted", 1);
            w.begin_dump();
            (s_clk, s_pc, s_instr, s_r0, s_r1, s_r2, s_r3, s_halted)
        });

        let mut cycles = 0usize;
        for cyc in 0..max_cycles {
            let pc_before = sim.get_bus(self.pc) as u8;
            let word = rom.get(pc_before as usize).copied().unwrap_or(encode_halt());
            if let (Some(w), Some(s)) = (vcd.as_deref_mut(), vcd_sigs) {
                w.timestamp((cyc as u64) * 10);
                w.record_u64(s.0, 0);
                w.record_u64(s.1, pc_before as u64);
                w.record_u64(s.2, word as u64);
            }
            self.step_fast(&mut sim, rom, 0);
            cycles += 1;
            let snap = self.snapshot_fast(&sim);
            if let (Some(w), Some(s)) = (vcd.as_deref_mut(), vcd_sigs) {
                w.timestamp((cyc as u64) * 10 + 5);
                w.record_u64(s.0, 1);
                w.record_u64(s.1, snap.pc as u64);
                w.record_u64(s.3, snap.regs[0] as u64);
                w.record_u64(s.4, snap.regs[1] as u64);
                w.record_u64(s.5, snap.regs[2] as u64);
                w.record_u64(s.6, snap.regs[3] as u64);
                w.record_u64(s.7, snap.halted as u64);
            }
            if snap.halted {
                break;
            }
        }
        (self.snapshot_fast(&sim), cycles)
    }

    /// 64-Way Bit-Parallel SIMD Silicon Farm: emulates 64 independent SiCore-8 transistor CPUs in lockstep!
    pub fn run_64_parallel(
        &self,
        compiled: &CompiledSilicon,
        roms: &[Vec<u16>; 64],
        cycles: usize,
    ) -> [u8; 64] {
        let mut sim = Simd64SiliconSim::from_compiled(compiled.clone());
        sim.set_input_all(self.clk, false);
        sim.set_input_all(self.rst_n, false);
        sim.set_bus_all(self.instr, 0);
        sim.set_bus_all(self.io_in, 0);
        sim.settle();
        sim.set_input_all(self.rst_n, true);
        sim.settle();

        let mut words = [0u64; 64];
        for _ in 0..cycles {
            let pcs = sim.get_bus_lanes(self.pc);
            for lane in 0..64 {
                let p = pcs[lane] as usize;
                words[lane] = roms[lane].get(p).copied().unwrap_or(encode_halt()) as u64;
            }
            sim.set_bus_lanes(self.instr, &words);
            sim.settle();
            sim.clock_tick(self.clk);
        }
        let r0 = sim.get_bus_lanes(self.regs[0]);
        std::array::from_fn(|i| r0[i] as u8)
    }
}
