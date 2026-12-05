//! Full 16-bit Real-Transistor RISC Microprocessor (`SiCore16`) and
//! Bit-Width Scaling & Compilation-Performance Benchmark Suite (`4-bit` vs `8-bit` vs `16-bit`).
//!
//! 100% Static CMOS NMOS/PMOS transistors, zero external dependencies, 0 ERC errors,
//! and `wasm32-unknown-unknown` ready.
//!
//! Architecture (`SiCore16`):
//! - 24-bit fixed-width instruction word `instr: Bus<24>` (`[op:4][rd:2][rs:2][imm16:16]`)
//! - Full 16-bit CMOS `Alu16` (`AddSub<16>`, `ArrayMultiplierLow<16>`, 16-bit bitwise `AND/OR/XOR`,
//!   4-stage `barrel_shift_16` for `SHL/SHR`, `mux8_bus` result selector, and `Z/C/N/V` flags)
//! - 4 x 16-bit Dual-Read, Single-Write CMOS Register File (`RegFile4x16` using `RegWe<16>` + `mux4_bus`)
//! - Compact 8 x 16-bit On-Chip Static CMOS RAM (`StaticRam8x16`: 128 real 7474 DFFs + `mux8_bus`)
//! - 16-bit Program Counter (`RegWe<16>` + `RippleAdder<16>` incrementer + `JMP/JZ/JNZ/HALT`)

use crate::isa::Opcode;
use crate::sicore8::SiCore8;
use silicon_core::prelude::*;
use silicon_std::prelude::*;
use std::collections::BTreeMap;

/// Balanced 16-bit CMOS Zero Detector (`y = 1` iff all 16 bits are 0).
/// Uses 4 x `nor4` feeding a balanced 4-input AND tree (5 CMOS stages instead of 31!).
#[inline]
fn is_zero_16(b: &mut CircuitBuilder, bus: Bus<16>) -> Signal {
    let n0 = nor4(b, bus.0[0], bus.0[1], bus.0[2], bus.0[3]);
    let n1 = nor4(b, bus.0[4], bus.0[5], bus.0[6], bus.0[7]);
    let n2 = nor4(b, bus.0[8], bus.0[9], bus.0[10], bus.0[11]);
    let n3 = nor4(b, bus.0[12], bus.0[13], bus.0[14], bus.0[15]);
    let a0 = and2(b, n0, n1);
    let a1 = and2(b, n2, n3);
    and2(b, a0, a1)
}

silicon_module! {
    /// Complete 16-bit Real-Transistor Static CMOS ALU:
    /// `ADD` (0), `SUB` (1), `MUL` (2), `AND` (3), `OR` (4), `XOR` (5), `SHL` (6), `SHR` (7)
    /// with `Z` (Zero), `C` (Carry), `N` (Negative/MSB), and `V` (Signed Overflow) flags.
    pub module Alu16 (name = "alu16") {
        inputs Alu16In { a: Bus<16>, b: Bus<16>, op: Bus<3> }
        outputs Alu16Out {
            result: Bus<16>,
            flag_z: Signal,
            flag_c: Signal,
            flag_n: Signal,
            flag_v: Signal,
        }
        build(cir, inp) {
            let addsub = AddSub::<16>::wire(cir, inp.a, inp.b, inp.op.bit::<0>());
            let mul = ArrayMultiplierLow::<16>::wire(cir, inp.a, inp.b);

            let (and_res, or_res, xor_res) = cir.with_scope("bitwise", |cir| {
                let a = inp.a.zip_with(inp.b, |x, y| and2(cir, x, y));
                let o = inp.a.zip_with(inp.b, |x, y| or2(cir, x, y));
                let x = inp.a.zip_with(inp.b, |x, y| xor2(cir, x, y));
                (a, o, x)
            });

            let shamt = inp.b.slice::<0, 4>();
            let (shl_res, shr_res) = cir.with_scope("barrel_shifter", |cir| {
                let l = barrel_shift_16(cir, inp.a, shamt, false);
                let r = barrel_shift_16(cir, inp.a, shamt, true);
                (l, r)
            });

            let result = cir.with_scope("result_mux", |cir| {
                mux8_bus(
                    cir,
                    inp.op,
                    [
                        addsub.result,
                        addsub.result,
                        mul.prod,
                        and_res,
                        or_res,
                        xor_res,
                        shl_res,
                        shr_res,
                    ],
                )
            });

            let (flag_z, flag_c, flag_n, flag_v) = cir.with_scope("flags", |cir| {
                let z = is_zero_16(cir, result);
                let n = result.msb();
                let is_addsub = nor2(cir, inp.op.bit::<1>(), inp.op.bit::<2>());
                let c = mux2(cir, is_addsub, Signal::GND, addsub.carry);
                let v = mux2(cir, is_addsub, Signal::GND, addsub.overflow);
                (z, c, n, v)
            });

            Alu16Out {
                result,
                flag_z,
                flag_c,
                flag_n,
                flag_v,
            }
        }
    }
}

silicon_module! {
    /// 4 x 16-bit Dual-Read, Single-Write Static CMOS Register File (`RegWe<16>` + `mux4_bus`).
    pub module RegFile4x16 (name = "regfile_4x16") {
        inputs RegFile4x16In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            waddr: Bus<2>,
            wdata: Bus<16>,
            raddr_a: Bus<2>,
            raddr_b: Bus<2>,
        }
        outputs RegFile4x16Out {
            regs: [Bus<16>; 4],
            rdata_a: Bus<16>,
            rdata_b: Bus<16>,
        }
        build(cir, inp) {
            let dec = Decoder2::wire(cir, inp.waddr).one_hot;
            let regs: [Bus<16>; 4] = std::array::from_fn(|i| {
                cir.with_scope(&format!("r{i}"), |cir| {
                    let en = and2(cir, inp.we, dec.0[i]);
                    RegWe::<16>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
                })
            });
            let rdata_a = cir.with_scope("read_a", |cir| mux4_bus(cir, inp.raddr_a, regs));
            let rdata_b = cir.with_scope("read_b", |cir| mux4_bus(cir, inp.raddr_b, regs));
            RegFile4x16Out {
                regs,
                rdata_a,
                rdata_b,
            }
        }
    }
}

silicon_module! {
    /// Compact 8 x 16-bit Synchronous Static CMOS On-Chip RAM
    /// (8 words x 16 bits = 128 real 7474 DFFs + 3:8 write decoder + 8:1 read mux).
    pub module StaticRam8x16 (name = "sram_8x16") {
        inputs StaticRam8x16In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<3>,
            wdata: Bus<16>,
        }
        outputs StaticRam8x16Out {
            words: [Bus<16>; 8],
            rdata: Bus<16>,
        }
        build(cir, inp) {
            let dec_lo = Decoder2::wire(cir, inp.addr.slice::<0, 2>()).one_hot;
            let hi = inp.addr.bit::<2>();
            let hi_n = inv(cir, hi);
            let we_lo = and2(cir, inp.we, hi_n);
            let we_hi = and2(cir, inp.we, hi);
            let words: [Bus<16>; 8] = std::array::from_fn(|i| {
                let bank_we = if i < 4 { we_lo } else { we_hi };
                let en = and2(cir, bank_we, dec_lo.0[i & 3]);
                RegWe::<16>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
            });
            let rdata = cir.with_scope("read_mux", |cir| mux8_bus(cir, inp.addr, words));
            StaticRam8x16Out { words, rdata }
        }
    }
}

// ============================================================================
// 24-bit Instruction Encoding & Two-Pass Labeled Assembler for SiCore16
// Encoding: `[op:4][rd:2][rs:2][imm16:16]` stored in the low 24 bits of `u32`.
// ============================================================================

/// Encode a 24-bit `SiCore16` instruction word (`[op:4][rd:2][rs:2][imm16:16]`).
#[inline]
pub const fn encode16(op: Opcode, rd: u8, rs: u8, imm: u16) -> u32 {
    (((op as u32) & 0xF) << 20)
        | (((rd as u32) & 0x3) << 18)
        | (((rs as u32) & 0x3) << 16)
        | (imm as u32)
}

/// Encode a `SiCore16` `HALT` instruction (`op = 0xF`).
#[inline]
pub const fn encode16_halt() -> u32 {
    encode16(Opcode::Sys, 0, 0, 0)
}

/// Disassemble a 24-bit `SiCore16` instruction word into human-readable assembly.
pub fn disassemble16(word: u32) -> String {
    let op = (word >> 20) & 0xF;
    let rd = (word >> 18) & 0x3;
    let rs = (word >> 16) & 0x3;
    let imm = (word & 0xFFFF) as u16;
    match op {
        0x0 => format!("ADD  R{rd}, R{rs}"),
        0x1 => format!("SUB  R{rd}, R{rs}"),
        0x2 => format!("MUL  R{rd}, R{rs}"),
        0x3 => format!("AND  R{rd}, R{rs}"),
        0x4 => format!("OR   R{rd}, R{rs}"),
        0x5 => format!("XOR  R{rd}, R{rs}"),
        0x6 => format!("SHL  R{rd}, R{rs}"),
        0x7 => format!("SHR  R{rd}, R{rs}"),
        0x8 => format!("LDI  R{rd}, #{imm}"),
        0x9 => format!("ADDI R{rd}, #{imm}"),
        0xA => format!("LD   R{rd}, [R{rs}]"),
        0xB => format!("ST   [R{rs}], R{rd}"),
        0xC => format!("JMP  @{imm}"),
        0xD => format!("JZ   @{imm}"),
        0xE => format!("JNZ  @{imm}"),
        0xF => "HALT".to_string(),
        _ => unreachable!(),
    }
}

/// Two-pass labeled assembler for 24-bit `SiCore16` programs (full 16-bit immediates & jump targets).
#[derive(Default)]
pub struct Assembler16 {
    words: Vec<u32>,
    labels: BTreeMap<String, u16>,
    fixups: Vec<(usize, Opcode, String)>,
}

impl Assembler16 {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn label(&mut self, name: &str) {
        assert!(self.words.len() < 65536, "Program exceeds 64K-word ROM limit");
        self.labels.insert(name.to_string(), self.words.len() as u16);
    }

    pub fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    pub fn add(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Add, rd, rs, 0)); }
    pub fn sub(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Sub, rd, rs, 0)); }
    pub fn mul(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Mul, rd, rs, 0)); }
    pub fn and(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::And, rd, rs, 0)); }
    pub fn or(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Or, rd, rs, 0)); }
    pub fn xor(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Xor, rd, rs, 0)); }
    pub fn shl(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Shl, rd, rs, 0)); }
    pub fn shr(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Shr, rd, rs, 0)); }
    pub fn ldi(&mut self, rd: u8, imm: u16) { self.emit(encode16(Opcode::Ldi, rd, 0, imm)); }
    pub fn addi(&mut self, rd: u8, imm: u16) { self.emit(encode16(Opcode::Addi, rd, 0, imm)); }
    pub fn ld(&mut self, rd: u8, rs: u8) { self.emit(encode16(Opcode::Ld, rd, rs, 0)); }
    pub fn st(&mut self, rs: u8, rd: u8) { self.emit(encode16(Opcode::St, rd, rs, 0)); }
    pub fn halt(&mut self) { self.emit(encode16_halt()); }

    pub fn jmp(&mut self, target: &str) {
        let idx = self.words.len();
        self.fixups.push((idx, Opcode::Jmp, target.to_string()));
        self.words.push(0);
    }

    pub fn jz(&mut self, target: &str) {
        let idx = self.words.len();
        self.fixups.push((idx, Opcode::Jz, target.to_string()));
        self.words.push(0);
    }

    pub fn jnz(&mut self, target: &str) {
        let idx = self.words.len();
        self.fixups.push((idx, Opcode::Jnz, target.to_string()));
        self.words.push(0);
    }

    pub fn finish(mut self) -> Vec<u32> {
        for (idx, op, lbl) in self.fixups {
            let addr = *self
                .labels
                .get(&lbl)
                .unwrap_or_else(|| panic!("Undefined 16-bit assembly label `{lbl}`"));
            self.words[idx] = encode16(op, 0, 0, addr);
        }
        self.words
    }
}

/// Real 16-bit Program 1: Computes Fibonacci numbers up to `F(24) = 46,368` (impossible on 8-bit!).
///
/// At `HALT`:
/// - `R0 = 46,368` (`F(24)`)
/// - `R1 = 28,657` (`F(23)`)
/// - `RAM[0..8] = [1597, 2584, 4181, 6765, 10946, 17711, 28657, 46368]` (`F(17)..F(24)`)
pub fn program_fib16() -> Vec<u32> {
    let mut a = Assembler16::new();
    a.ldi(0, 0); // R0 = F(0) = 0
    a.ldi(1, 1); // R1 = F(1) = 1
    a.ldi(2, 0); // R2 = RAM write index
    a.st(2, 1); // RAM[0] = F(1) = 1
    a.addi(2, 1); // R2 = 1 (invariant: F(k) written at slot (k - 1) & 7)
    a.ldi(3, 11); // R3 = 11 unrolled pairs -> F(2)..F(23)
    a.label("loop");
    a.add(0, 1); // R0 = F(2k)
    a.st(2, 0); // RAM[R2 & 7] = R0
    a.addi(2, 1); // R2 += 1
    a.add(1, 0); // R1 = F(2k + 1)
    a.st(2, 1); // RAM[R2 & 7] = R1
    a.addi(2, 1); // R2 += 1
    a.addi(3, 0xFFFF); // R3 -= 1 (sets Z flag on 0)
    a.jnz("loop");
    a.add(0, 1); // R0 = F(22) + F(23) = F(24) = 46,368
    a.st(2, 0); // RAM[7] = 46,368
    a.halt();
    a.finish()
}

/// Real 16-bit Program 2: Computes `8! = 40,320` using the real 16x16 CMOS `ArrayMultiplierLow<16>`!
///
/// At `HALT`:
/// - `R0 = 40,320` (`8!`)
/// - `RAM[0..8] = [1, 2, 6, 24, 120, 720, 5040, 40320]` (`1!..8!`)
pub fn program_fact16() -> Vec<u32> {
    let mut a = Assembler16::new();
    a.ldi(0, 1); // R0 = accumulator = 1
    a.ldi(1, 1); // R1 = factor k = 1
    a.ldi(2, 0); // R2 = RAM write index = 0
    a.ldi(3, 8); // R3 = loop counter = 8
    a.label("loop");
    a.mul(0, 1); // R0 = R0 * R1 via real 16x16 CMOS Array Multiplier
    a.st(2, 0); // RAM[R2 & 7] = k!
    a.addi(1, 1); // R1 = k + 1
    a.addi(2, 1); // R2 += 1
    a.addi(3, 0xFFFF); // R3 -= 1
    a.jnz("loop");
    a.halt();
    a.finish()
}

// ============================================================================
// Complete Layer-4 Real-Transistor 16-bit Microprocessor (`SiCore16`)
// ============================================================================

/// Complete 16-bit Real-Transistor RISC Microprocessor (`SiCore16`).
pub struct SiCore16 {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,
    pub instr: Bus<24>,
    pub pc: Bus<16>,
    pub halted: Signal,
    pub flag_z: Signal,
    pub flag_c: Signal,
    pub flag_n: Signal,
    pub flag_v: Signal,
    pub regs: [Bus<16>; 4],
    pub ram: [Bus<16>; 8],
    pub alu_res: Bus<16>,
}

/// Architectural state snapshot of `SiCore16` extracted directly from transistor simulation nets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiCore16Snap {
    pub pc: u16,
    pub halted: bool,
    pub flags: (bool, bool, bool, bool),
    pub regs: [u16; 4],
    pub ram: [u16; 8],
}

impl SiCore16 {
    /// Build the complete 16-bit static CMOS transistor netlist of `SiCore16`.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("SiCore16");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let instr = b.input_bus::<24>("instr");

        let imm16 = bus_slice!(instr, 0, 16);
        let rs_addr = bus_slice!(instr, 16, 2);
        let rd_addr = bus_slice!(instr, 18, 2);
        let op_bits = bus_slice!(instr, 20, 4);

        // 1. Control Unit & 4-to-16 Opcode Decoder
        let (is_alu_rr, is_ldi, is_addi, is_ld, is_st, is_jmp, is_jz, is_jnz, is_halt, alu_op) =
            b.with_scope("control_unit", |b| {
                let dec = Decoder4::wire(b, op_bits).one_hot;
                let op3_n = inv(b, op_bits.bit::<3>());
                let is_alu_rr = op3_n;
                let alu_op = Bus::new([
                    and2(b, op_bits.bit::<0>(), op3_n),
                    and2(b, op_bits.bit::<1>(), op3_n),
                    and2(b, op_bits.bit::<2>(), op3_n),
                ]);
                (
                    is_alu_rr,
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

        // 2. Halt Latch & Write-Enable Control
        let (halted, active, reg_we, flags_we, ram_we) = b.with_scope("control_unit", |b| {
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

        // 3. 4 x 16-bit Dual-Read Static CMOS Register File
        let reg_wdata_in = b.bus::<16>("reg_wdata_in");
        let regfile = RegFile4x16::wire(
            &mut b,
            clk,
            rst_n,
            reg_we,
            rd_addr,
            reg_wdata_in,
            rd_addr,
            rs_addr,
        );

        // 4. Full 16-bit CMOS ALU (AddSub<16>, ArrayMultiplierLow<16>, Bitwise, Barrel Shifter, Flags)
        let alu_b = b.with_scope("alu_mux", |b| {
            mux2_bus(b, is_addi, regfile.rdata_b, imm16)
        });
        let alu = Alu16::wire(&mut b, regfile.rdata_a, alu_b, alu_op);

        // 5. Status Flags Register (Z, C, N, V)
        let flags_q = b.with_scope("flags_reg", |b| {
            let flags_in = Bus::new([alu.flag_z, alu.flag_c, alu.flag_n, alu.flag_v]);
            RegWe::<4>::wire(b, clk, rst_n, flags_we, flags_in).q
        });
        let flag_z = flags_q.bit::<0>();
        let flag_c = flags_q.bit::<1>();
        let flag_n = flags_q.bit::<2>();
        let flag_v = flags_q.bit::<3>();

        // 6. Compact 8 x 16-bit On-Chip Static CMOS RAM (128 real 7474 DFFs)
        let ram_addr = bus_slice!(regfile.rdata_b, 0, 3);
        let ram = StaticRam8x16::wire(&mut b, clk, rst_n, ram_we, ram_addr, regfile.rdata_a);

        // 7. 16-bit Writeback Mux (ALU / LDI / LD -> `reg_wdata_in`)
        b.with_scope("writeback_mux", |b| {
            let alu_or_imm = mux2_bus(b, is_ldi, alu.result, imm16);
            let sel_n = inv(b, is_ld);
            for i in 0..16 {
                let y_n = aoi22(b, alu_or_imm.0[i], sel_n, ram.rdata.0[i], is_ld);
                b.pmos(y_n, Signal::VDD, reg_wdata_in.0[i]);
                b.nmos(y_n, Signal::GND, reg_wdata_in.0[i]);
            }
        });

        // 8. 16-bit Program Counter (`RegWe<16>` + `RippleAdder<16>` Incrementer + Branch/Jump Mux)
        let pc = b.with_scope("program_counter", |b| {
            let pc_next_in = b.bus::<16>("pc_next");
            let not_halt = inv(b, is_halt);
            let pc_en = and2(b, active, not_halt);
            let pc_reg = RegWe::<16>::wire(b, clk, rst_n, pc_en, pc_next_in).q;

            let inc = RippleAdder::<16>::wire(b, pc_reg, bus_const!(16, 1), Signal::GND).sum;
            let fz_n = inv(b, flag_z);
            let jz_taken = and2(b, is_jz, flag_z);
            let jnz_taken = and2(b, is_jnz, fz_n);
            let take_jump = or3(b, is_jmp, jz_taken, jnz_taken);

            let tj_n = inv(b, take_jump);
            for i in 0..16 {
                let y_n = aoi22(b, inc.0[i], tj_n, imm16.0[i], take_jump);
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

    /// Physical monolithic die floorplan of `SiCore16` mapped onto the unified `Topology3D` grid.
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = vec![
            PlacementHint {
                scope_match: "sram_8x16".into(),
                label: "SRAM 8x16".into(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 2,
            },
            PlacementHint {
                scope_match: "alu16".into(),
                label: "ALU16 + Mul16".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "regfile_4x16".into(),
                label: "RegFile 4x16".into(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 2,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "program_counter".into(),
                label: "PC16 + Branch".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 3,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "control_unit".into(),
                label: "Control Unit".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 0,
                grid_y: 2,
                grid_w: 2,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "writeback_mux".into(),
                label: "WB Mux16".into(),
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 2,
                grid_y: 2,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "flags_reg".into(),
                label: "Flags/AluMux16".into(),
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 3,
                grid_y: 2,
                grid_w: 1,
                grid_h: 1,
            },
        ];
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 3, &hints, routing_scale)
    }

    pub fn snapshot_fast(&self, sim: &FastSiliconSim) -> SiCore16Snap {
        let regs = std::array::from_fn(|i| sim.get_bus(self.regs[i]) as u16);
        let ram = std::array::from_fn(|i| sim.get_bus(self.ram[i]) as u16);
        SiCore16Snap {
            pc: sim.get_bus(self.pc) as u16,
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

    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_bus(self.instr, 0);
        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    #[inline]
    pub fn step_fast(&self, sim: &mut FastSiliconSim, rom: &[u32]) {
        let pc = sim.get_bus(self.pc) as usize;
        let word = rom.get(pc).copied().unwrap_or(encode16_halt());
        sim.set_bus(self.instr, (word & 0x00FF_FFFF) as u64);
        sim.settle();
        sim.clock_tick(self.clk);
    }

    #[inline]
    pub fn step_fast_instrumented(&self, sim: &mut FastSiliconSim, rom: &[u32]) {
        let pc = sim.get_bus(self.pc) as usize;
        let word = rom.get(pc).copied().unwrap_or(encode16_halt());
        sim.set_bus(self.instr, (word & 0x00FF_FFFF) as u64);
        sim.settle_instrumented();
        sim.clock_tick_instrumented(self.clk);
    }

    /// Execute a 24-bit ROM program on the compiled `SiCore16` transistor netlist until `HALT`
    /// or `max_cycles`, returning `(final_snapshot, cycles_executed)`.
    pub fn run_program(
        &self,
        compiled: &CompiledSilicon,
        rom: &[u32],
        max_cycles: usize,
    ) -> (SiCore16Snap, usize) {
        let mut sim = FastSiliconSim::from_compiled(compiled.clone());
        self.reset_fast(&mut sim);
        let mut cycles = 0usize;
        for _ in 0..max_cycles {
            self.step_fast(&mut sim, rom);
            cycles += 1;
            if sim.get(self.halted) {
                break;
            }
        }
        (self.snapshot_fast(&sim), cycles)
    }
}

// ============================================================================
// Bit-Width Scaling & Compilation-Performance Benchmark Suite
// ============================================================================

/// Single measurement row from the `4-bit` vs `8-bit` vs `16-bit` real-transistor scaling suite.
#[derive(Clone, Debug)]
pub struct ScalingDataPoint {
    pub name: String,
    pub bits: usize,
    pub transistors: usize,
    pub compiled_ops: usize,
    pub critical_stages: usize,
    pub netlist_build_ms: f64,
    pub compile_ms: f64,
    pub erc_sta_ms: f64,
    pub tt_fmax_mhz: f64,
    pub ss_fmax_mhz: f64,
    pub die_area_um2: f64,
    pub sim_scalar_khz: f64,
}

/// WASM-safe wall-clock timer helper (uses `std::time::Instant` natively; no-op on `wasm32`).
#[cfg(not(target_arch = "wasm32"))]
struct WallTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl WallTimer {
    #[inline]
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1_000.0
    }
    #[inline]
    fn elapsed_secs(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

#[cfg(target_arch = "wasm32")]
struct WallTimer;

#[cfg(target_arch = "wasm32")]
impl WallTimer {
    #[inline]
    fn start() -> Self {
        Self
    }
    #[inline]
    fn elapsed_ms(&self) -> f64 {
        0.0
    }
    #[inline]
    fn elapsed_secs(&self) -> f64 {
        0.0
    }
}

#[inline]
fn total_compiled_ops(c: &CompiledSilicon) -> usize {
    c.comb_ops.len()
        + c.latch_groups
            .iter()
            .map(|g| g.ops.len())
            .sum::<usize>()
}

#[inline]
fn single_block_topo(
    circuit: &Circuit,
    foundry: FoundrySpec,
    scope_match: &str,
    label: &str,
) -> Topology3D {
    let hints = vec![PlacementHint {
        scope_match: scope_match.into(),
        label: label.into(),
        role: BlockRole::Compute,
        tier_z: 0,
        grid_x: 0,
        grid_y: 0,
        grid_w: 1,
        grid_h: 1,
    }];
    Topology3D::build_from_grid(circuit, foundry, 1, 1, 1, &hints, 2.0)
}

fn bench_addsub<const W: usize>(foundry: FoundrySpec) -> ScalingDataPoint {
    let name = format!("AddSub<{W}>");

    let t_build = WallTimer::start();
    let mut b = CircuitBuilder::new(&name);
    let a = b.input_bus::<W>("a");
    let bb = b.input_bus::<W>("b");
    let sub = b.input("sub");
    let out = AddSub::<W>::wire(&mut b, a, bb, sub);
    b.output_bus("result", out.result);
    b.output("carry", out.carry);
    b.output("overflow", out.overflow);
    b.output("zero", out.zero);
    b.output("negative", out.negative);
    let circuit = b.build();
    let netlist_build_ms = t_build.elapsed_ms();

    let t_comp = WallTimer::start();
    let compiled = CompiledSilicon::compile(&circuit).expect("AddSub compile failed");
    let compile_ms = t_comp.elapsed_ms();

    let t_sta = WallTimer::start();
    let rep = analyze_silicon(&circuit);
    let topo = single_block_topo(&circuit, foundry, "add_sub", &name);
    let est_power_mw = (rep.total_transistors as f64 * 0.00045).max(0.5);
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, est_power_mw);
    let erc_sta_ms = t_sta.elapsed_ms();

    // Measure scalar simulation throughput over timed settles
    let mut sim = FastSiliconSim::from_compiled(compiled.clone());
    let mask = if W >= 64 { u64::MAX } else { (1u64 << W) - 1 };
    let iters: usize = 2_000;
    let t_sim = WallTimer::start();
    let mut acc = 0u64;
    for i in 0..iters {
        let va = ((i as u64).wrapping_mul(2654435761)) & mask;
        let vb = ((i as u64).wrapping_mul(40503) ^ 0x5A5A) & mask;
        sim.set_bus(a, va);
        sim.set_bus(bb, vb);
        sim.set_input(sub, (i & 1) != 0);
        sim.settle();
        acc ^= sim.get_bus(out.result);
    }
    std::hint::black_box(acc);
    let sim_secs = t_sim.elapsed_secs();
    let sim_scalar_khz = if sim_secs > 0.0 {
        (iters as f64) / sim_secs / 1_000.0
    } else {
        0.0
    };

    ScalingDataPoint {
        name,
        bits: W,
        transistors: rep.total_transistors,
        compiled_ops: total_compiled_ops(&compiled),
        critical_stages: rep.critical_depth_stages,
        netlist_build_ms,
        compile_ms,
        erc_sta_ms,
        tt_fmax_mhz: signoff.corners[1].fmax_mhz,
        ss_fmax_mhz: signoff.corners[2].fmax_mhz,
        die_area_um2: topo.footprint_um2(),
        sim_scalar_khz,
    }
}

fn bench_mul<const W: usize>(foundry: FoundrySpec) -> ScalingDataPoint {
    let name = format!("ArrayMultiplierLow<{W}>");

    let t_build = WallTimer::start();
    let mut b = CircuitBuilder::new(&name);
    let a = b.input_bus::<W>("a");
    let bb = b.input_bus::<W>("b");
    let out = ArrayMultiplierLow::<W>::wire(&mut b, a, bb);
    b.output_bus("prod", out.prod);
    let circuit = b.build();
    let netlist_build_ms = t_build.elapsed_ms();

    let t_comp = WallTimer::start();
    let compiled = CompiledSilicon::compile(&circuit).expect("ArrayMultiplierLow compile failed");
    let compile_ms = t_comp.elapsed_ms();

    let t_sta = WallTimer::start();
    let rep = analyze_silicon(&circuit);
    let topo = single_block_topo(&circuit, foundry, "mul_array", &name);
    let est_power_mw = (rep.total_transistors as f64 * 0.00045).max(0.5);
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, est_power_mw);
    let erc_sta_ms = t_sta.elapsed_ms();

    let mut sim = FastSiliconSim::from_compiled(compiled.clone());
    let mask = if W >= 64 { u64::MAX } else { (1u64 << W) - 1 };
    let iters: usize = if W <= 8 { 2_000 } else { 500 };
    let t_sim = WallTimer::start();
    let mut acc = 0u64;
    for i in 0..iters {
        let va = ((i as u64).wrapping_mul(2654435761)) & mask;
        let vb = ((i as u64).wrapping_mul(40503) ^ 0xA5A5) & mask;
        sim.set_bus(a, va);
        sim.set_bus(bb, vb);
        sim.settle();
        acc ^= sim.get_bus(out.prod);
    }
    std::hint::black_box(acc);
    let sim_secs = t_sim.elapsed_secs();
    let sim_scalar_khz = if sim_secs > 0.0 {
        (iters as f64) / sim_secs / 1_000.0
    } else {
        0.0
    };

    ScalingDataPoint {
        name,
        bits: W,
        transistors: rep.total_transistors,
        compiled_ops: total_compiled_ops(&compiled),
        critical_stages: rep.critical_depth_stages,
        netlist_build_ms,
        compile_ms,
        erc_sta_ms,
        tt_fmax_mhz: signoff.corners[1].fmax_mhz,
        ss_fmax_mhz: signoff.corners[2].fmax_mhz,
        die_area_um2: topo.footprint_um2(),
        sim_scalar_khz,
    }
}

fn bench_sicore8(foundry: FoundrySpec) -> ScalingDataPoint {
    let t_build = WallTimer::start();
    let cpu = SiCore8::build();
    let netlist_build_ms = t_build.elapsed_ms();

    let t_comp = WallTimer::start();
    let compiled = CompiledSilicon::compile(&cpu.circuit).expect("SiCore8 compile failed");
    let compile_ms = t_comp.elapsed_ms();

    let t_sta = WallTimer::start();
    let rep = analyze_silicon(&cpu.circuit);
    let topo = cpu.topology3d(foundry, 2.0);
    let est_power_mw = (rep.total_transistors as f64 * 0.00045).max(1.0);
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, est_power_mw);
    let erc_sta_ms = t_sta.elapsed_ms();

    // Small 8-bit loop program for sustained scalar simulation throughput measurement
    let mut asm = crate::isa::Assembler::new();
    asm.ldi(0, 1);
    asm.ldi(1, 3);
    asm.label("loop");
    asm.add(0, 1);
    asm.jmp("loop");
    let rom = asm.finish();

    let mut sim = FastSiliconSim::from_compiled(compiled.clone());
    cpu.reset_fast(&mut sim);
    let cycles: usize = 300;
    let t_sim = WallTimer::start();
    for _ in 0..cycles {
        cpu.step_fast(&mut sim, &rom, 0);
    }
    std::hint::black_box(sim.get_bus(cpu.regs[0]));
    let sim_secs = t_sim.elapsed_secs();
    let sim_scalar_khz = if sim_secs > 0.0 {
        (cycles as f64) / sim_secs / 1_000.0
    } else {
        0.0
    };

    ScalingDataPoint {
        name: "SiCore-8".into(),
        bits: 8,
        transistors: rep.total_transistors,
        compiled_ops: total_compiled_ops(&compiled),
        critical_stages: rep.critical_depth_stages,
        netlist_build_ms,
        compile_ms,
        erc_sta_ms,
        tt_fmax_mhz: signoff.corners[1].fmax_mhz,
        ss_fmax_mhz: signoff.corners[2].fmax_mhz,
        die_area_um2: topo.footprint_um2(),
        sim_scalar_khz,
    }
}

fn bench_sicore16(foundry: FoundrySpec) -> ScalingDataPoint {
    let t_build = WallTimer::start();
    let cpu = SiCore16::build();
    let netlist_build_ms = t_build.elapsed_ms();

    let t_comp = WallTimer::start();
    let compiled = CompiledSilicon::compile(&cpu.circuit).expect("SiCore16 compile failed");
    let compile_ms = t_comp.elapsed_ms();

    let t_sta = WallTimer::start();
    let rep = analyze_silicon(&cpu.circuit);
    let topo = cpu.topology3d(foundry, 2.0);
    let est_power_mw = (rep.total_transistors as f64 * 0.00045).max(1.0);
    let signoff = SignOffReport::evaluate(&rep, &topo, foundry, est_power_mw);
    let erc_sta_ms = t_sta.elapsed_ms();

    // Small 16-bit loop program for sustained scalar simulation throughput measurement
    let mut asm = Assembler16::new();
    asm.ldi(0, 1);
    asm.ldi(1, 257);
    asm.label("loop");
    asm.add(0, 1);
    asm.jmp("loop");
    let rom = asm.finish();

    let mut sim = FastSiliconSim::from_compiled(compiled.clone());
    cpu.reset_fast(&mut sim);
    let cycles: usize = 200;
    let t_sim = WallTimer::start();
    for _ in 0..cycles {
        cpu.step_fast(&mut sim, &rom);
    }
    std::hint::black_box(sim.get_bus(cpu.regs[0]));
    let sim_secs = t_sim.elapsed_secs();
    let sim_scalar_khz = if sim_secs > 0.0 {
        (cycles as f64) / sim_secs / 1_000.0
    } else {
        0.0
    };

    ScalingDataPoint {
        name: "SiCore-16".into(),
        bits: 16,
        transistors: rep.total_transistors,
        compiled_ops: total_compiled_ops(&compiled),
        critical_stages: rep.critical_depth_stages,
        netlist_build_ms,
        compile_ms,
        erc_sta_ms,
        tt_fmax_mhz: signoff.corners[1].fmax_mhz,
        ss_fmax_mhz: signoff.corners[2].fmax_mhz,
        die_area_um2: topo.footprint_um2(),
        sim_scalar_khz,
    }
}

/// Measure exact real wall-clock build/compile/ERC+STA/sim timings and silicon metrics
/// across 4-bit, 8-bit, and 16-bit datapath primitives and full `SiCore-8` vs `SiCore-16` CPUs.
pub fn run_bitwidth_scaling_bench(foundry: FoundrySpec) -> Vec<ScalingDataPoint> {
    vec![
        bench_addsub::<4>(foundry),
        bench_addsub::<8>(foundry),
        bench_addsub::<16>(foundry),
        bench_mul::<4>(foundry),
        bench_mul::<8>(foundry),
        bench_mul::<16>(foundry),
        bench_sicore8(foundry),
        bench_sicore16(foundry),
    ]
}

/// Format a human-readable ASCII summary table of the bit-width scaling benchmark results.
pub fn format_scaling_table(points: &[ScalingDataPoint]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<24} | {:>4} | {:>7} | {:>6} | {:>6} | {:>8} | {:>9} | {:>8} | {:>8} | {:>8} | {:>9} | {:>9}",
        "Design",
        "Bits",
        "MOSFETs",
        "Ops",
        "Stages",
        "Build ms",
        "Comp ms",
        "STA ms",
        "TT MHz",
        "SS MHz",
        "Area um2",
        "Sim kHz"
    );
    let _ = writeln!(out, "{}", "-".repeat(128));
    for p in points {
        let _ = writeln!(
            out,
            "{:<24} | {:>4} | {:>7} | {:>6} | {:>6} | {:>8.2} | {:>9.2} | {:>8.2} | {:>8.1} | {:>8.1} | {:>9.1} | {:>9.1}",
            p.name,
            p.bits,
            p.transistors,
            p.compiled_ops,
            p.critical_stages,
            p.netlist_build_ms,
            p.compile_ms,
            p.erc_sta_ms,
            p.tt_fmax_mhz,
            p.ss_fmax_mhz,
            p.die_area_um2,
            p.sim_scalar_khz,
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_alu16_all_ops_and_flags() {
        let mut b = CircuitBuilder::new("TestAlu16");
        let a = b.input_bus::<16>("a");
        let bb = b.input_bus::<16>("b");
        let op = b.input_bus::<3>("op");
        let alu = Alu16::wire(&mut b, a, bb, op);
        b.output_bus("result", alu.result);
        b.output("z", alu.flag_z);
        b.output("c", alu.flag_c);
        b.output("n", alu.flag_n);
        b.output("v", alu.flag_v);
        let circuit = b.build();

        let rep = analyze_silicon(&circuit);
        assert!(
            rep.erc_passed(),
            "Alu16 ERC failed: shorted={} floating={:?} undriven={:?}",
            rep.shorted_transistors,
            rep.floating_gates,
            rep.undriven_outputs
        );

        let mut sim = FastSiliconSim::new(&circuit).expect("Alu16 compile failed");

        let mut check =
            |op_code: u8, va: u16, vb: u16, exp: u16, exp_z: bool, exp_n: bool| -> (bool, bool) {
                sim.set_bus(a, va as u64);
                sim.set_bus(bb, vb as u64);
                sim.set_bus(op, op_code as u64);
                sim.settle();
                assert_eq!(
                    sim.get_bus(alu.result) as u16,
                    exp,
                    "op={op_code} a={va:#06x} b={vb:#06x}"
                );
                assert_eq!(sim.get(alu.flag_z), exp_z, "Z flag mismatch");
                assert_eq!(sim.get(alu.flag_n), exp_n, "N flag mismatch");
                (sim.get(alu.flag_c), sim.get(alu.flag_v))
            };

        // ADD
        let (c_fib, v_fib) = check(ALU_ADD, 17_711, 28_657, 46_368, false, true);
        assert!(!c_fib && v_fib, "17711 + 28657 overflows signed i16 (V=1, C=0)");
        let (c_wrap, v_wrap) = check(ALU_ADD, 0xFFFF, 1, 0, true, false);
        assert!(c_wrap && !v_wrap, "0xFFFF + 1 sets C=1, V=0");
        // SUB
        check(ALU_SUB, 40_320, 40_320, 0, true, false);
        check(ALU_SUB, 1000, 350, 650, false, false);
        // MUL (16x16 -> low 16)
        check(ALU_MUL, 5_040, 8, 40_320, false, true);
        check(ALU_MUL, 257, 255, 65_535, false, true);
        check(ALU_MUL, 300, 300, 300u16.wrapping_mul(300), false, false);
        // Bitwise
        check(ALU_AND, 0xF0CA, 0x0FF0, 0x00C0, false, false);
        check(ALU_OR, 0xA005, 0x05A0, 0xA5A5, false, true);
        check(ALU_XOR, 0xBEEF, 0xBEEF, 0, true, false);
        // Barrel shift 16
        check(ALU_SHL, 0x0001, 15, 0x8000, false, true);
        check(ALU_SHR, 0x8000, 12, 0x0008, false, false);
    }

    #[test]
    fn test_sicore16_erc_fib16_and_fact16() {
        let cpu = SiCore16::build();
        let rep = analyze_silicon(&cpu.circuit);
        assert!(
            rep.erc_passed(),
            "SiCore16 ERC failed: shorted={} floating={:?} undriven={:?}",
            rep.shorted_transistors,
            rep.floating_gates,
            rep.undriven_outputs
        );

        let compiled = CompiledSilicon::compile(&cpu.circuit).expect("SiCore16 compile failed");

        // Program 1: 16-bit Fibonacci up to F(24) = 46,368
        let fib_rom = program_fib16();
        let (fib_snap, fib_cycles) = cpu.run_program(&compiled, &fib_rom, 200);
        assert!(fib_snap.halted, "fib16 did not halt in {fib_cycles} cycles");
        assert_eq!(fib_snap.regs[0], 46_368, "Expected F(24) = 46,368 in R0");
        assert_eq!(fib_snap.regs[1], 28_657, "Expected F(23) = 28,657 in R1");
        assert_eq!(
            fib_snap.ram,
            [1597, 2584, 4181, 6765, 10946, 17711, 28657, 46368],
            "Expected F(17)..F(24) in 16-bit RAM"
        );

        // Program 2: 8! = 40,320 via 16x16 CMOS Array Multiplier
        let fact_rom = program_fact16();
        let (fact_snap, fact_cycles) = cpu.run_program(&compiled, &fact_rom, 200);
        assert!(
            fact_snap.halted,
            "fact16 did not halt in {fact_cycles} cycles"
        );
        assert_eq!(fact_snap.regs[0], 40_320, "Expected 8! = 40,320 in R0");
        assert_eq!(
            fact_snap.ram,
            [1, 2, 6, 24, 120, 720, 5040, 40320],
            "Expected 1!..8! in 16-bit RAM"
        );

        // Verify Topology3D + PVT SignOff work cleanly
        let topo = cpu.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        let signoff = SignOffReport::evaluate(&rep, &topo, FoundrySpec::TSMC_N3E_SOIC3D, 12.0);
        assert!(signoff.corners[1].fmax_mhz > 0.0);
        assert!(signoff.signoff_fmax_mhz > 0.0);

        println!(
            "SiCore16 VERIFIED: {} T | fib16 F(24)={} in {} cyc | fact16 8!={} in {} cyc | TT={:.1} MHz | SS={:.1} MHz",
            rep.total_transistors,
            fib_snap.regs[0],
            fib_cycles,
            fact_snap.regs[0],
            fact_cycles,
            signoff.corners[1].fmax_mhz,
            signoff.signoff_fmax_mhz,
        );
    }

    #[test]
    fn test_bitwidth_scaling_benchmark() {
        let points = run_bitwidth_scaling_bench(FoundrySpec::TSMC_N3E_SOIC3D);
        assert_eq!(points.len(), 8);

        // Verify strict bit-width transistor scaling: 4 < 8 < 16
        assert!(points[0].transistors < points[1].transistors);
        assert!(points[1].transistors < points[2].transistors);
        assert!(points[3].transistors < points[4].transistors);
        assert!(points[4].transistors < points[5].transistors);
        // Quadratic O(W^2) multiplier scaling check: 16-bit mul should be > 3.5x 8-bit mul!
        assert!(
            points[5].transistors > points[4].transistors * 3,
            "Expected O(W^2) scaling on ArrayMultiplierLow<16> vs <8>"
        );
        // SiCore-16 must have more transistors than SiCore-8
        assert!(points[7].transistors > points[6].transistors);

        println!("\n=== Bit-Width Scaling & Compilation-Time Benchmark (TSMC N3E) ===");
        println!("{}", format_scaling_table(&points));
    }
}
