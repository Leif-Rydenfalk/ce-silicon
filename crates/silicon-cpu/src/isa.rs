use std::collections::BTreeMap;

/// 16-bit Fixed-Width RISC ISA for the real-transistor `SiCore-8` CPU.
/// Encoding: `[op:4][rd:2][rs:2][imm8:8]`
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Add = 0x0,
    Sub = 0x1,
    Mul = 0x2,
    And = 0x3,
    Or = 0x4,
    Xor = 0x5,
    Shl = 0x6,
    Shr = 0x7,
    Ldi = 0x8,
    Addi = 0x9,
    Ld = 0xA,
    St = 0xB,
    Jmp = 0xC,
    Jz = 0xD,
    Jnz = 0xE,
    /// System opcode: `imm[0] == 0` -> `HALT`, `imm[0] == 1` -> `IN rd` (reads hardware `io_in` bus!).
    Sys = 0xF,
}

#[inline]
pub const fn encode(op: Opcode, rd: u8, rs: u8, imm: u8) -> u16 {
    (((op as u16) & 0xF) << 12)
        | (((rd as u16) & 0x3) << 10)
        | (((rs as u16) & 0x3) << 8)
        | (imm as u16)
}

#[inline]
pub const fn encode_halt() -> u16 {
    encode(Opcode::Sys, 0, 0, 0)
}

#[inline]
pub const fn encode_in(rd: u8) -> u16 {
    encode(Opcode::Sys, rd, 0, 1)
}

pub fn disassemble(word: u16) -> String {
    let op = (word >> 12) & 0xF;
    let rd = (word >> 10) & 0x3;
    let rs = (word >> 8) & 0x3;
    let imm = word & 0xFF;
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
        0xF => {
            if (imm & 1) == 1 {
                format!("IN   R{rd}")
            } else {
                "HALT".to_string()
            }
        }
        _ => unreachable!(),
    }
}

/// Two-pass labeled assembler for writing clean, bug-free `SiCore-8` programs & games!
#[derive(Default)]
pub struct Assembler {
    words: Vec<u16>,
    labels: BTreeMap<String, u8>,
    fixups: Vec<(usize, Opcode, String)>,
}

impl Assembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn label(&mut self, name: &str) {
        assert!(self.words.len() < 256, "Program exceeds 256-word ROM limit");
        self.labels.insert(name.to_string(), self.words.len() as u8);
    }

    pub fn emit(&mut self, w: u16) {
        self.words.push(w);
    }

    pub fn add(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Add, rd, rs, 0)); }
    pub fn sub(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Sub, rd, rs, 0)); }
    pub fn mul(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Mul, rd, rs, 0)); }
    pub fn and(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::And, rd, rs, 0)); }
    pub fn or(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Or, rd, rs, 0)); }
    pub fn xor(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Xor, rd, rs, 0)); }
    pub fn shl(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Shl, rd, rs, 0)); }
    pub fn shr(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Shr, rd, rs, 0)); }
    pub fn ldi(&mut self, rd: u8, imm: u8) { self.emit(encode(Opcode::Ldi, rd, 0, imm)); }
    pub fn addi(&mut self, rd: u8, imm: u8) { self.emit(encode(Opcode::Addi, rd, 0, imm)); }
    pub fn ld(&mut self, rd: u8, rs: u8) { self.emit(encode(Opcode::Ld, rd, rs, 0)); }
    pub fn st(&mut self, rs: u8, rd: u8) { self.emit(encode(Opcode::St, rd, rs, 0)); }
    pub fn input(&mut self, rd: u8) { self.emit(encode_in(rd)); }
    pub fn halt(&mut self) { self.emit(encode_halt()); }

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

    pub fn finish(mut self) -> Vec<u16> {
        for (idx, op, lbl) in self.fixups {
            let addr = *self
                .labels
                .get(&lbl)
                .unwrap_or_else(|| panic!("Undefined assembly label `{lbl}`"));
            self.words[idx] = encode(op, 0, 0, addr);
        }
        self.words
    }
}
