//! `ce-silicon-rt` — Zero-Dependency `#![no_std]` Rust Runtime & RISC-V `custom-0` Intrinsics for `SiCore-AI32`!
//!
//! Compiles cleanly for BOTH:
//! - Bare-metal `rustc --target riscv32i-unknown-none-elf` (emits real `.insn r 0x0B, ...` custom-0 opcodes!)
//! - Host Rust (`x86_64` / `aarch64` / `wasm32`) with bit-exact W4A8 software fallback for unit testing.

#![no_std]

/// Pack two signed 4-bit weights (`w_lo`, `w_hi` in `-8..=7`) into a single byte for Tier-1 Weight SRAM.
#[inline(always)]
pub const fn pack_w4_pair(w_lo: i8, w_hi: i8) -> u8 {
    ((w_lo as u8) & 0x0F) | (((w_hi as u8) & 0x0F) << 4)
}

/// Unpack low signed 4-bit weight (`-8..=7`) from a packed W4 byte (sign-extended to `i8`).
#[inline(always)]
pub const fn unpack_w4_lo(byte: u8) -> i8 {
    (((byte & 0x0F) << 4) as i8) >> 4
}

/// Unpack high signed 4-bit weight (`-8..=7`) from a packed W4 byte (sign-extended to `i8`).
#[inline(always)]
pub const fn unpack_w4_hi(byte: u8) -> i8 {
    ((byte & 0xF0) as i8) >> 4
}

/// Hardware `ReluQuantUnit` bit-exact software mirror: `if do_relu && acc < 0 { 0 } else { (acc >> 3) as i8 }`.
#[inline(always)]
pub const fn relu_quant_w4a8(acc: i16, do_relu: bool) -> i8 {
    if do_relu && acc < 0 {
        0
    } else {
        ((acc >> 3) & 0xFF) as i8
    }
}

/// Execute one 4x4 W4A8 systolic tile (`Y[4] = X[4] * W[4][4]`) via `SiCore-AI32` `custom-0` opcodes
/// (`TLOAD.W4`, `TLOAD.A8`, `TMAC.4x4`, `TSTORE`) on `riscv32`, or bit-exact reference on host!
#[inline(always)]
pub fn matmul_tile_4x4_w4a8(act: &[i8; 4], weights: &[[i8; 4]; 4], out: &mut [i16; 4]) {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let w_ptr = weights.as_ptr();
        let a_ptr = act.as_ptr();
        let o_ptr = out.as_mut_ptr();
        core::arch::asm!(
            ".insn r 0x0B, 0, 0, x5, {w}, x0",  // TLOAD.W4
            ".insn r 0x0B, 1, 0, x6, {a}, x0",  // TLOAD.A8
            ".insn r 0x0B, 2, 0, x7, x5, x6",   // TMAC.4x4 (32 ops/cycle)
            ".insn r 0x0B, 4, 0, x0, {o}, x7",  // TSTORE
            w = in(reg) w_ptr,
            a = in(reg) a_ptr,
            o = in(reg) o_ptr,
            out("x5") _,
            out("x6") _,
            out("x7") _,
            options(nostack)
        );
    }

    #[cfg(not(target_arch = "riscv32"))]
    {
        let mut c = 0;
        while c < 4 {
            let mut sum: i32 = 0;
            let mut r = 0;
            while r < 4 {
                sum += (act[r] as i32) * (weights[r][c] as i32);
                r += 1;
            }
            out[c] = sum as i16;
            c += 1;
        }
    }
}

/// Read `SiCore-AI32` hardware `mcycle` CSR counter on `riscv32` (returns `0` on host).
#[inline(always)]
pub fn read_mcycle() -> u32 {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let cyc: u32;
        core::arch::asm!("csrr {0}, mcycle", out(reg) cyc, options(nomem, nostack));
        return cyc;
    }
    #[cfg(not(target_arch = "riscv32"))]
    {
        0
    }
}
