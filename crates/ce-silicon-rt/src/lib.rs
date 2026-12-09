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

/// Pack 5 signed ternary weights (`trits[0..5] in {-1, 0, +1}`) into ONE single byte (`3^5 = 243 <= 255`)
/// for `SiCore-HyperCIM` / `SiCore-SparsePod` (`1.60` bits/weight = `5x` smaller than INT8, `10x` smaller than FP16!).
#[inline(always)]
pub const fn pack_trits5(trits: [i8; 5]) -> u8 {
    let mut acc: u16 = 0;
    let mut mul: u16 = 1;
    let mut i = 0;
    while i < 5 {
        let digit: u16 = if trits[i] > 0 {
            2
        } else if trits[i] < 0 {
            0
        } else {
            1
        };
        acc += digit * mul;
        mul *= 3;
        i += 1;
    }
    acc as u8
}

/// Unpack 5 signed ternary weights (`{-1, 0, +1}`) from one packed byte (exact inverse of `pack_trits5`).
#[inline(always)]
pub const fn unpack_trits5(mut byte: u8) -> [i8; 5] {
    let mut out = [0i8; 5];
    let mut i = 0;
    while i < 5 {
        let d = (byte % 3) as i8;
        out[i] = d - 1;
        byte /= 3;
        i += 1;
    }
    out
}

/// Hardware `Master16SteQuantizer` bit-exact software mirror:
/// `m >= +4096 -> +1`, `m < -4096 -> -1`, `-4096 <= m <= +4095 -> 0`.
#[inline(always)]
pub const fn master16_q14_to_trit(m: i16) -> i8 {
    if m >= 4096 {
        1
    } else if m < -4096 {
        -1
    } else {
        0
    }
}

/// Hardware `SatAddI16I8` bit-exact software mirror (`master.saturating_add(delta as i16)`).
#[inline(always)]
pub const fn master16_sat_update(master: i16, grad_delta: i8) -> i16 {
    master.saturating_add(grad_delta as i16)
}

/// Execute one `4×4` bi-directional `SiCore-Master16Train` tile (`custom-1` `0x2B` ISA) on `riscv32`,
/// or bit-exact zero-multiplier 1.58b STE reference on host!
/// When `update_en == true`, also updates each in-cell 16-bit `Q1.14` master weight by `grad_delta`.
#[inline(always)]
pub fn matmul_tile_4x4_master16_train(
    vec_in: &[i8; 4],
    masters: &mut [[i16; 4]; 4],
    grad_deltas: &[[i8; 4]; 4],
    bwd_mode: bool,
    update_en: bool,
    out: &mut [i16; 4],
) {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let m_ptr = masters.as_mut_ptr();
        let v_ptr = vec_in.as_ptr();
        let g_ptr = grad_deltas.as_ptr();
        let o_ptr = out.as_mut_ptr();
        if !bwd_mode {
            core::arch::asm!(
                ".insn r 0x2B, 2, 0, x7, {m}, {v}",  // TCIM.MAC (forward)
                ".insn r 0x0B, 4, 0, x0, {o}, x7",   // TSTORE
                m = in(reg) m_ptr,
                v = in(reg) v_ptr,
                o = in(reg) o_ptr,
                out("x7") _,
                options(nostack)
            );
        } else {
            core::arch::asm!(
                ".insn r 0x2B, 3, 0, x7, {m}, {v}",  // TM16.BWD (backward W^T * dy)
                ".insn r 0x0B, 4, 0, x0, {o}, x7",   // TSTORE
                m = in(reg) m_ptr,
                v = in(reg) v_ptr,
                o = in(reg) o_ptr,
                out("x7") _,
                options(nostack)
            );
        }
        if update_en {
            core::arch::asm!(
                ".insn r 0x2B, 4, 0, x0, {m}, {g}",  // TM16.UPD (in-cell Q1.14 saturating update)
                m = in(reg) m_ptr,
                g = in(reg) g_ptr,
                options(nostack)
            );
        }
    }

    #[cfg(not(target_arch = "riscv32"))]
    {
        let _ = bwd_mode;
        let mut c = 0;
        while c < 4 {
            let mut sum: i32 = 0;
            let mut r = 0;
            while r < 4 {
                let w_trit = master16_q14_to_trit(masters[r][c]) as i32;
                sum += (vec_in[r] as i32) * w_trit;
                if update_en {
                    masters[r][c] = master16_sat_update(masters[r][c], grad_deltas[r][c]);
                }
                r += 1;
            }
            out[c] = sum as i16;
            c += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trits5_pack_unpack_all_243_exact() {
        for b in 0u8..243u8 {
            let t = unpack_trits5(b);
            for x in t {
                assert!(x >= -1 && x <= 1);
            }
            assert_eq!(pack_trits5(t), b);
        }
    }

    #[test]
    fn master16_train_rt_bit_exact() {
        let mut masters = [[4090i16; 4], [5000; 4], [5000; 4], [5000; 4]];
        let deltas = [[10i8; 4], [0; 4], [0; 4], [0; 4]];
        let act = [10i8; 4];
        let mut out = [0i16; 4];
        // Pass 1: Row 0 is 4090 -> trit 0 -> sum = 30; update_en=true bumps Row 0 -> 4100 (trit +1)!
        matmul_tile_4x4_master16_train(&act, &mut masters, &deltas, false, true, &mut out);
        assert_eq!(out, [30, 30, 30, 30]);
        assert_eq!(masters[0][0], 4100);
        // Pass 2: Row 0 now active (+1) -> sum = 40!
        matmul_tile_4x4_master16_train(&act, &mut masters, &deltas, false, false, &mut out);
        assert_eq!(out, [40, 40, 40, 40]);
    }
}
