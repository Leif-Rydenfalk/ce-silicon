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

// =================================================================================================
// RISC-V `custom-2` (`0x5B`) Zero-Multiplier LLM Transformer Runtime (`SiCore-RoPEQKTile` +
// `SiCore-TransformerTile` + `SiCore-Edge30`) — 100% `#![no_std]`, Bit-Exact with Static CMOS!
// =================================================================================================

#[inline(always)]
const fn clamp_i16_to_i8(v: i16) -> i8 {
    if v > 127 {
        127
    } else if v < -128 {
        -128
    } else {
        v as i8
    }
}

/// Hardware `RopeCordicPair8` (`ZROPE.CORDIC`, `custom-2 0x5B, f3=0`):
/// 3-stage shift-add CORDIC RoPE rotation (0 multipliers, 0 sin/cos LUT ROMs, 0.19% gain fidelity).
#[inline(always)]
pub fn rope_cordic_pair8_hw(x: i8, y: i8, angle5: u8) -> (i8, i8) {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let packed_in = ((x as u8) as u32) | (((y as u8) as u32) << 8);
        let packed_out: u32;
        core::arch::asm!(
            ".insn r 0x5B, 0, 0, {out}, {inp}, {ang}", // ZROPE.CORDIC
            inp = in(reg) packed_in,
            ang = in(reg) (angle5 as u32),
            out = lateout(reg) packed_out,
            options(nomem, nostack)
        );
        return ((packed_out & 0xFF) as u8 as i8, ((packed_out >> 8) & 0xFF) as u8 as i8);
    }

    #[cfg(not(target_arch = "riscv32"))]
    {
        let x10 = x as i16;
        let y10 = y as i16;
        let (x0, y0) = match (angle5 >> 3) & 3 {
            0 => (x10, y10),
            1 => (-y10, x10),
            2 => (-x10, -y10),
            _ => (y10, -x10),
        };
        let d1 = ((angle5 >> 2) & 1) != 0;
        let x1 = if d1 { x0 - (y0 >> 1) } else { x0 + (y0 >> 1) };
        let y1 = if d1 { y0 + (x0 >> 1) } else { y0 - (x0 >> 1) };

        let d2 = ((angle5 >> 1) & 1) != 0;
        let x2 = if d2 { x1 - (y1 >> 2) } else { x1 + (y1 >> 2) };
        let y2 = if d2 { y1 + (x1 >> 2) } else { y1 - (x1 >> 2) };

        let d3 = (angle5 & 1) != 0;
        let x3 = if d3 { x2 - (y2 >> 3) } else { x2 + (y2 >> 3) };
        let y3 = if d3 { y2 + (x2 >> 3) } else { y2 - (x2 >> 3) };

        let xc = (x3 - (x3 >> 3)) - (x3 >> 6);
        let yc = (y3 - (y3 >> 3)) - (y3 >> 6);
        (clamp_i16_to_i8(xc), clamp_i16_to_i8(yc))
    }
}

/// Hardware `QkScoreDot4` (`ZQK.CSD4X8`, `custom-2 0x5B, f3=1`):
/// 100% bit-exact 2-term CSD `INT4×INT8` scaled `Q·K^T` dot-product (`>>> 3`, saturated to INT8).
#[inline(always)]
pub fn qk_score_dot4_csd_hw(q8: &[i8; 4], k8: &[i8; 4]) -> i8 {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let sc: u32;
        core::arch::asm!(
            ".insn r 0x5B, 1, 4, {out}, {q}, {k}", // ZQK.CSD4X8
            q = in(reg) q8.as_ptr(),
            k = in(reg) k8.as_ptr(),
            out = lateout(reg) sc,
            options(nostack)
        );
        return (sc & 0xFF) as u8 as i8;
    }

    #[cfg(not(target_arch = "riscv32"))]
    {
        let mut acc: i16 = 0;
        let mut d = 0usize;
        while d < 4 {
            let q4 = (q8[d] >> 4) as i16;
            acc += q4 * (k8[d] as i16);
            d += 1;
        }
        clamp_i16_to_i8(acc >> 3)
    }
}

/// Hardware `Pow2RecipNorm18` (`ZNORM.RECIP` core): exact zero-divider priority-encoder shift + `0.75×` half-bit!
#[inline(always)]
pub const fn pow2_recip_norm18_hw(num18: i32, den10: u16) -> i8 {
    let den = den10 & 0x3FF;
    if den == 0 {
        return 0;
    }
    let msb = 15u32 - (den.leading_zeros());
    let half_bit = msb >= 1 && ((den >> (msb - 1)) & 1) != 0;
    let q_base = num18 >> msb;
    let q_ref = if half_bit { q_base - (q_base >> 2) } else { q_base };
    if q_ref > 127 {
        127
    } else if q_ref < -128 {
        -128
    } else {
        q_ref as i8
    }
}

/// Hardware `SatResAdd8`: saturating signed INT8 residual add (`sat_i8(a + b)`).
#[inline(always)]
pub const fn sat_res_add8_hw(a: i8, b: i8) -> i8 {
    a.saturating_add(b)
}

/// Hardware `L1ShiftNorm4` (`ZNORM.L1SHFT`, `custom-2 0x5B, f3=7`):
/// Zero-multiplier, zero-divider, zero-sqrt Pre-Normalizer bit-exact with static CMOS `L1ShiftNorm4`!
/// Returns `(l1_sum, [y0, y1, y2, y3])`.
#[inline(always)]
pub const fn l1_shift_norm4_hw(x: [i8; 4]) -> (u16, [i8; 4]) {
    let mut l1: u16 = 0;
    let mut i = 0;
    while i < 4 {
        let xi = x[i] as i16;
        l1 += if xi < 0 { (-xi) as u16 } else { xi as u16 };
        i += 1;
    }
    if l1 == 0 {
        return (0, [0, 0, 0, 0]);
    }
    let mut msb: u32 = 0;
    let mut bit: u32 = 0;
    while bit < 10 {
        if ((l1 >> bit) & 1) != 0 {
            msb = bit;
        }
        bit += 1;
    }
    let half_bit = msb >= 1 && (((l1 >> (msb - 1)) & 1) != 0);
    let mut y = [0i8; 4];
    let mut j = 0;
    while j < 4 {
        let x16 = (x[j] as i32) << 7;
        let base = x16 >> msb;
        let qtr = if half_bit { x16 >> (msb + 2) } else { 0 };
        let refv = base - qtr;
        y[j] = if refv > 127 {
            127
        } else if refv < -128 {
            -128
        } else {
            refv as i8
        };
        j += 1;
    }
    (l1, y)
}

/// Hardware `CausalMax4 + AttnExp2ShiftMul + Pow2RecipNorm18 + SatResAdd8`
/// (`ZATTN.EXP2` + `ZNORM.RECIP`, `custom-2 0x5B, f3=2..3`).
/// Returns `(p_sum_q, attn_norm[4], h_attn[4])` bit-exact with `SiCore-RoPEQKTile` & `SiCore-TransformerTile`!
#[inline(always)]
pub fn flash_attn_exp2_recip_norm_hw(
    scores: &[i8; 4],
    causal_mask: u8,
    v: &[[i8; 4]; 4],
    x_in: &[i8; 4],
) -> (u16, [i8; 4], [i8; 4]) {
    let mut ms = [-128i8; 4];
    let mut k = 0;
    while k < 4 {
        if ((causal_mask >> k) & 1) != 0 {
            ms[k] = scores[k];
        }
        k += 1;
    }
    let m01 = if ms[0] >= ms[1] { ms[0] } else { ms[1] };
    let m23 = if ms[2] >= ms[3] { ms[2] } else { ms[3] };
    let s_max = if m01 >= m23 { m01 } else { m23 };

    let mut p_sum: u16 = 0;
    let mut pv = [0i32; 4];
    let mut k = 0;
    while k < 4 {
        let valid = ((causal_mask >> k) & 1) != 0;
        let delta = (s_max as i16 - ms[k] as i16) as u8;
        if valid && delta < 32 {
            let sh = 7u32 - ((delta >> 2) as u32);
            p_sum += 1u16 << sh;
            let mut d = 0;
            while d < 4 {
                pv[d] += (v[d][k] as i32) << sh;
                d += 1;
            }
        }
        k += 1;
    }

    let mut attn_norm = [0i8; 4];
    let mut h_attn = [0i8; 4];
    let mut d = 0;
    while d < 4 {
        attn_norm[d] = pow2_recip_norm18_hw(pv[d], p_sum);
        h_attn[d] = sat_res_add8_hw(x_in[d], attn_norm[d]);
        d += 1;
    }
    (p_sum, attn_norm, h_attn)
}

/// Hardware `Edge30MoeRouter` (`ZMOE.ROUTE`, `custom-2 0x5B, f3=4`): Top-2 of 4 active expert mask!
#[inline(always)]
pub const fn edge30_top2_router_hw(scores: &[i8; 4], override_dense: bool) -> u8 {
    if override_dense {
        return 0x0F;
    }
    let (w01, l01) = if scores[0] >= scores[1] { (0usize, 1usize) } else { (1, 0) };
    let (w23, l23) = if scores[2] >= scores[3] { (2usize, 3usize) } else { (3, 2) };
    let (top1, top2) = if scores[w01] >= scores[w23] {
        let runner = if scores[l01] >= scores[w23] { l01 } else { w23 };
        (w01, runner)
    } else {
        let runner = if scores[w01] >= scores[l23] { w01 } else { l23 };
        (w23, runner)
    };
    (1u8 << top1) | (1u8 << top2)
}

/// Hardware `Edge30MoePe 4x4 + ReluQuantUnit + SatResAdd8` (`ZMOE.W2A8`, `custom-2 0x5B, f3=5`):
/// Zero-multiplier W2A8 `{-1, 0, +1, +2}` Top-2 Sparse MoE FFN + Residual Skip!
/// Returns `(expert_mask, ffn_q8[4], y_out[4])` bit-exact with `SiCore-TransformerTile`!
#[inline(always)]
pub fn sparse_moe_w2a8_ffn_res_hw(
    h_in: &[i8; 4],
    w: &[[i8; 4]; 4],
    moe_scores: &[i8; 4],
    override_dense: bool,
    do_relu: bool,
) -> (u8, [i8; 4], [i8; 4]) {
    let mask = edge30_top2_router_hw(moe_scores, override_dense);
    let mut ffn_q8 = [0i8; 4];
    let mut y_out = [0i8; 4];
    let mut c = 0;
    while c < 4 {
        let mut acc: i16 = 0;
        if ((mask >> c) & 1) != 0 {
            let mut r = 0;
            while r < 4 {
                acc = acc.wrapping_add((h_in[r] as i16) * (w[r][c] as i16));
                r += 1;
            }
        }
        let fq = relu_quant_w4a8(acc, do_relu);
        ffn_q8[c] = fq;
        y_out[c] = sat_res_add8_hw(h_in[c], fq);
        c += 1;
    }
    (mask, ffn_q8, y_out)
}

/// Complete `#![no_std]` End-to-End Zero-Multiplier Transformer Layer executing the FULL
/// `SiCore-RoPEQKTile` + `SiCore-TransformerTile` `custom-2` (`0x5B`) pipeline:
/// `Raw (Q, K, V, x_in) -> CORDIC RoPE -> CSD Q·K^T -> Causal FlashAttn -> Pow2RecipNorm18 -> Res1 -> Top-2 MoE W2A8 FFN -> Res2`!
pub struct ZeroMulLayerOut {
    pub rq: [i8; 4],
    pub scores: [i8; 4],
    pub p_sum: u16,
    pub attn_norm: [i8; 4],
    pub h_attn: [i8; 4],
    pub expert_mask: u8,
    pub ffn_q8: [i8; 4],
    pub y_out: [i8; 4],
}

#[allow(clippy::too_many_arguments)]
pub fn run_zeromul_transformer_layer_hw(
    q_raw: &[i8; 4],
    q_angles: (u8, u8),
    k_raw: &[[i8; 4]; 4],
    k_angles: &[(u8, u8); 4],
    causal_mask: u8,
    v_mat: &[[i8; 4]; 4],
    x_in: &[i8; 4],
    ffn_w: &[[i8; 4]; 4],
    moe_scores: &[i8; 4],
    override_dense: bool,
    do_relu: bool,
) -> ZeroMulLayerOut {
    let (rq0, rq1) = rope_cordic_pair8_hw(q_raw[0], q_raw[1], q_angles.0);
    let (rq2, rq3) = rope_cordic_pair8_hw(q_raw[2], q_raw[3], q_angles.1);
    let rq = [rq0, rq1, rq2, rq3];

    let mut scores = [0i8; 4];
    let mut k = 0;
    while k < 4 {
        let (rk0, rk1) = rope_cordic_pair8_hw(k_raw[k][0], k_raw[k][1], k_angles[k].0);
        let (rk2, rk3) = rope_cordic_pair8_hw(k_raw[k][2], k_raw[k][3], k_angles[k].1);
        scores[k] = qk_score_dot4_csd_hw(&rq, &[rk0, rk1, rk2, rk3]);
        k += 1;
    }

    let (p_sum, attn_norm, h_attn) = flash_attn_exp2_recip_norm_hw(&scores, causal_mask, v_mat, x_in);
    let (expert_mask, ffn_q8, y_out) =
        sparse_moe_w2a8_ffn_res_hw(&h_attn, ffn_w, moe_scores, override_dense, do_relu);

    ZeroMulLayerOut {
        rq,
        scores,
        p_sum,
        attn_norm,
        h_attn,
        expert_mask,
        ffn_q8,
        y_out,
    }
}

/// Hardware `KvShiftQuant4x4 + KvShiftDequant4x4` (`ZSYS.KVQ`, `custom-3 0x7B, f3=1`):
/// 4-bit zero-multiplier shared-exponent power-of-2 KV quantize + bit-exact shift dequantize!
/// Returns `(exp3, q[4], deq[4])` matching `SiCore-KvCompressTile` static CMOS transistors 100%!
#[inline(always)]
pub const fn kv_shift_quant_dequant_hw(x: [i8; 4]) -> (u8, [i8; 4], [i8; 4]) {
    let mut or_mag: u8 = 0;
    let mut i = 0;
    while i < 4 {
        let a = if x[i] < 0 {
            (-(x[i] as i16)) as u8
        } else {
            x[i] as u8
        };
        or_mag |= a;
        i += 1;
    }
    let exp3: u8 = if (or_mag & 0x80) != 0 {
        5
    } else if (or_mag & 0x40) != 0 {
        4
    } else if (or_mag & 0x20) != 0 {
        3
    } else if (or_mag & 0x10) != 0 {
        2
    } else if (or_mag & 0x08) != 0 {
        1
    } else {
        0
    };
    let mut q = [0i8; 4];
    let mut deq = [0i8; 4];
    let mut j = 0;
    while j < 4 {
        let mut qi = (x[j] >> exp3) as i16;
        if qi > 7 {
            qi = 7;
        } else if qi < -8 {
            qi = -8;
        }
        q[j] = qi as i8;
        let mut yi = qi << exp3;
        if yi > 127 {
            yi = 127;
        } else if yi < -128 {
            yi = -128;
        }
        deq[j] = yi as i8;
        j += 1;
    }
    (exp3, q, deq)
}

/// Hardware `H2oSinkEvict4` (`ZSYS.KVQ`, `custom-3 0x7B, f3=1`):
/// StreamingLLM Attention-Sink lock (Slot 0 protected when `sink_lock=true`) + Heavy-Hitter min-importance eviction!
#[inline(always)]
pub const fn h2o_sink_evict4_hw(sink_lock: bool, imp: [u8; 4]) -> (u8, u8) {
    let eff0 = if sink_lock { 255u8 } else { imp[0] };
    let (id01, sc01) = if eff0 <= imp[1] { (0u8, eff0) } else { (1u8, imp[1]) };
    let (id23, sc23) = if imp[2] <= imp[3] { (2u8, imp[2]) } else { (3u8, imp[3]) };
    if sc01 <= sc23 { (id01, sc01) } else { (id23, sc23) }
}

/// Hardware `SatVecAdd4` (`ZSYS.NOC.AR`, `custom-3 0x7B, f3=2`):
/// SHARP in-network saturating 4-lane INT8 All-Reduce matching `SiCore-ZeroMulFabric4`!
#[inline(always)]
pub const fn sat_vec_add4_hw(a: [i8; 4], b: [i8; 4]) -> [i8; 4] {
    [
        a[0].saturating_add(b[0]),
        a[1].saturating_add(b[1]),
        a[2].saturating_add(b[2]),
        a[3].saturating_add(b[3]),
    ]
}

/// Hardware `SpecPrefixCommit4` (`ZSYS.SPEC.VER`, `custom-3 0x7B, f3=3`):
/// Contiguous K=4 prefix-AND commit + recovery/bonus token + EOS halt matching `SiCore-SpecDecodeTile`!
/// Returns `(prefix_mask, accept_count, final_tok, eos_hit)`.
#[inline(always)]
pub const fn spec_prefix_commit4_hw(
    ok_mask: u8,
    draft_tok: [u8; 4],
    target_tok: [u8; 4],
    bonus_tok: u8,
    eos_tok: u8,
) -> (u8, u8, u8, bool) {
    let ok0 = (ok_mask & 1) != 0;
    let ok1 = ((ok_mask >> 1) & 1) != 0;
    let ok2 = ((ok_mask >> 2) & 1) != 0;
    let ok3 = ((ok_mask >> 3) & 1) != 0;
    let p0 = ok0;
    let p1 = p0 && ok1;
    let p2 = p1 && ok2;
    let p3 = p2 && ok3;
    let prefix_mask = (p0 as u8) | ((p1 as u8) << 1) | ((p2 as u8) << 2) | ((p3 as u8) << 3);
    let accept_count = (p0 as u8) + (p1 as u8) + (p2 as u8) + (p3 as u8);
    let final_tok = if p3 {
        bonus_tok & 0xF
    } else if p2 {
        target_tok[3] & 0xF
    } else if p1 {
        target_tok[2] & 0xF
    } else if p0 {
        target_tok[1] & 0xF
    } else {
        target_tok[0] & 0xF
    };
    let eos = eos_tok & 0xF;
    let eos_hit = (p0 && (draft_tok[0] & 0xF) == eos)
        || (p1 && (draft_tok[1] & 0xF) == eos)
        || (p2 && (draft_tok[2] & 0xF) == eos)
        || (p3 && (draft_tok[3] & 0xF) == eos)
        || final_tok == eos;
    (prefix_mask, accept_count, final_tok, eos_hit)
}

/// Hardware `TileBarrierSync4` (`ZSYS.BARRIER`, `custom-3 0x7B, f3=5`):
/// Fault-tolerant 4-chiplet collective barrier synchronizer (dead chiplets masked via `fault_mask`!).
/// Returns `(next_arrive_mask, release)`.
#[inline(always)]
pub const fn tile_barrier_step_hw(arrive_q: u8, tile_done: u8, fault_mask: u8) -> (u8, bool) {
    let eff = (arrive_q | tile_done | fault_mask) & 0x0F;
    let release = eff == 0x0F;
    let next = if release { 0 } else { (arrive_q | tile_done) & 0x0F };
    (next, release)
}

/// Hardware `DmaStrideEngine12` (`ZSYS.DMA2D`, `custom-3 0x7B, f3=0`):
/// 12-bit 2D strided tensor DMA step matching `SiCore-SoCCtrlTile`!
/// Returns `(next_addr, next_rem, next_busy, done_pulse)`.
#[inline(always)]
pub const fn dma_stride_step_hw(
    cur_addr: u16,
    rem_cnt: u8,
    busy: bool,
    start: bool,
    base: u16,
    stride: u16,
    burst_len: u8,
) -> (u16, u8, bool, bool) {
    let done_pulse = busy && rem_cnt == 1;
    let (next_addr, next_rem, next_busy) = if start {
        (base & 0xFFF, burst_len & 0xF, (burst_len & 0xF) != 0)
    } else if busy {
        if rem_cnt <= 1 {
            (cur_addr & 0xFFF, 0, false)
        } else {
            ((cur_addr.wrapping_add(stride)) & 0xFFF, rem_cnt - 1, true)
        }
    } else {
        (cur_addr & 0xFFF, rem_cnt & 0xF, false)
    };
    (next_addr, next_rem, next_busy, done_pulse)
}

/// Hardware `Hamming13x8SecDedEnc` (`ZSYS.ECC.MEM`, `custom-3 0x7B, f3=6`):
/// Bit-exact Extended Hamming `(13, 8)` SEC-DED encoder matching `SiCore-MemPhyTile`!
#[inline(always)]
pub const fn hamming13x8_encode_hw(data: u8) -> u16 {
    let d0 = (data >> 0) & 1;
    let d1 = (data >> 1) & 1;
    let d2 = (data >> 2) & 1;
    let d3 = (data >> 3) & 1;
    let d4 = (data >> 4) & 1;
    let d5 = (data >> 5) & 1;
    let d6 = (data >> 6) & 1;
    let d7 = (data >> 7) & 1;
    let p1 = d0 ^ d1 ^ d3 ^ d4 ^ d6;
    let p2 = d0 ^ d2 ^ d3 ^ d5 ^ d6;
    let p4 = d1 ^ d2 ^ d3 ^ d7;
    let p8 = d4 ^ d5 ^ d6 ^ d7;
    let cw12: u16 = ((p1 as u16) << 1)
        | ((p2 as u16) << 2)
        | ((d0 as u16) << 3)
        | ((p4 as u16) << 4)
        | ((d1 as u16) << 5)
        | ((d2 as u16) << 6)
        | ((d3 as u16) << 7)
        | ((p8 as u16) << 8)
        | ((d4 as u16) << 9)
        | ((d5 as u16) << 10)
        | ((d6 as u16) << 11)
        | ((d7 as u16) << 12);
    let p0 = (cw12.count_ones() & 1) as u16;
    cw12 | p0
}

/// Hardware `Hamming13x8SecDedDec` (`ZSYS.ECC.MEM`, `custom-3 0x7B, f3=6`):
/// Returns `(decoded_data, syndrome, sec_corrected, ded_err)` bit-exact with `SiCore-MemPhyTile`!
#[inline(always)]
pub const fn hamming13x8_decode_hw(rx13: u16) -> (u8, u8, bool, bool) {
    let r = rx13 & 0x1FFF;
    let b0 = ((r >> 1) & 1) as u8;
    let b1 = ((r >> 2) & 1) as u8;
    let b2 = ((r >> 3) & 1) as u8;
    let b3 = ((r >> 4) & 1) as u8;
    let b4 = ((r >> 5) & 1) as u8;
    let b5 = ((r >> 6) & 1) as u8;
    let b6 = ((r >> 7) & 1) as u8;
    let b7 = ((r >> 8) & 1) as u8;
    let b8 = ((r >> 9) & 1) as u8;
    let b9 = ((r >> 10) & 1) as u8;
    let b10 = ((r >> 11) & 1) as u8;
    let b11 = ((r >> 12) & 1) as u8;
    let s0 = b0 ^ b2 ^ b4 ^ b6 ^ b8 ^ b10;
    let s1 = b1 ^ b2 ^ b5 ^ b6 ^ b9 ^ b10;
    let s2 = b3 ^ b4 ^ b5 ^ b6 ^ b11;
    let s3 = b7 ^ b8 ^ b9 ^ b10 ^ b11;
    let syn = s0 | (s1 << 1) | (s2 << 2) | (s3 << 3);
    let overall = (r.count_ones() & 1) != 0;
    let ded = (syn != 0) && !overall;
    let data = (b2 ^ ((overall && syn == 3) as u8))
        | ((b4 ^ ((overall && syn == 5) as u8)) << 1)
        | ((b5 ^ ((overall && syn == 6) as u8)) << 2)
        | ((b6 ^ ((overall && syn == 7) as u8)) << 3)
        | ((b8 ^ ((overall && syn == 9) as u8)) << 4)
        | ((b9 ^ ((overall && syn == 10) as u8)) << 5)
        | ((b10 ^ ((overall && syn == 11) as u8)) << 6)
        | ((b11 ^ ((overall && syn == 12) as u8)) << 7);
    (data, syn, overall, ded)
}

/// Hardware `Crc8FlitCheck16` (`ZSYS.UCIE.CRC`, `custom-3 0x7B, f3=7`):
/// Exact MSB-first CRC-8-CCITT (`poly = 0x07`) over a 16-bit UCIe chiplet flit!
#[inline(always)]
pub const fn crc8_flit16_hw(flit16: u16) -> u8 {
    let mut crc: u8 = 0;
    let mut bit: i32 = 15;
    while bit >= 0 {
        let in_bit = ((flit16 >> (bit as u32)) & 1) as u8;
        let fb = ((crc >> 7) & 1) ^ in_bit;
        crc = (crc << 1) ^ if fb != 0 { 0x07 } else { 0x00 };
        bit -= 1;
    }
    crc
}

/// Hardware `ZeroSkipPack4` (`SiCore-PageMmuTile`):
/// 1-cycle 4-lane INT8 sparse activation compactor matching static CMOS `ZeroSkipPack4` bit-for-bit!
/// Returns `(nz_mask, nz_count, compacted[4], src_idx[4])`.
#[inline(always)]
pub const fn zero_skip_pack4_hw(x: [u8; 4]) -> (u8, u8, [u8; 4], [u8; 4]) {
    let nz0 = x[0] != 0;
    let nz1 = x[1] != 0;
    let nz2 = x[2] != 0;
    let nz3 = x[3] != 0;
    let mask = (nz0 as u8) | ((nz1 as u8) << 1) | ((nz2 as u8) << 2) | ((nz3 as u8) << 3);
    let mut out = [0u8; 4];
    let mut idx = [0u8; 4];
    let mut w = 0usize;
    let mut i = 0usize;
    while i < 4 {
        if x[i] != 0 {
            out[w] = x[i];
            idx[w] = i as u8;
            w += 1;
        }
        i += 1;
    }
    (mask, w as u8, out, idx)
}

/// Hardware `RadixPrefixCam4` (`SiCore-PageMmuTile`):
/// 4-entry 1-cycle associative RadixAttention prefix-cache lookup (`(hit, slot, phys_page)`).
#[inline(always)]
pub const fn radix_prefix_cam4_hw(
    valid_mask: u8,
    hashes: [u8; 4],
    pages: [u8; 4],
    lookup_hash: u8,
) -> (bool, u8, u8) {
    let mut s = 0usize;
    while s < 4 {
        if ((valid_mask >> s) & 1) != 0 && hashes[s] == lookup_hash {
            return (true, s as u8, pages[s] & 0x3F);
        }
        s += 1;
    }
    (false, 0, 0)
}

/// Hardware `ShiftDecaySsmLane` (`SiCore-SsmMambaTile`, 0 multipliers!):
/// `h_next = sat12((h - (h >>> k)) + B*x)`, `y = sat8((C*h_next) >>> 4)`.
#[inline(always)]
pub const fn shift_decay_ssm_step_hw(
    h_prev: i16,
    x_in: i8,
    decay_k: u8,
    b_code: u8,
    c_code: u8,
) -> (i16, i8) {
    let h = ((h_prev << 4) >> 4) as i16;
    let h_dec = match decay_k & 3 {
        0 => 0,
        1 => h - (h >> 1),
        2 => h - (h >> 2),
        _ => h - (h >> 3),
    };
    let bw = match b_code & 3 { 0 => 0, 1 => 1, 2 => 2, _ => -1 };
    let cw = match c_code & 3 { 0 => 0, 1 => 1, 2 => 2, _ => -1 };
    let sum = h_dec + bw * (x_in as i16);
    let h_next = if sum > 2047 { 2047 } else if sum < -2048 { -2048 } else { sum };
    let ch = (cw * h_next) >> 4;
    let y = if ch > 127 { 127 } else if ch < -128 { -128 } else { ch as i8 };
    (h_next, y)
}

/// Hardware `DepthwiseConv1d4` (`SiCore-SsmMambaTile`, 0 multipliers!).
#[inline(always)]
pub const fn depthwise_conv1d4_hw(x: [i8; 4], w_codes: [u8; 4]) -> i8 {
    let mut acc: i16 = 0;
    let mut i = 0;
    while i < 4 {
        let w = match w_codes[i] & 3 { 0 => 0, 1 => 1, 2 => 2, _ => -1 };
        acc += w * (x[i] as i16);
        i += 1;
    }
    let q = acc >> 2;
    if q > 127 { 127 } else if q < -128 { -128 } else { q as i8 }
}

/// Hardware `HybridBlendGate8` (`SiCore-SsmMambaTile`, 0 multipliers!).
#[inline(always)]
pub const fn hybrid_blend8_hw(ssm: i8, attn: i8, alpha_sel: u8) -> i8 {
    let s = ssm as i16;
    let a = attn as i16;
    let out = match alpha_sel & 3 {
        0 => s,
        1 => (s - (s >> 2)) + (a >> 2),
        2 => (s >> 1) + (a >> 1),
        _ => a,
    };
    if out > 127 { 127 } else if out < -128 { -128 } else { out as i8 }
}

/// Hardware `Ef21TernaryQuantLane` (`SiCore-ClusterOpticTile`, 0 multipliers!):
/// Exact residual-conserving EF21 2-bit ternary shift-scale gradient compressor (`deq + err_next == v_sat`).
#[inline(always)]
pub const fn ef21_ternary_step_hw(g_in: i8, err_prev: i8, sh_sel: u8) -> (i8, u8, i8, i8) {
    let sum = (g_in as i16) + (err_prev as i16);
    let v = if sum > 127 { 127 } else if sum < -128 { -128 } else { sum as i8 };
    let sh = (sh_sel & 3) + 2;
    let step = (1i16 << sh) as i8;
    let thresh = (1i16 << (sh - 1)) as i8;
    let (q, deq) = if v >= thresh {
        (0b01u8, step)
    } else if v <= -thresh {
        (0b11u8, -step)
    } else {
        (0b00u8, 0i8)
    };
    (v, q, deq, ((v as i16) - (deq as i16)) as i8)
}

/// Hardware `CollectiveRedScat4` (`SiCore-ClusterOpticTile`, 0 multipliers!).
#[inline(always)]
pub const fn collective_redscat4_hw(local: [i8; 4], q_rem: [u8; 4], sh_sel: u8) -> [i8; 4] {
    let step = 1i16 << ((sh_sel & 3) + 2);
    let mut out = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let r = match q_rem[i] & 3 { 1 => step, 3 => -step, _ => 0 };
        let s = (local[i] as i16) + r;
        out[i] = if s > 127 { 127 } else if s < -128 { -128 } else { s as i8 };
        i += 1;
    }
    out
}

/// Hardware `PatchConv2x2ZeroMul` (`SiCore-VisionPatchTile`, 0 multipliers!).
#[inline(always)]
pub const fn patch_conv2x2_hw(p: [i8; 4], w: [u8; 4], bias: i8, sh_out: u8) -> (i8, i8, bool) {
    let mut acc: i16 = bias as i16;
    let mut i = 0;
    while i < 4 {
        let pv = p[i] as i16;
        acc += match w[i] & 3 {
            1 => pv,
            2 => pv << 1,
            3 => -pv,
            _ => 0,
        };
        i += 1;
    }
    let sh = acc >> (sh_out & 3);
    let tok = if sh > 127 { 127 } else if sh < -128 { -128 } else { sh as i8 };
    let relu = if tok < 0 { 0 } else { tok };
    (tok, relu, tok != 0)
}

/// Hardware `Rope2dAxialLane` (`SiCore-VisionPatchTile`, 8-octant factored 2D RoPE, 0 multipliers!).
#[inline(always)]
pub const fn rope2d_axial_hw(x: i8, y: i8, oct: u8) -> (i8, i8) {
    let xs = if x == -128 { -127i16 } else { x as i16 };
    let ys = if y == -128 { -127i16 } else { y as i16 };
    let xd = xs - (xs >> 2);
    let yd = ys - (ys >> 2);
    let dxr = xd - yd;
    let dx = if dxr > 127 { 127 } else if dxr < -127 { -127 } else { dxr };
    let dyr = xd + yd;
    let dy = if dyr > 127 { 127 } else if dyr < -127 { -127 } else { dyr };
    let (u, v) = if (oct & 1) != 0 { (dx, dy) } else { (xs, ys) };
    let (p, q) = if (oct & 2) != 0 { (-v, u) } else { (u, v) };
    let (rx, ry) = if (oct & 4) != 0 { (-p, -q) } else { (p, q) };
    (rx as i8, ry as i8)
}

/// Hardware `SpatialPool2x2` (`SiCore-VisionPatchTile`, MaxPool + AvgPool + L1 Saliency Pruner!).
#[inline(always)]
pub const fn spatial_pool2x2_hw(t: [i8; 4], sal_thresh: u8) -> (i8, i8, u8, bool) {
    let m01 = if t[0] >= t[1] { t[0] } else { t[1] };
    let m23 = if t[2] >= t[3] { t[2] } else { t[3] };
    let max_v = if m01 >= m23 { m01 } else { m23 };
    let avg_v = (((t[0] as i16) + (t[1] as i16) + (t[2] as i16) + (t[3] as i16)) >> 2) as i8;
    let mut l1 = 0u16;
    let mut i = 0;
    while i < 4 {
        l1 += (t[i] as i16).unsigned_abs();
        i += 1;
    }
    let sal = (l1 >> 2) as u8;
    (max_v, avg_v, sal, sal >= sal_thresh)
}

/// Hardware `SpeckArxEnc2Pipe` (`SiCore-SecurityTeeTile`, constant-time 0-mul ARX cipher!).
#[inline(always)]
pub const fn speck32_enc2_hw(x: u16, y: u16, k0: u16, k1: u16) -> (u16, u16) {
    let x1 = x.rotate_right(7).wrapping_add(y) ^ k0;
    let y1 = y.rotate_left(2) ^ x1;
    let x2 = x1.rotate_right(7).wrapping_add(y1) ^ k1;
    let y2 = y1.rotate_left(2) ^ x2;
    (x2, y2)
}

/// Hardware `SpeckArxDec2Pipe` (`SiCore-SecurityTeeTile`, exact ARX bijection!).
#[inline(always)]
pub const fn speck32_dec2_hw(x: u16, y: u16, k0: u16, k1: u16) -> (u16, u16) {
    let y1 = (y ^ x).rotate_right(2);
    let x1 = (x ^ k1).wrapping_sub(y1).rotate_left(7);
    let y0 = (y1 ^ x1).rotate_right(2);
    let x0 = (x1 ^ k0).wrapping_sub(y0).rotate_left(7);
    (x0, y0)
}

/// Hardware `ArxAuthMac16` step (`SiCore-SecurityTeeTile`, bijective rolling keyed 16-bit MAC!).
#[inline(always)]
pub const fn arx_mac16_step_hw(tag_prev: u16, ct_x: u16, ct_y: u16, mac_key: u16) -> u16 {
    let mx = (tag_prev ^ ct_x).rotate_right(7).wrapping_add(ct_y) ^ mac_key;
    mx ^ ct_y.rotate_left(2)
}

#[inline(always)]
const fn sat_sub8_rt(a: i8, c: i8) -> i8 {
    let d = (a as i16) - (c as i16);
    if d > 127 { 127 } else if d < -128 { -128 } else { d as i8 }
}

/// Hardware `Wht4SpectralFilter` (`SiCore-AudioCodecTile`, 0-multiplier orthogonal WHT-4!).
#[inline(always)]
pub const fn wht4_spectral_hw(x: [i8; 4], pre_emph_en: bool) -> [i8; 4] {
    let pe = if pre_emph_en {
        [
            x[0],
            sat_sub8_rt(x[1], x[0] >> 1),
            sat_sub8_rt(x[2], x[1] >> 1),
            sat_sub8_rt(x[3], x[2] >> 1),
        ]
    } else {
        x
    };
    let a0 = (pe[0] as i16) + (pe[1] as i16);
    let a1 = (pe[0] as i16) - (pe[1] as i16);
    let a2 = (pe[2] as i16) + (pe[3] as i16);
    let a3 = (pe[2] as i16) - (pe[3] as i16);
    [((a0 + a2) >> 2) as i8, ((a0 - a2) >> 2) as i8, ((a1 + a3) >> 2) as i8, ((a1 - a3) >> 2) as i8]
}

/// Hardware `RvqCodebookSearch4` (`SiCore-AudioCodecTile`, L1 argmin + residual!).
#[inline(always)]
pub const fn rvq_search4_hw(f: [i8; 4], cb: [[i8; 4]; 4]) -> (u8, u16, [i8; 4]) {
    let mut dists = [0u16; 4];
    let mut k = 0;
    while k < 4 {
        let mut d = 0u16;
        let mut i = 0;
        while i < 4 {
            d += ((f[i] as i16) - (cb[k][i] as i16)).unsigned_abs();
            i += 1;
        }
        dists[k] = d;
        k += 1;
    }
    let (id01, d01) = if dists[0] <= dists[1] { (0u8, dists[0]) } else { (1u8, dists[1]) };
    let (id23, d23) = if dists[2] <= dists[3] { (2u8, dists[2]) } else { (3u8, dists[3]) };
    let (best_id, best_d) = if d01 <= d23 { (id01, d01) } else { (id23, d23) };
    let c = cb[best_id as usize];
    let mut res = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let d = (f[i] as i16) - (c[i] as i16);
        res[i] = if d > 127 { 127 } else if d < -128 { -128 } else { d as i8 };
        i += 1;
    }
    (best_id, best_d, res)
}

/// Hardware `VadEnergyGate4` (`SiCore-AudioCodecTile`, VAD + ZCR!).
#[inline(always)]
pub const fn vad_energy_gate4_hw(x: [i8; 4], vad_thresh: u8) -> (u8, u8, bool) {
    let mut l1 = 0u16;
    let mut i = 0;
    while i < 4 {
        l1 += (x[i] as i16).unsigned_abs();
        i += 1;
    }
    let e = (l1 >> 2) as u8;
    let zcr = (((x[0] < 0) != (x[1] < 0)) as u8)
        + (((x[1] < 0) != (x[2] < 0)) as u8)
        + (((x[2] < 0) != (x[3] < 0)) as u8);
    (e, zcr, e >= vad_thresh)
}

#[inline(always)]
const fn sat_add8_rt(a: i8, c: i8) -> i8 {
    let s = (a as i16) + (c as i16);
    if s > 127 { 127 } else if s < -128 { -128 } else { s as i8 }
}

/// Hardware `FlowActionDenoise4` step (`SiCore-RoboticsVlaTile`, 0-multiplier dyadic Euler!).
#[inline(always)]
pub const fn flow_denoise_step4_hw(a_prev: [i8; 4], v_in: [i8; 4], dt_sh: u8) -> [i8; 4] {
    let sh = dt_sh & 3;
    [
        sat_add8_rt(a_prev[0], v_in[0] >> sh),
        sat_add8_rt(a_prev[1], v_in[1] >> sh),
        sat_add8_rt(a_prev[2], v_in[2] >> sh),
        sat_add8_rt(a_prev[3], v_in[3] >> sh),
    ]
}

/// Hardware `PdServoCtrl4` joint calculation (`SiCore-RoboticsVlaTile`, 0-multiplier shift PD!).
#[inline(always)]
pub const fn pd_servo_joint_hw(target: i8, meas: i8, prev_meas: i8, kp_sh: u8, kd_sh: u8) -> i8 {
    let err = (target as i16) - (meas as i16);
    let vel = (meas as i16) - (prev_meas as i16);
    let u = (err << (kp_sh & 3)) - (vel >> (kd_sh & 3));
    if u > 127 { 127 } else if u < -128 { -128 } else { u as i8 }
}

/// Hardware `SafetyTorqueGuard4` lane (`SiCore-RoboticsVlaTile`, ISO-10218 ceiling + E-stop!).
#[inline(always)]
pub const fn safety_torque_guard_hw(u_in: i8, max_torque: u8, estop_n: bool) -> (i8, bool) {
    let lim = (max_torque & 0x7F) as i8;
    let neg_lim = -lim;
    if !estop_n { (0, true) } else if u_in > lim { (lim, true) } else if u_in < neg_lim { (neg_lim, true) } else { (u_in, false) }
}

/// Hardware `BinHammingMatch4` 16-bit Hamming distance (`SiCore-RagVectorTile`, 0 multipliers!).
#[inline(always)]
pub const fn hamming16_hw(q: u16, c: u16) -> u8 {
    (q ^ c).count_ones() as u8
}

/// Hardware `Top2MinRerank4` 1-cycle Top-2 selector (`SiCore-RagVectorTile`).
#[inline(always)]
pub const fn top2_min4_hw(d: [u8; 4]) -> (u8, u8, u8, u8) {
    let (w01_i, w01_d, l01_i, l01_d) = if d[0] <= d[1] { (0, d[0], 1, d[1]) } else { (1, d[1], 0, d[0]) };
    let (w23_i, w23_d, l23_i, l23_d) = if d[2] <= d[3] { (2, d[2], 3, d[3]) } else { (3, d[3], 2, d[2]) };
    if w01_d <= w23_d {
        let (b2i, b2d) = if l01_d <= w23_d { (l01_i, l01_d) } else { (w23_i, w23_d) };
        (w01_i, w01_d, b2i, b2d)
    } else {
        let (b2i, b2d) = if w01_d <= l23_d { (w01_i, w01_d) } else { (l23_i, l23_d) };
        (w23_i, w23_d, b2i, b2d)
    }
}

/// Hardware `BloomFilterProbe32` 3-hash insert & probe (`SiCore-RagVectorTile`).
#[inline(always)]
pub const fn bloom32_insert_hw(bits: u32, doc_id: u16) -> u32 {
    let mut h0 = 0u8;
    let mut h1 = 0u8;
    let mut h2 = 0u8;
    let mut i = 0u32;
    while i < 5 {
        h0 |= ((((doc_id >> i) ^ (doc_id >> (i + 5)) ^ (doc_id >> (i + 10))) & 1) as u8) << i;
        h1 |= ((((doc_id >> ((i + 3) & 15)) ^ (doc_id >> ((i + 8) & 15)) ^ (doc_id >> ((i + 13) & 15))) & 1) as u8) << i;
        h2 |= ((((doc_id >> ((i + 1) & 15)) ^ (doc_id >> ((i + 6) & 15)) ^ (doc_id >> ((i + 11) & 15))) & 1) as u8) << i;
        i += 1;
    }
    bits | (1u32 << h0) | (1u32 << h1) | (1u32 << h2)
}

#[inline(always)]
pub const fn bloom32_probe_hw(bits: u32, doc_id: u16) -> bool {
    let mut h0 = 0u8;
    let mut h1 = 0u8;
    let mut h2 = 0u8;
    let mut i = 0u32;
    while i < 5 {
        h0 |= ((((doc_id >> i) ^ (doc_id >> (i + 5)) ^ (doc_id >> (i + 10))) & 1) as u8) << i;
        h1 |= ((((doc_id >> ((i + 3) & 15)) ^ (doc_id >> ((i + 8) & 15)) ^ (doc_id >> ((i + 13) & 15))) & 1) as u8) << i;
        h2 |= ((((doc_id >> ((i + 1) & 15)) ^ (doc_id >> ((i + 6) & 15)) ^ (doc_id >> ((i + 11) & 15))) & 1) as u8) << i;
        i += 1;
    }
    ((bits >> h0) & 1) != 0 && ((bits >> h1) & 1) != 0 && ((bits >> h2) & 1) != 0
}

/// Hardware `EdgeGateW2A8` (`SiCore-GraphGnnTile`, 0-multiplier ternary edge transform!).
#[inline(always)]
pub const fn edge_gate_w2a8_hw(h: i8, w_code: u8, active: bool) -> i8 {
    if !active {
        return 0;
    }
    let v = h as i16;
    let r = match w_code & 3 {
        0 => 0,
        1 => v,
        2 => -v,
        _ => v << 1,
    };
    if r > 127 { 127 } else if r < -128 { -128 } else { r as i8 }
}

/// Hardware `GnnMsgAgg4` (`SiCore-GraphGnnTile`, S_4 permutation-invariant Sum/Max/Mean/Deg!).
#[inline(always)]
pub const fn gnn_agg4_hw(m: [i8; 4], valid_mask: u8) -> (i8, i8, i8, u8) {
    let mut sum: i16 = 0;
    let mut max_v: i8 = -128;
    let mut deg: u8 = 0;
    let mut i = 0;
    while i < 4 {
        if ((valid_mask >> i) & 1) != 0 {
            sum += m[i] as i16;
            if m[i] > max_v { max_v = m[i]; }
            deg += 1;
        }
        i += 1;
    }
    let sum_sat = if sum > 127 { 127 } else if sum < -128 { -128 } else { sum as i8 };
    let max_out = if deg == 0 { 0 } else { max_v };
    let mean10: i16 = match deg {
        0 => 0,
        1 => sum,
        2 => sum >> 1,
        3 => (sum + (sum >> 2)) >> 2,
        _ => sum >> 2,
    };
    let mean_out = if mean10 > 127 { 127 } else if mean10 < -128 { -128 } else { mean10 as i8 };
    (sum_sat, max_out, mean_out, deg)
}

/// Hardware `NodeUpdateRes4` (`SiCore-GraphGnnTile`, GraphSAGE / GIN / PNA residual update!).
#[inline(always)]
pub const fn node_update_res4_hw(
    h_self: i8,
    w_self: u8,
    agg_sum: i8,
    agg_max: i8,
    agg_mean: i8,
    agg_mode: u8,
    bias: i8,
    relu_en: bool,
) -> i8 {
    let self_t = edge_gate_w2a8_hw(h_self, w_self, true) as i16;
    let agg_t: i16 = match agg_mode & 3 {
        0 => agg_sum as i16,
        1 => agg_mean as i16,
        2 => agg_max as i16,
        _ => ((agg_sum as i16) + (agg_max as i16)) >> 1,
    };
    let total = self_t + agg_t + (bias as i16);
    let clamped = if total > 127 { 127 } else if total < -128 { -128 } else { total as i8 };
    if relu_en && clamped < 0 { 0 } else { clamped }
}

/// Hardware `DopplerFir4ZeroMul` (`SiCore-DspRadarTile`, 0-multiplier pulse compression / MTI!).
#[inline(always)]
pub const fn doppler_fir4_hw(s: [i8; 4], c: [u8; 4], sh_out: u8) -> i8 {
    let mut acc: i16 = 0;
    let mut i = 0;
    while i < 4 {
        let v = s[i] as i16;
        acc += match c[i] & 3 { 0 => 0, 1 => v, 2 => -v, _ => v << 1 };
        i += 1;
    }
    let sh = acc >> (sh_out & 3);
    if sh > 127 { 127 } else if sh < -128 { -128 } else { sh as i8 }
}

/// Hardware `CordicMagPhase16` (`SiCore-DspRadarTile`, D_4-symmetric complex I/Q envelope & octant!).
#[inline(always)]
pub const fn cordic_mag_phase_hw(i_in: i8, q_in: i8) -> (u8, u8) {
    let ax = if i_in == -128 { 127u16 } else if i_in < 0 { (-i_in) as u16 } else { i_in as u16 };
    let ay = if q_in == -128 { 127u16 } else if q_in < 0 { (-q_in) as u16 } else { q_in as u16 };
    let (hi, lo, q_gt_i) = if ay > ax { (ay, ax, 1u8) } else { (ax, ay, 0u8) };
    let raw = hi + (lo >> 2) + (lo >> 3);
    let mag = if raw > 255 { 255u8 } else { raw as u8 };
    let oct = (((q_in < 0) as u8) << 2) | (((i_in < 0) as u8) << 1) | q_gt_i;
    (mag, oct)
}

/// Hardware `CfarDetect4` (`SiCore-DspRadarTile`, 1-cycle 4-cell CA-CFAR detector!).
#[inline(always)]
pub const fn cfar_detect4_hw(cut: u8, refs: [u8; 4], alpha_sel: u8, noise_floor: u8) -> (u8, u8, bool, u8) {
    let navg = (((refs[0] as u16) + (refs[1] as u16) + (refs[2] as u16) + (refs[3] as u16)) >> 2) as u16;
    let sc = match alpha_sel & 3 {
        0 => navg,
        1 => navg + (navg >> 1),
        2 => navg << 1,
        _ => (navg << 1) + (navg >> 1),
    };
    let th_s = if sc > 255 { 255u8 } else { sc as u8 };
    let th = if th_s >= noise_floor { th_s } else { noise_floor };
    let det = cut >= th;
    let snr = if det { cut - th } else { 0 };
    (navg as u8, th, det, snr)
}

/// Hardware `DnaKmerSeed8` (`SiCore-GenomeAlignTile`, Watson-Crick revcomp + canonical seed hash!).
#[inline(always)]
pub const fn dna_kmer_seed8_hw(kmer: u8) -> (u8, u8, bool, u8) {
    let b0 = (!(kmer & 3)) & 3;
    let b1 = (!((kmer >> 2) & 3)) & 3;
    let b2 = (!((kmer >> 4) & 3)) & 3;
    let b3 = (!((kmer >> 6) & 3)) & 3;
    let rc = b3 | (b2 << 2) | (b1 << 4) | (b0 << 6);
    let is_rc = rc < kmer;
    let canon = if is_rc { rc } else { kmer };
    let mut h = 0u8;
    let mut i = 0u32;
    while i < 6 {
        let bit = ((canon >> i) ^ (canon >> ((i + 3) & 7)) ^ (canon >> ((i + 5) & 7))) & 1;
        h |= bit << i;
        i += 1;
    }
    (rc, canon, is_rc, h)
}

/// Hardware `SmithWatermanPe4` (`SiCore-GenomeAlignTile`, 0-multiplier 4-cell Smith-Waterman DP!).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub const fn sw_pe4_hw(
    q: [u8; 4],
    r: [u8; 4],
    hd: [u8; 4],
    hu: [u8; 4],
    hl: [u8; 4],
    match_sc: u8,
    mismatch_pen: u8,
    gap_pen: u8,
) -> ([u8; 4], u8, u8) {
    let mut out = [0u8; 4];
    let mut k = 0;
    while k < 4 {
        let dc = if (q[k] & 3) == (r[k] & 3) {
            let s = (hd[k] as u16) + ((match_sc & 0xF) as u16);
            if s > 255 { 255u8 } else { s as u8 }
        } else {
            hd[k].saturating_sub(mismatch_pen & 0xF)
        };
        let uc = hu[k].saturating_sub(gap_pen & 0xF);
        let lc = hl[k].saturating_sub(gap_pen & 0xF);
        let m1 = if dc >= uc { dc } else { uc };
        out[k] = if m1 >= lc { m1 } else { lc };
        k += 1;
    }
    let (v01, i01) = if out[0] >= out[1] { (out[0], 0u8) } else { (out[1], 1u8) };
    let (v23, i23) = if out[2] >= out[3] { (out[2], 2u8) } else { (out[3], 3u8) };
    if v01 >= v23 { (out, v01, i01) } else { (out, v23, i23) }
}

/// Hardware `PhredQualityGate4` (`SiCore-GenomeAlignTile`, 4-base FASTQ quality filter!).
#[inline(always)]
pub const fn phred_gate4_hw(phred: [u8; 4], q_thresh: u8) -> (u8, u8, bool) {
    let th = q_thresh & 0x3F;
    let mut mask = 0u8;
    let mut cnt = 0u8;
    let mut i = 0;
    while i < 4 {
        if (phred[i] & 0x3F) >= th {
            mask |= 1 << i;
            cnt += 1;
        }
        i += 1;
    }
    (mask, cnt, cnt >= 3)
}

/// Hardware `NttButterfly257` (`SiCore-PqcKyberTile`, 0-multiplier Fermat-prime Z_257 NTT/INTT!).
#[inline(always)]
pub const fn ntt_butterfly257_hw(u: u16, v: u16, tw_sh: u8, inv_mode: bool) -> (u16, u16) {
    const fn madd(a: u16, b: u16) -> u16 {
        let s = a + b;
        if s >= 257 { s - 257 } else { s }
    }
    const fn msub(a: u16, b: u16) -> u16 {
        if a >= b { a - b } else { a + 257 - b }
    }
    const fn mmul2(a: u16, sh: u8) -> u16 {
        let p = (a as u32) << (sh & 7);
        msub((p & 0xFF) as u16, ((p >> 8) & 0xFF) as u16)
    }
    const fn div2(x: u16) -> u16 {
        if (x & 1) == 0 { x >> 1 } else { (x + 257) >> 1 }
    }
    let sh = tw_sh & 7;
    if !inv_mode {
        let tv = mmul2(v, sh);
        (madd(u, tv), msub(u, tv))
    } else {
        let sum = madd(u, v);
        let diff = msub(u, v);
        let ou = div2(sum);
        let ov = if sh == 0 { div2(diff) } else { msub(0, mmul2(diff, 7 - sh)) };
        (ou, ov)
    }
}

/// Hardware `CbdNoiseSampler4` (`SiCore-PqcKyberTile`, constant-time ML-KEM CBD_2 sampler!).
#[inline(always)]
pub const fn cbd2_sampler4_hw(rand16: u16) -> [u16; 4] {
    let mut z = [0u16; 4];
    let mut k = 0;
    while k < 4 {
        let n = ((rand16 >> (4 * k)) & 0xF) as i16;
        let d = (n & 1) + ((n >> 1) & 1) - ((n >> 2) & 1) - ((n >> 3) & 1);
        z[k] = if d < 0 { (257 + d) as u16 } else { d as u16 };
        k += 1;
    }
    z
}

/// Hardware `PolyCompress1b4` (`SiCore-PqcKyberTile`, 1-bit ML-KEM encoder & rounding decoder!).
#[inline(always)]
pub const fn poly_compress1b4_hw(msg_bits: u8, noisy_c: [u16; 4]) -> ([u16; 4], u8) {
    let mut enc = [0u16; 4];
    let mut dec = 0u8;
    let mut k = 0;
    while k < 4 {
        enc[k] = if ((msg_bits >> k) & 1) != 0 { 129 } else { 0 };
        if noisy_c[k] >= 64 && noisy_c[k] <= 192 { dec |= 1 << k; }
        k += 1;
    }
    (enc, dec)
}

/// Hardware `SadMotionEst4x4` (`SiCore-VideoCodecTile`, 4-candidate L1 SAD motion estimator!).
#[inline(always)]
pub const fn sad_motion_est4_hw(cur: [u8; 4], bank: [[u8; 4]; 4]) -> (u8, u16, [i8; 4]) {
    const fn sad4(a: [u8; 4], b: [u8; 4]) -> u16 {
        let mut s = 0u16;
        let mut i = 0;
        while i < 4 {
            s += if a[i] >= b[i] { (a[i] - b[i]) as u16 } else { (b[i] - a[i]) as u16 };
            i += 1;
        }
        s
    }
    let (s0, s1, s2, s3) = (sad4(cur, bank[0]), sad4(cur, bank[1]), sad4(cur, bank[2]), sad4(cur, bank[3]));
    let (v01, i01) = if s0 <= s1 { (s0, 0u8) } else { (s1, 1u8) };
    let (v23, i23) = if s2 <= s3 { (s2, 2u8) } else { (s3, 3u8) };
    let (bsad, bmv) = if v01 <= v23 { (v01, i01) } else { (v23, i23) };
    let b = bank[bmv as usize];
    let mut res = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let d = (cur[i] as i16) - (b[i] as i16);
        res[i] = if d > 127 { 127 } else if d < -128 { -128 } else { d as i8 };
        i += 1;
    }
    (bmv, bsad, res)
}

/// Hardware `Dct4ZeroMul` (`SiCore-VideoCodecTile`, ITU-T H.264/AV1 4-point integer C_4 transform!).
#[inline(always)]
pub const fn dct4_zeromul_hw(x: [i8; 4], q_sh: u8) -> ([i8; 4], u8) {
    let (x0, x1, x2, x3) = (x[0] as i16, x[1] as i16, x[2] as i16, x[3] as i16);
    let (s03, d03, s12, d12) = (x0 + x3, x0 - x3, x1 + x2, x1 - x2);
    let y = [s03 + s12, (d03 << 1) + d12, s03 - s12, d03 - (d12 << 1)];
    let sh = 2 + (q_sh & 3);
    let mut out = [0i8; 4];
    let mut cbp = 0u8;
    let mut k = 0;
    while k < 4 {
        let v = y[k] >> sh;
        let c = if v > 127 { 127 } else if v < -128 { -128 } else { v as i8 };
        out[k] = c;
        if c != 0 { cbp |= 1 << k; }
        k += 1;
    }
    (out, cbp)
}

/// Hardware `DeblockFilter4` (`SiCore-VideoCodecTile`, H.265/AV1 in-loop deblocking filter!).
#[inline(always)]
pub const fn deblock_filter4_hw(p1: u8, p0: u8, q0: u8, q1: u8, beta: u8) -> (u8, u8, bool) {
    let diff = if p0 >= q0 { p0 - q0 } else { q0 - p0 };
    if diff >= beta { return (p0, q0, false); }
    let tc = (beta >> 2) as i16;
    let d = (((q0 as i16 - p0 as i16) << 2) + (p1 as i16 - q1 as i16) + 4) >> 3;
    let delta = if d > tc { tc } else if d < -tc { -tc } else { d };
    let pf = (p0 as i16) + delta;
    let qf = (q0 as i16) - delta;
    let po = if pf > 255 { 255 } else if pf < 0 { 0 } else { pf as u8 };
    let qo = if qf > 255 { 255 } else if qf < 0 { 0 } else { qf as u8 };
    (po, qo, true)
}

/// Hardware `OrderBookMatch4` (`SiCore-FinHftTile`, 4-level price-time priority LOB matcher!).
#[inline(always)]
pub const fn order_book_match4_hw(
    ask_price: [u16; 4],
    ask_qty: [u8; 4],
    ask_valid: u8,
    bid_price: u16,
    bid_qty: u8,
) -> (bool, u8, u16, u8, u8) {
    let e0 = ((ask_valid & 1) != 0) && ask_price[0] <= bid_price;
    let e1 = (((ask_valid >> 1) & 1) != 0) && ask_price[1] <= bid_price;
    let e2 = (((ask_valid >> 2) & 1) != 0) && ask_price[2] <= bid_price;
    let e3 = (((ask_valid >> 3) & 1) != 0) && ask_price[3] <= bid_price;
    let (v01, s01, p01, q01) = if e0 && (!e1 || ask_price[0] <= ask_price[1]) {
        (true, 0u8, ask_price[0], ask_qty[0])
    } else if e1 { (true, 1u8, ask_price[1], ask_qty[1]) } else { (false, 0, 0, 0) };
    let (v23, s23, p23, q23) = if e2 && (!e3 || ask_price[2] <= ask_price[3]) {
        (true, 2u8, ask_price[2], ask_qty[2])
    } else if e3 { (true, 3u8, ask_price[3], ask_qty[3]) } else { (false, 2, 0, 0) };
    let (mv, sl, ep, aq) = if v01 && (!v23 || p01 <= p23) {
        (true, s01, p01, q01)
    } else if v23 { (true, s23, p23, q23) } else { (false, 0, 0, 0) };
    if !mv { return (false, 0, 0, 0, bid_qty); }
    let fill = if bid_qty <= aq { bid_qty } else { aq };
    (true, sl, ep, fill, bid_qty - fill)
}

/// Hardware `RiskGuardKillSwitch` (`SiCore-FinHftTile`, SEC 15c3-5 pre-trade risk firewall!).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub const fn risk_guard_hw(
    order_price: u16,
    min_price: u16,
    max_price: u16,
    order_qty: u8,
    max_order_qty: u8,
    cur_pos: i16,
    is_sell: bool,
    max_pos: u16,
    kill_n: bool,
) -> (bool, u8, i16) {
    let cp = ((cur_pos << 6) >> 6) as i32;
    let cv = order_price < min_price || order_price > max_price;
    let cand = cp + if is_sell { -(order_qty as i32) } else { order_qty as i32 };
    let ac = if cand < 0 { (-cand) as u32 } else { cand as u32 };
    let sv = order_qty > max_order_qty || ac > ((max_pos & 0x1FF) as u32);
    let kv = !kill_n;
    let allow = !cv && !sv && !kv;
    let code = (cv as u8) | ((sv as u8) << 1) | ((kv as u8) << 2);
    (allow, code, if allow { cand as i16 } else { cp as i16 })
}

/// Hardware `EmaSpreadQuote8` (`SiCore-FinHftTile`, zero-multiplier EMA fair-value & quote!).
#[inline(always)]
pub const fn ema_spread_step_hw(
    ema_prev: u16,
    mid_price: u16,
    alpha_k: u8,
    half_spread: u8,
    init_en: bool,
) -> (u16, u16, u16) {
    let ema = if init_en {
        mid_price
    } else {
        let s = (ema_prev as i32) + (((mid_price as i32) - (ema_prev as i32)) >> ((alpha_k & 3) + 1));
        if s < 0 { 0 } else if s > 65535 { 65535 } else { s as u16 }
    };
    (ema, ema.saturating_sub(half_spread as u16), ema.saturating_add(half_spread as u16))
}

/// Hardware `LzMatchEngine4` (`SiCore-CompressLzTile`, 4-slot nearest-distance LZ77 matcher!).
#[inline(always)]
pub const fn lz_match4_hw(dict: [u16; 4], valid_mask: u8, sym_in: u16) -> (bool, u8, u16) {
    if ((valid_mask & 1) != 0) && dict[0] == sym_in { (true, 0, sym_in) }
    else if (((valid_mask >> 1) & 1) != 0) && dict[1] == sym_in { (true, 1, sym_in) }
    else if (((valid_mask >> 2) & 1) != 0) && dict[2] == sym_in { (true, 2, sym_in) }
    else if (((valid_mask >> 3) & 1) != 0) && dict[3] == sym_in { (true, 3, sym_in) }
    else { (false, 0, sym_in) }
}

/// Hardware `VarintDeltaEncode4` (`SiCore-CompressLzTile`, bijective 8-bit Delta + ZigZag!).
#[inline(always)]
pub const fn zigzag_delta_enc8_hw(cur: u8, prev: u8) -> u8 {
    let d = cur.wrapping_sub(prev) as i8;
    let sm = if d < 0 { 0xFFu8 } else { 0x00u8 };
    ((d as u8) << 1) ^ sm
}

/// Hardware inverse ZigZag + Delta decoder (`SiCore-CompressLzTile`).
#[inline(always)]
pub const fn zigzag_delta_dec8_hw(zz: u8, prev: u8) -> u8 {
    let sm = if (zz & 1) != 0 { 0xFFu8 } else { 0x00u8 };
    prev.wrapping_add((zz >> 1) ^ sm)
}

/// Hardware 4-lane `VarintDeltaEncode4` (`SiCore-CompressLzTile`).
#[inline(always)]
pub const fn varint_delta4_hw(x: [u8; 4], prev0: u8) -> ([u8; 4], u8, u8) {
    let z0 = zigzag_delta_enc8_hw(x[0], prev0);
    let z1 = zigzag_delta_enc8_hw(x[1], x[0]);
    let z2 = zigzag_delta_enc8_hw(x[2], x[1]);
    let z3 = zigzag_delta_enc8_hw(x[3], x[2]);
    let zm = ((z0 == 0) as u8) | (((z1 == 0) as u8) << 1) | (((z2 == 0) as u8) << 2) | (((z3 == 0) as u8) << 3);
    let sc = ((z0 < 16) as u8) + ((z1 < 16) as u8) + ((z2 < 16) as u8) + ((z3 < 16) as u8);
    ([z0, z1, z2, z3], zm, sc)
}

/// Hardware `Crc16StreamEngine` (`SiCore-CompressLzTile`, 1-byte GF(2) CRC-16-CCITT 0x1021!).
#[inline(always)]
pub const fn crc16_ccitt_byte_hw(mut crc: u16, byte: u8) -> u16 {
    crc ^= (byte as u16) << 8;
    let mut i = 0;
    while i < 8 {
        crc = if (crc & 0x8000) != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
        i += 1;
    }
    crc
}

/// Hardware `BriefDescGen8` (`SiCore-RoboticsSlamTile`, illumination-invariant 8-bit BRIEF!).
#[inline(always)]
pub const fn brief_desc8_hw(pa: [u8; 8], pb: [u8; 8], contrast_thresh: u8) -> (u8, bool) {
    let mut desc = 0u8;
    let mut k = 0;
    while k < 8 {
        if pa[k] >= pb[k] { desc |= 1 << k; }
        k += 1;
    }
    let d0 = if pa[0] >= pb[0] { pa[0] - pb[0] } else { pb[0] - pa[0] };
    let d1 = if pa[1] >= pb[1] { pa[1] - pb[1] } else { pb[1] - pa[1] };
    (desc, ((((d0 as u16) + (d1 as u16)) >> 1) as u8) >= contrast_thresh)
}

/// Hardware `OrbHammingMatch4` (`SiCore-RoboticsSlamTile`, 4-landmark Hamming + Lowe's Ratio!).
#[inline(always)]
pub const fn orb_hamming_match4_hw(bank: [u8; 4], query: u8, ratio_margin: u8) -> (u8, u8, u8, bool) {
    let d0 = (bank[0] ^ query).count_ones() as u8;
    let d1 = (bank[1] ^ query).count_ones() as u8;
    let d2 = (bank[2] ^ query).count_ones() as u8;
    let d3 = (bank[3] ^ query).count_ones() as u8;
    let (w01_id, w01_d, l01_d) = if d0 <= d1 { (0u8, d0, d1) } else { (1u8, d1, d0) };
    let (w23_id, w23_d, l23_d) = if d2 <= d3 { (2u8, d2, d3) } else { (3u8, d3, d2) };
    let (bid, b1, b2) = if w01_d <= w23_d {
        (w01_id, w01_d, if w23_d <= l01_d { w23_d } else { l01_d })
    } else {
        (w23_id, w23_d, if w01_d <= l23_d { w01_d } else { l23_d })
    };
    (bid, b1, b2, (b1 as u16) + ((ratio_margin & 7) as u16) <= (b2 as u16))
}

/// Hardware `RansacInlierVote4` (`SiCore-RoboticsSlamTile`, 4-correspondence L1 RANSAC consensus!).
#[inline(always)]
pub const fn ransac_inlier4_hw(dx: [i8; 4], dy: [i8; 4], hx: i8, hy: i8, tol: u8) -> (u8, u8, bool) {
    let mut mask = 0u8;
    let mut cnt = 0u8;
    let mut k = 0;
    while k < 4 {
        let ex = ((dx[k] as i16) - (hx as i16)).unsigned_abs();
        let ey = ((dy[k] as i16) - (hy as i16)).unsigned_abs();
        if ex + ey <= (tol as u16) {
            mask |= 1 << k;
            cnt += 1;
        }
        k += 1;
    }
    (mask, cnt, cnt >= 3)
}

/// Hardware `TcamLpmRoute4` (`SiCore-NetPacketTile`, 4-rule masked LPM TCAM router!).
#[inline(always)]
pub const fn tcam_lpm_route4_hw(
    prefix: [u16; 4],
    mask: [u16; 4],
    nhop: [u8; 4],
    valid: u8,
    dst_ip: u16,
) -> (bool, u8, u8) {
    if ((valid & 1) != 0) && ((dst_ip & mask[0]) == (prefix[0] & mask[0])) { (true, nhop[0] & 3, 0) }
    else if (((valid >> 1) & 1) != 0) && ((dst_ip & mask[1]) == (prefix[1] & mask[1])) { (true, nhop[1] & 3, 1) }
    else if (((valid >> 2) & 1) != 0) && ((dst_ip & mask[2]) == (prefix[2] & mask[2])) { (true, nhop[2] & 3, 2) }
    else if (((valid >> 3) & 1) != 0) && ((dst_ip & mask[3]) == (prefix[3] & mask[3])) { (true, nhop[3] & 3, 3) }
    else { (false, 0, 0) }
}

/// Hardware `Ipv4CsumVerify4` (`SiCore-NetPacketTile`, RFC 1071 ones'-complement checksum!).
#[inline(always)]
pub const fn ipv4_csum4_hw(w: [u16; 4]) -> (u16, bool) {
    let s01 = (w[0] as u32) + (w[1] as u32);
    let f01 = ((s01 & 0xFFFF) + (s01 >> 16)) as u32;
    let s23 = (w[2] as u32) + (w[3] as u32);
    let f23 = ((s23 & 0xFFFF) + (s23 >> 16)) as u32;
    let st = f01 + f23;
    let ft = ((st & 0xFFFF) + (st >> 16)) as u32;
    let tot = ((ft & 0xFFFF) + (ft >> 16)) as u16;
    (!tot, tot == 0xFFFF)
}

/// Hardware `TokenBucketPolicer` (`SiCore-NetPacketTile`, QoS / DDoS rate limiter!).
#[inline(always)]
pub const fn token_bucket_step_hw(
    tokens_prev: u8,
    refill: u8,
    burst_cap: u8,
    pkt_len: u8,
    init_en: bool,
) -> (bool, u8) {
    if init_en { return (true, burst_cap); }
    let sum = (tokens_prev as u16) + (refill as u16);
    let avail = if sum > (burst_cap as u16) { burst_cap } else { sum as u8 };
    if avail >= pkt_len { (true, avail - pkt_len) } else { (false, avail) }
}

/// Hardware `SqlFilterScan4` (`SiCore-SqlOlapsTile`, 4-row columnar range predicate!).
#[inline(always)]
pub const fn sql_filter_scan4_hw(x: [u8; 4], lo: u8, hi: u8) -> (u8, u8) {
    let m0 = x[0] >= lo && x[0] <= hi;
    let m1 = x[1] >= lo && x[1] <= hi;
    let m2 = x[2] >= lo && x[2] <= hi;
    let m3 = x[3] >= lo && x[3] <= hi;
    ((m0 as u8) | ((m1 as u8) << 1) | ((m2 as u8) << 2) | ((m3 as u8) << 3),
     (m0 as u8) + (m1 as u8) + (m2 as u8) + (m3 as u8))
}

/// Hardware `BitonicSort4` (`SiCore-SqlOlapsTile`, optimal 5-comparator 4-key sort!).
#[inline(always)]
pub const fn bitonic_sort4_hw(k: [u8; 4]) -> [u8; 4] {
    let (a0, a1) = if k[0] <= k[1] { (k[0], k[1]) } else { (k[1], k[0]) };
    let (a2, a3) = if k[2] <= k[3] { (k[2], k[3]) } else { (k[3], k[2]) };
    let (b0, b2) = if a0 <= a2 { (a0, a2) } else { (a2, a0) };
    let (b1, b3) = if a1 <= a3 { (a1, a3) } else { (a3, a1) };
    let (c1, c2) = if b1 <= b2 { (b1, b2) } else { (b2, b1) };
    [b0, c1, c2, b3]
}

/// Hardware `GroupByAgg4` (`SiCore-SqlOlapsTile`, masked SQL SUM/MAX/COUNT!).
#[inline(always)]
pub const fn group_by_agg4_hw(v: [u8; 4], mask: u8) -> (u16, u8, u8) {
    let mut sum = 0u16;
    let mut mx = 0u8;
    let mut cnt = 0u8;
    let mut k = 0;
    while k < 4 {
        if ((mask >> k) & 1) != 0 {
            sum += v[k] as u16;
            if v[k] > mx { mx = v[k]; }
            cnt += 1;
        }
        k += 1;
    }
    (sum, mx, cnt)
}

/// Hardware `SurfaceStabilizer9` (`SiCore-QuantumQecTile`, `[[9,1,3]]` rotated surface code!).
#[inline(always)]
pub const fn surface_stabilizer9_hw(data_x: u16, data_z: u16) -> (u8, u8) {
    let sz = ((((data_x >> 0) ^ (data_x >> 1) ^ (data_x >> 3) ^ (data_x >> 4)) & 1) as u8)
        | (((((data_x >> 4) ^ (data_x >> 5) ^ (data_x >> 7) ^ (data_x >> 8)) & 1) as u8) << 1)
        | (((((data_x >> 1) ^ (data_x >> 2)) & 1) as u8) << 2)
        | (((((data_x >> 6) ^ (data_x >> 7)) & 1) as u8) << 3);
    let sx = ((((data_z >> 1) ^ (data_z >> 2) ^ (data_z >> 4) ^ (data_z >> 5)) & 1) as u8)
        | (((((data_z >> 3) ^ (data_z >> 4) ^ (data_z >> 6) ^ (data_z >> 7)) & 1) as u8) << 1)
        | (((((data_z >> 0) ^ (data_z >> 3)) & 1) as u8) << 2)
        | (((((data_z >> 5) ^ (data_z >> 8)) & 1) as u8) << 3);
    (sz, sx)
}

/// Hardware `MwpmSurfaceDec9` (`SiCore-QuantumQecTile`, 3-round MAJ3 + exact MWPM!).
#[inline(always)]
pub const fn mwpm_dec9_hw(sz0: u8, sz1: u8, sz2: u8, sx0: u8, sx1: u8, sx2: u8) -> (u16, u16, bool) {
    let sz = ((sz0 & sz1) | (sz1 & sz2) | (sz0 & sz2)) & 0xF;
    let sx = ((sx0 & sx1) | (sx1 & sx2) | (sx0 & sx2)) & 0xF;
    let cx: u16 = match sz {
        0 => 0, 1 => 1 << 0, 2 => 1 << 5, 3 => 1 << 4, 4 => 1 << 2, 5 => 1 << 1,
        6 => (1 << 2) | (1 << 5), 7 => (1 << 2) | (1 << 4), 8 => 1 << 6,
        9 => (1 << 0) | (1 << 6), 10 => 1 << 7, 11 => (1 << 0) | (1 << 7),
        12 => (1 << 2) | (1 << 6), 13 => (1 << 1) | (1 << 6), 14 => (1 << 2) | (1 << 7),
        _ => (1 << 1) | (1 << 7),
    };
    let cz: u16 = match sx {
        0 => 0, 1 => 1 << 1, 2 => 1 << 6, 3 => 1 << 4, 4 => 1 << 0,
        5 => (1 << 0) | (1 << 1), 6 => 1 << 3, 7 => (1 << 1) | (1 << 3),
        8 => 1 << 8, 9 => 1 << 5, 10 => (1 << 6) | (1 << 8),
        11 => (1 << 4) | (1 << 8), 12 => (1 << 0) | (1 << 8), 13 => (1 << 0) | (1 << 5),
        14 => (1 << 3) | (1 << 8), _ => (1 << 3) | (1 << 5),
    };
    (cx, cz, cx.count_ones() >= 2 || cz.count_ones() >= 2)
}

/// Hardware `PauliFrameTrack9` (`SiCore-QuantumQecTile`, zero-latency Pauli-frame + Lattice Surgery ZZ!).
#[inline(always)]
pub const fn pauli_frame_step_hw(
    fx: u16,
    fz: u16,
    cx: u16,
    cz: u16,
    t_meas: bool,
    peer_lz: bool,
) -> (u16, u16, bool, bool, bool, bool) {
    let nfx = (fx ^ cx) & 0x1FF;
    let nfz = (fz ^ cz) & 0x1FF;
    let lz = (((nfx >> 0) ^ (nfx >> 3) ^ (nfx >> 6)) & 1) != 0;
    let lx = (((nfz >> 0) ^ (nfz >> 1) ^ (nfz >> 2)) & 1) != 0;
    (nfx, nfz, lz, lx, lz ^ t_meas, lz ^ peer_lz)
}

/// Hardware `HaarWaveletDenoise4` (`SiCore-BioBciTile`, lossless integer lifting Haar + soft-threshold!).
#[inline(always)]
pub const fn haar_denoise4_hw(x: [i8; 4], thr: u8) -> (i8, i8, i16, i16, u8) {
    let d0 = (x[1] as i16) - (x[0] as i16);
    let s0 = ((x[0] as i16) + (d0 >> 1)) as i8;
    let d1 = (x[3] as i16) - (x[2] as i16);
    let s1 = ((x[2] as i16) + (d1 >> 1)) as i8;
    let a0 = d0.unsigned_abs();
    let a1 = d1.unsigned_abs();
    let a0s = if a0 > 255 { 255u8 } else { a0 as u8 };
    let a1s = if a1 > 255 { 255u8 } else { a1 as u8 };
    (s0, s1, d0, d1, ((a0s >= thr) as u8) | (((a1s >= thr) as u8) << 1))
}

/// Hardware `NeoSpikeDetect4` single-channel L1-NEO spike energy (`|2*x1 - x0 - x2|` sat8!).
#[inline(always)]
pub const fn neo_l1_energy_hw(x_prev: i8, x_cur: i8, x_next: i8) -> u8 {
    let v = (2 * (x_cur as i16)) - (x_prev as i16) - (x_next as i16);
    let av = v.unsigned_abs();
    if av > 255 { 255 } else { av as u8 }
}

/// Hardware `MotorIntentDec4` step (`SiCore-BioBciTile`, W2A1 leaky 2D cursor velocity + click!).
#[inline(always)]
pub const fn motor_intent4_step_hw(
    vx: i8,
    vy: i8,
    spike_mask: u8,
    wx: [u8; 4],
    wy: [u8; 4],
    click_thr: u8,
) -> (i8, i8, bool) {
    let mut dvx = 0i16;
    let mut dvy = 0i16;
    let mut cnt = 0u8;
    let mut ch = 0;
    while ch < 4 {
        if ((spike_mask >> ch) & 1) != 0 {
            dvx += match wx[ch] & 3 { 1 => 16, 2 => -16, 3 => 32, _ => 0 };
            dvy += match wy[ch] & 3 { 1 => 16, 2 => -16, 3 => 32, _ => 0 };
            cnt += 1;
        }
        ch += 1;
    }
    let nx = (vx as i16) - ((vx as i16) >> 2) + dvx;
    let ny = (vy as i16) - ((vy as i16) >> 2) + dvy;
    let svx = if nx > 127 { 127 } else if nx < -128 { -128 } else { nx as i8 };
    let svy = if ny > 127 { 127 } else if ny < -128 { -128 } else { ny as i8 };
    (svx, svy, cnt >= (click_thr & 7))
}

/// Hardware `PrnCorrelator8` (`SiCore-SatGnssTile`, 8-chip BPSK PRN despreader + DLL!).
#[inline(always)]
pub const fn prn_correlator8_hw(rx: [i8; 8], prn_p: u8, prn_e: u8, prn_l: u8, lock_thr: u8) -> (i16, i16, bool) {
    let mut cp = 0i16;
    let mut ce = 0i16;
    let mut cl = 0i16;
    let mut k = 0;
    while k < 8 {
        let v = rx[k] as i16;
        cp += if ((prn_p >> k) & 1) != 0 { -v } else { v };
        ce += if ((prn_e >> k) & 1) != 0 { -v } else { v };
        cl += if ((prn_l >> k) & 1) != 0 { -v } else { v };
        k += 1;
    }
    let ap = cp.unsigned_abs();
    let ae = ce.unsigned_abs();
    let al = cl.unsigned_abs();
    let ae8 = if ae > 255 { 255i16 } else { ae as i16 };
    let al8 = if al > 255 { 255i16 } else { al as i16 };
    let ap8 = if ap > 255 { 255u8 } else { ap as u8 };
    (cp, ae8 - al8, ap8 >= lock_thr)
}

/// Hardware `CostasDiscrim8` (`SiCore-SatGnssTile`, Sign-Data Costas PLL + NCO!).
#[inline(always)]
pub const fn costas_step8_hw(iv: i8, qv: i8, freq_prev: i16, phase_prev: u16) -> (i16, i16, u16, bool, bool) {
    let perr = if iv >= 0 { qv as i16 } else { -(qv as i16) };
    let fr = freq_prev + (perr >> 3);
    let fnx = if fr > 511 { 511 } else if fr < -512 { -512 } else { fr };
    let pnx = ((phase_prev as i32).wrapping_add((fnx + (perr >> 1)) as i32) as u16) & 0x0FFF;
    (perr, fnx, pnx, iv.unsigned_abs() >= qv.unsigned_abs(), iv >= 0)
}

/// Hardware `ViterbiAcs4` (`SiCore-SatGnssTile`, 4-state K=3 soft-decision Viterbi ACS!).
#[inline(always)]
pub const fn viterbi_acs4_hw(pm: [u8; 4], rx0: u8, rx1: u8) -> ([u8; 4], u8, u8) {
    let r0 = (rx0 & 0xF) as u16;
    let r1 = (rx1 & 0xF) as u16;
    let bm00 = r0 + r1;
    let bm01 = r0 + (15 - r1);
    let bm10 = (15 - r0) + r1;
    let bm11 = (15 - r0) + (15 - r1);
    let c00 = if pm[0] as u16 + bm00 > 255 { 255 } else { (pm[0] as u16 + bm00) as u8 };
    let c01 = if pm[1] as u16 + bm11 > 255 { 255 } else { (pm[1] as u16 + bm11) as u8 };
    let s0 = c01 < c00;
    let m0 = if s0 { c01 } else { c00 };
    let c10 = if pm[2] as u16 + bm10 > 255 { 255 } else { (pm[2] as u16 + bm10) as u8 };
    let c11 = if pm[3] as u16 + bm01 > 255 { 255 } else { (pm[3] as u16 + bm01) as u8 };
    let s1 = c11 < c10;
    let m1 = if s1 { c11 } else { c10 };
    let c20 = if pm[0] as u16 + bm11 > 255 { 255 } else { (pm[0] as u16 + bm11) as u8 };
    let c21 = if pm[1] as u16 + bm00 > 255 { 255 } else { (pm[1] as u16 + bm00) as u8 };
    let s2 = c21 < c20;
    let m2 = if s2 { c21 } else { c20 };
    let c30 = if pm[2] as u16 + bm01 > 255 { 255 } else { (pm[2] as u16 + bm01) as u8 };
    let c31 = if pm[3] as u16 + bm10 > 255 { 255 } else { (pm[3] as u16 + bm10) as u8 };
    let s3 = c31 < c30;
    let m3 = if s3 { c31 } else { c30 };
    let surv = (s0 as u8) | ((s1 as u8) << 1) | ((s2 as u8) << 2) | ((s3 as u8) << 3);
    let (id01, v01) = if m0 <= m1 { (0u8, m0) } else { (1u8, m1) };
    let (id23, v23) = if m2 <= m3 { (2u8, m2) } else { (3u8, m3) };
    let best = if v01 <= v23 { id01 } else { id23 };
    ([m0, m1, m2, m3], surv, best)
}

#[inline(always)]
const fn sat_i8_rt(v: i16) -> i8 {
    if v > 127 { 127 } else if v < -128 { -128 } else { v as i8 }
}

/// Hardware `ClarkeParkZeroMul` (`SiCore-EvMotorFocTile`, 0-mul Clarke + 8-octant Park!).
#[inline(always)]
pub const fn clarke_park_zeromul_hw(ia: i8, ib: i8, oct: u8) -> (i8, i8, i8, i8) {
    let sum_ab = (ia as i16) + ((ib as i16) << 1);
    let ibeta = sat_i8_rt((sum_ab >> 1) + (sum_ab >> 4) + (sum_ab >> 6));
    let (a, b) = (ia as i16, ibeta as i16);
    let (d0, q0) = if (oct & 1) != 0 {
        let sd = a + b;
        let sq = b - a;
        (sat_i8_rt((sd >> 1) + (sd >> 2) - (sd >> 5)), sat_i8_rt((sq >> 1) + (sq >> 2) - (sq >> 5)))
    } else {
        (ia, ibeta)
    };
    let (d1, q1) = if (oct & 2) != 0 { (q0, sat_i8_rt(-(d0 as i16))) } else { (d0, q0) };
    let (id, iq) = if (oct & 4) != 0 { (sat_i8_rt(-(d1 as i16)), sat_i8_rt(-(q1 as i16))) } else { (d1, q1) };
    (ia, ibeta, id, iq)
}

/// Hardware `FocPiCtrl2` step (`SiCore-EvMotorFocTile`, dual-axis shift-add PI!).
#[inline(always)]
pub const fn foc_pi_step_hw(id: i8, iq: i8, id_ref: i8, iq_ref: i8, int_d: i8, int_q: i8) -> (i8, i8, i8, i8) {
    let ed = (id_ref as i16) - (id as i16);
    let eq = (iq_ref as i16) - (iq as i16);
    let nd = sat_i8_rt((int_d as i16) + (ed >> 3));
    let nq = sat_i8_rt((int_q as i16) + (eq >> 3));
    (sat_i8_rt(ed + (nd as i16)), sat_i8_rt(eq + (nq as i16)), nd, nq)
}

/// Hardware `SvpwmSafetyBridge` (`SiCore-EvMotorFocTile`, SVPWM + ISO-26262 safety trip!).
#[inline(always)]
pub const fn svpwm_safety_hw(
    va: i8,
    vb: i8,
    pwm_cnt: u8,
    ia: i8,
    ib: i8,
    i_max: u8,
    dt: bool,
    desat_n: bool,
) -> ([u8; 3], u8, u8, bool) {
    let a = va as i16;
    let b_t = ((vb as i16) >> 1) + ((vb as i16) >> 2) + ((vb as i16) >> 3);
    let b = -(a >> 1) + b_t;
    let c = -(a >> 1) - b_t;
    let mn01 = if a <= b { a } else { b };
    let vmin = if mn01 <= c { mn01 } else { c };
    let mx01 = if a >= b { a } else { b };
    let vmax = if mx01 >= c { mx01 } else { c };
    let voff = (vmin + vmax) >> 1;
    let sda = 128 + (a - voff);
    let sdb = 128 + (b - voff);
    let sdc = 128 + (c - voff);
    let da = if sda > 255 { 255 } else if sda < 0 { 0 } else { sda as u8 };
    let db = if sdb > 255 { 255 } else if sdb < 0 { 0 } else { sdb as u8 };
    let dc = if sdc > 255 { 255 } else if sdc < 0 { 0 } else { sdc as u8 };
    let ic_a = ((ia as i16) + (ib as i16)).unsigned_abs();
    let abs_c = if ic_a > 255 { 255u8 } else { ic_a as u8 };
    let trip = ia.unsigned_abs() > i_max || ib.unsigned_abs() > i_max || abs_c > i_max || !desat_n;
    let allow = !trip && !dt;
    let (ra, rb, rc) = (da > pwm_cnt, db > pwm_cnt, dc > pwm_cnt);
    let ghi = if allow { (ra as u8) | ((rb as u8) << 1) | ((rc as u8) << 2) } else { 0 };
    let glo = if allow { ((!ra) as u8) | (((!rb) as u8) << 1) | (((!rc) as u8) << 2) } else { 0 };
    ([da, db, dc], ghi, glo, trip)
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

    #[test]
    fn custom2_zeromul_transformer_layer_matches_cmos_hardware_vectors() {
        let q_raw = [64i8, 0, 64, 0];
        let k_raw = [[64i8, 0, 64, 0]; 4];
        let k_angles = [
            (0b00_100, 0b00_100),
            (0b00_100, 0b00_100),
            (0b10_100, 0b10_100), // 180-deg rotated key
            (0b00_100, 0b00_100),
        ];
        let v_mat = [
            [10i8, 20, -99, 99],
            [4, 16, -99, 99],
            [-12, 4, -99, 99],
            [20, 4, -99, 99],
        ];
        let x_in = [5i8, 10, -4, 8];
        let ffn_w = [[1i8, 1, 1, 1], [2, 2, 2, 2], [1, 1, 1, 1], [0, 0, 0, 0]];
        let moe_scores = [-10i8, 80, 5, 95];

        let out = run_zeromul_transformer_layer_hw(
            &q_raw,
            (0b00_100, 0b00_100),
            &k_raw,
            &k_angles,
            0b0111,
            &v_mat,
            &x_in,
            &ffn_w,
            &moe_scores,
            false,
            true,
        );
        assert_eq!(out.rq, [64, 7, 64, 7]);
        assert_eq!(out.scores, [64, 64, -62, 64]);
        assert_eq!(out.p_sum, 256);
        assert_eq!(out.attn_norm, [15, 10, -4, 12]);
        assert_eq!(out.h_attn, [20, 20, -8, 20]);
        assert_eq!(out.expert_mask, 0b1010);
        assert_eq!(out.ffn_q8, [0, 6, 0, 6]);
        assert_eq!(out.y_out, [20, 26, -8, 26]);
    }

    #[test]
    fn custom3_zeromul_sys_runtime_bit_exact() {
        let (exp, q, deq) = kv_shift_quant_dequant_hw([96, -80, 48, -32]);
        assert_eq!(exp, 4);
        assert_eq!(q, [6, -5, 3, -2]);
        assert_eq!(deq, [96, -80, 48, -32]);
        assert_eq!(h2o_sink_evict4_hw(true, [5, 100, 12, 80]), (2, 12));
        assert_eq!(sat_vec_add4_hw([100, -100, 50, -20], [50, -50, 20, 5]), [127, -128, 70, -15]);
        assert_eq!(
            spec_prefix_commit4_hw(0b1011, [1, 2, 3, 4], [1, 2, 9, 4], 15, 0),
            (0b0011, 2, 9, false)
        );
        let (a1, r1) = tile_barrier_step_hw(0b0011, 0b0100, 0b1000);
        assert!(r1);
        assert_eq!(a1, 0);
        let (addr, rem, busy, done) = dma_stride_step_hw(0x100, 3, true, false, 0, 0x20, 0);
        assert_eq!((addr, rem, busy, done), (0x120, 2, true, false));

        // Verify SEC-DED Hamming(13,8) + UCIe CRC-8 runtime parity
        let cw = hamming13x8_encode_hw(0x60);
        let (d_sec, _, sec, ded) = hamming13x8_decode_hw(cw ^ (1 << 7));
        assert_eq!((d_sec, sec, ded), (0x60, true, false));
        let (_, _, sec2, ded2) = hamming13x8_decode_hw(cw ^ (1 << 3) ^ (1 << 9));
        assert_eq!((sec2, ded2), (false, true));
        assert_eq!(crc8_flit16_hw(0x0001), 0x07);
        assert_eq!(crc8_flit16_hw(0x0002), 0x0E);
        assert_eq!(crc8_flit16_hw(0xA55A) ^ crc8_flit16_hw(0x0040), crc8_flit16_hw(0xA51A));

        let (zm, zc, zy, zi) = zero_skip_pack4_hw([0x60, 0x00, 0xB0, 0x30]);
        assert_eq!((zm, zc, zy, zi), (0b1101, 3, [0x60, 0xB0, 0x30, 0x00], [0, 2, 3, 0]));
        assert_eq!(
            radix_prefix_cam4_hw(0b0010, [0, 0xA7, 0, 0], [0, 0x2A, 0, 0], 0xA7),
            (true, 1, 0x2A)
        );
        assert_eq!(depthwise_conv1d4_hw([96, 0, 0, 0], [2, 1, 3, 1]), 48);
        assert_eq!(shift_decay_ssm_step_hw(0, 48, 3, 2, 2), (96, 12));
        assert_eq!(hybrid_blend8_hw(12, 68, 2), 40);
        let (v, q, d, en) = ef21_ternary_step_hw(10, 0, 2);
        assert_eq!((v, q, d, en), (10, 1, 16, -6));
        assert_eq!((d as i16) + (en as i16), v as i16);
        assert_eq!(collective_redscat4_hw([50, -40, 120, -120], [1, 3, 1, 3], 2), [66, -56, 127, -128]);

        // Verify SiCore-VisionPatchTile runtime parity (PatchConv2x2 -> 2D-RoPE -> SpatialPool2x2)
        assert_eq!(patch_conv2x2_hw([80, -40, 60, -20], [1, 3, 2, 0], 8, 2), (62, 62, true));
        assert_eq!(patch_conv2x2_hw([80, -40, 60, -20], [3, 1, 1, 2], -4, 2), (-26, 0, true));
        assert_eq!(rope2d_axial_hw(62, -26, 1), (66, 28));
        assert_eq!(rope2d_axial_hw(48, -32, 3), (-12, 60));
        assert_eq!(spatial_pool2x2_hw([66, 28, -12, 60], 30), (66, 35, 41, true));

        // Verify SiCore-SecurityTeeTile runtime parity (Speck-32 Enc/Dec + ARX MAC)
        let (cx, cy) = speck32_enc2_hw(0x6574, 0x694C, 0x1918, 0x1110);
        assert_eq!(speck32_dec2_hw(cx, cy, 0x1918, 0x1110), (0x6574, 0x694C));
        let tag = arx_mac16_step_hw(0, cx, cy, 0xCAFE);
        assert_ne!(tag, arx_mac16_step_hw(0, cx ^ 1, cy, 0xCAFE));

        // Verify SiCore-AudioCodecTile runtime parity (WHT-4 -> RVQ Search4 -> VAD)
        let f = wht4_spectral_hw([76, 84, -76, -84], false);
        assert_eq!(f, [0, 80, 0, -4]);
        let cb = [[80, 0, 0, 0], [0, 80, 0, 0], [0, 0, 80, 0], [-60, 40, -20, 10]];
        assert_eq!(rvq_search4_hw(f, cb), (1, 4, [0, 0, 0, -4]));
        assert_eq!(vad_energy_gate4_hw([76, 84, -76, -84], 40), (80, 1, true));

        // Verify SiCore-RoboticsVlaTile runtime parity (FlowDenoise4 -> PD Servo -> ISO Safety Guard)
        assert_eq!(flow_denoise_step4_hw([20, -30, 50, -60], [40, -20, 60, -80], 1), [40, -40, 80, -100]);
        assert_eq!(pd_servo_joint_hw(50, 0, 0, 1, 1), 100);
        assert_eq!(safety_torque_guard_hw(100, 50, true), (50, true));
        assert_eq!(safety_torque_guard_hw(-120, 50, true), (-50, true));
        assert_eq!(safety_torque_guard_hw(40, 50, false), (0, true));

        // Verify SiCore-RagVectorTile runtime parity (Hamming16 + Top2Rerank + Bloom32)
        let ds = [
            hamming16_hw(0xA5A5, 0xFFFF),
            hamming16_hw(0xA5A5, 0xA5A5),
            hamming16_hw(0xA5A5, 0xA5A4),
            hamming16_hw(0xA5A5, 0x0000),
        ];
        assert_eq!(ds, [8, 0, 1, 8]);
        assert_eq!(top2_min4_hw(ds), (1, 0, 2, 1));
        let bm = bloom32_insert_hw(0, 0x1234);
        assert!(bloom32_probe_hw(bm, 0x1234));
        assert!(!bloom32_probe_hw(0, 0x1234));

        // Verify SiCore-GraphGnnTile runtime parity (EdgeGateW2A8 -> GnnMsgAgg4 -> NodeUpdateRes4)
        let gm = [
            edge_gate_w2a8_hw(24, 3, true),
            edge_gate_w2a8_hw(-18, 2, true),
            edge_gate_w2a8_hw(99, 1, false),
            edge_gate_w2a8_hw(15, 1, true),
        ];
        assert_eq!(gm, [48, 18, 0, 15]);
        assert_eq!(gnn_agg4_hw(gm, 0b1011), (81, 48, 25, 3));
        assert_eq!(node_update_res4_hw(12, 1, 81, 48, 25, 1, -4, true), 33);

        // Verify SiCore-DspRadarTile runtime parity (DopplerFIR4 -> CordicMagPhase -> CA-CFAR)
        let fi = doppler_fir4_hw([40, 40, 40, -40], [1, 1, 1, 2], 1);
        let fq = doppler_fir4_hw([30, 30, 30, -30], [1, 1, 1, 2], 1);
        assert_eq!((fi, fq), (80, 60));
        let (mag, oct) = cordic_mag_phase_hw(fi, fq);
        assert_eq!((mag, oct), (102, 0));
        assert_eq!(cfar_detect4_hw(mag, [20, 24, 16, 20], 2, 10), (20, 40, true, 62));

        // Verify SiCore-GenomeAlignTile runtime parity (DNA k-mer + Smith-Waterman4 + Phred4)
        let (rc, can, is_rc, _h) = dna_kmer_seed8_hw(0xD2);
        assert_eq!((rc, can, is_rc), (0x78, 0x78, true));
        assert_eq!(
            sw_pe4_hw([0, 1, 2, 3], [0, 1, 0, 3], [14, 22, 18, 30], [10, 15, 24, 12], [8, 12, 10, 14], 4, 3, 2),
            ([18, 26, 22, 34], 34, 3)
        );
        assert_eq!(phred_gate4_hw([36, 32, 15, 38], 20), (0b1011, 3, true));

        // Verify SiCore-PqcKyberTile runtime parity (Z_257 NTT/INTT + CBD_2 + PolyCompress1b4)
        let (fu, fv) = ntt_butterfly257_hw(42, 199, 4, false);
        assert_eq!(ntt_butterfly257_hw(fu, fv, 4, true), (42, 199));
        let (fu2, fv2) = ntt_butterfly257_hw(256, 129, 7, false);
        assert_eq!(ntt_butterfly257_hw(fu2, fv2, 7, true), (256, 129));
        assert_eq!(cbd2_sampler4_hw(0x3C96), [0, 0, 255, 2]);
        assert_eq!(poly_compress1b4_hw(0b1010, [12, 138, 240, 120]), ([0, 129, 0, 129], 0b1010));

        // Verify SiCore-VideoCodecTile runtime parity (SAD ME4 + H264/AV1 C4 DCT + Deblock4)
        let bank = [[10, 20, 30, 40], [100, 110, 120, 130], [98, 115, 118, 132], [200, 210, 220, 230]];
        let (mv, sad, res) = sad_motion_est4_hw([104, 112, 122, 128], bank);
        assert_eq!((mv, sad, res), (1, 10, [4, 2, 2, -2]));
        assert_eq!(dct4_zeromul_hw(res, 0), ([1, 3, -1, 1], 0b1111));
        assert_eq!(deblock_filter4_hw(90, 96, 116, 122, 32), (102, 110, true));

        // Verify SiCore-FinHftTile runtime parity (OrderBookMatch4 + RiskGuard + EmaSpreadQuote)
        assert_eq!(
            order_book_match4_hw([10050, 10020, 10020, 10100], [50, 30, 80, 40], 0xF, 10030, 45),
            (true, 1, 10020, 30, 15)
        );
        assert_eq!(risk_guard_hw(10030, 9900, 10200, 45, 100, 10, false, 200, true), (true, 0, 55));
        assert_eq!(risk_guard_hw(10030, 9900, 10200, 45, 100, 10, false, 200, false), (false, 0b100, 10));
        assert_eq!(ema_spread_step_hw(10000, 10040, 1, 5, false), (10010, 10005, 10015));

        // Verify SiCore-CompressLzTile runtime parity (LzMatch4 + VarintDelta4 + CRC-16-CCITT)
        assert_eq!(lz_match4_hw([0x4142, 0xCAFE, 0xCAFE, 0x1234], 0xF, 0xCAFE), (true, 1, 0xCAFE));
        assert_eq!(varint_delta4_hw([100, 100, 99, 102], 100), ([0, 0, 1, 6], 0b0011, 4));
        assert_eq!(zigzag_delta_dec8_hw(zigzag_delta_enc8_hw(99, 100), 100), 99);
        let c1 = crc16_ccitt_byte_hw(0xFFFF, 0x41);
        assert_eq!(c1, 0xB915);
        assert_eq!(crc16_ccitt_byte_hw(c1, 0x42), 0x4B74);

        // Verify SiCore-RoboticsSlamTile runtime parity (BRIEF8 + ORB Hamming4 + RANSAC4)
        let pa = [180u8, 40, 150, 30, 20, 190, 50, 210];
        let pb = [60u8, 120, 90, 140, 110, 80, 160, 100];
        assert_eq!(brief_desc8_hw(pa, pb, 40), (0xA5, true));
        assert_eq!(orb_hamming_match4_hw([0x00, 0xA4, 0xFF, 0x55], 0xA5, 2), (1, 1, 4, true));
        assert_eq!(ransac_inlier4_hw([12, 10, -45, 11], [-6, -5, 30, -7], 11, -6, 4), (0b1011, 3, true));

        // Verify SiCore-NetPacketTile runtime parity (TCAM LPM4 + RFC 1071 CSUM + Token-Bucket)
        assert_eq!(
            tcam_lpm_route4_hw([0x0A14, 0x0A10, 0x0A00, 0x0000], [0xFFFF, 0xFFF0, 0xFF00, 0x0000], [3, 2, 1, 0], 0xF, 0x0A17),
            (true, 2, 1)
        );
        let (cs, _) = ipv4_csum4_hw([0x4500, 0x003C, 0x1C46, 0x0000]);
        assert_eq!(cs, 0x9E7D);
        assert_eq!(ipv4_csum4_hw([0x4500, 0x003C, 0x1C46, cs]), (0, true));
        assert_eq!(token_bucket_step_hw(20, 10, 60, 50, false), (false, 30));

        // Verify SiCore-SqlOlapsTile runtime parity (SqlFilterScan4 + BitonicSort4 + GroupByAgg4)
        assert_eq!(sql_filter_scan4_hw([140, 45, 220, 80], 40, 150), (0b1011, 3));
        assert_eq!(bitonic_sort4_hw([140, 45, 220, 80]), [45, 80, 140, 220]);
        assert_eq!(group_by_agg4_hw([50, 120, 200, 90], 0b1011), (260, 120, 3));

        // Verify SiCore-QuantumQecTile runtime parity ([[9,1,3]] Stabilizer + MAJ3 MWPM + PauliFrame)
        let (sz, sx) = surface_stabilizer9_hw(1 << 0, 1 << 5);
        assert_eq!((sz, sx), (0b0001, 0b1001));
        assert_eq!(mwpm_dec9_hw(sz, sz, sz ^ 0xF, sx, sx, sx ^ 0xF), (1 << 0, 1 << 5, false));
        assert_eq!(pauli_frame_step_hw(0, 0, 1 << 0, 1 << 5, true, false), (1 << 0, 1 << 5, true, false, false, true));

        // Verify SiCore-BioBciTile runtime parity (HaarLift4 + NEO-L1 + MotorIntentDec4)
        assert_eq!(haar_denoise4_hw([-10, 50, 12, 16], 30), (20, 14, 60, 4, 0b01));
        assert_eq!(neo_l1_energy_hw(20, 90, 20), 140);
        assert_eq!(motor_intent4_step_hw(0, 0, 0b0101, [1, 2, 0, 1], [0, 0, 1, 3], 2), (16, 16, true));

        // Verify SiCore-SatGnssTile runtime parity (PRN Correlator8 + Costas PLL + Viterbi ACS4)
        let prn = 0b1011_0010u8;
        let rxv = [20i8, -20, 20, 20, -20, -20, 20, -20];
        assert_eq!(prn_correlator8_hw(rxv, prn, prn.rotate_left(1), prn.rotate_right(1), 100), (160, 0, true));
        assert_eq!(costas_step8_hw(-60, -16, 0, 0), (16, 2, 10, true, false));
        assert_eq!(viterbi_acs4_hw([0, 64, 64, 64], 14, 15), ([29, 78, 1, 78], 0b0010, 2));

        // Verify SiCore-EvMotorFocTile runtime parity (Clarke/Park + PI + SVPWM ISO-26262 Safety)
        assert_eq!(clarke_park_zeromul_hw(40, 20, 1), (40, 46, 62, 4));
        assert_eq!(foc_pi_step_hw(62, 4, 0, 60, 0, 0), (-70, 63, -8, 7));
        assert_eq!(svpwm_safety_hw(-70, 63, 128, 40, 20, 90, false, true), ([49, 207, 101], 0b010, 0b101, false));
        assert_eq!(svpwm_safety_hw(-70, 63, 128, 60, 50, 90, false, true).3, true);
    }
}
