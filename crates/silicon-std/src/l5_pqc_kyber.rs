//! Layer 5ac: Zero-Multiplier Post-Quantum Cryptography (NIST FIPS 203 ML-KEM / Kyber & Ring-LWE)
//! Lattice Arithmetic Accelerator (`l5_pqc_kyber.rs`)!
//!
//! Pure static NMOS/PMOS CMOS over the **Fermat Prime Ring `Z_257` (`q = 2^8 + 1 = 257`)**
//! (**0 hardware multipliers, 0 dividers, 0 FPUs, 0 LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`NttButterfly257`**: Constant-time Radix-2 Zero-Multiplier Forward/Inverse NTT Butterfly
//!    over `Z_257` (`2^8 ≡ -1 mod 257`), where arbitrary twiddle multiplication `v * 2^sh mod 257`
//!    collapses to `1` barrel-shifter + `1` modular subtraction `(lo - hi) mod 257` (`0` multipliers!).
//!    Formally SAT-proven to satisfy exact **NTT/INTT Bijection**
//!    `InvButterfly(FwdButterfly(u, v, tw), tw) == (u, v)` AND canonical closure `∈ [0, 256]` (`UNSAT`)!
//! 2. **`CbdNoiseSampler4`**: Constant-time ML-KEM / Kyber **Centered Binomial Distribution `CBD_2`**
//!    error sampler mapping 16 PRNG bits → 4 canonical `Z_257` noise elements `{-2,-1,0,+1,+2}`.
//! 3. **`PolyCompress1b4`**: ML-KEM 1-bit plaintext encoder (`0→0`, `1→129`) and noise-tolerant
//!    midpoint rounding decoder (`64 <= c <= 192 -> 1`, tolerating `|e| <= 63` LWE error)!

use crate::l0_cmos::{and2, inv, or2, xor2, HalfAdder};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Canonical Fermat prime modulus `q = 2^8 + 1 = 257`.
pub const PQC_Q: u16 = 257;

/// Exact modular addition `(a + b) mod 257` for `a, b ∈ [0, 256]`.
#[inline]
pub const fn ref_mod_add257(a: u16, b: u16) -> u16 {
    let s = a + b;
    if s >= PQC_Q { s - PQC_Q } else { s }
}

/// Exact modular subtraction `(a - b) mod 257` for `a, b ∈ [0, 256]`.
#[inline]
pub const fn ref_mod_sub257(a: u16, b: u16) -> u16 {
    if a >= b { a - b } else { a + PQC_Q - b }
}

/// Exact zero-multiplier twiddle multiply `(a * 2^sh) mod 257` for `a ∈ [0, 256], sh ∈ 0..=7`.
#[inline]
pub const fn ref_mod_mul_pow2_257(a: u16, sh: u8) -> u16 {
    let p = (a as u32) << (sh & 7);
    let lo = (p & 0xFF) as u16;
    let hi = ((p >> 8) & 0xFF) as u16;
    ref_mod_sub257(lo, hi)
}

/// Exact division by `2` in `Z_257`: `(x * 129) mod 257 = (x even) ? x>>1 : (x+257)>>1`.
#[inline]
pub const fn ref_div2_257(x: u16) -> u16 {
    if (x & 1) == 0 { x >> 1 } else { (x + PQC_Q) >> 1 }
}

/// Exact software reference for `NttButterfly257` (Forward CT when `inv_mode=false`, exact
/// Inverse GS when `inv_mode=true` so `Inv(Fwd(u, v, sh), sh) == (u, v)` for ALL `u,v ∈ 0..=256`!).
#[inline]
pub const fn ref_ntt_butterfly257(u: u16, v: u16, tw_sh: u8, inv_mode: bool) -> (u16, u16) {
    let sh = tw_sh & 7;
    if !inv_mode {
        let tv = ref_mod_mul_pow2_257(v, sh);
        (ref_mod_add257(u, tv), ref_mod_sub257(u, tv))
    } else {
        let sum = ref_mod_add257(u, v);
        let diff = ref_mod_sub257(u, v);
        let out_u = ref_div2_257(sum);
        let out_v = if sh == 0 {
            ref_div2_257(diff)
        } else {
            let scaled = ref_mod_mul_pow2_257(diff, 7 - sh);
            ref_mod_sub257(0, scaled)
        };
        (out_u, out_v)
    }
}

/// Exact software reference for `CbdNoiseSampler4`: maps 16 uniform PRNG bits -> 4 `CBD_2` samples
/// both as canonical `Z_257` (`{255, 256, 0, 1, 2}`) and signed INT8 (`{-2, -1, 0, +1, +2}`).
#[inline]
pub const fn ref_cbd2_sampler4(rand16: u16) -> ([u16; 4], [i8; 4]) {
    let mut z = [0u16; 4];
    let mut s = [0i8; 4];
    let mut k = 0;
    while k < 4 {
        let nib = ((rand16 >> (4 * k)) & 0xF) as i8;
        let a = (nib & 1) + ((nib >> 1) & 1);
        let b = ((nib >> 2) & 1) + ((nib >> 3) & 1);
        let d = a - b;
        s[k] = d;
        z[k] = if d < 0 { (257 + d as i16) as u16 } else { d as u16 };
        k += 1;
    }
    (z, s)
}

/// Exact software reference for `PolyCompress1b4`:
/// returns `(encoded[4], decoded_bits_4b)` (`dec_k = (64 <= c_k <= 192)`).
#[inline]
pub const fn ref_poly_compress1b4(msg_bits: u8, noisy_c: [u16; 4]) -> ([u16; 4], u8) {
    let mut enc = [0u16; 4];
    let mut dec = 0u8;
    let mut k = 0;
    while k < 4 {
        enc[k] = if ((msg_bits >> k) & 1) != 0 { 129 } else { 0 };
        if noisy_c[k] >= 64 && noisy_c[k] <= 192 {
            dec |= 1 << k;
        }
        k += 1;
    }
    (enc, dec)
}

#[inline]
fn zext9_to_10(x: Bus<9>) -> Bus<10> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], Signal::GND,
    ])
}

#[inline]
fn trunc10_to_9(x: Bus<10>) -> Bus<9> {
    Bus::new([
        x.0[0], x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8],
    ])
}

/// Pure-CMOS canonical `(a + b) mod 257` for `a, b ∈ [0, 256]`.
pub fn wire_mod_add257(b: &mut CircuitBuilder, a: Bus<9>, c: Bus<9>) -> Bus<9> {
    let s10 = RippleAdder::<10>::wire(b, zext9_to_10(a), zext9_to_10(c), Signal::GND).sum;
    // Subtract 257 (`0x101`) -> `~0x101 = 0x2FE` in 10-bit 1's-complement + cin=1
    let inv_257 = Bus::<10>::constant((!257u64) & 0x3FF);
    let sub = RippleAdder::<10>::wire(b, s10, inv_257, Signal::VDD);
    mux2_bus(b, sub.cout, trunc10_to_9(s10), trunc10_to_9(sub.sum))
}

/// Pure-CMOS canonical `(a - b) mod 257` for `a, b ∈ [0, 256]`.
pub fn wire_mod_sub257(b: &mut CircuitBuilder, a: Bus<9>, c: Bus<9>) -> Bus<9> {
    let a10 = zext9_to_10(a);
    let c10 = zext9_to_10(c);
    let inv_c10 = Bus::new(std::array::from_fn(|i| inv(b, c10.0[i])));
    let diff = RippleAdder::<10>::wire(b, a10, inv_c10, Signal::VDD);
    let plus257 = RippleAdder::<10>::wire(b, diff.sum, Bus::<10>::constant(257), Signal::GND).sum;
    mux2_bus(b, diff.cout, trunc10_to_9(plus257), trunc10_to_9(diff.sum))
}

/// Pure-CMOS zero-multiplier `(a * 2^sh) mod 257` (`1` barrel-shifter + `1` `mod_sub257`!).
pub fn wire_mod_mul_pow2_257(b: &mut CircuitBuilder, a: Bus<9>, sh: Bus<3>) -> Bus<9> {
    // 3-stage barrel left-shift of 9-bit `a` into 16-bit `p = a << sh` (0..=7):
    let mut cur = Bus::<16>::new([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], a.0[8],
        Signal::GND, Signal::GND, Signal::GND, Signal::GND, Signal::GND, Signal::GND, Signal::GND,
    ]);
    for stage in 0..3 {
        let amt = 1usize << stage;
        let shifted = Bus::<16>::new(std::array::from_fn(|i| {
            if i >= amt { cur.0[i - amt] } else { Signal::GND }
        }));
        cur = mux2_bus(b, sh.0[stage], cur, shifted);
    }
    let lo = Bus::<9>::new([
        cur.0[0], cur.0[1], cur.0[2], cur.0[3], cur.0[4], cur.0[5], cur.0[6], cur.0[7], Signal::GND,
    ]);
    let hi = Bus::<9>::new([
        cur.0[8], cur.0[9], cur.0[10], cur.0[11], cur.0[12], cur.0[13], cur.0[14], cur.0[15], Signal::GND,
    ]);
    wire_mod_sub257(b, lo, hi)
}

/// Pure-CMOS exact division by `2` in `Z_257`: `x even -> x>>1`, `x odd -> (x+257)>>1`.
pub fn wire_div2_257(b: &mut CircuitBuilder, x: Bus<9>) -> Bus<9> {
    let x_even = Bus::<9>::new([
        x.0[1], x.0[2], x.0[3], x.0[4], x.0[5], x.0[6], x.0[7], x.0[8], Signal::GND,
    ]);
    let xp = RippleAdder::<10>::wire(b, zext9_to_10(x), Bus::<10>::constant(257), Signal::GND).sum;
    let x_odd = Bus::<9>::new(std::array::from_fn(|i| xp.0[i + 1]));
    mux2_bus(b, x.0[0], x_even, x_odd)
}

/// Combinational core of `NttButterfly257` (shared directly with formal SAT bijection proof!).
pub fn wire_ntt_butterfly257_comb(
    b: &mut CircuitBuilder,
    u: Bus<9>,
    v: Bus<9>,
    tw_sh: Bus<3>,
    inv_mode: Signal,
) -> (Bus<9>, Bus<9>) {
    // Forward path: tv = v * 2^tw_sh mod 257; f_u = u + tv; f_v = u - tv
    let tv = wire_mod_mul_pow2_257(b, v, tw_sh);
    let f_u = wire_mod_add257(b, u, tv);
    let f_v = wire_mod_sub257(b, u, tv);

    // Inverse path: i_u = div2(u + v); diff = u - v;
    //   if tw_sh == 0: i_v = div2(diff)
    //   else:          i_v = -(diff * 2^(7 - tw_sh)) mod 257  (note `7 - tw_sh == ~tw_sh` in 3 bits!)
    let sum = wire_mod_add257(b, u, v);
    let diff = wire_mod_sub257(b, u, v);
    let i_u = wire_div2_257(b, sum);
    let diff_div2 = wire_div2_257(b, diff);

    let inv_sh = Bus::<3>::new([inv(b, tw_sh.0[0]), inv(b, tw_sh.0[1]), inv(b, tw_sh.0[2])]);
    let scaled = wire_mod_mul_pow2_257(b, diff, inv_sh);
    let neg_scaled = wire_mod_sub257(b, Bus::<9>::constant(0), scaled);

    let nz01 = or2(b, tw_sh.0[0], tw_sh.0[1]);
    let sh_nz = or2(b, nz01, tw_sh.0[2]);
    let i_v = mux2_bus(b, sh_nz, diff_div2, neg_scaled);

    let out_u = mux2_bus(b, inv_mode, f_u, i_u);
    let out_v = mux2_bus(b, inv_mode, f_v, i_v);
    (out_u, out_v)
}

/// 1. `NttButterfly257`: Constant-Time Zero-Multiplier Fermat-Prime `Z_257` NTT/INTT Butterfly.
pub struct NttButterfly257 {
    pub out_u_q: Bus<9>,
    pub out_v_q: Bus<9>,
}

impl NttButterfly257 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        u: Bus<9>,
        v: Bus<9>,
        tw_sh: Bus<3>,
        inv_mode: Signal,
    ) -> Self {
        let (ou, ov) = wire_ntt_butterfly257_comb(b, u, v, tw_sh, inv_mode);
        let out_u_q = RegWe::<9>::wire(b, clk, rst_n, en, ou).q;
        let out_v_q = RegWe::<9>::wire(b, clk, rst_n, en, ov).q;
        Self { out_u_q, out_v_q }
    }
}

/// 2. `CbdNoiseSampler4`: Constant-Time ML-KEM / Kyber `CBD_2` Error Sampler (4 lanes).
pub struct CbdNoiseSampler4 {
    pub err_z257_q: [Bus<9>; 4],
}

impl CbdNoiseSampler4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        rand16: Bus<16>,
    ) -> Self {
        let mut errs = [Bus::<9>::constant(0); 4];
        for k in 0..4 {
            let a0 = rand16.0[4 * k];
            let a1 = rand16.0[4 * k + 1];
            let b0 = rand16.0[4 * k + 2];
            let b1 = rand16.0[4 * k + 3];
            let ha_a = HalfAdder::wire(b, a0, a1);
            let ha_b = HalfAdder::wire(b, b0, b1);
            let a9 = Bus::<9>::new([
                ha_a.sum, ha_a.carry, Signal::GND, Signal::GND, Signal::GND,
                Signal::GND, Signal::GND, Signal::GND, Signal::GND,
            ]);
            let b9 = Bus::<9>::new([
                ha_b.sum, ha_b.carry, Signal::GND, Signal::GND, Signal::GND,
                Signal::GND, Signal::GND, Signal::GND, Signal::GND,
            ]);
            let e_z = wire_mod_sub257(b, a9, b9);
            errs[k] = RegWe::<9>::wire(b, clk, rst_n, en, e_z).q;
        }
        Self { err_z257_q: errs }
    }
}

/// 3. `PolyCompress1b4`: ML-KEM 1-Bit Message Encoder (`0/129`) & Noise-Tolerant Rounding Decoder.
pub struct PolyCompress1b4 {
    pub enc_q: [Bus<9>; 4],
    pub dec_bits_q: Bus<4>,
}

impl PolyCompress1b4 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        msg_bits: Bus<4>,
        noisy_c: [Bus<9>; 4],
    ) -> Self {
        let mut enc_q = [Bus::<9>::constant(0); 4];
        let mut dec_c = [Signal::GND; 4];
        let inv_64 = Bus::<10>::constant((!64u64) & 0x3FF);
        let c192 = Bus::<10>::constant(192);
        for k in 0..4 {
            let e_c = mux2_bus(b, msg_bits.0[k], Bus::<9>::constant(0), Bus::<9>::constant(129));
            enc_q[k] = RegWe::<9>::wire(b, clk, rst_n, en, e_c).q;

            // `64 <= c <= 192` via two 10-bit unsigned comparators:
            let c10 = zext9_to_10(noisy_c[k]);
            let ge_64 = RippleAdder::<10>::wire(b, c10, inv_64, Signal::VDD).cout;
            let inv_c10 = Bus::new(std::array::from_fn(|i| inv(b, c10.0[i])));
            let le_192 = RippleAdder::<10>::wire(b, c192, inv_c10, Signal::VDD).cout;
            dec_c[k] = and2(b, ge_64, le_192);
        }
        let dec_bits_q = RegWe::<4>::wire(b, clk, rst_n, en, Bus::new(dec_c)).q;
        Self { enc_q, dec_bits_q }
    }
}

/// Pure-CMOS 9-bit bus mismatch detector (for SAT proofs).
pub fn wire_bus9_neq(b: &mut CircuitBuilder, a: Bus<9>, c: Bus<9>) -> Signal {
    let d: [Signal; 9] = std::array::from_fn(|i| xor2(b, a.0[i], c.0[i]));
    let o01 = or2(b, d[0], d[1]);
    let o23 = or2(b, d[2], d[3]);
    let o45 = or2(b, d[4], d[5]);
    let o67 = or2(b, d[6], d[7]);
    let o03 = or2(b, o01, o23);
    let o47 = or2(b, o45, o67);
    let o07 = or2(b, o03, o47);
    or2(b, o07, d[8])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ntt_butterfly257_cbd2_and_compress1b_bit_exact() {
        let mut b = CircuitBuilder::new("PqcKyberUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let u = b.input_bus::<9>("u");
        let v = b.input_bus::<9>("v");
        let tw = b.input_bus::<3>("tw");
        let inv_m = b.input("inv_m");
        let rand16 = b.input_bus::<16>("rand16");
        let msg = b.input_bus::<4>("msg");
        let nc: [Bus<9>; 4] = std::array::from_fn(|k| b.input_bus::<9>(&format!("nc{k}")));

        let bf = NttButterfly257::wire(&mut b, clk, rst_n, en, u, v, tw, inv_m);
        let cbd = CbdNoiseSampler4::wire(&mut b, clk, rst_n, en, rand16);
        let pc = PolyCompress1b4::wire(&mut b, clk, rst_n, en, msg, nc);

        b.output_bus("ou_q", bf.out_u_q);
        b.output_bus("ov_q", bf.out_v_q);
        for k in 0..4 {
            b.output_bus(&format!("ez{k}_q"), cbd.err_z257_q[k]);
            b.output_bus(&format!("enc{k}_q"), pc.enc_q[k]);
        }
        b.output_bus("dec_q", pc.dec_bits_q);

        let circ = b.build();
        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&circ).expect("compile PqcKyberUnitTest"),
        );
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        // Verify Fwd -> Inv roundtrip across ALL 8 twiddle shifts (0..=7) including boundary 256!
        let pairs: &[(u16, u16)] = &[(42, 199), (0, 256), (256, 256), (129, 64), (255, 1)];
        for &(uv, vv) in pairs {
            for sh in 0..8u8 {
                sim.set_bus(u, uv as u64);
                sim.set_bus(v, vv as u64);
                sim.set_bus(tw, sh as u64);
                sim.set_input(inv_m, false);
                sim.set_bus(rand16, 0x3C96);
                sim.set_bus(msg, 0b1010);
                let nc_v = [20u16, 145, 63, 192];
                for k in 0..4 {
                    sim.set_bus(nc[k], nc_v[k] as u64);
                }
                tick(&mut sim);

                let fu = (sim.get_bus(bf.out_u_q) & 0x1FF) as u16;
                let fv = (sim.get_bus(bf.out_v_q) & 0x1FF) as u16;
                assert_eq!((fu, fv), ref_ntt_butterfly257(uv, vv, sh, false));

                let (ez_exp, _) = ref_cbd2_sampler4(0x3C96);
                for k in 0..4 {
                    assert_eq!((sim.get_bus(cbd.err_z257_q[k]) & 0x1FF) as u16, ez_exp[k]);
                }
                let (enc_exp, dec_exp) = ref_poly_compress1b4(0b1010, nc_v);
                for k in 0..4 {
                    assert_eq!((sim.get_bus(pc.enc_q[k]) & 0x1FF) as u16, enc_exp[k]);
                }
                assert_eq!((sim.get_bus(pc.dec_bits_q) & 0xF) as u8, dec_exp);

                // Feed forward outputs right back into Inverse mode -> must recover exact (uv, vv)!
                sim.set_bus(u, fu as u64);
                sim.set_bus(v, fv as u64);
                sim.set_input(inv_m, true);
                tick(&mut sim);
                let ru = (sim.get_bus(bf.out_u_q) & 0x1FF) as u16;
                let rv = (sim.get_bus(bf.out_v_q) & 0x1FF) as u16;
                assert_eq!((ru, rv), (uv, vv), "roundtrip failed for ({uv},{vv}) sh={sh}");
            }
        }
    }
}
