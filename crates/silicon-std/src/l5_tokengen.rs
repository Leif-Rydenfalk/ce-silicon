//! Layer 5l: Zero-Multiplier Hardware Autoregressive Token Generator & Sampler (`l5_tokengen.rs`)!
//!
//! Eliminates host CPU involvement from autoregressive LLM decoding using 100% static NMOS/PMOS
//! CMOS transistors (**0 multipliers, 0 dividers, 0 `exp()`/`log()`, 0 LUT ROMs, 0 DSP48E2**):
//!
//! 1. **`Lfsr16Rng`**: Maximal-length 16-bit Fibonacci LFSR (`x^16 + x^14 + x^13 + x^11 + 1`,
//!    period `65,535`, reset-safe `0xACE1` seed via constant XOR offset).
//! 2. **`TempJitterSampler4`**: Zero-multiplier hardware Greedy ArgMax (`temp_sel=00`) +
//!    Shift-Temperature Stochastic Token Sampler (`temp_sel=01/10/11` adds `sext8(nibble << k)`
//!    via `SatResAdd8` + exact signed 8-bit 2-level ArgMax tournament!).
//! 3. **`AutoRegKvCtrl`**: Hardware autoregressive decode FSM tracking `pos_q[3:0]`, auto-generating
//!    `causal_mask[3:0]`, 5-bit CORDIC RoPE position angles `(rope_angle_lo, rope_angle_hi)`,
//!    ring-buffer `kv_slot[1:0]`, and automatic `<EOS>` halt (`halted_q`)!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, mux4_bus, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_attention::SatResAdd8;
use silicon_core::prelude::*;

/// Exact signed 8-bit `a >= b` comparator in pure static CMOS (handles two's-complement overflow!).
fn i8_ge_exact(cir: &mut CircuitBuilder, a: Bus<8>, b: Bus<8>) -> Signal {
    let nb = b.map(|bit| inv(cir, bit));
    let diff = RippleAdder::<8>::wire(cir, a, nb, Signal::VDD).sum;
    let ab_diff = xor2(cir, a.0[7], b.0[7]);
    let ad_diff = xor2(cir, a.0[7], diff.0[7]);
    let ovf = and2(cir, ab_diff, ad_diff);
    let lt = xor2(cir, diff.0[7], ovf);
    inv(cir, lt)
}

/// Exact constant-mask XOR (`v ^ MASK`, zero transistors on 0-bits, single 2T inverter on 1-bits!).
fn xor_const<const W: usize>(cir: &mut CircuitBuilder, v: Bus<W>, mask: u16) -> Bus<W> {
    Bus::<W>::from_fn(|i| {
        if ((mask >> i) & 1) != 0 {
            inv(cir, v.0[i])
        } else {
            v.0[i]
        }
    })
}

/// Exact software reference for 1 step of `Lfsr16Rng` (`x^16 + x^14 + x^13 + x^11 + 1`, reset=`0xACE1`).
#[inline]
pub const fn ref_lfsr16_step(cur: u16) -> u16 {
    let fb = ((cur >> 15) ^ (cur >> 13) ^ (cur >> 12) ^ (cur >> 10)) & 1;
    (cur << 1) | fb
}

/// Exact software reference for `TempJitterSampler4`: returns `(win_id, win_score, eff_logits)`.
#[inline]
pub const fn ref_temp_jitter_sampler4(
    logits: [i8; 4],
    temp_sel: u8,
    rng16: u16,
) -> (u8, i8, [i8; 4]) {
    let mut eff = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let nib = ((rng16 >> (i * 4)) & 0xF) as u8;
        let s4 = (((nib << 4) as i8) >> 4) as i16; // signed [-8, +7]
        let jit: i8 = match temp_sel & 3 {
            0 => 0,
            1 => s4 as i8,
            2 => (s4 << 1) as i8,
            _ => (s4 << 2) as i8,
        };
        eff[i] = logits[i].saturating_add(jit);
        i += 1;
    }
    let (id01, sc01) = if eff[0] >= eff[1] { (0u8, eff[0]) } else { (1u8, eff[1]) };
    let (id23, sc23) = if eff[2] >= eff[3] { (2u8, eff[2]) } else { (3u8, eff[3]) };
    let (win_id, win_sc) = if sc01 >= sc23 { (id01, sc01) } else { (id23, sc23) };
    (win_id, win_sc, eff)
}

/// Exact software reference for `AutoRegKvCtrl` causal mask (`mask[k] = pos >= k`).
#[inline]
pub const fn ref_autoreg_causal_mask(pos: u8) -> u8 {
    let p = pos & 0xF;
    let m0 = 1u8;
    let m1 = if p >= 1 { 2u8 } else { 0u8 };
    let m2 = if p >= 2 { 4u8 } else { 0u8 };
    let m3 = if p >= 3 { 8u8 } else { 0u8 };
    m0 | m1 | m2 | m3
}

silicon_module! {
    /// 16-Bit Maximal-Length Fibonacci LFSR PRNG (`Lfsr16Rng`, period `65,535`, reset seed `0xACE1`)!
    pub module Lfsr16Rng (name = "lfsr16_rng") {
        inputs Lfsr16RngIn {
            clk: Signal,
            rst_n: Signal,
            step_en: Signal,
        }
        outputs Lfsr16RngOut {
            rng16: Bus<16>,
        }
        build(cir, inp) {
            const SEED: u16 = 0xACE1;
            let next_raw = cir.bus::<16>("lfsr_next_raw");
            let state_q = RegWe::<16>::wire(cir, inp.clk, inp.rst_n, inp.step_en, next_raw).q;
            let cur = xor_const::<16>(cir, state_q, SEED);

            // Taps at bits 15, 13, 12, 10 (`x^16 + x^14 + x^13 + x^11 + 1`)
            let x1 = xor2(cir, cur.0[15], cur.0[13]);
            let x2 = xor2(cir, cur.0[12], cur.0[10]);
            let fb = xor2(cir, x1, x2);
            let shifted = Bus::<16>::from_fn(|i| if i == 0 { fb } else { cur.0[i - 1] });
            let next_encoded = xor_const::<16>(cir, shifted, SEED);

            // Clean 4T CMOS feedback buffers into RegWe<16>
            for bit in 0..16 {
                let n = inv(cir, next_encoded.0[bit]);
                cir.pmos(n, Signal::VDD, next_raw.0[bit]);
                cir.nmos(n, Signal::GND, next_raw.0[bit]);
            }

            Lfsr16RngOut { rng16: cur }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier Hardware Greedy ArgMax & Shift-Temperature Token Sampler (`TempJitterSampler4`)!
    ///
    /// - `temp_sel = 00`: Exact Greedy ArgMax (`jitter = 0`)
    /// - `temp_sel = 01/10/11`: Shift-scaled signed 4-bit LFSR jitter (`<< 0/1/2`) added via `SatResAdd8`
    /// - 2-stage signed 8-bit exact comparator tree outputs `(win_id[1:0], win_score[7:0])`!
    pub module TempJitterSampler4 (name = "temp_jitter_sampler4") {
        inputs TempJitterSampler4In {
            l0: Bus<8>,
            l1: Bus<8>,
            l2: Bus<8>,
            l3: Bus<8>,
            temp_sel: Bus<2>,
            rng16: Bus<16>,
        }
        outputs TempJitterSampler4Out {
            win_id: Bus<2>,
            win_score: Bus<8>,
        }
        build(cir, inp) {
            let logits = [inp.l0, inp.l1, inp.l2, inp.l3];
            let mut eff = [Bus::<8>::constant(0); 4];

            for i in 0..4 {
                let base = i * 4;
                let s = inp.rng16.0[base + 3];
                let n_sh0 = Bus::<8>::from_fn(|b| if b < 4 { inp.rng16.0[base + b] } else { s });
                let n_sh1 = Bus::<8>::from_fn(|b| {
                    if b == 0 {
                        Signal::GND
                    } else if b < 5 {
                        inp.rng16.0[base + b - 1]
                    } else {
                        s
                    }
                });
                let n_sh2 = Bus::<8>::from_fn(|b| {
                    if b < 2 {
                        Signal::GND
                    } else if b < 6 {
                        inp.rng16.0[base + b - 2]
                    } else {
                        s
                    }
                });
                let jit = mux4_bus(cir, inp.temp_sel, [Bus::<8>::constant(0), n_sh0, n_sh1, n_sh2]);
                eff[i] = SatResAdd8::wire(cir, logits[i], jit).sum;
            }

            // Stage 1: pairwise exact signed 8-bit max
            let ge01 = i8_ge_exact(cir, eff[0], eff[1]);
            let sc01 = mux2_bus(cir, ge01, eff[1], eff[0]);
            let id01 = mux2_bus(cir, ge01, Bus::<2>::constant(1), Bus::<2>::constant(0));

            let ge23 = i8_ge_exact(cir, eff[2], eff[3]);
            let sc23 = mux2_bus(cir, ge23, eff[3], eff[2]);
            let id23 = mux2_bus(cir, ge23, Bus::<2>::constant(3), Bus::<2>::constant(2));

            // Stage 2: global winner
            let ge_top = i8_ge_exact(cir, sc01, sc23);
            let win_score = mux2_bus(cir, ge_top, sc23, sc01);
            let win_id = mux2_bus(cir, ge_top, id23, id01);

            TempJitterSampler4Out { win_id, win_score }
        }
    }
}

silicon_module! {
    /// Hardware Autoregressive Decode Controller (`AutoRegKvCtrl`)!
    ///
    /// Tracks token position `pos_q[3:0]`, auto-generates `causal_mask[3:0]`, 5-bit CORDIC RoPE
    /// angles `(rope_angle_lo, rope_angle_hi)`, ring-buffer `kv_slot[1:0]`, and halts automatically
    /// when `tok_id == eos_id`!
    pub module AutoRegKvCtrl (name = "autoreg_kv_ctrl") {
        inputs AutoRegKvCtrlIn {
            clk: Signal,
            rst_n: Signal,
            step_tok: Signal,
            tok_id: Bus<2>,
            eos_id: Bus<2>,
        }
        outputs AutoRegKvCtrlOut {
            pos_q: Bus<4>,
            kv_slot: Bus<2>,
            causal_mask: Bus<4>,
            rope_angle_lo: Bus<5>,
            rope_angle_hi: Bus<5>,
            halted_q: Signal,
        }
        build(cir, inp) {
            let pos_next_in = cir.bus::<4>("pos_next_in");
            let pos_we_in = cir.signal("pos_we_in");
            let halt_next_in = cir.signal("halt_next_in");

            let pos_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, pos_we_in, pos_next_in).q;
            let halt_q_bus = RegWe::<1>::wire(
                cir,
                inp.clk,
                inp.rst_n,
                Signal::VDD,
                Bus::new([halt_next_in]),
            )
            .q;
            let halted_q = halt_q_bus.0[0];

            // Detect `tok_id == eos_id`
            let d0 = xor2(cir, inp.tok_id.0[0], inp.eos_id.0[0]);
            let d1 = xor2(cir, inp.tok_id.0[1], inp.eos_id.0[1]);
            let eq0 = inv(cir, d0);
            let eq1 = inv(cir, d1);
            let is_eos = and2(cir, eq0, eq1);
            let step_eos = and2(cir, inp.step_tok, is_eos);
            let next_halt = or2(cir, halted_q, step_eos);

            // Saturating 4-bit position counter (`pos_q + 1`, clamped at 15) while `!halted_q`
            let not_halted = inv(cir, halted_q);
            let not_eos = inv(cir, is_eos);
            let active_step = and2(cir, inp.step_tok, not_halted);
            let pos_inc_en = and2(cir, active_step, not_eos);
            let p_and01 = and2(cir, pos_q.0[0], pos_q.0[1]);
            let p_and23 = and2(cir, pos_q.0[2], pos_q.0[3]);
            let is_max15 = and2(cir, p_and01, p_and23);
            let inc4 = RippleAdder::<4>::wire(cir, pos_q, Bus::<4>::constant(1), Signal::GND).sum;
            let next_pos = mux2_bus(cir, is_max15, inc4, Bus::<4>::constant(15));

            // Clean 4T CMOS feedback buffers
            for bit in 0..4 {
                let n = inv(cir, next_pos.0[bit]);
                cir.pmos(n, Signal::VDD, pos_next_in.0[bit]);
                cir.nmos(n, Signal::GND, pos_next_in.0[bit]);
            }
            let n_we = inv(cir, pos_inc_en);
            cir.pmos(n_we, Signal::VDD, pos_we_in);
            cir.nmos(n_we, Signal::GND, pos_we_in);
            let n_h = inv(cir, next_halt);
            cir.pmos(n_h, Signal::VDD, halt_next_in);
            cir.nmos(n_h, Signal::GND, halt_next_in);

            // Auto-generated Causal Mask: `mask[k] = (pos_q >= k)` for `k in 0..4`!
            let hi_nz = or2(cir, pos_q.0[2], pos_q.0[3]); // pos >= 4
            let lo_nz = or2(cir, pos_q.0[1], pos_q.0[0]);
            let ge1 = or2(cir, hi_nz, lo_nz);
            let ge2 = or2(cir, hi_nz, pos_q.0[1]);
            let ge3 = or2(cir, hi_nz, p_and01);
            let causal_mask = Bus::new([Signal::VDD, ge1, ge2, ge3]);

            // Auto-generated 5-bit CORDIC RoPE angles (fast harmonic + slow harmonic)
            let rope_angle_lo = Bus::new([
                Signal::GND,
                pos_q.0[0],
                pos_q.0[1],
                pos_q.0[2],
                pos_q.0[3],
            ]);
            let rope_angle_hi = Bus::new([
                pos_q.0[0],
                pos_q.0[1],
                pos_q.0[2],
                pos_q.0[3],
                Signal::GND,
            ]);
            let kv_slot = Bus::new([pos_q.0[0], pos_q.0[1]]);

            AutoRegKvCtrlOut {
                pos_q,
                kv_slot,
                causal_mask,
                rope_angle_lo,
                rope_angle_hi,
                halted_q,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfsr16_rng_matches_reference_and_never_locks_on_reset() {
        let mut b = CircuitBuilder::new("lfsr16_test");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let step_en = b.input("step_en");
        let out = Lfsr16Rng::wire(&mut b, clk, rst_n, step_en).rng16;
        b.output_bus("rng16", out);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "Lfsr16Rng ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile Lfsr16Rng"),
        );
        sim.set_input(rst_n, false);
        sim.set_input(step_en, false);
        sim.clock_tick(clk);
        sim.set_input(rst_n, true);
        sim.settle();

        let mut expected: u16 = 0xACE1;
        assert_eq!((sim.get_bus(out) & 0xFFFF) as u16, expected);

        sim.set_input(step_en, true);
        for step in 0..64 {
            sim.settle();
            sim.clock_tick(clk);
            expected = ref_lfsr16_step(expected);
            let got = (sim.get_bus(out) & 0xFFFF) as u16;
            assert_eq!(got, expected, "LFSR16 mismatch at step {step}");
            assert_ne!(got, 0, "LFSR16 hit lockup 0!");
        }
    }

    #[test]
    fn temp_jitter_sampler4_and_autoreg_kv_ctrl_bit_exact() {
        // 1. TempJitterSampler4 across greedy (00) + all 3 shift-temperature regimes (01, 10, 11)
        let mut b = CircuitBuilder::new("sampler4_test");
        let l: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("l{i}")));
        let temp_sel = b.input_bus::<2>("temp_sel");
        let rng16 = b.input_bus::<16>("rng16");
        let u = TempJitterSampler4::wire(&mut b, l[0], l[1], l[2], l[3], temp_sel, rng16);
        b.output_bus("win_id", u.win_id);
        b.output_bus("win_score", u.win_score);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "TempJitterSampler4 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile TempJitterSampler4"),
        );
        let logit_cases: [[i8; 4]; 5] = [
            [-128, 127, -50, 0],
            [10, 10, 12, 11],
            [-40, -10, -80, -5],
            [120, 122, 118, 125],
            [0, 0, 0, 0],
        ];
        for &lv in &logit_cases {
            for temp in 0u8..4 {
                for &rng in &[0xACE1u16, 0x59C3, 0x8F70, 0x7878] {
                    for i in 0..4 {
                        sim.set_bus(l[i], (lv[i] as u8) as u64);
                    }
                    sim.set_bus(temp_sel, temp as u64);
                    sim.set_bus(rng16, rng as u64);
                    sim.settle();
                    let gid = (sim.get_bus(u.win_id) & 3) as u8;
                    let gsc = (sim.get_bus(u.win_score) & 0xFF) as u8 as i8;
                    let (eid, esc, _) = ref_temp_jitter_sampler4(lv, temp, rng);
                    assert_eq!((gid, gsc), (eid, esc), "Sampler mismatch lv={lv:?} T={temp} rng={rng:#x}");
                }
            }
        }

        // 2. AutoRegKvCtrl causal mask progression & <EOS> auto-halt!
        let mut b2 = CircuitBuilder::new("autoreg_test");
        let clk = b2.input("clk");
        let rst_n = b2.input("rst_n");
        let step_tok = b2.input("step_tok");
        let tok_id = b2.input_bus::<2>("tok_id");
        let eos_id = b2.input_bus::<2>("eos_id");
        let ctrl = AutoRegKvCtrl::wire(&mut b2, clk, rst_n, step_tok, tok_id, eos_id);
        b2.output_bus("pos_q", ctrl.pos_q);
        b2.output_bus("causal_mask", ctrl.causal_mask);
        b2.output("halted_q", ctrl.halted_q);
        let cir2 = b2.build();
        assert!(analyze_silicon(&cir2).erc_passed(), "AutoRegKvCtrl ERC failed");

        let mut sim2 = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir2).expect("compile AutoRegKvCtrl"),
        );
        sim2.set_input(rst_n, false);
        sim2.set_input(step_tok, false);
        sim2.set_bus(eos_id, 3); // EOS = token 3
        sim2.clock_tick(clk);
        sim2.set_input(rst_n, true);
        sim2.settle();

        assert_eq!(sim2.get_bus(ctrl.pos_q), 0);
        assert_eq!(sim2.get_bus(ctrl.causal_mask), 0b0001);
        assert!(!sim2.get(ctrl.halted_q));

        // Emit 3 non-EOS tokens (pos: 0 -> 1 -> 2 -> 3, causal_mask: 0001 -> 0011 -> 0111 -> 1111)
        sim2.set_input(step_tok, true);
        for step in 1u8..=3 {
            sim2.set_bus(tok_id, (step - 1) as u64);
            sim2.settle();
            sim2.clock_tick(clk);
            assert_eq!(sim2.get_bus(ctrl.pos_q) as u8, step);
            assert_eq!(sim2.get_bus(ctrl.causal_mask) as u8, ref_autoreg_causal_mask(step));
            assert!(!sim2.get(ctrl.halted_q));
        }

        // Emit <EOS> token 3 -> chip auto-halts and freezes pos_q!
        sim2.set_bus(tok_id, 3);
        sim2.settle();
        sim2.clock_tick(clk);
        assert!(sim2.get(ctrl.halted_q));
        assert_eq!(sim2.get_bus(ctrl.pos_q), 3);

        // Further step_tok clocks stay halted!
        sim2.set_bus(tok_id, 0);
        sim2.settle();
        sim2.clock_tick(clk);
        assert!(sim2.get(ctrl.halted_q));
        assert_eq!(sim2.get_bus(ctrl.pos_q), 3);
    }
}
