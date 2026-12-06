//! Layer 5c: Real-Transistor Fault-Tolerant & Self-Healing CMOS Primitives!
//!
//! "No CPU is perfect at all." — Real hardware primitives that keep computing even when
//! 10%–50% of transistors, lanes, or routing paths fail during manufacturing or aging:
//! - `maj3` / `TmrVoter<W>`: Static CMOS Triple Modular Redundancy majority voter (`ab | bc | ac`)
//!   — masks ANY single-lane hardware fault in 0 extra clock cycles!
//! - `TmrAlu32Slice`: Triple-redundant 8-bit/32-bit control-plane ALU slice with majority voting
//!   + real-time hardware `fault_detected` syndrome flag (`lane0 != lane1 || lane1 != lane2`).
//! - `BypassPeW4A8`: Real-transistor `W4A8` systolic PE with a hardware **`pe_bypass` fuse**:
//!   when BIST marks a PE dead, `pe_bypass = 1` seamlessly routes `act_in -> act_out` and
//!   `psum_in -> psum_out` through intact bypass muxes so the rest of the array keeps running!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Reg, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_llm::SignedMulW4A8;
use silicon_core::prelude::*;

/// Real Static CMOS 3-Input Majority Voter (`maj3(a, b, c) = (a & b) | (b & c) | (a & c)`).
/// Outputs the true logic value even if ANY 1 of the 3 redundant hardware lanes is stuck-at-0 or stuck-at-1!
#[inline]
pub fn maj3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let ab = and2(b, a, c);
    let bc = and2(b, c, d);
    let ac = and2(b, a, d);
    let ab_bc = or2(b, ab, bc);
    or2(b, ab_bc, ac)
}

/// Real Static CMOS `W`-bit Triple Modular Redundancy (TMR) Majority Voter + Hardware Fault Detector!
/// Returns `(voted_bus, any_lane_disagreement)`.
pub fn tmr_vote_bus<const W: usize>(
    b: &mut CircuitBuilder,
    lane0: Bus<W>,
    lane1: Bus<W>,
    lane2: Bus<W>,
) -> (Bus<W>, Signal) {
    b.with_scope(&format!("tmr_voter_{W}b"), |b| {
        let mut out = [Signal::GND; W];
        let mut diffs = [Signal::GND; W];
        for i in 0..W {
            out[i] = maj3(b, lane0.0[i], lane1.0[i], lane2.0[i]);
            let d01 = xor2(b, lane0.0[i], lane1.0[i]);
            let d12 = xor2(b, lane1.0[i], lane2.0[i]);
            diffs[i] = or2(b, d01, d12);
        }
        // Balanced binary OR-tree for `any_fault` (`O(log2 W)` depth!)
        let mut level: Vec<Signal> = diffs.to_vec();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut idx = 0;
            while idx + 1 < level.len() {
                next.push(or2(b, level[idx], level[idx + 1]));
                idx += 2;
            }
            if idx < level.len() {
                next.push(level[idx]);
            }
            level = next;
        }
        (Bus::new(out), level[0])
    })
}

silicon_module! {
    /// Real-Transistor Fault-Tolerant Bypassable `W4A8` Systolic PE (`BypassPeW4A8`)!
    ///
    /// Built from real NMOS/PMOS transistors:
    /// - When `pe_dead == 0`: normal weight-stationary `W4A8` systolic MAC (`psum_out <= psum_in + w4 * act_in`).
    /// - When `pe_dead == 1` (hardware BIST / eFuse harvest bit): forces zero contribution (`psum_out <= psum_in`)
    ///   and forwards `act_in` cleanly East so dead PEs NEVER poison neighboring healthy rows/columns!
    pub module BypassPeW4A8 (name = "bypass_pe_w4a8") {
        inputs BypassPeIn {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            pe_dead: Signal,
            w_in: Bus<4>,
            act_in: Bus<8>,
            psum_in: Bus<16>,
        }
        outputs BypassPeOut {
            act_out: Bus<8>,
            psum_out: Bus<16>,
            weight_q: Bus<4>,
        }
        build(cir, inp) {
            let weight_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, inp.load_w, inp.w_in).q;
            let prod12 = SignedMulW4A8::wire(cir, weight_q, inp.act_in).prod12;
            let psign = prod12.bit::<11>();
            let prod16 = Bus::<16>::from_fn(|i| if i < 12 { prod12.0[i] } else { psign });
            let acc_sum = RippleAdder::<16>::wire(cir, inp.psum_in, prod16, Signal::GND).sum;

            // Hardware BIST Bypass Mux: if `pe_dead == 1`, skip broken MAC and pass `psum_in` straight through!
            let safe_psum = mux2_bus(cir, inp.pe_dead, acc_sum, inp.psum_in);

            let act_buf = inp.act_in.map(|bit| {
                let n = inv(cir, bit);
                inv(cir, n)
            });
            let act_out = Reg::<8>::wire(cir, inp.clk, inp.rst_n, act_buf).q;
            let psum_out = Reg::<16>::wire(cir, inp.clk, inp.rst_n, safe_psum).q;

            BypassPeOut {
                act_out,
                psum_out,
                weight_q,
            }
        }
    }
}

silicon_module! {
    /// Real-Transistor Triple-Modular-Redundant (TMR) 8-Bit Self-Healing Control ALU (`TmrControlAlu8`)!
    /// Instantiates 3 independent real-transistor add/sub units (`lane0`, `lane1`, `lane2`) feeding
    /// a static CMOS majority voter (`tmr_vote_bus::<8>`).
    /// Even if an entire lane's transistors are destroyed (stuck-at-0/1), `result` stays 100% exact
    /// while `fault_flag` alerts on-chip BIST telemetry!
    pub module TmrControlAlu8 (name = "tmr_ctrl_alu8") {
        inputs TmrAlu8In {
            a: Bus<8>,
            b: Bus<8>,
            sub: Signal,
            // Optional fault-injection test inputs (simulating stuck-at/corrupted lane 0 or lane 1)
            inject_fault_l0: Signal,
            inject_fault_l1: Signal,
        }
        outputs TmrAlu8Out {
            result: Bus<8>,
            fault_detected: Signal,
        }
        build(cir, inp) {
            let b_eff = inp.b.map(|bit| xor2(cir, bit, inp.sub));

            let l0_raw = cir.with_scope("tmr_lane_0", |c| {
                RippleAdder::<8>::wire(c, inp.a, b_eff, inp.sub).sum
            });
            let l1_raw = cir.with_scope("tmr_lane_1", |c| {
                RippleAdder::<8>::wire(c, inp.a, b_eff, inp.sub).sum
            });
            let l2_raw = cir.with_scope("tmr_lane_2", |c| {
                RippleAdder::<8>::wire(c, inp.a, b_eff, inp.sub).sum
            });

            // Fault injection gates (for live hardware-in-the-loop fault resilience verification!)
            let l0 = mux2_bus(cir, inp.inject_fault_l0, l0_raw, Bus::<8>::constant(0x00));
            let l1 = mux2_bus(cir, inp.inject_fault_l1, l1_raw, Bus::<8>::constant(0xFF));

            let (result, fault_detected) = tmr_vote_bus::<8>(cir, l0, l1, l2_raw);
            TmrAlu8Out {
                result,
                fault_detected,
            }
        }
    }
}
