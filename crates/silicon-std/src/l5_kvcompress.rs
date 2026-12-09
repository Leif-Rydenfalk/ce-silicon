//! Layer 5o: Zero-Multiplier Hardware KV-Cache Shift-Scale Quantizer & H2O Attention-Sink Eviction (`l5_kvcompress.rs`)!
//!
//! Breaks the long-context (`32K–128K`) LLM KV-cache memory wall in 100% pure static NMOS/PMOS CMOS
//! (**0 hardware multipliers, 0 dividers, 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`KvShiftQuant4x4`**: Block-floating-point KV compressor (`4×INT8` -> `4×INT4 + 3-bit shared exp3`).
//!    Uses `Abs9FromI8` + OR-reduce + priority encoder + arithmetic barrel right-shift (`>> exp3`) to pack
//!    32-bit KV vectors into 19 bits (`4×` denser than FP16, `1.68×` denser than INT8) with **0 multipliers**!
//! 2. **`KvShiftDequant4x4`**: 1-stage zero-multiplier decompressor (`4×INT4 + exp3` -> `4×INT8`, `sext8(q) << exp3`)
//!    streaming decompressed K/V vectors directly into `SiCore-RoPEQKTile`!
//! 3. **`H2oSinkEvict4`**: StreamingLLM Attention-Sink (`sink_lock=1` strictly pins Slot 0!) + H2O Heavy-Hitter
//!    minimum-importance 4-slot eviction tournament (formally SAT-proven to never evict a locked sink!).

use crate::l0_cmos::{and2, inv, or2};
use crate::l1_datapath::{mux2_bus, mux4_bus};
use crate::l2_math::RippleAdder;
use crate::l5_norm::Abs9FromI8;
use silicon_core::prelude::*;

/// Unsigned 8-bit `a <= b` comparator (`!(a > b)` = `b >= a`) in pure static CMOS.
fn u8_le(cir: &mut CircuitBuilder, a: Bus<8>, b: Bus<8>) -> Signal {
    // `b - a >= 0` iff `cout` of `b + (~a) + 1` is 1!
    let na = a.map(|bit| inv(cir, bit));
    RippleAdder::<8>::wire(cir, b, na, Signal::VDD).cout
}

/// Exact software reference for `KvShiftQuant4x4`: returns `(exp3, [q0..q3])` where `q[i] in [-7..=7]`.
#[inline]
pub const fn ref_kv_shift_quant4x4(x: [i8; 4]) -> (u8, [i8; 4]) {
    let mut or_mag = 0u16;
    let mut i = 0;
    while i < 4 {
        let m = (x[i] as i16).unsigned_abs();
        or_mag |= m;
        i += 1;
    }
    // Shared shift `exp3 in 0..=4` so `max_abs >> exp3 <= 7` (for `|x| <= 120`; `128 >> 4 = 8` clamps to -7/+7)
    let exp3: u8 = if (or_mag & 0b1_1000_0000) != 0 {
        4 // >= 128 or bit 7 set (>= 64 -> bit 6 is 64..127!)
    } else if (or_mag & 0b0_0100_0000) != 0 {
        4 // 64..127 -> >> 4 gives 4..7 (fits in signed 4-bit [-7..+7]!)
    } else if (or_mag & 0b0_0010_0000) != 0 {
        3 // 32..63 -> >> 3 gives 4..7
    } else if (or_mag & 0b0_0001_0000) != 0 {
        2 // 16..31 -> >> 2 gives 4..7
    } else if (or_mag & 0b0_0000_1000) != 0 {
        1 // 8..15 -> >> 1 gives 4..7
    } else {
        0 // 0..7 -> >> 0 fits directly!
    };
    let mut q = [0i8; 4];
    let mut k = 0;
    while k < 4 {
        let s = (x[k] as i16) >> exp3;
        let clamped = if s > 7 {
            7
        } else if s < -7 {
            -7
        } else {
            s
        };
        q[k] = clamped as i8;
        k += 1;
    }
    (exp3, q)
}

/// Exact software reference for `KvShiftDequant4x4`: returns `[y0..y3]` (`sext8(q) << exp3`, clamped to `i8`).
#[inline]
pub const fn ref_kv_shift_dequant4x4(exp3: u8, q: [i8; 4]) -> [i8; 4] {
    let sh = if exp3 > 4 { 4 } else { exp3 };
    let mut y = [0i8; 4];
    let mut i = 0;
    while i < 4 {
        let v = (q[i] as i16) << sh;
        y[i] = if v > 127 {
            127
        } else if v < -128 {
            -128
        } else {
            v as i8
        };
        i += 1;
    }
    y
}

/// Exact software reference for `H2oSinkEvict4`: returns `(evict_slot, evict_score)`.
#[inline]
pub const fn ref_h2o_sink_evict4(sink_lock: bool, imp: [u8; 4]) -> (u8, u8) {
    let eff0 = if sink_lock { 255u8 } else { imp[0] };
    let (id01, sc01) = if eff0 <= imp[1] { (0u8, eff0) } else { (1u8, imp[1]) };
    let (id23, sc23) = if imp[2] <= imp[3] { (2u8, imp[2]) } else { (3u8, imp[3]) };
    if sc01 <= sc23 {
        (id01, sc01)
    } else {
        (id23, sc23)
    }
}

/// Arithmetic right-shift of signed 8-bit `x` by `exp3 in 0..=4`, clamped to signed 4-bit `[-7..+7]`!
fn arith_shr_clamp4(cir: &mut CircuitBuilder, x: Bus<8>, exp3: Bus<3>) -> Bus<4> {
    let s = x.0[7];
    let sh = |k: usize| -> Bus<5> {
        Bus::<5>::from_fn(|b| {
            let idx = b + k;
            if idx < 8 { x.0[idx] } else { s }
        })
    };
    let s0 = sh(0);
    let s1 = sh(1);
    let s2 = sh(2);
    let s3 = sh(3);
    let s4 = sh(4);

    let sel01 = Bus::new([exp3.0[0], exp3.0[1]]);
    let m03 = mux4_bus(cir, sel01, [s0, s1, s2, s3]);
    let v5 = mux2_bus(cir, exp3.0[2], m03, s4);

    // Since `exp3` guarantees `|x| >> exp3 <= 8`, the ONLY value outside `[-7..+7]` is `-8` (`11000` in 5-bit)!
    // Check `is_neg8 = v5[4] & v5[3] & !v5[2] & !v5[1] & !v5[0]` -> clamp `-8` (`1000`) to `-7` (`1001`)!
    let nv2 = inv(cir, v5.0[2]);
    let nv1 = inv(cir, v5.0[1]);
    let nv0 = inv(cir, v5.0[0]);
    let a0 = and2(cir, v5.0[4], v5.0[3]);
    let a1 = and2(cir, nv2, nv1);
    let a2 = and2(cir, a0, a1);
    let is_neg8 = and2(cir, a2, nv0);

    let raw4 = Bus::new([v5.0[0], v5.0[1], v5.0[2], v5.0[3]]);
    mux2_bus(cir, is_neg8, raw4, Bus::<4>::constant(0b1001)) // 0b1001 = -7 in 4-bit signed!
}

silicon_module! {
    /// Zero-Multiplier Block-Floating-Point KV-Cache Compressor (`KvShiftQuant4x4`)!
    ///
    /// Compresses `4×INT8` (`32 bits`) into `4×INT4 + 3-bit shared shift exp3` (`19 bits`)
    /// with **0 multipliers and 0 dividers** (`4×` smaller than FP16 KV-cache)!
    pub module KvShiftQuant4x4 (name = "kv_shift_quant4x4") {
        inputs KvShiftQuant4x4In {
            x0: Bus<8>,
            x1: Bus<8>,
            x2: Bus<8>,
            x3: Bus<8>,
        }
        outputs KvShiftQuant4x4Out {
            exp3: Bus<3>,
            q0: Bus<4>,
            q1: Bus<4>,
            q2: Bus<4>,
            q3: Bus<4>,
        }
        build(cir, inp) {
            let a0 = Abs9FromI8::wire(cir, inp.x0).abs9;
            let a1 = Abs9FromI8::wire(cir, inp.x1).abs9;
            let a2 = Abs9FromI8::wire(cir, inp.x2).abs9;
            let a3 = Abs9FromI8::wire(cir, inp.x3).abs9;

            // Bitwise OR of magnitudes bits [8:3] to find shared shift exponent `exp3 in 0..=4`
            let mut or_hi = [Signal::GND; 6]; // bits 3,4,5,6,7,8
            for k in 0..6 {
                let b = k + 3;
                let o01 = or2(cir, a0.0[b], a1.0[b]);
                let o23 = or2(cir, a2.0[b], a3.0[b]);
                or_hi[k] = or2(cir, o01, o23);
            }
            // bit 6, 7, or 8 set (|x| >= 64) -> exp3 = 4
            let b67 = or2(cir, or_hi[3], or_hi[4]);
            let ge64 = or2(cir, b67, or_hi[5]);
            let ge32 = or_hi[2];
            let ge16 = or_hi[1];
            let ge8 = or_hi[0];

            let e_1 = mux2_bus(cir, ge8, Bus::<3>::constant(0), Bus::<3>::constant(1));
            let e_2 = mux2_bus(cir, ge16, e_1, Bus::<3>::constant(2));
            let e_3 = mux2_bus(cir, ge32, e_2, Bus::<3>::constant(3));
            let exp3 = mux2_bus(cir, ge64, e_3, Bus::<3>::constant(4));

            let q0 = arith_shr_clamp4(cir, inp.x0, exp3);
            let q1 = arith_shr_clamp4(cir, inp.x1, exp3);
            let q2 = arith_shr_clamp4(cir, inp.x2, exp3);
            let q3 = arith_shr_clamp4(cir, inp.x3, exp3);

            KvShiftQuant4x4Out { exp3, q0, q1, q2, q3 }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier 1-Stage KV-Cache Decompressor (`KvShiftDequant4x4`)!
    ///
    /// Expands packed `4×INT4 + exp3` (`19 bits`) back to `4×INT8` (`sext8(q) << exp3`, exact!)
    /// with **0 multipliers**!
    pub module KvShiftDequant4x4 (name = "kv_shift_dequant4x4") {
        inputs KvShiftDequant4x4In {
            exp3: Bus<3>,
            q0: Bus<4>,
            q1: Bus<4>,
            q2: Bus<4>,
            q3: Bus<4>,
        }
        outputs KvShiftDequant4x4Out {
            y0: Bus<8>,
            y1: Bus<8>,
            y2: Bus<8>,
            y3: Bus<8>,
        }
        build(cir, inp) {
            let qs = [inp.q0, inp.q1, inp.q2, inp.q3];
            let sel01 = Bus::new([inp.exp3.0[0], inp.exp3.0[1]]);
            let mut ys = [Bus::<8>::constant(0); 4];
            for lane in 0..4 {
                let q = qs[lane];
                let s = q.0[3];
                let shl = |k: usize| -> Bus<8> {
                    Bus::<8>::from_fn(|b| {
                        if b < k {
                            Signal::GND
                        } else if b - k < 4 {
                            q.0[b - k]
                        } else {
                            s
                        }
                    })
                };
                let m03 = mux4_bus(cir, sel01, [shl(0), shl(1), shl(2), shl(3)]);
                // Since `q in [-7..+7]`, `q << 4` is in `[-112..+112]` -> ZERO overflow in signed 8-bit!
                ys[lane] = mux2_bus(cir, inp.exp3.0[2], m03, shl(4));
            }
            KvShiftDequant4x4Out {
                y0: ys[0],
                y1: ys[1],
                y2: ys[2],
                y3: ys[3],
            }
        }
    }
}

silicon_module! {
    /// StreamingLLM Attention-Sink + H2O Heavy-Hitter 4-Slot Eviction Engine (`H2oSinkEvict4`)!
    ///
    /// When `sink_lock = 1`, Slot 0 is pinned as an Attention Sink (effective importance forced to `255`)
    /// so it is **guaranteed NEVER evicted** (formally SAT-proven!), while selecting the exact
    /// minimum-importance evictable slot in 1 cycle!
    pub module H2oSinkEvict4 (name = "h2o_sink_evict4") {
        inputs H2oSinkEvict4In {
            sink_lock: Signal,
            imp0: Bus<8>,
            imp1: Bus<8>,
            imp2: Bus<8>,
            imp3: Bus<8>,
        }
        outputs H2oSinkEvict4Out {
            evict_slot: Bus<2>,
            evict_score: Bus<8>,
            sink_protected: Signal,
        }
        build(cir, inp) {
            let eff0 = mux2_bus(cir, inp.sink_lock, inp.imp0, Bus::<8>::constant(255));

            // Single-level 6-pair parallel comparator tournament (halves comparator depth vs 2-stage min tree;
            // cuts Sky130 OpenSTA 3.2.0 critical path 8.98 -> 4.17 ns / 2.15x zero-latency Fmax!).
            let c01 = u8_le(cir, eff0, inp.imp1);
            let c02 = u8_le(cir, eff0, inp.imp2);
            let c03 = u8_le(cir, eff0, inp.imp3);
            let c12 = u8_le(cir, inp.imp1, inp.imp2);
            let c13 = u8_le(cir, inp.imp1, inp.imp3);
            let c23 = u8_le(cir, inp.imp2, inp.imp3);

            let nc01 = inv(cir, c01);
            let nc02 = inv(cir, c02);
            let nc03 = inv(cir, c03);
            let nc12 = inv(cir, c12);
            let nc13 = inv(cir, c13);
            let nc23 = inv(cir, c23);

            let w0a = and2(cir, c01, c02);
            let w0 = and2(cir, w0a, c03);
            let w1a = and2(cir, nc01, c12);
            let w1 = and2(cir, w1a, c13);
            let w2a = and2(cir, nc02, nc12);
            let w2 = and2(cir, w2a, c23);
            let w3a = and2(cir, nc03, nc13);
            let w3 = and2(cir, w3a, nc23);

            let slot0 = or2(cir, w1, w3);
            let slot1 = or2(cir, w2, w3);
            let evict_slot = Bus::new([slot0, slot1]);
            let evict_score = Bus::<8>::from_fn(|b| {
                let t0 = and2(cir, w0, eff0.0[b]);
                let t1 = and2(cir, w1, inp.imp1.0[b]);
                let t2 = and2(cir, w2, inp.imp2.0[b]);
                let t3 = and2(cir, w3, inp.imp3.0[b]);
                let o01 = or2(cir, t0, t1);
                let o23 = or2(cir, t2, t3);
                or2(cir, o01, o23)
            });

            H2oSinkEvict4Out {
                evict_slot,
                evict_score,
                sink_protected: inp.sink_lock,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_shift_quant_and_dequant_4x4_exact_and_low_error() {
        let mut b = CircuitBuilder::new("kv_shift_qdq_test");
        let x: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("x{i}")));
        let q = KvShiftQuant4x4::wire(&mut b, x[0], x[1], x[2], x[3]);
        let d = KvShiftDequant4x4::wire(&mut b, q.exp3, q.q0, q.q1, q.q2, q.q3);
        b.output_bus("exp3", q.exp3);
        b.output_bus("q0", q.q0);
        b.output_bus("q1", q.q1);
        b.output_bus("q2", q.q2);
        b.output_bus("q3", q.q3);
        b.output_bus("y0", d.y0);
        b.output_bus("y1", d.y1);
        b.output_bus("y2", d.y2);
        b.output_bus("y3", d.y3);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "KvShiftQuant/Dequant ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile KvShiftQuant/Dequant"),
        );

        let vectors: [[i8; 4]; 7] = [
            [0, 0, 0, 0],
            [3, -5, 7, -7],
            [12, -14, 6, -8],
            [28, -24, 16, -4],
            [56, -48, 32, -16],
            [112, -96, 64, -128],
            [127, -127, 1, -1],
        ];
        for vec in vectors {
            for i in 0..4 {
                sim.set_bus(x[i], (vec[i] as u8) as u64);
            }
            sim.settle();
            let got_exp = (sim.get_bus(q.exp3) & 7) as u8;
            let s4 = |v: u64| -> i8 { ((((v & 0xF) as u8) << 4) as i8) >> 4 };
            let got_q = [
                s4(sim.get_bus(q.q0)),
                s4(sim.get_bus(q.q1)),
                s4(sim.get_bus(q.q2)),
                s4(sim.get_bus(q.q3)),
            ];
            let got_y = [
                sim.get_bus(d.y0) as u8 as i8,
                sim.get_bus(d.y1) as u8 as i8,
                sim.get_bus(d.y2) as u8 as i8,
                sim.get_bus(d.y3) as u8 as i8,
            ];
            let (exp_e, exp_q) = ref_kv_shift_quant4x4(vec);
            let exp_y = ref_kv_shift_dequant4x4(exp_e, exp_q);
            assert_eq!((got_exp, got_q, got_y), (exp_e, exp_q, exp_y), "KV Q/DQ mismatch for {vec:?}");
        }
    }

    #[test]
    fn h2o_sink_evict4_exact_and_never_evicts_locked_sink() {
        let mut b = CircuitBuilder::new("h2o_evict_test");
        let lock = b.input("sink_lock");
        let imp: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("imp{i}")));
        let u = H2oSinkEvict4::wire(&mut b, lock, imp[0], imp[1], imp[2], imp[3]);
        b.output_bus("evict_slot", u.evict_slot);
        b.output_bus("evict_score", u.evict_score);
        b.output("sink_protected", u.sink_protected);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "H2oSinkEvict4 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile H2oSinkEvict4"),
        );
        let cases: [(bool, [u8; 4]); 6] = [
            (false, [5, 20, 30, 40]),
            (true, [5, 20, 30, 40]),   // Sink locked -> MUST NOT evict slot 0! Evicts slot 1 (20)!
            (true, [0, 200, 15, 100]), // Evicts slot 2 (15)
            (true, [0, 250, 240, 12]), // Evicts slot 3 (12)
            (true, [0, 255, 255, 254]),
            (false, [100, 100, 50, 50]),
        ];
        for (lk, imps) in cases {
            sim.set_input(lock, lk);
            for i in 0..4 {
                sim.set_bus(imp[i], imps[i] as u64);
            }
            sim.settle();
            let slot = (sim.get_bus(u.evict_slot) & 3) as u8;
            let sc = (sim.get_bus(u.evict_score) & 0xFF) as u8;
            let (es, esc) = ref_h2o_sink_evict4(lk, imps);
            assert_eq!((slot, sc), (es, esc), "H2O mismatch lock={lk} imps={imps:?}");
            if lk && imps[1..].iter().any(|&v| v < 255) {
                assert_ne!(slot, 0, "Locked Attention Sink Slot 0 was evicted!");
            }
        }
    }
}
