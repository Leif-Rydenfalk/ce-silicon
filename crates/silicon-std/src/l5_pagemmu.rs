//! Layer 5r: Zero-Multiplier RadixAttention KV Page MMU, Zero-Skip Compactor & Continuous-Batching Scheduler (`l5_pagemmu.rs`)!
//!
//! Eliminates host CPU vLLM/SGLang scheduling bubbles and zero-activation DRAM waste in 100% pure
//! static NMOS/PMOS CMOS (**0 hardware multipliers, 0 dividers, 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`ZeroSkipPack4`**: 1-cycle combinational 4-lane INT8 sparse activation/weight compactor!
//!    Detects non-zero lanes (`nz_mask[3:0]`, `nz_count[2:0]`), packs all non-zero bytes contiguously
//!    left into `out[0..4]` (tail zero-filled) while preserving exact lane order + emitting `src_idx[0..4]`!
//! 2. **`RadixPrefixCam4`**: 4-entry fully-associative 1-cycle RadixAttention / PagedAttention KV
//!    Prefix-Cache CAM! Stores `(valid, prefix_hash[7:0], phys_page[5:0])`; on lookup, returns
//!    `cam_hit`, `hit_slot[1:0]`, and `hit_phys_page[5:0]` in 1 clock cycle (deduplicating shared
//!    system-prompt KV pages across concurrent users!).
//! 3. **`ContBatchSched4`**: 4-slot continuous-batching hardware request scheduler! Tracks
//!    `active_q[4]`, `is_prefill_q[4]`, and `rem_toks_q[4][4]`; admits new requests into the first
//!    free slot (`admit_en`), schedules decode-first (`sched_valid`, `sched_slot[1:0]`, `sched_is_decode`),
//!    decrements `rem_toks_q` on `step_done`, and auto-retires completed slots (`retire_pulse`)!

use crate::l0_cmos::{and2, inv, mux2, or2, xor2};
use crate::l1_datapath::{mux2_bus, mux4_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for `ZeroSkipPack4`:
/// returns `(nz_mask, nz_count, compacted_vals[4], src_idx[4])`.
#[inline]
pub const fn ref_zero_skip_pack4(x: [u8; 4]) -> (u8, u8, [u8; 4], [u8; 4]) {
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

/// Pure-CMOS 8-bit non-zero detector (`x != 0`).
fn nz8(b: &mut CircuitBuilder, x: Bus<8>) -> Signal {
    let o01 = or2(b, x.0[0], x.0[1]);
    let o23 = or2(b, x.0[2], x.0[3]);
    let o45 = or2(b, x.0[4], x.0[5]);
    let o67 = or2(b, x.0[6], x.0[7]);
    let o03 = or2(b, o01, o23);
    let o47 = or2(b, o45, o67);
    or2(b, o03, o47)
}

/// Pure-CMOS 8-bit equality comparator (`a == c`).
fn eq8(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let mut e = [Signal::GND; 8];
    for i in 0..8 {
        let d = xor2(b, a.0[i], c.0[i]);
        e[i] = inv(b, d);
    }
    let a01 = and2(b, e[0], e[1]);
    let a23 = and2(b, e[2], e[3]);
    let a45 = and2(b, e[4], e[5]);
    let a67 = and2(b, e[6], e[7]);
    let a03 = and2(b, a01, a23);
    let a47 = and2(b, a45, a67);
    and2(b, a03, a47)
}

/// Pure-CMOS 4-bit non-zero detector (`x != 0`).
fn nz4(b: &mut CircuitBuilder, x: Bus<4>) -> Signal {
    let o01 = or2(b, x.0[0], x.0[1]);
    let o23 = or2(b, x.0[2], x.0[3]);
    or2(b, o01, o23)
}

silicon_module! {
    /// 1-Cycle Pure-CMOS 4-Lane Sparse Activation/Weight Zero-Skip Compactor (`ZeroSkipPack4`).
    ///
    /// Packs all non-zero bytes of `[x0, x1, x2, x3]` contiguously left into `[y0, y1, y2, y3]`
    /// preserving order, zero-fills trailing slots, and emits `nz_mask`, `nz_count`, and `idx0..idx3`.
    pub module ZeroSkipPack4 (name = "zero_skip_pack4") {
        inputs ZeroSkipPack4In {
            x0: Bus<8>,
            x1: Bus<8>,
            x2: Bus<8>,
            x3: Bus<8>,
        }
        outputs ZeroSkipPack4Out {
            nz_mask: Bus<4>,
            nz_count: Bus<3>,
            y0: Bus<8>,
            y1: Bus<8>,
            y2: Bus<8>,
            y3: Bus<8>,
            idx0: Bus<2>,
            idx1: Bus<2>,
            idx2: Bus<2>,
            idx3: Bus<2>,
        }
        build(b, inp) {
            let z0 = nz8(b, inp.x0);
            let z1 = nz8(b, inp.x1);
            let z2 = nz8(b, inp.x2);
            let z3 = nz8(b, inp.x3);

            // Popcount of 4 non-zero bits: exact 3-bit sum `(z0 + z1) + (z2 + z3)`
            let s01_0 = xor2(b, z0, z1);
            let s01_1 = and2(b, z0, z1);
            let s23_0 = xor2(b, z2, z3);
            let s23_1 = and2(b, z2, z3);
            let cnt = RippleAdder::<3>::wire(
                b,
                Bus::new([s01_0, s01_1, Signal::GND]),
                Bus::new([s23_0, s23_1, Signal::GND]),
                Signal::GND,
            )
            .sum;

            // Prefix-ranked compaction via exact 2-stage butterfly / rank-select network:
            // Stage A: compact pair (0,1) -> (a0, a1) with valid (va0, va1) and idx (ia0, ia1)
            let a0 = mux2_bus(b, z0, inp.x1, inp.x0);
            let ia0 = mux2_bus(b, z0, Bus::<2>::constant(1), Bus::<2>::constant(0));
            let va0 = or2(b, z0, z1);

            let va1 = and2(b, z0, z1);
            let a1 = mux2_bus(b, va1, Bus::<8>::constant(0), inp.x1);
            let ia1 = mux2_bus(b, va1, Bus::<2>::constant(0), Bus::<2>::constant(1));

            // Stage A: compact pair (2,3) -> (b0, b1) with valid (vb0, vb1) and idx (ib0, ib1)
            let b0 = mux2_bus(b, z2, inp.x3, inp.x2);
            let ib0 = mux2_bus(b, z2, Bus::<2>::constant(3), Bus::<2>::constant(2));
            let vb0 = or2(b, z2, z3);

            let vb1 = and2(b, z2, z3);
            let b1 = mux2_bus(b, vb1, Bus::<8>::constant(0), inp.x3);
            let ib1 = mux2_bus(b, vb1, Bus::<2>::constant(0), Bus::<2>::constant(3));

            // Stage B: merge left pair (count_L in {0,1,2}) with right pair (b0, b1):
            //   count_L == 0 (!va0):         y = [b0, b1,  0,  0]
            //   count_L == 1 (va0 && !va1):  y = [a0, b0, b1,  0]
            //   count_L == 2 (va1):          y = [a0, a1, b0, b1]
            let y0 = mux2_bus(b, va0, b0, a0);
            let idx0_raw = mux2_bus(b, va0, ib0, ia0);
            let y0_valid = or2(b, va0, vb0);
            let idx0 = mux2_bus(b, y0_valid, Bus::<2>::constant(0), idx0_raw);

            // y1: if va1 -> a1; else if va0 -> b0; else -> b1
            let y1_not_va1 = mux2_bus(b, va0, b1, b0);
            let idx1_not_va1 = mux2_bus(b, va0, ib1, ib0);
            let y1 = mux2_bus(b, va1, y1_not_va1, a1);
            let idx1_raw = mux2_bus(b, va1, idx1_not_va1, ia1);
            let y1_valid = or2(b, cnt.0[1], cnt.0[2]); // count >= 2
            let idx1 = mux2_bus(b, y1_valid, Bus::<2>::constant(0), idx1_raw);

            // y2: if va1 -> b0; else if va0 -> b1; else -> 0
            let y2_not_va1 = mux2_bus(b, va0, Bus::<8>::constant(0), b1);
            let idx2_not_va1 = mux2_bus(b, va0, Bus::<2>::constant(0), ib1);
            let y2 = mux2_bus(b, va1, y2_not_va1, b0);
            let idx2_raw = mux2_bus(b, va1, idx2_not_va1, ib0);
            let c0_and_c1 = and2(b, cnt.0[0], cnt.0[1]);
            let y2_valid = or2(b, cnt.0[2], c0_and_c1); // count >= 3
            let idx2 = mux2_bus(b, y2_valid, Bus::<2>::constant(0), idx2_raw);

            // y3: if va1 -> b1; else -> 0
            let y3 = mux2_bus(b, va1, Bus::<8>::constant(0), b1);
            let idx3_raw = mux2_bus(b, va1, Bus::<2>::constant(0), ib1);
            let y3_valid = cnt.0[2]; // count == 4
            let idx3 = mux2_bus(b, y3_valid, Bus::<2>::constant(0), idx3_raw);

            ZeroSkipPack4Out {
                nz_mask: Bus::new([z0, z1, z2, z3]),
                nz_count: cnt,
                y0,
                y1,
                y2,
                y3,
                idx0,
                idx1,
                idx2,
                idx3,
            }
        }
    }
}

silicon_module! {
    /// 4-Entry 1-Cycle Fully-Associative RadixAttention Prefix-Cache KV CAM (`RadixPrefixCam4`).
    ///
    /// Deduplicates shared system-prompt KV blocks across concurrent users in 1 cycle (`0` multipliers).
    pub module RadixPrefixCam4 (name = "radix_prefix_cam4") {
        inputs RadixPrefixCam4In {
            clk: Signal,
            rst_n: Signal,
            insert_en: Signal,
            insert_slot: Bus<2>,
            insert_hash: Bus<8>,
            insert_phys_page: Bus<6>,
            lookup_hash: Bus<8>,
        }
        outputs RadixPrefixCam4Out {
            cam_hit: Signal,
            hit_slot: Bus<2>,
            hit_phys_page: Bus<6>,
            valid_mask_q: Bus<4>,
        }
        build(b, inp) {
            let slot_oh = Decoder2::wire(b, inp.insert_slot).one_hot;
            let mut valid_q = [Signal::GND; 4];
            let mut hash_q = [Bus::<8>::constant(0); 4];
            let mut page_q = [Bus::<6>::constant(0); 4];
            let mut match_s = [Signal::GND; 4];

            for s in 0..4 {
                let we = and2(b, inp.insert_en, slot_oh.0[s]);
                valid_q[s] = RegWe::<1>::wire(b, inp.clk, inp.rst_n, we, Bus::new([Signal::VDD]))
                    .q
                    .0[0];
                hash_q[s] = RegWe::<8>::wire(b, inp.clk, inp.rst_n, we, inp.insert_hash).q;
                page_q[s] = RegWe::<6>::wire(b, inp.clk, inp.rst_n, we, inp.insert_phys_page).q;
                let h_eq = eq8(b, hash_q[s], inp.lookup_hash);
                match_s[s] = and2(b, valid_q[s], h_eq);
            }

            let h01 = or2(b, match_s[0], match_s[1]);
            let h23 = or2(b, match_s[2], match_s[3]);
            let cam_hit = or2(b, h01, h23);

            // Lowest-index priority encode of `match_s[0..4]` -> `hit_slot[1:0]`
            let nm0 = inv(b, match_s[0]);
            let nm1 = inv(b, match_s[1]);
            let nm2 = inv(b, match_s[2]);
            let m1_only = and2(b, nm0, match_s[1]);
            let nm01 = and2(b, nm0, nm1);
            let m2_only = and2(b, nm01, match_s[2]);
            let nm012 = and2(b, nm01, nm2);
            let m3_only = and2(b, nm012, match_s[3]);

            let hit_s0 = or2(b, m1_only, m3_only);
            let hit_s1 = or2(b, m2_only, m3_only);
            let hit_slot = Bus::new([hit_s0, hit_s1]);

            let raw_page = mux4_bus(b, hit_slot, page_q);
            let hit_phys_page = mux2_bus(b, cam_hit, Bus::<6>::constant(0), raw_page);

            RadixPrefixCam4Out {
                cam_hit,
                hit_slot,
                hit_phys_page,
                valid_mask_q: Bus::new(valid_q),
            }
        }
    }
}

silicon_module! {
    /// 4-Slot Hardware Continuous-Batching Decode-First Request Scheduler (`ContBatchSched4`).
    ///
    /// Admits new requests into the first free slot (`admit_en`), schedules decode-first
    /// (`sched_valid`, `sched_slot`, `sched_is_decode`), decrements `rem_toks_q` on `step_done`,
    /// and auto-retires completed slots (`retire_pulse`) with zero host-CPU polling bubbles!
    pub module ContBatchSched4 (name = "cont_batch_sched4") {
        inputs ContBatchSched4In {
            clk: Signal,
            rst_n: Signal,
            admit_en: Signal,
            admit_is_prefill: Signal,
            admit_len: Bus<4>,
            step_done: Signal,
        }
        outputs ContBatchSched4Out {
            active_mask_q: Bus<4>,
            sched_valid: Signal,
            sched_slot: Bus<2>,
            sched_is_decode: Signal,
            free_available: Signal,
            admit_slot: Bus<2>,
            retire_pulse: Signal,
            sched_rem_toks: Bus<4>,
        }
        build(b, inp) {
            let active_d_in = b.bus::<4>("cb_active_d");
            let active_we_in = b.bus::<4>("cb_active_we");
            let prefill_d_in = b.bus::<4>("cb_prefill_d");
            let prefill_we_in = b.bus::<4>("cb_prefill_we");
            let rem_d_in: [Bus<4>; 4] = std::array::from_fn(|s| b.bus::<4>(&format!("cb_rem_d_{s}")));
            let rem_we_in = b.bus::<4>("cb_rem_we");

            let mut active_q = [Signal::GND; 4];
            let mut prefill_q = [Signal::GND; 4];
            let mut rem_q = [Bus::<4>::constant(0); 4];
            for s in 0..4 {
                active_q[s] = RegWe::<1>::wire(
                    b,
                    inp.clk,
                    inp.rst_n,
                    active_we_in.0[s],
                    Bus::new([active_d_in.0[s]]),
                )
                .q
                .0[0];
                prefill_q[s] = RegWe::<1>::wire(
                    b,
                    inp.clk,
                    inp.rst_n,
                    prefill_we_in.0[s],
                    Bus::new([prefill_d_in.0[s]]),
                )
                .q
                .0[0];
                rem_q[s] = RegWe::<4>::wire(b, inp.clk, inp.rst_n, rem_we_in.0[s], rem_d_in[s]).q;
            }

            // Priority encode 4 bits (lowest index wins)
            let prio4 = |b: &mut CircuitBuilder, m: [Signal; 4]| -> (Signal, Bus<2>) {
                let any01 = or2(b, m[0], m[1]);
                let any23 = or2(b, m[2], m[3]);
                let any = or2(b, any01, any23);
                let n0 = inv(b, m[0]);
                let n1 = inv(b, m[1]);
                let n2 = inv(b, m[2]);
                let w1 = and2(b, n0, m[1]);
                let n01 = and2(b, n0, n1);
                let w2 = and2(b, n01, m[2]);
                let n012 = and2(b, n01, n2);
                let w3 = and2(b, n012, m[3]);
                let s0 = or2(b, w1, w3);
                let s1 = or2(b, w2, w3);
                (any, Bus::new([s0, s1]))
            };

            // 1. Decode-first scheduling: pick lowest active non-prefill slot; else lowest active prefill slot!
            let dec_mask: [Signal; 4] = std::array::from_fn(|s| {
                let not_pf = inv(b, prefill_q[s]);
                and2(b, active_q[s], not_pf)
            });
            let (has_dec, dec_slot) = prio4(b, dec_mask);
            let (has_any, any_slot) = prio4(b, active_q);
            let sched_valid = has_any;
            let sched_is_decode = has_dec;
            let sched_slot = mux2_bus(b, has_dec, any_slot, dec_slot);
            let sched_oh = Decoder2::wire(b, sched_slot).one_hot;
            let sched_rem_toks = mux4_bus(b, sched_slot, rem_q);

            // 2. Free slot discovery for new request admission
            let free_mask: [Signal; 4] = std::array::from_fn(|s| inv(b, active_q[s]));
            let (free_available, admit_slot) = prio4(b, free_mask);
            let admit_ok = and2(b, inp.admit_en, free_available);
            let admit_oh = Decoder2::wire(b, admit_slot).one_hot;

            // 3. Step completion & auto-retire when `rem_toks <= 1`
            let step_ok = and2(b, inp.step_done, sched_valid);
            let sched_12 = or2(b, sched_rem_toks.0[1], sched_rem_toks.0[2]);
            let sched_gt1 = or2(b, sched_12, sched_rem_toks.0[3]);
            let sched_is_last = inv(b, sched_gt1);
            let retire_pulse = and2(b, step_ok, sched_is_last);

            for s in 0..4 {
                let do_admit_s = and2(b, admit_ok, admit_oh.0[s]);
                let do_step_s = and2(b, step_ok, sched_oh.0[s]);
                let rem_12_s = or2(b, rem_q[s].0[1], rem_q[s].0[2]);
                let rem_gt1_s = or2(b, rem_12_s, rem_q[s].0[3]);
                let rem_last_s = inv(b, rem_gt1_s);
                let do_retire_s = and2(b, do_step_s, rem_last_s);

                // Next active: admit sets 1; retire clears to 0
                let act_we = or2(b, do_admit_s, do_retire_s);
                let act_d = do_admit_s;

                // Next prefill: admit sets admit_is_prefill; stepping a prefill slot promotes it to decode (0)!
                let pf_we = or2(b, do_admit_s, do_step_s);
                let pf_d = mux2(b, do_admit_s, Signal::GND, inp.admit_is_prefill);

                // Next rem_toks: admit loads admit_len (or 1 if 0); step decrements by 1!
                let len_nz = nz4(b, inp.admit_len);
                let admit_len_clamped = mux2_bus(b, len_nz, Bus::<4>::constant(1), inp.admit_len);
                let rem_dec = RippleAdder::<4>::wire(b, rem_q[s], Bus::<4>::constant(0xF), Signal::GND).sum;
                let rem_after_step = mux2_bus(b, rem_last_s, rem_dec, Bus::<4>::constant(0));
                let rem_d = mux2_bus(b, do_admit_s, rem_after_step, admit_len_clamped);
                let r_we = or2(b, do_admit_s, do_step_s);

                let drive = |b: &mut CircuitBuilder, src: Signal, dst: Signal| {
                    let n = inv(b, src);
                    b.pmos(n, Signal::VDD, dst);
                    b.nmos(n, Signal::GND, dst);
                };
                drive(b, act_d, active_d_in.0[s]);
                drive(b, act_we, active_we_in.0[s]);
                drive(b, pf_d, prefill_d_in.0[s]);
                drive(b, pf_we, prefill_we_in.0[s]);
                drive(b, r_we, rem_we_in.0[s]);
                for bit in 0..4 {
                    drive(b, rem_d.0[bit], rem_d_in[s].0[bit]);
                }
            }

            ContBatchSched4Out {
                active_mask_q: Bus::new(active_q),
                sched_valid,
                sched_slot,
                sched_is_decode,
                free_available,
                admit_slot,
                retire_pulse,
                sched_rem_toks,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_skip_pack4_cmos_exact_across_all_16_sparsity_masks() {
        let mut b = CircuitBuilder::new("test_zero_skip_pack4");
        let x: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("x{i}")));
        let u = ZeroSkipPack4::wire(&mut b, x[0], x[1], x[2], x[3]);
        b.output_bus("nz_mask", u.nz_mask);
        b.output_bus("nz_count", u.nz_count);
        b.output_bus("y0", u.y0);
        b.output_bus("y1", u.y1);
        b.output_bus("y2", u.y2);
        b.output_bus("y3", u.y3);
        b.output_bus("idx0", u.idx0);
        b.output_bus("idx1", u.idx1);
        b.output_bus("idx2", u.idx2);
        b.output_bus("idx3", u.idx3);
        let c = b.build();
        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());

        let payloads: [[u8; 4]; 3] = [
            [0x60, 0xB0, 0x30, 0xE0],
            [0x11, 0x22, 0x33, 0x44],
            [0xFF, 0x01, 0x80, 0x7F],
        ];
        for p in payloads {
            for mask in 0u8..16u8 {
                let v = [
                    if (mask & 1) != 0 { p[0] } else { 0 },
                    if (mask & 2) != 0 { p[1] } else { 0 },
                    if (mask & 4) != 0 { p[2] } else { 0 },
                    if (mask & 8) != 0 { p[3] } else { 0 },
                ];
                let (rm, rc, ry, ri) = ref_zero_skip_pack4(v);
                for i in 0..4 {
                    sim.set_bus(x[i], v[i] as u64);
                }
                sim.settle();
                assert_eq!(sim.get_bus(u.nz_mask) as u8, rm);
                assert_eq!(sim.get_bus(u.nz_count) as u8, rc);
                assert_eq!(
                    [
                        sim.get_bus(u.y0) as u8,
                        sim.get_bus(u.y1) as u8,
                        sim.get_bus(u.y2) as u8,
                        sim.get_bus(u.y3) as u8,
                    ],
                    ry,
                    "ZeroSkipPack4 value mismatch on mask {mask:04b}"
                );
                assert_eq!(
                    [
                        sim.get_bus(u.idx0) as u8,
                        sim.get_bus(u.idx1) as u8,
                        sim.get_bus(u.idx2) as u8,
                        sim.get_bus(u.idx3) as u8,
                    ],
                    ri,
                    "ZeroSkipPack4 idx mismatch on mask {mask:04b}"
                );
            }
        }
    }

    #[test]
    fn radix_prefix_cam4_and_cont_batch_sched4_cmos_exact() {
        // 1. RadixPrefixCam4
        let mut b = CircuitBuilder::new("test_radix_cam4");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let ins_en = b.input("ins_en");
        let ins_slot = b.input_bus::<2>("ins_slot");
        let ins_hash = b.input_bus::<8>("ins_hash");
        let ins_page = b.input_bus::<6>("ins_page");
        let lkp_hash = b.input_bus::<8>("lkp_hash");
        let cam = RadixPrefixCam4::wire(&mut b, clk, rst_n, ins_en, ins_slot, ins_hash, ins_page, lkp_hash);
        b.output("hit", cam.cam_hit);
        b.output_bus("slot", cam.hit_slot);
        b.output_bus("page", cam.hit_phys_page);
        let c = b.build();
        let mut s = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c).unwrap());
        let tick = |sim: &mut FastSiliconSim, ck: Signal| {
            sim.set_input(ck, false);
            sim.settle();
            sim.set_input(ck, true);
            sim.settle();
            sim.set_input(ck, false);
            sim.settle();
        };

        s.set_input(rst_n, false);
        s.set_input(ins_en, false);
        tick(&mut s, clk);
        s.set_input(rst_n, true);

        // Insert system-prompt prefix hash 0xA7 -> phys_page 0x2A at slot 1
        s.set_input(ins_en, true);
        s.set_bus(ins_slot, 1);
        s.set_bus(ins_hash, 0xA7);
        s.set_bus(ins_page, 0x2A);
        tick(&mut s, clk);
        s.set_input(ins_en, false);

        s.set_bus(lkp_hash, 0xA7);
        s.settle();
        assert!(s.get(cam.cam_hit));
        assert_eq!(s.get_bus(cam.hit_slot), 1);
        assert_eq!(s.get_bus(cam.hit_phys_page), 0x2A);

        s.set_bus(lkp_hash, 0x99);
        s.settle();
        assert!(!s.get(cam.cam_hit));
        assert_eq!(s.get_bus(cam.hit_phys_page), 0);

        // 2. ContBatchSched4 (decode-first priority + auto-retire)
        let mut b2 = CircuitBuilder::new("test_cont_batch4");
        let ck2 = b2.input("clk");
        let rn2 = b2.input("rst_n");
        let adm_en = b2.input("admit_en");
        let adm_pf = b2.input("admit_pf");
        let adm_len = b2.input_bus::<4>("admit_len");
        let step_done = b2.input("step_done");
        let cb = ContBatchSched4::wire(&mut b2, ck2, rn2, adm_en, adm_pf, adm_len, step_done);
        b2.output_bus("act", cb.active_mask_q);
        b2.output("sv", cb.sched_valid);
        b2.output_bus("ss", cb.sched_slot);
        b2.output("sd", cb.sched_is_decode);
        b2.output("ret", cb.retire_pulse);
        let c2 = b2.build();
        let mut s2 = FastSiliconSim::from_compiled(CompiledSilicon::compile(&c2).unwrap());

        s2.set_input(rn2, false);
        s2.set_input(adm_en, false);
        s2.set_input(step_done, false);
        tick(&mut s2, ck2);
        s2.set_input(rn2, true);

        // Admit Slot 0 as Prefill (len=2)
        s2.set_input(adm_en, true);
        s2.set_input(adm_pf, true);
        s2.set_bus(adm_len, 2);
        tick(&mut s2, ck2);

        // Admit Slot 1 as Decode (len=1) -> Decode-first scheduler MUST pick Slot 1 over Prefill Slot 0!
        s2.set_input(adm_pf, false);
        s2.set_bus(adm_len, 1);
        tick(&mut s2, ck2);
        s2.set_input(adm_en, false);
        s2.settle();

        assert_eq!(s2.get_bus(cb.active_mask_q), 0b0011);
        assert!(s2.get(cb.sched_valid) && s2.get(cb.sched_is_decode));
        assert_eq!(s2.get_bus(cb.sched_slot), 1);

        // Step done on Slot 1 (len=1) -> retires Slot 1 immediately!
        s2.set_input(step_done, true);
        s2.settle();
        assert!(s2.get(cb.retire_pulse));
        tick(&mut s2, ck2);
        s2.set_input(step_done, false);
        s2.settle();

        assert_eq!(s2.get_bus(cb.active_mask_q), 0b0001);
        assert_eq!(s2.get_bus(cb.sched_slot), 0);
        assert!(!s2.get(cb.sched_is_decode)); // Slot 0 is still Prefill until stepped once
    }
}
