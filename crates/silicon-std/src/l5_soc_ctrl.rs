//! Layer 5p: Zero-Multiplier Autonomous SoC Command Queue, 2D Strided DMA & Fault-Tolerant Barrier (`l5_soc_ctrl.rs`)!
//!
//! Coordinates our complete 7-chiplet Zero-Multiplier AI SoC in 100% pure static NMOS/PMOS CMOS
//! (**0 hardware multipliers, 0 dividers, 0 LUT ROMs, 0 FPGA DSP48E2 slices**):
//!
//! 1. **`TileBarrierSync4`**: Fault-tolerant 4-chiplet collective barrier synchronizer!
//!    Accumulates tile completion pulses (`arrive_q |= tile_done`), masks out dead/harvested chiplets
//!    via `fault_mask` so a defective chiplet NEVER deadlocks the package, fires 1-cycle `barrier_release`
//!    the exact cycle `(arrive_q | tile_done | fault_mask) == 4'b1111`, and auto-clears `arrive_q`!
//! 2. **`DmaStrideEngine12`**: Zero-multiplier 12-bit strided tensor DMA address & burst generator
//!    (`base_addr`, `stride`, `burst_len` -> `cur_addr_q`, `rem_cnt_q`, `busy_q`, `done_pulse`).
//! 3. **`CmdQueueFifo4`**: Hardware 4-entry 16-bit circular command-descriptor FIFO with strict
//!    overflow/underflow guards (`full`, `empty`, `count_q[2:0]`, `head_q[1:0]`, `tail_q[1:0]`).

use crate::l0_cmos::{and2, inv, mux2, or2};
use crate::l1_datapath::{mux2_bus, mux4_bus, Decoder2, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

/// Exact software reference for `TileBarrierSync4` combinational next-state logic:
/// returns `(barrier_release, next_arrive_mask)`.
#[inline]
pub const fn ref_tile_barrier_step(
    arrive_q: u8,
    tile_done: u8,
    fault_mask: u8,
) -> (bool, u8) {
    let seen = (arrive_q | tile_done) & 0xF;
    let eff = (seen | fault_mask) & 0xF;
    let release = eff == 0xF;
    let next_arrive = if release { 0 } else { seen };
    (release, next_arrive)
}

/// Exact software reference for `DmaStrideEngine12` step:
/// returns `(next_addr, next_rem, next_busy, done_pulse)`.
#[inline]
pub const fn ref_dma_stride_step(
    addr_q: u16,
    rem_q: u8,
    busy_q: bool,
    start: bool,
    base_addr: u16,
    stride: u16,
    burst_len: u8,
) -> (u16, u8, bool, bool) {
    if start && !busy_q {
        let len = burst_len & 0xF;
        if len == 0 {
            (base_addr & 0xFFF, 0, false, true)
        } else {
            (base_addr & 0xFFF, len, true, false)
        }
    } else if busy_q {
        let next_addr = (addr_q.wrapping_add(stride)) & 0xFFF;
        let next_rem = rem_q.saturating_sub(1);
        let done = rem_q <= 1;
        (next_addr, next_rem, !done, done)
    } else {
        (addr_q & 0xFFF, rem_q & 0xF, false, false)
    }
}

silicon_module! {
    /// Fault-Tolerant 4-Chiplet Collective Barrier Synchronizer (`TileBarrierSync4`)!
    ///
    /// Accumulates asynchronous tile arrivals (`arrive_q |= tile_done`), masks defective/harvested
    /// tiles via `fault_mask` (preventing deadlock!), fires `barrier_release` when all healthy tiles
    /// have arrived (`(arrive_q | tile_done | fault_mask) == 4'b1111`), and auto-resets `arrive_q`!
    pub module TileBarrierSync4 (name = "tile_barrier_sync4") {
        inputs TileBarrierSync4In {
            clk: Signal,
            rst_n: Signal,
            tile_done: Bus<4>,
            fault_mask: Bus<4>,
        }
        outputs TileBarrierSync4Out {
            arrive_q: Bus<4>,
            barrier_release: Signal,
        }
        build(cir, inp) {
            let arr_next_in = cir.bus::<4>("arr_next_in");
            let arrive_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, Signal::VDD, arr_next_in).q;

            let seen: [Signal; 4] =
                std::array::from_fn(|i| or2(cir, arrive_q.0[i], inp.tile_done.0[i]));
            let eff: [Signal; 4] =
                std::array::from_fn(|i| or2(cir, seen[i], inp.fault_mask.0[i]));

            let a01 = and2(cir, eff[0], eff[1]);
            let a23 = and2(cir, eff[2], eff[3]);
            let barrier_release = and2(cir, a01, a23);

            let next_arr = mux2_bus(cir, barrier_release, Bus::new(seen), Bus::<4>::constant(0));
            for bit in 0..4 {
                let n = inv(cir, next_arr.0[bit]);
                cir.pmos(n, Signal::VDD, arr_next_in.0[bit]);
                cir.nmos(n, Signal::GND, arr_next_in.0[bit]);
            }

            TileBarrierSync4Out {
                arrive_q,
                barrier_release,
            }
        }
    }
}

silicon_module! {
    /// Zero-Multiplier 12-Bit 2D Strided Tensor DMA Address Generator (`DmaStrideEngine12`)!
    ///
    /// Streams contiguous or strided weight/KV pages (`cur_addr_q += stride`, `rem_cnt_q -= 1`)
    /// autonomously with zero CPU loop overhead and zero hardware multipliers!
    pub module DmaStrideEngine12 (name = "dma_stride_engine12") {
        inputs DmaStrideEngine12In {
            clk: Signal,
            rst_n: Signal,
            start: Signal,
            base_addr: Bus<12>,
            stride: Bus<12>,
            burst_len: Bus<4>,
        }
        outputs DmaStrideEngine12Out {
            cur_addr_q: Bus<12>,
            rem_cnt_q: Bus<4>,
            busy_q: Signal,
            done_pulse: Signal,
        }
        build(cir, inp) {
            let addr_next_in = cir.bus::<12>("dma_addr_next");
            let addr_we_in = cir.signal("dma_addr_we");
            let rem_next_in = cir.bus::<4>("dma_rem_next");
            let rem_we_in = cir.signal("dma_rem_we");
            let busy_next_in = cir.signal("dma_busy_next");
            let busy_we_in = cir.signal("dma_busy_we");

            let cur_addr_q =
                RegWe::<12>::wire(cir, inp.clk, inp.rst_n, addr_we_in, addr_next_in).q;
            let rem_cnt_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, rem_we_in, rem_next_in).q;
            let busy_q = RegWe::<1>::wire(
                cir,
                inp.clk,
                inp.rst_n,
                busy_we_in,
                Bus::new([busy_next_in]),
            )
            .q
            .0[0];

            let not_busy = inv(cir, busy_q);
            let do_start = and2(cir, inp.start, not_busy);

            // Check `burst_len == 0` and `rem_cnt_q <= 1` (`!rem[3] & !rem[2] & !rem[1]`)
            let bl01 = or2(cir, inp.burst_len.0[0], inp.burst_len.0[1]);
            let bl23 = or2(cir, inp.burst_len.0[2], inp.burst_len.0[3]);
            let bl_nz = or2(cir, bl01, bl23);
            let bl_zero = inv(cir, bl_nz);

            let r12 = or2(cir, rem_cnt_q.0[1], rem_cnt_q.0[2]);
            let r_gt1 = or2(cir, r12, rem_cnt_q.0[3]);
            let rem_le1 = inv(cir, r_gt1);

            let done_busy = and2(cir, busy_q, rem_le1);
            let done_zero = and2(cir, do_start, bl_zero);
            let done_pulse = or2(cir, done_busy, done_zero);

            let addr_step =
                RippleAdder::<12>::wire(cir, cur_addr_q, inp.stride, Signal::GND).sum;
            // `rem_dec = rem_cnt_q - 1` (`rem + 0xF`, clamped to 0 when `rem_le1`)
            let rem_sub =
                RippleAdder::<4>::wire(cir, rem_cnt_q, Bus::<4>::constant(0xF), Signal::GND).sum;
            let rem_dec = mux2_bus(cir, rem_le1, rem_sub, Bus::<4>::constant(0));

            let addr_next = mux2_bus(cir, do_start, addr_step, inp.base_addr);
            let rem_next = mux2_bus(cir, do_start, rem_dec, inp.burst_len);
            let not_done_busy = inv(cir, done_busy);
            let busy_from_run = and2(cir, busy_q, not_done_busy);
            let busy_next = mux2(cir, do_start, busy_from_run, bl_nz);
            let any_we = or2(cir, do_start, busy_q);

            for bit in 0..12 {
                let n = inv(cir, addr_next.0[bit]);
                cir.pmos(n, Signal::VDD, addr_next_in.0[bit]);
                cir.nmos(n, Signal::GND, addr_next_in.0[bit]);
            }
            for bit in 0..4 {
                let n = inv(cir, rem_next.0[bit]);
                cir.pmos(n, Signal::VDD, rem_next_in.0[bit]);
                cir.nmos(n, Signal::GND, rem_next_in.0[bit]);
            }
            let nb = inv(cir, busy_next);
            cir.pmos(nb, Signal::VDD, busy_next_in);
            cir.nmos(nb, Signal::GND, busy_next_in);

            let nw = inv(cir, any_we);
            cir.pmos(nw, Signal::VDD, addr_we_in);
            cir.nmos(nw, Signal::GND, addr_we_in);
            cir.pmos(nw, Signal::VDD, rem_we_in);
            cir.nmos(nw, Signal::GND, rem_we_in);
            cir.pmos(nw, Signal::VDD, busy_we_in);
            cir.nmos(nw, Signal::GND, busy_we_in);

            DmaStrideEngine12Out {
                cur_addr_q,
                rem_cnt_q,
                busy_q,
                done_pulse,
            }
        }
    }
}

silicon_module! {
    /// 4-Entry 16-Bit Circular Hardware Command-Descriptor Queue (`CmdQueueFifo4`)!
    ///
    /// Strict overflow/underflow-guarded FIFO (`full = (count == 4)`, `empty = (count == 0)`)
    /// supporting simultaneous enqueue + dequeue in the same clock cycle!
    pub module CmdQueueFifo4 (name = "cmd_queue_fifo4") {
        inputs CmdQueueFifo4In {
            clk: Signal,
            rst_n: Signal,
            enq: Signal,
            deq: Signal,
            cmd_in: Bus<16>,
        }
        outputs CmdQueueFifo4Out {
            cmd_out: Bus<16>,
            count_q: Bus<3>,
            head_q: Bus<2>,
            tail_q: Bus<2>,
            full: Signal,
            empty: Signal,
        }
        build(cir, inp) {
            let head_next_in = cir.bus::<2>("fifo_head_next");
            let head_we_in = cir.signal("fifo_head_we");
            let tail_next_in = cir.bus::<2>("fifo_tail_next");
            let tail_we_in = cir.signal("fifo_tail_we");
            let cnt_next_in = cir.bus::<3>("fifo_cnt_next");
            let cnt_we_in = cir.signal("fifo_cnt_we");

            let head_q = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, head_we_in, head_next_in).q;
            let tail_q = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, tail_we_in, tail_next_in).q;
            let count_q = RegWe::<3>::wire(cir, inp.clk, inp.rst_n, cnt_we_in, cnt_next_in).q;

            let full = count_q.0[2];
            let c01 = or2(cir, count_q.0[0], count_q.0[1]);
            let nz = or2(cir, c01, count_q.0[2]);
            let empty = inv(cir, nz);

            let not_full = inv(cir, full);
            let not_empty = inv(cir, empty);
            let enq_ok = and2(cir, inp.enq, not_full);
            let deq_ok = and2(cir, inp.deq, not_empty);

            // Write into circular 4x16-bit command descriptor bank at `tail_q`
            let t_dec = Decoder2::wire(cir, tail_q).one_hot;
            let entries: [Bus<16>; 4] = std::array::from_fn(|s| {
                let we = and2(cir, enq_ok, t_dec.0[s]);
                RegWe::<16>::wire(cir, inp.clk, inp.rst_n, we, inp.cmd_in).q
            });
            let cmd_out = mux4_bus(cir, head_q, entries);

            let head_inc =
                RippleAdder::<2>::wire(cir, head_q, Bus::<2>::constant(1), Signal::GND).sum;
            let tail_inc =
                RippleAdder::<2>::wire(cir, tail_q, Bus::<2>::constant(1), Signal::GND).sum;
            let cnt_inc =
                RippleAdder::<3>::wire(cir, count_q, Bus::<3>::constant(1), Signal::GND).sum;
            let cnt_dec =
                RippleAdder::<3>::wire(cir, count_q, Bus::<3>::constant(0b111), Signal::GND).sum;

            let not_deq = inv(cir, deq_ok);
            let not_enq = inv(cir, enq_ok);
            let inc_only = and2(cir, enq_ok, not_deq);
            let dec_only = and2(cir, deq_ok, not_enq);
            let cnt_we = or2(cir, inc_only, dec_only);
            let cnt_next = mux2_bus(cir, inc_only, cnt_dec, cnt_inc);

            for bit in 0..2 {
                let nh = inv(cir, head_inc.0[bit]);
                cir.pmos(nh, Signal::VDD, head_next_in.0[bit]);
                cir.nmos(nh, Signal::GND, head_next_in.0[bit]);
                let nt = inv(cir, tail_inc.0[bit]);
                cir.pmos(nt, Signal::VDD, tail_next_in.0[bit]);
                cir.nmos(nt, Signal::GND, tail_next_in.0[bit]);
            }
            for bit in 0..3 {
                let nc = inv(cir, cnt_next.0[bit]);
                cir.pmos(nc, Signal::VDD, cnt_next_in.0[bit]);
                cir.nmos(nc, Signal::GND, cnt_next_in.0[bit]);
            }
            let nhw = inv(cir, deq_ok);
            cir.pmos(nhw, Signal::VDD, head_we_in);
            cir.nmos(nhw, Signal::GND, head_we_in);

            let ntw = inv(cir, enq_ok);
            cir.pmos(ntw, Signal::VDD, tail_we_in);
            cir.nmos(ntw, Signal::GND, tail_we_in);

            let ncw = inv(cir, cnt_we);
            cir.pmos(ncw, Signal::VDD, cnt_we_in);
            cir.nmos(ncw, Signal::GND, cnt_we_in);

            CmdQueueFifo4Out {
                cmd_out,
                count_q,
                head_q,
                tail_q,
                full,
                empty,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_barrier_sync4_fault_tolerant_and_autoclear_exact() {
        let mut b = CircuitBuilder::new("barrier4_test");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let done = b.input_bus::<4>("tile_done");
        let fmask = b.input_bus::<4>("fault_mask");
        let u = TileBarrierSync4::wire(&mut b, clk, rst_n, done, fmask);
        b.output_bus("arrive_q", u.arrive_q);
        b.output("release", u.barrier_release);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "TileBarrierSync4 ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile TileBarrierSync4"),
        );
        sim.set_input(rst_n, false);
        sim.set_bus(done, 0);
        sim.set_bus(fmask, 0b1000); // Tile 3 is dead/harvested -> MUST NOT deadlock!
        sim.settle();
        sim.clock_tick(clk);
        sim.set_input(rst_n, true);

        // Tiles 0 & 1 arrive -> not released yet (`arrive_q = 0b0011`)
        sim.set_bus(done, 0b0011);
        sim.settle();
        assert!(!sim.get(u.barrier_release));
        sim.clock_tick(clk);
        assert_eq!(sim.get_bus(u.arrive_q), 0b0011);

        // Tile 2 arrives -> `(0b0011 | 0b0100 | fault 0b1000) == 0b1111` -> RELEASES & auto-clears!
        sim.set_bus(done, 0b0100);
        sim.settle();
        assert!(sim.get(u.barrier_release));
        sim.clock_tick(clk);
        sim.set_bus(done, 0);
        sim.settle();
        assert_eq!(sim.get_bus(u.arrive_q), 0);
    }

    #[test]
    fn dma_stride_engine12_and_cmd_queue_fifo4_exact() {
        let mut b = CircuitBuilder::new("dma_fifo_test");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let start = b.input("start");
        let base = b.input_bus::<12>("base");
        let stride = b.input_bus::<12>("stride");
        let blen = b.input_bus::<4>("blen");
        let enq = b.input("enq");
        let deq = b.input("deq");
        let cmd_in = b.input_bus::<16>("cmd_in");

        let dma = DmaStrideEngine12::wire(&mut b, clk, rst_n, start, base, stride, blen);
        let fifo = CmdQueueFifo4::wire(&mut b, clk, rst_n, enq, deq, cmd_in);
        b.output_bus("cur_addr_q", dma.cur_addr_q);
        b.output_bus("rem_cnt_q", dma.rem_cnt_q);
        b.output("busy_q", dma.busy_q);
        b.output("done_pulse", dma.done_pulse);
        b.output_bus("cmd_out", fifo.cmd_out);
        b.output_bus("count_q", fifo.count_q);
        b.output("full", fifo.full);
        b.output("empty", fifo.empty);
        let cir = b.build();
        assert!(analyze_silicon(&cir).erc_passed(), "DMA+FIFO ERC failed");

        let mut sim = FastSiliconSim::from_compiled(
            CompiledSilicon::compile(&cir).expect("compile DMA+FIFO"),
        );
        sim.set_input(rst_n, false);
        sim.set_input(start, false);
        sim.set_input(enq, false);
        sim.set_input(deq, false);
        sim.settle();
        sim.clock_tick(clk);
        sim.set_input(rst_n, true);

        // 1) Test 2D strided DMA: base=0x100, stride=0x20, burst_len=3 -> 0x100 -> 0x120 -> 0x140 -> done!
        sim.set_bus(base, 0x100);
        sim.set_bus(stride, 0x20);
        sim.set_bus(blen, 3);
        sim.set_input(start, true);
        sim.settle();
        sim.clock_tick(clk);
        sim.set_input(start, false);
        assert_eq!(sim.get_bus(dma.cur_addr_q), 0x100);
        assert_eq!(sim.get_bus(dma.rem_cnt_q), 3);
        assert!(sim.get(dma.busy_q));

        sim.settle();
        sim.clock_tick(clk);
        assert_eq!(sim.get_bus(dma.cur_addr_q), 0x120);
        assert_eq!(sim.get_bus(dma.rem_cnt_q), 2);

        sim.settle();
        sim.clock_tick(clk);
        assert_eq!(sim.get_bus(dma.cur_addr_q), 0x140);
        assert_eq!(sim.get_bus(dma.rem_cnt_q), 1);
        sim.settle();
        assert!(sim.get(dma.done_pulse));

        sim.clock_tick(clk);
        assert!(!sim.get(dma.busy_q));
        assert_eq!(sim.get_bus(dma.rem_cnt_q), 0);

        // 2) Test CmdQueueFifo4: push 4 descriptors, verify full guard ignores 5th, pop all 4 in order!
        assert!(sim.get(fifo.empty));
        let cmds = [0x1111u64, 0x2222, 0x3333, 0x4444];
        sim.set_input(enq, true);
        for &c in &cmds {
            sim.set_bus(cmd_in, c);
            sim.settle();
            sim.clock_tick(clk);
        }
        assert!(sim.get(fifo.full));
        assert_eq!(sim.get_bus(fifo.count_q), 4);
        // 5th enqueue MUST be ignored when full!
        sim.set_bus(cmd_in, 0xDEAD);
        sim.settle();
        sim.clock_tick(clk);
        sim.set_input(enq, false);
        assert_eq!(sim.get_bus(fifo.count_q), 4);

        sim.set_input(deq, true);
        for &exp in &cmds {
            sim.settle();
            assert_eq!(sim.get_bus(fifo.cmd_out), exp);
            sim.clock_tick(clk);
        }
        sim.set_input(deq, false);
        sim.settle();
        assert!(sim.get(fifo.empty));
    }
}
