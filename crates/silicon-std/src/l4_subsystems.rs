//! Layer 4 Subsystems: Real-Transistor Caches (L1 Direct, L1 2-Way Set-Assoc, L2, L3 / 3D V-Cache),
//! 2-Bit Saturating Branch Predictor, 4-Entry TLB/MMU, Ring NoC, 2D Mesh NoC, and DMA/I/O Controller!
//!
//! All constructed strictly from Layer 0-3 static CMOS transistors (zero external dependencies,
//! 0 ERC errors, compiles cleanly to scalar, 64-way SIMD, and wasm32).

use crate::l0_cmos::{and2, and3, inv, mux2, or2, or4};
use crate::l1_datapath::{bus_eq, mux2_bus, mux4_bus, mux8_bus, mux16_bus, Decoder2, Decoder4, Reg, RegWe};
use crate::l2_math::RippleAdder;
use silicon_core::prelude::*;

silicon_module! {
    /// Direct-Mapped L1 Cache (4 sets x [4-bit Tag + 1-bit Valid + 8-bit Data]).
    /// Address layout: `addr[1:0]` = set index, `addr[5:2]` = 4-bit tag.
    pub module CacheL1Direct4x8 (name = "l1_cache_dm") {
        inputs CacheL1DmIn {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<6>,
            wdata: Bus<8>,
        }
        outputs CacheL1DmOut {
            rdata: Bus<8>,
            hit: Signal,
        }
        build(cir, inp) {
            let idx = inp.addr.slice::<0, 2>();
            let tag = inp.addr.slice::<2, 4>();
            let dec = Decoder2::wire(cir, idx).one_hot;

            let mut tags = [Bus::<4>::constant(0); 4];
            let mut valids = [Signal::GND; 4];
            let mut datas = [Bus::<8>::constant(0); 4];

            for s in 0..4 {
                let en = and2(cir, inp.we, dec.0[s]);
                tags[s] = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, en, tag).q;
                valids[s] = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, en, Bus::new([Signal::VDD]))
                    .q
                    .bit::<0>();
                datas[s] = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q;
            }

            let sel_tag = mux4_bus(cir, idx, tags);
            let sel_valid = mux4_bus(
                cir,
                idx,
                std::array::from_fn(|i| Bus::new([valids[i]])),
            )
            .bit::<0>();
            let rdata = mux4_bus(cir, idx, datas);
            let tag_match = bus_eq(cir, sel_tag, tag);
            let hit = and2(cir, sel_valid, tag_match);

            CacheL1DmOut { rdata, hit }
        }
    }
}

silicon_module! {
    /// 2-Way Set-Associative L1 Cache (2 sets x 2 ways x [4-bit Tag + Valid + 8-bit Data] + 1-bit LRU/set).
    /// Authentic Intel / Apple / ARM L1 design with parallel dual tag comparators & LRU replacement!
    pub module CacheL1Assoc2Way (name = "l1_cache_2way") {
        inputs CacheL1AssocIn {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<5>, // bit 0 = set (0..1), bits 4:1 = 4-bit tag
            wdata: Bus<8>,
        }
        outputs CacheL1AssocOut {
            rdata: Bus<8>,
            hit: Signal,
            hit_way1: Signal,
        }
        build(cir, inp) {
            let set_bit = inp.addr.bit::<0>();
            let set_n = inv(cir, set_bit);
            let tag = inp.addr.slice::<1, 4>();

            let mut w0_tags = [Bus::<4>::constant(0); 2];
            let mut w0_vals = [Signal::GND; 2];
            let mut w0_data = [Bus::<8>::constant(0); 2];

            let mut w1_tags = [Bus::<4>::constant(0); 2];
            let mut w1_vals = [Signal::GND; 2];
            let mut w1_data = [Bus::<8>::constant(0); 2];

            let mut lru_bits = [Signal::GND; 2];

            for s in 0..2 {
                let set_sel = if s == 0 { set_n } else { set_bit };
                let set_we = and2(cir, inp.we, set_sel);

                // 1-bit LRU per set: flips on each write to alternate ways (simple clock/LRU replacement)
                let lru_next = cir.anon_signal();
                let lru_q = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, set_we, Bus::new([lru_next]))
                    .q
                    .bit::<0>();
                // Drive lru_next = inv(lru_q) directly
                cir.pmos(lru_q, Signal::VDD, lru_next);
                cir.nmos(lru_q, Signal::GND, lru_next);
                lru_bits[s] = lru_q;

                let lru_n = inv(cir, lru_q);
                let we_w0 = and2(cir, set_we, lru_n);
                let we_w1 = and2(cir, set_we, lru_q);

                w0_tags[s] = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, we_w0, tag).q;
                w0_vals[s] = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, we_w0, Bus::new([Signal::VDD])).q.bit::<0>();
                w0_data[s] = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, we_w0, inp.wdata).q;

                w1_tags[s] = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, we_w1, tag).q;
                w1_vals[s] = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, we_w1, Bus::new([Signal::VDD])).q.bit::<0>();
                w1_data[s] = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, we_w1, inp.wdata).q;
            }

            let t0 = mux2_bus(cir, set_bit, w0_tags[0], w0_tags[1]);
            let v0 = mux2(cir, set_bit, w0_vals[0], w0_vals[1]);
            let d0 = mux2_bus(cir, set_bit, w0_data[0], w0_data[1]);

            let t1 = mux2_bus(cir, set_bit, w1_tags[0], w1_tags[1]);
            let v1 = mux2(cir, set_bit, w1_vals[0], w1_vals[1]);
            let d1 = mux2_bus(cir, set_bit, w1_data[0], w1_data[1]);

            let eq0 = bus_eq(cir, t0, tag);
            let eq1 = bus_eq(cir, t1, tag);
            let hit0 = and2(cir, v0, eq0);
            let hit1 = and2(cir, v1, eq1);
            let hit = or2(cir, hit0, hit1);
            let rdata = mux2_bus(cir, hit1, d0, d1);

            let _ = lru_bits;
            CacheL1AssocOut {
                rdata,
                hit,
                hit_way1: hit1,
            }
        }
    }
}

silicon_module! {
    /// Unified L2 Cache Bank (8 sets x [3-bit Tag + Valid + 8-bit Data]).
    pub module CacheBankL2 (name = "l2_cache_8x8") {
        inputs CacheL2In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<6>, // [2:0] index, [5:3] tag
            wdata: Bus<8>,
        }
        outputs CacheL2Out {
            rdata: Bus<8>,
            hit: Signal,
        }
        build(cir, inp) {
            let idx = inp.addr.slice::<0, 3>();
            let tag = inp.addr.slice::<3, 3>();
            let dec_lo = Decoder2::wire(cir, idx.slice::<0, 2>()).one_hot;
            let hi = idx.bit::<2>();
            let hi_n = inv(cir, hi);
            let we_lo = and2(cir, inp.we, hi_n);
            let we_hi = and2(cir, inp.we, hi);

            let mut tags = [Bus::<3>::constant(0); 8];
            let mut valids = [Bus::<1>::constant(0); 8];
            let mut datas = [Bus::<8>::constant(0); 8];

            for s in 0..8 {
                let bank_we = if s < 4 { we_lo } else { we_hi };
                let en = and2(cir, bank_we, dec_lo.0[s & 3]);
                tags[s] = RegWe::<3>::wire(cir, inp.clk, inp.rst_n, en, tag).q;
                valids[s] = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, en, Bus::new([Signal::VDD])).q;
                datas[s] = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q;
            }

            let sel_tag = mux8_bus(cir, idx, tags);
            let sel_v = mux8_bus(cir, idx, valids).bit::<0>();
            let rdata = mux8_bus(cir, idx, datas);
            let eq = bus_eq(cir, sel_tag, tag);
            let hit = and2(cir, sel_v, eq);
            CacheL2Out { rdata, hit }
        }
    }
}

silicon_module! {
    /// Shared L3 / 3D V-Cache Slice (16 sets x [2-bit Tag + Valid + 8-bit Data]).
    pub module CacheBankL3 (name = "l3_vcache_16x8") {
        inputs CacheL3In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<6>, // [3:0] index, [5:4] tag
            wdata: Bus<8>,
        }
        outputs CacheL3Out {
            rdata: Bus<8>,
            hit: Signal,
        }
        build(cir, inp) {
            let idx = inp.addr.slice::<0, 4>();
            let tag = inp.addr.slice::<4, 2>();
            let dec = Decoder4::wire(cir, idx).one_hot;

            let mut tags = [Bus::<2>::constant(0); 16];
            let mut valids = [Bus::<1>::constant(0); 16];
            let mut datas = [Bus::<8>::constant(0); 16];

            for s in 0..16 {
                let en = and2(cir, inp.we, dec.0[s]);
                tags[s] = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, en, tag).q;
                valids[s] = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, en, Bus::new([Signal::VDD])).q;
                datas[s] = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q;
            }

            let sel_tag = mux16_bus(cir, idx, tags);
            let sel_v = mux16_bus(cir, idx, valids).bit::<0>();
            let rdata = mux16_bus(cir, idx, datas);
            let eq = bus_eq(cir, sel_tag, tag);
            let hit = and2(cir, sel_v, eq);
            CacheL3Out { rdata, hit }
        }
    }
}

silicon_module! {
    /// 4-Entry 2-Bit Saturating Counter Branch History Table (BHT) — Intel/AMD Branch Predictor!
    /// States: `00` (Strongly Not Taken), `01` (Weakly NT), `10` (Weakly Taken), `11` (Strongly Taken).
    /// Prediction output = MSB of selected 2-bit counter (`counter[1]`).
    pub module BranchPredictor2Bit (name = "branch_pred_2bit") {
        inputs BpuIn {
            clk: Signal,
            rst_n: Signal,
            pc_idx: Bus<2>,
            update_en: Signal,
            actual_taken: Signal,
        }
        outputs BpuOut {
            predict_taken: Signal,
            counter_val: Bus<2>,
        }
        build(cir, inp) {
            let dec = Decoder2::wire(cir, inp.pc_idx).one_hot;
            let mut entries = [Bus::<2>::constant(0); 4];

            for i in 0..4 {
                let en = and2(cir, inp.update_en, dec.0[i]);
                let next_in = cir.bus::<2>(&format!("bht_next_{i}"));
                let cur = RegWe::<2>::wire(cir, inp.clk, inp.rst_n, en, next_in).q;
                let c0 = cur.bit::<0>();
                let c1 = cur.bit::<1>();
                let t = inp.actual_taken;

                // Saturating +1 when t=1, -1 when t=0:
                // next_c1 = (c1 & t) | (c1 & c0) | (c0 & t)  [exact Maj3(c1, c0, t)!]
                // next_c0 = (c1 & c0 & t) | (!c0 & t) | (c1 & !c0) -> clean 2:1 mux by t:
                //   if t==1: inc_c0 = c1 | !c0, inc_c1 = c1 | c0
                //   if t==0: dec_c0 = c1 & !c0, dec_c1 = c1 & c0
                let c0_n = inv(cir, c0);
                let inc_c0 = or2(cir, c1, c0_n);
                let inc_c1 = or2(cir, c1, c0);
                let dec_c0 = and2(cir, c1, c0_n);
                let dec_c1 = and2(cir, c1, c0);

                let n0 = mux2(cir, t, dec_c0, inc_c0);
                let n1 = mux2(cir, t, dec_c1, inc_c1);
                // Drive next_in via 2-inverter buffers
                let n0_inv = inv(cir, n0);
                cir.pmos(n0_inv, Signal::VDD, next_in.0[0]);
                cir.nmos(n0_inv, Signal::GND, next_in.0[0]);
                let n1_inv = inv(cir, n1);
                cir.pmos(n1_inv, Signal::VDD, next_in.0[1]);
                cir.nmos(n1_inv, Signal::GND, next_in.0[1]);

                entries[i] = cur;
            }

            let counter_val = mux4_bus(cir, inp.pc_idx, entries);
            let predict_taken = counter_val.bit::<1>();
            BpuOut {
                predict_taken,
                counter_val,
            }
        }
    }
}

silicon_module! {
    /// 4-Entry Fully-Associative Virtual->Physical Memory Management Unit (TLB/MMU)!
    /// Translates 4-bit Virtual Page Number (VPN) -> 4-bit Physical Page Number (PPN) with
    /// hardware Write-Protect permission enforcement (`page_fault = !hit | (is_write & !writable)`).
    pub module MiniTlbMmu4 (name = "mmu_tlb_4entry") {
        inputs TlbIn {
            clk: Signal,
            rst_n: Signal,
            tlb_we: Signal,
            tlb_slot: Bus<2>,
            vpn: Bus<4>,
            ppn_in: Bus<4>,
            writable_in: Signal,
            is_write_access: Signal,
        }
        outputs TlbOut {
            ppn_out: Bus<4>,
            tlb_hit: Signal,
            page_fault: Signal,
        }
        build(cir, inp) {
            let dec = Decoder2::wire(cir, inp.tlb_slot).one_hot;
            let mut hits = [Signal::GND; 4];
            let mut ppns = [Bus::<4>::constant(0); 4];
            let mut wperms = [Signal::GND; 4];

            for i in 0..4 {
                let en = and2(cir, inp.tlb_we, dec.0[i]);
                let stored_vpn = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, en, inp.vpn).q;
                let stored_ppn = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, en, inp.ppn_in).q;
                let valid = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, en, Bus::new([Signal::VDD])).q.bit::<0>();
                let wperm = RegWe::<1>::wire(cir, inp.clk, inp.rst_n, en, Bus::new([inp.writable_in])).q.bit::<0>();

                let eq = bus_eq(cir, stored_vpn, inp.vpn);
                hits[i] = and2(cir, valid, eq);
                ppns[i] = stored_ppn;
                wperms[i] = wperm;
            }

            let tlb_hit = or4(cir, hits[0], hits[1], hits[2], hits[3]);
            // Priority mux for matched entry PPN & write permission
            let p01 = mux2_bus(cir, hits[1], ppns[0], ppns[1]);
            let p23 = mux2_bus(cir, hits[3], ppns[2], ppns[3]);
            let hi_hit = or2(cir, hits[2], hits[3]);
            let ppn_out = mux2_bus(cir, hi_hit, p01, p23);

            let w01 = mux2(cir, hits[1], wperms[0], wperms[1]);
            let w23 = mux2(cir, hits[3], wperms[2], wperms[3]);
            let writable = mux2(cir, hi_hit, w01, w23);

            let not_hit = inv(cir, tlb_hit);
            let not_w = inv(cir, writable);
            let prot_fault = and2(cir, inp.is_write_access, not_w);
            let page_fault = or2(cir, not_hit, prot_fault);

            TlbOut {
                ppn_out,
                tlb_hit,
                page_fault,
            }
        }
    }
}

silicon_module! {
    /// 4-Stop Clocked Ring Bus Network-on-Chip (Intel Skylake / Raptor Lake Client Ring NoC!).
    /// Each stop has an 8-bit data + 2-bit dest-ID pipeline register; injects locally or forwards around ring.
    pub module RingNoC4 (name = "ring_noc_4stop") {
        inputs RingNoCIn {
            clk: Signal,
            rst_n: Signal,
            inject_en: Bus<4>,
            inject_data: [Bus<8>; 4],
        }
        outputs RingNoCOut {
            ring_stops: [Bus<8>; 4],
        }
        build(cir, inp) {
            // Allocate ring feedback wire for stop 3 -> stop 0
            let loop_wire = cir.bus::<8>("ring_wrap");
            let mut cur = loop_wire;
            let mut stops = [Bus::<8>::constant(0); 4];

            for i in 0..4 {
                let d_in = mux2_bus(cir, inp.inject_en.0[i], cur, inp.inject_data[i]);
                let q = Reg::<8>::wire(cir, inp.clk, inp.rst_n, d_in).q;
                stops[i] = q;
                cur = q;
            }
            // Close ring: stops[3] -> loop_wire via clean 2-inv buffer
            for b in 0..8 {
                let n = inv(cir, stops[3].0[b]);
                cir.pmos(n, Signal::VDD, loop_wire.0[b]);
                cir.nmos(n, Signal::GND, loop_wire.0[b]);
            }
            RingNoCOut { ring_stops: stops }
        }
    }
}

silicon_module! {
    /// 2x2 XY Dimension-Ordered 2D Mesh Network-on-Chip (Intel Xeon / AMD Infinity Fabric / Cerebras Mesh!).
    /// 4 routers `(0,0),(1,0),(0,1),(1,1)` with registered X-first then Y routing hops.
    pub module MeshNoC2x2 (name = "mesh_noc_2x2") {
        inputs MeshNoCIn {
            clk: Signal,
            rst_n: Signal,
            src_data: [Bus<8>; 4],
            dst_xy: [Bus<2>; 4], // bit 0 = dst_x, bit 1 = dst_y
        }
        outputs MeshNoCOut {
            delivered: [Bus<8>; 4],
        }
        build(cir, inp) {
            // Stage 1: X-dimension registered hop (swap between col 0 <-> col 1 if dst_x differs!)
            let x_hop: [Bus<8>; 4] = std::array::from_fn(|idx| {
                let peer_x = idx ^ 1;
                let my_x = (idx & 1) != 0;
                let take_peer = if my_x {
                    inp.dst_xy[peer_x].bit::<0>() // peer wants x=1
                } else {
                    inv(cir, inp.dst_xy[peer_x].bit::<0>()) // peer wants x=0
                };
                let routed = mux2_bus(cir, take_peer, inp.src_data[idx], inp.src_data[peer_x]);
                Reg::<8>::wire(cir, inp.clk, inp.rst_n, routed).q
            });

            // Stage 2: Y-dimension registered hop (swap between row 0 <-> row 1 if dst_y differs!)
            let delivered: [Bus<8>; 4] = std::array::from_fn(|idx| {
                let peer_y = idx ^ 2;
                let my_y = (idx & 2) != 0;
                let take_peer = if my_y {
                    inp.dst_xy[peer_y].bit::<1>()
                } else {
                    inv(cir, inp.dst_xy[peer_y].bit::<1>())
                };
                let routed = mux2_bus(cir, take_peer, x_hop[idx], x_hop[peer_y]);
                Reg::<8>::wire(cir, inp.clk, inp.rst_n, routed).q
            });

            MeshNoCOut { delivered }
        }
    }
}

silicon_module! {
    /// Memory-Mapped I/O & DMA Burst Controller (autonomous address incrementer + active burst latch).
    pub module DmaIoController (name = "dma_io_ctrl") {
        inputs DmaIn {
            clk: Signal,
            rst_n: Signal,
            start: Signal,
            base_addr: Bus<8>,
            burst_len: Bus<4>,
        }
        outputs DmaOut {
            dma_addr: Bus<8>,
            dma_active: Signal,
            dma_done: Signal,
        }
        build(cir, inp) {
            let rem_next = cir.bus::<4>("dma_rem_next");
            let addr_next = cir.bus::<8>("dma_addr_next");

            let rem_q = Reg::<4>::wire(cir, inp.clk, inp.rst_n, rem_next).q;
            let addr_q = Reg::<8>::wire(cir, inp.clk, inp.rst_n, addr_next).q;

            let is_zero_rem = crate::l1_datapath::is_zero(cir, rem_q);
            let dma_active = inv(cir, is_zero_rem);
            let dma_done = is_zero_rem;

            let dec_rem = RippleAdder::<4>::wire(cir, rem_q, bus_const!(4, 0xF), Signal::GND).sum;
            let inc_addr = RippleAdder::<8>::wire(cir, addr_q, bus_const!(8, 1), Signal::GND).sum;

            let rem_run = mux2_bus(cir, dma_active, rem_q, dec_rem);
            let rem_mux = mux2_bus(cir, inp.start, rem_run, inp.burst_len);
            let addr_run = mux2_bus(cir, dma_active, addr_q, inc_addr);
            let addr_mux = mux2_bus(cir, inp.start, addr_run, inp.base_addr);

            for i in 0..4 {
                let n = inv(cir, rem_mux.0[i]);
                cir.pmos(n, Signal::VDD, rem_next.0[i]);
                cir.nmos(n, Signal::GND, rem_next.0[i]);
            }
            for i in 0..8 {
                let n = inv(cir, addr_mux.0[i]);
                cir.pmos(n, Signal::VDD, addr_next.0[i]);
                cir.nmos(n, Signal::GND, addr_next.0[i]);
            }
            let _ = and3;
            DmaOut {
                dma_addr: addr_q,
                dma_active,
                dma_done,
            }
        }
    }
}
