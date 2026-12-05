//! Layer 4: Real-Transistor Intel/AMD/Apple-Class Desktop CPU/SoC (`MiniIntelCore`)
//! & Progressive Cache / 3D V-Cache / NoC / MMU / BPU Ablation Benchmark!
//!
//! 100% static NMOS/PMOS CMOS transistors built strictly from `silicon-core` + `silicon-std`
//! (zero external dependencies, 0 ERC errors, `wasm32-unknown-unknown` compatible).
//!
//! # Architecture (`MiniIntelCore`)
//! Combines all major desktop / workstation CPU subsystems in real static CMOS transistors:
//! - **2-Lane 8-bit SIMD Execution Unit** (`Alu8` lane 0 + `AddSub<8>` lane 1, AVX/NEON style)
//! - **4x8 Dual-Read Single-Write Register File** (`RegFile4x8`)
//! - **L1 2-Way Set-Associative Cache** (`CacheL1Assoc2Way`, parallel dual tag comparators + LRU)
//! - **L2 Unified Cache Bank** (`CacheBankL2`, 8x8 + hierarchical hit mux)
//! - **L3 Shared / AMD 3D V-Cache Slice** (`CacheBankL3`, 16x8, planar OR Tier-1 SoIC-X 3D stack)
//! - **4-Entry 2-Bit Saturating Branch Predictor** (`BranchPredictor2Bit`, `00..11` BHT)
//! - **4-Entry Fully-Associative TLB / MMU** (`MiniTlbMmu4`, VPN->PPN + write-protect page fault)
//! - **4-Stop Clocked Ring NoC** (`RingNoC4`, Intel Skylake / Raptor Lake Client Ring Bus)
//! - **DMA / I/O Burst Controller** (`DmaIoController`, autonomous burst address engine)

use silicon_core::prelude::*;
use silicon_std::prelude::*;

/// Default floorplan routing scale used in the progressive cache/NoC ablation benchmark.
pub const ABLATION_ROUTING_SCALE: f64 = 2.0;

#[cfg(not(target_arch = "wasm32"))]
struct WallTimer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl WallTimer {
    #[inline]
    fn start() -> Self {
        Self(std::time::Instant::now())
    }

    #[inline]
    fn elapsed_ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1_000.0
    }
}

#[cfg(target_arch = "wasm32")]
struct WallTimer;

#[cfg(target_arch = "wasm32")]
impl WallTimer {
    #[inline]
    fn start() -> Self {
        Self
    }

    #[inline]
    fn elapsed_ms(&self) -> f64 {
        0.0
    }
}

/// Complete real-transistor Intel/AMD/Apple-class 8-bit CPU/SoC combining 2-lane SIMD ALU,
/// 3-level cache hierarchy (L1 2-way + L2 + L3/3D V-Cache), 2-bit BPU, 4-entry TLB/MMU,
/// 4-stop Ring NoC, and DMA/I/O Burst Controller.
pub struct MiniIntelCore {
    pub circuit: Circuit,

    // Clock & active-low async reset
    pub clk: Signal,
    pub rst_n: Signal,

    // Register File & 2-Lane SIMD Execution controls
    pub rf_we: Signal,
    pub rf_waddr: Bus<2>,
    pub rf_raddr_a: Bus<2>,
    pub rf_raddr_b: Bus<2>,
    /// Register writeback source: `0 = rf_wdata_ext`, `1 = simd_res0`, `2 = cache_rdata`, `3 = ring_stops[0]`.
    pub rf_wsrc: Bus<2>,
    pub rf_wdata_ext: Bus<8>,
    /// `1` = Lane 0 ALU reads `RegFile4x8` ports A/B; `0` = Lane 0 reads external `simd_a0`/`simd_b0`.
    pub simd_use_rf: Signal,
    pub alu_op: Bus<3>,
    pub simd_a0: Bus<8>,
    pub simd_b0: Bus<8>,
    pub simd_a1: Bus<8>,
    pub simd_b1: Bus<8>,

    // Branch Predictor (4-entry 2-bit saturating BHT) controls
    pub bpu_pc_idx: Bus<2>,
    pub bpu_update_en: Signal,
    pub bpu_actual_taken: Signal,
    /// `1` = feed Lane-0 ALU zero flag as branch resolution; `0` = external `bpu_actual_taken`.
    pub bpu_use_alu_z: Signal,

    // TLB / MMU controls
    pub tlb_we: Signal,
    pub tlb_slot: Bus<2>,
    pub tlb_vpn: Bus<4>,
    pub tlb_ppn_in: Bus<4>,
    pub tlb_writable_in: Signal,
    pub is_write_access: Signal,
    /// `1` = form physical address `{mem_addr[1:0], tlb_ppn_out[3:0]}` and block cache writes on `page_fault`.
    pub use_tlb_addr: Signal,

    // 3-Level Cache Hierarchy controls
    pub mem_addr: Bus<6>,
    pub cache_wdata: Bus<8>,
    /// `1` = store Lane-0 SIMD result into caches; `0` = store external `cache_wdata`.
    pub cache_wsrc_alu: Signal,
    pub l1_we: Signal,
    pub l2_we: Signal,
    pub l3_we: Signal,

    // DMA / I/O Burst Controller controls
    pub dma_start: Signal,
    pub dma_base_addr: Bus<8>,
    pub dma_burst_len: Bus<4>,

    // 4-Stop Clocked Ring NoC controls
    pub noc_inject_en: Bus<4>,
    /// `1` = inject external `noc_inject_data[0..4]`; `0` = inject live `[simd_res0, cache_rdata, l3_rdata, dma_addr]`.
    pub noc_ext_sel: Signal,
    pub noc_inject_data: [Bus<8>; 4],

    // Observable outputs
    pub rf_regs: [Bus<8>; 4],
    pub rf_rdata_a: Bus<8>,
    pub rf_rdata_b: Bus<8>,
    pub simd_res0: Bus<8>,
    pub alu_flag_z: Signal,
    pub alu_flag_c: Signal,
    pub alu_flag_n: Signal,
    pub alu_flag_v: Signal,
    pub simd_res1: Bus<8>,
    pub lane1_carry: Signal,
    pub lane1_zero: Signal,
    pub bpu_predict_taken: Signal,
    pub bpu_counter: Bus<2>,
    pub tlb_ppn_out: Bus<4>,
    pub tlb_hit: Signal,
    pub page_fault: Signal,
    pub l1_rdata: Bus<8>,
    pub l1_hit: Signal,
    pub l1_hit_way1: Signal,
    pub l2_rdata: Bus<8>,
    pub l2_hit: Signal,
    pub l3_rdata: Bus<8>,
    pub l3_hit: Signal,
    pub cache_rdata: Bus<8>,
    pub any_cache_hit: Signal,
    pub dma_addr: Bus<8>,
    pub dma_active: Signal,
    pub dma_done: Signal,
    pub ring_stops: [Bus<8>; 4],
}

impl MiniIntelCore {
    /// Construct the complete real-transistor `MiniIntelCore` SoC netlist.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("MiniIntelCore");

        // Primary inputs
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");

        let rf_we = b.input("rf_we");
        let rf_waddr = b.input_bus::<2>("rf_waddr");
        let rf_raddr_a = b.input_bus::<2>("rf_raddr_a");
        let rf_raddr_b = b.input_bus::<2>("rf_raddr_b");
        let rf_wsrc = b.input_bus::<2>("rf_wsrc");
        let rf_wdata_ext = b.input_bus::<8>("rf_wdata_ext");
        let simd_use_rf = b.input("simd_use_rf");
        let alu_op = b.input_bus::<3>("alu_op");
        let simd_a0 = b.input_bus::<8>("simd_a0");
        let simd_b0 = b.input_bus::<8>("simd_b0");
        let simd_a1 = b.input_bus::<8>("simd_a1");
        let simd_b1 = b.input_bus::<8>("simd_b1");

        let bpu_pc_idx = b.input_bus::<2>("bpu_pc_idx");
        let bpu_update_en = b.input("bpu_update_en");
        let bpu_actual_taken = b.input("bpu_actual_taken");
        let bpu_use_alu_z = b.input("bpu_use_alu_z");

        let tlb_we = b.input("tlb_we");
        let tlb_slot = b.input_bus::<2>("tlb_slot");
        let tlb_vpn = b.input_bus::<4>("tlb_vpn");
        let tlb_ppn_in = b.input_bus::<4>("tlb_ppn_in");
        let tlb_writable_in = b.input("tlb_writable_in");
        let is_write_access = b.input("is_write_access");
        let use_tlb_addr = b.input("use_tlb_addr");

        let mem_addr = b.input_bus::<6>("mem_addr");
        let cache_wdata = b.input_bus::<8>("cache_wdata");
        let cache_wsrc_alu = b.input("cache_wsrc_alu");
        let l1_we = b.input("l1_we");
        let l2_we = b.input("l2_we");
        let l3_we = b.input("l3_we");

        let dma_start = b.input("dma_start");
        let dma_base_addr = b.input_bus::<8>("dma_base_addr");
        let dma_burst_len = b.input_bus::<4>("dma_burst_len");

        let noc_inject_en = b.input_bus::<4>("noc_inject_en");
        let noc_ext_sel = b.input("noc_ext_sel");
        let noc_inject_data = [
            b.input_bus::<8>("noc_in_0"),
            b.input_bus::<8>("noc_in_1"),
            b.input_bus::<8>("noc_in_2"),
            b.input_bus::<8>("noc_in_3"),
        ];

        // Feedback writeback wire into RegFile4x8 (crosses flip-flop boundary — zero comb loop).
        let rf_wdata_wire = b.with_scope("regfile_4x8", |b| b.bus::<8>("rf_wb_bus"));

        // 1. Register File (4x8 Dual-Read, Single-Write)
        let rf = RegFile4x8::wire(
            &mut b,
            clk,
            rst_n,
            rf_we,
            rf_waddr,
            rf_wdata_wire,
            rf_raddr_a,
            rf_raddr_b,
        );

        // 2. 2-Lane 8-bit SIMD Execution Unit (Alu8 Lane 0 + AddSub<8> Lane 1)
        let (alu0, lane1, cache_wdata_eff) = b.with_scope("simd_exec", |b| {
            let a0 = mux2_bus(b, simd_use_rf, simd_a0, rf.rdata_a);
            let b0 = mux2_bus(b, simd_use_rf, simd_b0, rf.rdata_b);
            let alu0 = Alu8::wire(b, a0, b0, alu_op);
            let lane1 = AddSub::<8>::wire(b, simd_a1, simd_b1, alu_op.bit::<0>());
            let wdata_eff = mux2_bus(b, cache_wsrc_alu, cache_wdata, alu0.result);
            (alu0, lane1, wdata_eff)
        });

        // 3. 4-Entry 2-Bit Saturating Branch Predictor (resolved from ALU Z-flag or external)
        let bpu = b.with_scope("branch_pred_2bit", |b| {
            let taken_eff = mux2(b, bpu_use_alu_z, bpu_actual_taken, alu0.flag_z);
            BranchPredictor2Bit::wire(b, clk, rst_n, bpu_pc_idx, bpu_update_en, taken_eff)
        });

        // 4. 4-Entry Virtual->Physical TLB / MMU + physical address & write-protect gate
        let (tlb, eff_addr, l1_we_eff, l2_we_eff, l3_we_eff) =
            b.with_scope("mmu_tlb_4entry", |b| {
                let tlb = MiniTlbMmu4::wire(
                    b,
                    clk,
                    rst_n,
                    tlb_we,
                    tlb_slot,
                    tlb_vpn,
                    tlb_ppn_in,
                    tlb_writable_in,
                    is_write_access,
                );
                let page_off = mem_addr.slice::<0, 2>();
                let phys_addr: Bus<6> = bus_concat!(page_off, tlb.ppn_out => 6);
                let eff_addr = mux2_bus(b, use_tlb_addr, mem_addr, phys_addr);
                let fault_block = and2(b, use_tlb_addr, tlb.page_fault);
                let write_ok = inv(b, fault_block);
                let l1_we_eff = and2(b, l1_we, write_ok);
                let l2_we_eff = and2(b, l2_we, write_ok);
                let l3_we_eff = and2(b, l3_we, write_ok);
                (tlb, eff_addr, l1_we_eff, l2_we_eff, l3_we_eff)
            });

        // 5. L1 2-Way Set-Associative Cache (2 sets x 2 ways x 8-bit + LRU)
        let l1 = CacheL1Assoc2Way::wire(
            &mut b,
            clk,
            rst_n,
            l1_we_eff,
            eff_addr.slice::<0, 5>(),
            cache_wdata_eff,
        );

        // 6. L3 Shared / 3D V-Cache Slice (16x8; placed on Tier 1 in 3D V-Cache topology!)
        let l3 = CacheBankL3::wire(&mut b, clk, rst_n, l3_we_eff, eff_addr, cache_wdata_eff);

        // 7. L2 Unified Cache Bank (8x8) + Hierarchical L1 -> L2 -> L3 Read Priority Controller
        let (l2, cache_rdata, any_cache_hit) = b.with_scope("l2_cache_8x8", |b| {
            let l2 = CacheBankL2::wire(b, clk, rst_n, l2_we_eff, eff_addr, cache_wdata_eff);
            let l2_or_l3 = mux2_bus(b, l2.hit, l3.rdata, l2.rdata);
            let cache_rdata = mux2_bus(b, l1.hit, l2_or_l3, l1.rdata);
            let hit_12 = or2(b, l1.hit, l2.hit);
            let any_hit = or2(b, hit_12, l3.hit);
            (l2, cache_rdata, any_hit)
        });

        // 8. DMA / I/O Burst Controller
        let dma = DmaIoController::wire(&mut b, clk, rst_n, dma_start, dma_base_addr, dma_burst_len);

        // 9. 4-Stop Clocked Ring NoC connecting Core(0) -> L1/L2(1) -> L3 V-Cache(2) -> DMA/IO(3)
        let ring = b.with_scope("ring_noc_4stop", |b| {
            let stop_in = [
                mux2_bus(b, noc_ext_sel, alu0.result, noc_inject_data[0]),
                mux2_bus(b, noc_ext_sel, cache_rdata, noc_inject_data[1]),
                mux2_bus(b, noc_ext_sel, l3.rdata, noc_inject_data[2]),
                mux2_bus(b, noc_ext_sel, dma.dma_addr, noc_inject_data[3]),
            ];
            RingNoC4::wire(b, clk, rst_n, noc_inject_en, stop_in)
        });

        // Close synchronous writeback mux into RegFile4x8 via clean 2-inv buffer
        b.with_scope("regfile_4x8", |b| {
            let wb = mux4_bus(
                b,
                rf_wsrc,
                [rf_wdata_ext, alu0.result, cache_rdata, ring.ring_stops[0]],
            );
            for i in 0..8 {
                let n = inv(b, wb.0[i]);
                b.pmos(n, Signal::VDD, rf_wdata_wire.0[i]);
                b.nmos(n, Signal::GND, rf_wdata_wire.0[i]);
            }
        });

        // Outputs & Probes
        b.output_bus("simd_res0", alu0.result);
        b.output("alu_flag_z", alu0.flag_z);
        b.output("alu_flag_c", alu0.flag_c);
        b.output("alu_flag_n", alu0.flag_n);
        b.output("alu_flag_v", alu0.flag_v);
        b.output_bus("simd_res1", lane1.result);
        b.output("lane1_carry", lane1.carry);
        b.output("lane1_zero", lane1.zero);
        b.output("bpu_predict_taken", bpu.predict_taken);
        b.output_bus("bpu_counter", bpu.counter_val);
        b.output_bus("tlb_ppn_out", tlb.ppn_out);
        b.output("tlb_hit", tlb.tlb_hit);
        b.output("page_fault", tlb.page_fault);
        b.output_bus("l1_rdata", l1.rdata);
        b.output("l1_hit", l1.hit);
        b.output("l1_hit_way1", l1.hit_way1);
        b.output_bus("l2_rdata", l2.rdata);
        b.output("l2_hit", l2.hit);
        b.output_bus("l3_rdata", l3.rdata);
        b.output("l3_hit", l3.hit);
        b.output_bus("cache_rdata", cache_rdata);
        b.output("any_cache_hit", any_cache_hit);
        b.output_bus("dma_addr", dma.dma_addr);
        b.output("dma_active", dma.dma_active);
        b.output("dma_done", dma.dma_done);
        for i in 0..4 {
            b.output_bus(&format!("ring_stop_{i}"), ring.ring_stops[i]);
            b.probe_bus(&format!("rf_r{i}"), rf.regs[i]);
        }
        b.probe_bus("rf_rdata_a", rf.rdata_a);
        b.probe_bus("rf_rdata_b", rf.rdata_b);

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            rf_we,
            rf_waddr,
            rf_raddr_a,
            rf_raddr_b,
            rf_wsrc,
            rf_wdata_ext,
            simd_use_rf,
            alu_op,
            simd_a0,
            simd_b0,
            simd_a1,
            simd_b1,
            bpu_pc_idx,
            bpu_update_en,
            bpu_actual_taken,
            bpu_use_alu_z,
            tlb_we,
            tlb_slot,
            tlb_vpn,
            tlb_ppn_in,
            tlb_writable_in,
            is_write_access,
            use_tlb_addr,
            mem_addr,
            cache_wdata,
            cache_wsrc_alu,
            l1_we,
            l2_we,
            l3_we,
            dma_start,
            dma_base_addr,
            dma_burst_len,
            noc_inject_en,
            noc_ext_sel,
            noc_inject_data,
            rf_regs: rf.regs,
            rf_rdata_a: rf.rdata_a,
            rf_rdata_b: rf.rdata_b,
            simd_res0: alu0.result,
            alu_flag_z: alu0.flag_z,
            alu_flag_c: alu0.flag_c,
            alu_flag_n: alu0.flag_n,
            alu_flag_v: alu0.flag_v,
            simd_res1: lane1.result,
            lane1_carry: lane1.carry,
            lane1_zero: lane1.zero,
            bpu_predict_taken: bpu.predict_taken,
            bpu_counter: bpu.counter_val,
            tlb_ppn_out: tlb.ppn_out,
            tlb_hit: tlb.tlb_hit,
            page_fault: tlb.page_fault,
            l1_rdata: l1.rdata,
            l1_hit: l1.hit,
            l1_hit_way1: l1.hit_way1,
            l2_rdata: l2.rdata,
            l2_hit: l2.hit,
            l3_rdata: l3.rdata,
            l3_hit: l3.hit,
            cache_rdata,
            any_cache_hit,
            dma_addr: dma.dma_addr,
            dma_active: dma.dma_active,
            dma_done: dma.dma_done,
            ring_stops: ring.ring_stops,
        }
    }

    fn base_core_hints() -> Vec<PlacementHint> {
        vec![
            PlacementHint {
                scope_match: "branch_pred_2bit".into(),
                label: "BPU (2-Bit BHT)".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "regfile_4x8".into(),
                label: "RegFile 4x8".into(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 1,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "simd_exec".into(),
                label: "2-Lane SIMD ALU".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "dma_io_ctrl".into(),
                label: "DMA / I/O Ctrl".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 3,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "mmu_tlb_4entry".into(),
                label: "MMU / 4-Entry TLB".into(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 0,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "l1_cache_2way".into(),
                label: "L1 2-Way Cache".into(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 1,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "l2_cache_8x8".into(),
                label: "L2 Unified Cache".into(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 2,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "ring_noc_4stop".into(),
                label: "4-Stop Ring NoC".into(),
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 3,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
        ]
    }

    /// 1-Tier Intel-style planar die (`6x2` grid): Core + L1/L2 + Uncore on left `4x2`,
    /// L3 Cache (`l3_vcache_16x8`) side-by-side on the same silicon tier at `(4, 0, 2x2)`.
    pub fn topology3d_planar(&self, foundry: FoundrySpec, scale: f64) -> Topology3D {
        let mut hints = Self::base_core_hints();
        hints.push(PlacementHint {
            scope_match: "l3_vcache_16x8".into(),
            label: "L3 Planar Cache (16x8)".into(),
            role: BlockRole::Memory,
            tier_z: 0,
            grid_x: 4,
            grid_y: 0,
            grid_w: 2,
            grid_h: 2,
        });
        Topology3D::build_from_grid(&self.circuit, foundry, 1, 6, 2, &hints, scale)
    }

    /// 2-Tier **AMD 3D V-Cache** layout (`4x2` footprint x 2 tiers): stacks `l3_vcache_16x8`
    /// directly on Tier 1 centered over the Tier-0 core/L1/L2 fabric via SoIC-X Cu-Cu hybrid bonds!
    pub fn topology3d_vcache(&self, foundry: FoundrySpec, scale: f64) -> Topology3D {
        let mut hints = Self::base_core_hints();
        hints.push(PlacementHint {
            scope_match: "l3_vcache_16x8".into(),
            label: "L3 3D V-Cache (Tier 1)".into(),
            role: BlockRole::Memory,
            tier_z: 1,
            grid_x: 1,
            grid_y: 0,
            grid_w: 2,
            grid_h: 2,
        });
        Topology3D::build_from_grid(&self.circuit, foundry, 2, 4, 2, &hints, scale)
    }

    /// Clear all control inputs and asynchronously reset every flip-flop across all subsystems.
    pub fn reset_sim(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.rf_we, false);
        sim.set_bus(self.rf_waddr, 0);
        sim.set_bus(self.rf_raddr_a, 0);
        sim.set_bus(self.rf_raddr_b, 0);
        sim.set_bus(self.rf_wsrc, 0);
        sim.set_bus(self.rf_wdata_ext, 0);
        sim.set_input(self.simd_use_rf, false);
        sim.set_bus(self.alu_op, 0);
        sim.set_bus(self.simd_a0, 0);
        sim.set_bus(self.simd_b0, 0);
        sim.set_bus(self.simd_a1, 0);
        sim.set_bus(self.simd_b1, 0);

        sim.set_bus(self.bpu_pc_idx, 0);
        sim.set_input(self.bpu_update_en, false);
        sim.set_input(self.bpu_actual_taken, false);
        sim.set_input(self.bpu_use_alu_z, false);

        sim.set_input(self.tlb_we, false);
        sim.set_bus(self.tlb_slot, 0);
        sim.set_bus(self.tlb_vpn, 0);
        sim.set_bus(self.tlb_ppn_in, 0);
        sim.set_input(self.tlb_writable_in, false);
        sim.set_input(self.is_write_access, false);
        sim.set_input(self.use_tlb_addr, false);

        sim.set_bus(self.mem_addr, 0);
        sim.set_bus(self.cache_wdata, 0);
        sim.set_input(self.cache_wsrc_alu, false);
        sim.set_input(self.l1_we, false);
        sim.set_input(self.l2_we, false);
        sim.set_input(self.l3_we, false);

        sim.set_input(self.dma_start, false);
        sim.set_bus(self.dma_base_addr, 0);
        sim.set_bus(self.dma_burst_len, 0);

        sim.set_bus(self.noc_inject_en, 0);
        sim.set_input(self.noc_ext_sel, false);
        for d in self.noc_inject_data {
            sim.set_bus(d, 0);
        }

        sim.settle();
        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    /// End-to-end transistor-level verification of EVERY subsystem in `MiniIntelCore`
    /// using `FastSiliconSim`:
    /// - 0 ERC errors (no shorted transistors, floating gates, or undriven outputs)
    /// - 2-Lane SIMD ALU + RegFile4x8 parallel vector ops & writeback
    /// - L1 2-way set-associative cache hit/miss/eviction across both ways
    /// - L2 & L3 cache store/hit + priority hierarchy
    /// - 2-bit saturating Branch Predictor training `00 -> 01 -> 10 -> 11 -> 10 -> 01 -> 00`
    /// - 4-entry TLB VPN->PPN translation & `page_fault = 1` on write to read-only page
    /// - 4-stop Ring NoC full 360-degree packet circulation
    /// - DMA/IO burst address increment & burst-length decrement to completion
    pub fn verify_all_subsystems(&self) -> Result<(), String> {
        let report = analyze_silicon(&self.circuit);
        if !report.erc_passed() {
            return Err(format!(
                "MiniIntelCore ERC failed: shorted={}, floating_gates={}, undriven_outputs={}",
                report.shorted_transistors,
                report.floating_gates.len(),
                report.undriven_outputs.len()
            ));
        }

        let mut sim = FastSiliconSim::new(&self.circuit)?;
        self.reset_sim(&mut sim);

        // --- 1. 2-Lane 8-bit SIMD ALU + RegFile4x8 ---
        sim.set_input(self.rf_we, true);
        sim.set_bus(self.rf_wsrc, 0);
        sim.set_bus(self.rf_waddr, 0);
        sim.set_bus(self.rf_wdata_ext, 25);
        sim.settle();
        sim.clock_tick(self.clk);

        sim.set_bus(self.rf_waddr, 1);
        sim.set_bus(self.rf_wdata_ext, 17);
        sim.settle();
        sim.clock_tick(self.clk);

        // Parallel 2-lane vector ADD: Lane 0 = R0 + R1 (25 + 17 = 42), Lane 1 = 100 + 55 = 155
        sim.set_input(self.rf_we, true);
        sim.set_bus(self.rf_wsrc, 1); // write back simd_res0 -> R2
        sim.set_bus(self.rf_waddr, 2);
        sim.set_bus(self.rf_raddr_a, 0);
        sim.set_bus(self.rf_raddr_b, 1);
        sim.set_input(self.simd_use_rf, true);
        sim.set_bus(self.alu_op, ALU_ADD as u64);
        sim.set_bus(self.simd_a1, 100);
        sim.set_bus(self.simd_b1, 55);
        sim.settle();
        if sim.get_bus(self.simd_res0) != 42 || sim.get_bus(self.simd_res1) != 155 {
            return Err(format!(
                "2-Lane SIMD ADD mismatch: lane0={}, lane1={}",
                sim.get_bus(self.simd_res0),
                sim.get_bus(self.simd_res1)
            ));
        }
        sim.clock_tick(self.clk);
        sim.set_input(self.rf_we, false);
        sim.settle();
        if sim.get_bus(self.rf_regs[2]) != 42 {
            return Err(format!(
                "RegFile writeback mismatch: expected R2=42, got {}",
                sim.get_bus(self.rf_regs[2])
            ));
        }

        // Parallel 2-lane vector SUB: Lane 0 = 25 - 17 = 8, Lane 1 = 100 - 55 = 45
        sim.set_bus(self.alu_op, ALU_SUB as u64);
        sim.settle();
        if sim.get_bus(self.simd_res0) != 8 || sim.get_bus(self.simd_res1) != 45 {
            return Err(format!(
                "2-Lane SIMD SUB mismatch: lane0={}, lane1={}",
                sim.get_bus(self.simd_res0),
                sim.get_bus(self.simd_res1)
            ));
        }
        sim.set_input(self.simd_use_rf, false);

        // --- 2. L1 2-Way Set-Associative Cache (both ways + LRU eviction) ---
        sim.set_input(self.use_tlb_addr, false);
        sim.set_input(self.cache_wsrc_alu, false);

        // Set 0, Tag 3 => addr[4:0] = (3 << 1) | 0 = 0x06
        let addr_s0_t3 = 0x06u64;
        let addr_s0_t5 = 0x0Au64; // Set 0, Tag 5
        let addr_s0_t7 = 0x0Eu64; // Set 0, Tag 7

        sim.set_bus(self.mem_addr, addr_s0_t3);
        sim.settle();
        if sim.get(self.l1_hit) {
            return Err("L1 2-way unexpectedly hit after reset".into());
        }

        // Write Tag 3 -> lands in Way 0
        sim.set_bus(self.cache_wdata, 0xAB);
        sim.set_input(self.l1_we, true);
        sim.settle();
        sim.clock_tick(self.clk);

        // Write Tag 5 -> LRU toggled, lands in Way 1
        sim.set_bus(self.mem_addr, addr_s0_t5);
        sim.set_bus(self.cache_wdata, 0xCD);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.l1_we, false);

        // Verify Tag 3 hits Way 0
        sim.set_bus(self.mem_addr, addr_s0_t3);
        sim.settle();
        if !sim.get(self.l1_hit) || sim.get(self.l1_hit_way1) || sim.get_bus(self.l1_rdata) != 0xAB
        {
            return Err(format!(
                "L1 Way 0 check failed: hit={}, way1={}, data={:#x}",
                sim.get(self.l1_hit),
                sim.get(self.l1_hit_way1),
                sim.get_bus(self.l1_rdata)
            ));
        }

        // Verify Tag 5 hits Way 1 simultaneously in the same set!
        sim.set_bus(self.mem_addr, addr_s0_t5);
        sim.settle();
        if !sim.get(self.l1_hit) || !sim.get(self.l1_hit_way1) || sim.get_bus(self.l1_rdata) != 0xCD
        {
            return Err(format!(
                "L1 Way 1 check failed: hit={}, way1={}, data={:#x}",
                sim.get(self.l1_hit),
                sim.get(self.l1_hit_way1),
                sim.get_bus(self.l1_rdata)
            ));
        }

        // Verify uncached Tag 7 misses
        sim.set_bus(self.mem_addr, addr_s0_t7);
        sim.settle();
        if sim.get(self.l1_hit) {
            return Err("L1 2-way false hit on uncached Tag 7".into());
        }

        // Write Tag 7 -> LRU evicts Way 0 (Tag 3), preserves Way 1 (Tag 5)
        sim.set_bus(self.cache_wdata, 0xEF);
        sim.set_input(self.l1_we, true);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.l1_we, false);

        sim.set_bus(self.mem_addr, addr_s0_t7);
        sim.settle();
        if !sim.get(self.l1_hit) || sim.get(self.l1_hit_way1) || sim.get_bus(self.l1_rdata) != 0xEF
        {
            return Err("L1 LRU replacement into Way 0 failed".into());
        }
        sim.set_bus(self.mem_addr, addr_s0_t3);
        sim.settle();
        if sim.get(self.l1_hit) {
            return Err("L1 evicted Tag 3 still hit".into());
        }
        sim.set_bus(self.mem_addr, addr_s0_t5);
        sim.settle();
        if !sim.get(self.l1_hit) || !sim.get(self.l1_hit_way1) || sim.get_bus(self.l1_rdata) != 0xCD
        {
            return Err("L1 Way 1 Tag 5 was clobbered during Way 0 eviction".into());
        }

        // --- 3. L2 Unified Cache & L3 Shared / V-Cache ---
        let l2_addr = 0b101_011u64; // tag=5, idx=3
        let l2_miss_addr = 0b010_011u64; // tag=2, idx=3
        sim.set_bus(self.mem_addr, l2_addr);
        sim.set_bus(self.cache_wdata, 0x77);
        sim.set_input(self.l2_we, true);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.l2_we, false);
        sim.settle();
        if !sim.get(self.l2_hit)
            || sim.get_bus(self.l2_rdata) != 0x77
            || sim.get_bus(self.cache_rdata) != 0x77
        {
            return Err(format!(
                "L2 store/hit failed: hit={}, l2_rdata={:#x}, cache_rdata={:#x}",
                sim.get(self.l2_hit),
                sim.get_bus(self.l2_rdata),
                sim.get_bus(self.cache_rdata)
            ));
        }
        sim.set_bus(self.mem_addr, l2_miss_addr);
        sim.settle();
        if sim.get(self.l2_hit) {
            return Err("L2 false hit on mismatched tag".into());
        }

        let l3_addr = 0b11_1001u64; // tag=3, idx=9
        let l3_miss_addr = 0b01_1001u64; // tag=1, idx=9
        sim.set_bus(self.mem_addr, l3_addr);
        sim.set_bus(self.cache_wdata, 0x99);
        sim.set_input(self.l3_we, true);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.l3_we, false);
        sim.settle();
        if !sim.get(self.l3_hit)
            || sim.get_bus(self.l3_rdata) != 0x99
            || sim.get_bus(self.cache_rdata) != 0x99
            || !sim.get(self.any_cache_hit)
        {
            return Err(format!(
                "L3 store/hit failed: hit={}, l3_rdata={:#x}, cache_rdata={:#x}",
                sim.get(self.l3_hit),
                sim.get_bus(self.l3_rdata),
                sim.get_bus(self.cache_rdata)
            ));
        }
        sim.set_bus(self.mem_addr, l3_miss_addr);
        sim.settle();
        if sim.get(self.l3_hit) {
            return Err("L3 false hit on mismatched tag".into());
        }

        // --- 4. 4-Entry 2-Bit Saturating Branch Predictor (00 -> 01 -> 10 -> 11 -> 10 -> 01 -> 00) ---
        sim.set_input(self.bpu_use_alu_z, false);
        sim.set_bus(self.bpu_pc_idx, 2);
        sim.set_input(self.bpu_update_en, false);
        sim.settle();
        if sim.get_bus(self.bpu_counter) != 0b00 || sim.get(self.bpu_predict_taken) {
            return Err("BPU initial state not 00 / Not Taken".into());
        }

        let up_seq = [(0b01, false), (0b10, true), (0b11, true), (0b11, true)];
        sim.set_input(self.bpu_update_en, true);
        sim.set_input(self.bpu_actual_taken, true);
        for (step, &(exp_cnt, exp_pred)) in up_seq.iter().enumerate() {
            sim.settle();
            sim.clock_tick(self.clk);
            let got_cnt = sim.get_bus(self.bpu_counter);
            let got_pred = sim.get(self.bpu_predict_taken);
            if got_cnt != exp_cnt || got_pred != exp_pred {
                return Err(format!(
                    "BPU upward train step {step}: expected ({exp_cnt:02b}, {exp_pred}), got ({got_cnt:02b}, {got_pred})"
                ));
            }
        }

        let down_seq = [(0b10, true), (0b01, false), (0b00, false), (0b00, false)];
        sim.set_input(self.bpu_actual_taken, false);
        for (step, &(exp_cnt, exp_pred)) in down_seq.iter().enumerate() {
            sim.settle();
            sim.clock_tick(self.clk);
            let got_cnt = sim.get_bus(self.bpu_counter);
            let got_pred = sim.get(self.bpu_predict_taken);
            if got_cnt != exp_cnt || got_pred != exp_pred {
                return Err(format!(
                    "BPU downward train step {step}: expected ({exp_cnt:02b}, {exp_pred}), got ({got_cnt:02b}, {got_pred})"
                ));
            }
        }
        sim.set_input(self.bpu_update_en, false);

        // --- 5. 4-Entry TLB / MMU (VPN->PPN translation + read-only write-protect page fault) ---
        sim.set_bus(self.tlb_vpn, 0x5);
        sim.set_input(self.is_write_access, false);
        sim.settle();
        if sim.get(self.tlb_hit) || !sim.get(self.page_fault) {
            return Err("TLB failed to raise page_fault on unmapped VPN".into());
        }

        // Map slot 0: VPN 0x5 -> PPN 0xA (writable)
        sim.set_input(self.tlb_we, true);
        sim.set_bus(self.tlb_slot, 0);
        sim.set_bus(self.tlb_vpn, 0x5);
        sim.set_bus(self.tlb_ppn_in, 0xA);
        sim.set_input(self.tlb_writable_in, true);
        sim.settle();
        sim.clock_tick(self.clk);

        // Map slot 1: VPN 0x3 -> PPN 0xC (read-only!)
        sim.set_bus(self.tlb_slot, 1);
        sim.set_bus(self.tlb_vpn, 0x3);
        sim.set_bus(self.tlb_ppn_in, 0xC);
        sim.set_input(self.tlb_writable_in, false);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.tlb_we, false);

        // Writable page read & write succeed
        sim.set_bus(self.tlb_vpn, 0x5);
        sim.set_input(self.is_write_access, true);
        sim.settle();
        if !sim.get(self.tlb_hit)
            || sim.get_bus(self.tlb_ppn_out) != 0xA
            || sim.get(self.page_fault)
        {
            return Err("TLB writable page translation failed".into());
        }

        // Read-only page: read succeeds, write raises page_fault = 1!
        sim.set_bus(self.tlb_vpn, 0x3);
        sim.set_input(self.is_write_access, false);
        sim.settle();
        if !sim.get(self.tlb_hit)
            || sim.get_bus(self.tlb_ppn_out) != 0xC
            || sim.get(self.page_fault)
        {
            return Err("TLB read-only page read unexpectedly faulted".into());
        }

        sim.set_input(self.is_write_access, true);
        sim.settle();
        if !sim.get(self.tlb_hit)
            || sim.get_bus(self.tlb_ppn_out) != 0xC
            || !sim.get(self.page_fault)
        {
            return Err("TLB failed to raise page_fault=1 on write to read-only page".into());
        }

        // Verify hardware write-protect blocks L3 store through TLB when use_tlb_addr=1!
        sim.set_input(self.use_tlb_addr, true);
        sim.set_bus(self.mem_addr, 0x02); // page_offset = 2 => phys_addr = (0xC << 2) | 2 = 0x32
        sim.set_bus(self.cache_wdata, 0x55);
        sim.set_input(self.l3_we, true);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.l3_we, false);
        sim.set_input(self.is_write_access, false);
        sim.settle();
        if sim.get(self.l3_hit) {
            return Err("Write-protected TLB page allowed unauthorized L3 cache write".into());
        }
        sim.set_input(self.use_tlb_addr, false);

        // --- 6. 4-Stop Clocked Ring NoC (360-degree packet circulation) ---
        sim.set_input(self.noc_ext_sel, true);
        sim.set_bus(self.noc_inject_en, 0b0001);
        sim.set_bus(self.noc_inject_data[0], 0x5A);
        sim.settle();
        sim.clock_tick(self.clk);
        if sim.get_bus(self.ring_stops[0]) != 0x5A {
            return Err(format!(
                "RingNoC inject at stop 0 failed: got {:#x}",
                sim.get_bus(self.ring_stops[0])
            ));
        }

        sim.set_bus(self.noc_inject_en, 0);
        for expected_stop in [1usize, 2, 3, 0] {
            sim.settle();
            sim.clock_tick(self.clk);
            let got = sim.get_bus(self.ring_stops[expected_stop]);
            if got != 0x5A {
                return Err(format!(
                    "RingNoC circulation failed at stop {expected_stop}: expected 0x5A, got {got:#x}"
                ));
            }
        }
        sim.set_input(self.noc_ext_sel, false);

        // --- 7. DMA / I/O Burst Controller ---
        if sim.get(self.dma_active) || !sim.get(self.dma_done) {
            return Err("DMA controller not idle after reset".into());
        }

        sim.set_input(self.dma_start, true);
        sim.set_bus(self.dma_base_addr, 0x40);
        sim.set_bus(self.dma_burst_len, 4);
        sim.settle();
        sim.clock_tick(self.clk);
        sim.set_input(self.dma_start, false);

        if sim.get_bus(self.dma_addr) != 0x40 || !sim.get(self.dma_active) || sim.get(self.dma_done)
        {
            return Err(format!(
                "DMA burst start failed: addr={:#x}, active={}, done={}",
                sim.get_bus(self.dma_addr),
                sim.get(self.dma_active),
                sim.get(self.dma_done)
            ));
        }

        for step in 1u64..=4 {
            sim.settle();
            sim.clock_tick(self.clk);
            let exp_addr = 0x40 + step;
            let exp_done = step == 4;
            let exp_active = !exp_done;
            if sim.get_bus(self.dma_addr) != exp_addr
                || sim.get(self.dma_active) != exp_active
                || sim.get(self.dma_done) != exp_done
            {
                return Err(format!(
                    "DMA step {step} mismatch: addr={:#x} (exp {exp_addr:#x}), active={} (exp {exp_active}), done={} (exp {exp_done})",
                    sim.get_bus(self.dma_addr),
                    sim.get(self.dma_active),
                    sim.get(self.dma_done)
                ));
            }
        }

        // One extra idle tick verifies address holds steady once burst completes
        sim.settle();
        sim.clock_tick(self.clk);
        if sim.get_bus(self.dma_addr) != 0x44 || sim.get(self.dma_active) || !sim.get(self.dma_done)
        {
            return Err("DMA did not hold final state after burst completion".into());
        }

        Ok(())
    }
}

/// One row of the progressive real-transistor Cache / 3D V-Cache / NoC / MMU / BPU ablation study.
#[derive(Clone, Debug)]
pub struct AblationRow {
    pub variant_name: String,
    pub tiers: usize,
    pub total_transistors: usize,
    pub pmos_count: usize,
    pub nmos_count: usize,
    /// Transistor multiplier relative to Variant 1 (`Bare 8-bit Compute Core`).
    pub transistor_overhead_x: f64,
    pub critical_depth_stages: usize,
    pub gate_delay_ps: f64,
    pub wire_delay_ps: f64,
    pub avg_wire_um: f64,
    pub longest_wire_um: f64,
    pub vertical_3d_wires: usize,
    pub footprint_um2: f64,
    /// Typical-Typical (25C) Fmax (MHz) from `SignOffReport`.
    pub tt_fmax_mhz: f64,
    /// Worst-case Slow-Slow (105C, -10% Vdd + IR-drop) Sign-Off Fmax (MHz).
    pub signoff_fmax_mhz: f64,
    /// Percentage Fmax slowdown relative to Variant 1 (`+` = slower, `-` = faster).
    pub slowdown_vs_bare_pct: f64,
    pub erc_passed: bool,
    pub signoff_all_pass: bool,
    /// End-to-end circuit build + `CompiledSilicon::compile` time in milliseconds (`0.0` on wasm32).
    pub compile_time_ms: f64,
    pub signoff: SignOffReport,
}

/// Direct real-transistor comparison row for `RingNoC4` vs `MeshNoC2x2`.
#[derive(Clone, Debug)]
pub struct NoCComparisonRow {
    pub noc_name: &'static str,
    /// Exact transistor count of the standalone NoC router fabric itself (`RingNoC4` vs `MeshNoC2x2`).
    pub noc_transistors: usize,
    /// Total transistor count including 4 registered endpoint tiles for inter-block wirelength extraction.
    pub fabric_total_transistors: usize,
    pub critical_depth_stages: usize,
    pub gate_delay_ps: f64,
    pub wire_delay_ps: f64,
    pub avg_wire_um: f64,
    pub longest_wire_um: f64,
    pub tt_fmax_mhz: f64,
    pub signoff_fmax_mhz: f64,
    pub erc_passed: bool,
    pub compile_time_ms: f64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CacheVariantKind {
    BareCore,
    L1Direct,
    L1TwoWay,
    L1L2,
    L1L2L3Planar,
    L1L2L3VCache,
}

/// Build one of the 6 progressive core+cache real-transistor variants (Variants 1..6).
fn build_progressive_variant(kind: CacheVariantKind) -> (Circuit, Vec<PlacementHint>, usize, usize, usize) {
    let name = match kind {
        CacheVariantKind::BareCore => "BareCore8",
        CacheVariantKind::L1Direct => "Core_L1DM",
        CacheVariantKind::L1TwoWay => "Core_L1_2Way",
        CacheVariantKind::L1L2 => "Core_L1_L2",
        CacheVariantKind::L1L2L3Planar => "Core_L1_L2_L3_Planar",
        CacheVariantKind::L1L2L3VCache => "Core_L1_L2_L3_3DVCache",
    };

    let mut b = CircuitBuilder::new(name);
    let clk = b.input("clk");
    let rst_n = b.input("rst_n");
    let rf_we = b.input("rf_we");
    let rf_waddr = b.input_bus::<2>("rf_waddr");
    let rf_raddr_a = b.input_bus::<2>("rf_raddr_a");
    let rf_raddr_b = b.input_bus::<2>("rf_raddr_b");
    let rf_wdata_ext = b.input_bus::<8>("rf_wdata_ext");
    let wb_sel = b.input("wb_sel");
    let alu_op = b.input_bus::<3>("alu_op");

    let rf_wdata_wire = b.with_scope("regfile_4x8", |b| b.bus::<8>("rf_wb"));
    let rf = RegFile4x8::wire(
        &mut b,
        clk,
        rst_n,
        rf_we,
        rf_waddr,
        rf_wdata_wire,
        rf_raddr_a,
        rf_raddr_b,
    );
    let alu = Alu8::wire(&mut b, rf.rdata_a, rf.rdata_b, alu_op);
    b.output_bus("alu_result", alu.result);
    b.output("alu_flag_z", alu.flag_z);

    let wb_src = match kind {
        CacheVariantKind::BareCore => alu.result,
        CacheVariantKind::L1Direct => {
            let mem_addr = b.input_bus::<6>("mem_addr");
            let l1_we = b.input("l1_we");
            let l1 = CacheL1Direct4x8::wire(&mut b, clk, rst_n, l1_we, mem_addr, alu.result);
            b.output_bus("l1_rdata", l1.rdata);
            b.output("l1_hit", l1.hit);
            b.with_scope("regfile_4x8", |b| mux2_bus(b, l1.hit, alu.result, l1.rdata))
        }
        CacheVariantKind::L1TwoWay => {
            let mem_addr = b.input_bus::<5>("mem_addr");
            let l1_we = b.input("l1_we");
            let l1 = CacheL1Assoc2Way::wire(&mut b, clk, rst_n, l1_we, mem_addr, alu.result);
            b.output_bus("l1_rdata", l1.rdata);
            b.output("l1_hit", l1.hit);
            b.output("l1_hit_way1", l1.hit_way1);
            b.with_scope("regfile_4x8", |b| mux2_bus(b, l1.hit, alu.result, l1.rdata))
        }
        CacheVariantKind::L1L2 => {
            let mem_addr = b.input_bus::<6>("mem_addr");
            let l1_we = b.input("l1_we");
            let l2_we = b.input("l2_we");
            let l1 = CacheL1Assoc2Way::wire(
                &mut b,
                clk,
                rst_n,
                l1_we,
                mem_addr.slice::<0, 5>(),
                alu.result,
            );
            let (l2, cache_rdata, any_hit) = b.with_scope("l2_cache_8x8", |b| {
                let l2 = CacheBankL2::wire(b, clk, rst_n, l2_we, mem_addr, alu.result);
                let data = mux2_bus(b, l1.hit, l2.rdata, l1.rdata);
                let hit = or2(b, l1.hit, l2.hit);
                (l2, data, hit)
            });
            b.output_bus("l1_rdata", l1.rdata);
            b.output("l1_hit", l1.hit);
            b.output_bus("l2_rdata", l2.rdata);
            b.output("l2_hit", l2.hit);
            b.output_bus("cache_rdata", cache_rdata);
            b.output("any_hit", any_hit);
            b.with_scope("regfile_4x8", |b| {
                mux2_bus(b, any_hit, alu.result, cache_rdata)
            })
        }
        CacheVariantKind::L1L2L3Planar | CacheVariantKind::L1L2L3VCache => {
            let mem_addr = b.input_bus::<6>("mem_addr");
            let l1_we = b.input("l1_we");
            let l2_we = b.input("l2_we");
            let l3_we = b.input("l3_we");
            // Buffer address inside core/alu scope so real inter-block wires fan out to L1/L2/L3
            // (and vertically via SoIC-X hybrid bonds to Tier-1 L3 V-Cache!).
            let addr_buf = b.with_scope("alu8", |b| {
                mem_addr.map(|bit| {
                    let n = inv(b, bit);
                    inv(b, n)
                })
            });
            let l1 = CacheL1Assoc2Way::wire(
                &mut b,
                clk,
                rst_n,
                l1_we,
                addr_buf.slice::<0, 5>(),
                alu.result,
            );
            let l3 = CacheBankL3::wire(&mut b, clk, rst_n, l3_we, addr_buf, alu.result);
            let (l2, cache_rdata, any_hit) = b.with_scope("l2_cache_8x8", |b| {
                let l2 = CacheBankL2::wire(b, clk, rst_n, l2_we, addr_buf, alu.result);
                let l2_or_l3 = mux2_bus(b, l2.hit, l3.rdata, l2.rdata);
                let data = mux2_bus(b, l1.hit, l2_or_l3, l1.rdata);
                let hit_12 = or2(b, l1.hit, l2.hit);
                let hit = or2(b, hit_12, l3.hit);
                (l2, data, hit)
            });
            b.output_bus("l1_rdata", l1.rdata);
            b.output("l1_hit", l1.hit);
            b.output_bus("l2_rdata", l2.rdata);
            b.output("l2_hit", l2.hit);
            b.output_bus("l3_rdata", l3.rdata);
            b.output("l3_hit", l3.hit);
            b.output_bus("cache_rdata", cache_rdata);
            b.output("any_hit", any_hit);
            b.with_scope("regfile_4x8", |b| {
                mux2_bus(b, any_hit, alu.result, cache_rdata)
            })
        }
    };

    b.with_scope("regfile_4x8", |b| {
        let wb = mux2_bus(b, wb_sel, rf_wdata_ext, wb_src);
        for i in 0..8 {
            let n = inv(b, wb.0[i]);
            b.pmos(n, Signal::VDD, rf_wdata_wire.0[i]);
            b.nmos(n, Signal::GND, rf_wdata_wire.0[i]);
        }
    });

    let circuit = b.build();

    let (hints, tiers, cols, rows) = match kind {
        CacheVariantKind::BareCore => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
            ],
            1,
            2,
            1,
        ),
        CacheVariantKind::L1Direct => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l1_cache_dm".into(),
                    label: "L1 Direct-Mapped (4x8)".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 1,
                    grid_w: 2,
                    grid_h: 1,
                },
            ],
            1,
            2,
            2,
        ),
        CacheVariantKind::L1TwoWay => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l1_cache_2way".into(),
                    label: "L1 2-Way Set-Assoc".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 1,
                    grid_w: 2,
                    grid_h: 1,
                },
            ],
            1,
            2,
            2,
        ),
        CacheVariantKind::L1L2 => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l1_cache_2way".into(),
                    label: "L1 2-Way Set-Assoc".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l2_cache_8x8".into(),
                    label: "L2 Unified (8x8)".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
            ],
            1,
            2,
            2,
        ),
        CacheVariantKind::L1L2L3Planar => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l1_cache_2way".into(),
                    label: "L1 2-Way Set-Assoc".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l2_cache_8x8".into(),
                    label: "L2 Unified (8x8)".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l3_vcache_16x8".into(),
                    label: "L3 Planar Cache (16x8)".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 2,
                    grid_y: 0,
                    grid_w: 2,
                    grid_h: 2,
                },
            ],
            1,
            4,
            2,
        ),
        CacheVariantKind::L1L2L3VCache => (
            vec![
                PlacementHint {
                    scope_match: "regfile_4x8".into(),
                    label: "RegFile 4x8".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "alu8".into(),
                    label: "Alu8 Compute".into(),
                    role: BlockRole::Compute,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 0,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l1_cache_2way".into(),
                    label: "L1 2-Way Set-Assoc".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 0,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l2_cache_8x8".into(),
                    label: "L2 Unified (8x8)".into(),
                    role: BlockRole::Memory,
                    tier_z: 0,
                    grid_x: 1,
                    grid_y: 1,
                    grid_w: 1,
                    grid_h: 1,
                },
                PlacementHint {
                    scope_match: "l3_vcache_16x8".into(),
                    label: "L3 3D V-Cache (Tier 1)".into(),
                    role: BlockRole::Memory,
                    tier_z: 1,
                    grid_x: 0,
                    grid_y: 0,
                    grid_w: 2,
                    grid_h: 2,
                },
            ],
            2,
            2,
            2,
        ),
    };

    (circuit, hints, tiers, cols, rows)
}

fn evaluate_ablation_row(
    variant_name: &str,
    circuit: &Circuit,
    topo: &Topology3D,
    foundry: FoundrySpec,
    compile_time_ms: f64,
    bare_transistors: Option<usize>,
    bare_signoff_fmax: Option<f64>,
) -> AblationRow {
    let report = analyze_silicon(circuit);
    // Realistic activity-scaled peak switching power (~0.65 uW / transistor at turbo activity)
    let peak_power_mw = (report.total_transistors as f64 * 0.00065).max(0.5);
    let signoff = SignOffReport::evaluate(&report, topo, foundry, peak_power_mw);

    let base_t = bare_transistors.unwrap_or(report.total_transistors).max(1) as f64;
    let base_f = bare_signoff_fmax.unwrap_or(signoff.signoff_fmax_mhz).max(1e-6);
    let transistor_overhead_x = report.total_transistors as f64 / base_t;
    let slowdown_vs_bare_pct = ((base_f - signoff.signoff_fmax_mhz) / base_f) * 100.0;

    AblationRow {
        variant_name: variant_name.to_string(),
        tiers: topo.num_tiers,
        total_transistors: report.total_transistors,
        pmos_count: report.pmos_count,
        nmos_count: report.nmos_count,
        transistor_overhead_x,
        critical_depth_stages: report.critical_depth_stages,
        gate_delay_ps: report.gate_delay_ps(foundry.process_node),
        wire_delay_ps: topo.critical_wire_delay_ps(),
        avg_wire_um: topo.avg_link_um,
        longest_wire_um: topo.longest_link_um,
        vertical_3d_wires: topo.vertical_3d_wire_count,
        footprint_um2: topo.footprint_um2(),
        tt_fmax_mhz: signoff.corners[1].fmax_mhz,
        signoff_fmax_mhz: signoff.signoff_fmax_mhz,
        slowdown_vs_bare_pct,
        erc_passed: report.erc_passed(),
        signoff_all_pass: signoff.all_corners_pass,
        compile_time_ms,
        signoff,
    }
}

/// Construct, compile, ERC/STA/Topology3D/PVT-SignOff analyze, and benchmark all
/// **7 progressive real-transistor CPU/Cache/3D-VCache/SoC variants**!
pub fn run_cache_noc_ablation(foundry: FoundrySpec) -> Vec<AblationRow> {
    let specs: [(&str, CacheVariantKind); 6] = [
        (
            "1. Bare 8-bit Compute Core (Alu8 + RegFile4x8)",
            CacheVariantKind::BareCore,
        ),
        (
            "2. + L1 Direct-Mapped Cache (4x8)",
            CacheVariantKind::L1Direct,
        ),
        (
            "3. + L1 2-Way Set-Assoc Cache (2x2x8 + LRU)",
            CacheVariantKind::L1TwoWay,
        ),
        (
            "4. + L1 (2-Way) + L2 Unified Cache (8x8)",
            CacheVariantKind::L1L2,
        ),
        (
            "5. + L1 + L2 + L3 Planar Cache (16x8)",
            CacheVariantKind::L1L2L3Planar,
        ),
        (
            "6. + L1 + L2 + L3 3D V-Cache (2-Tier SoIC-X)",
            CacheVariantKind::L1L2L3VCache,
        ),
    ];

    let mut rows = Vec::with_capacity(7);
    let mut bare_t = None;
    let mut bare_fmax = None;

    for (label, kind) in specs {
        let timer = WallTimer::start();
        let (circuit, hints, tiers, cols, rows_g) = build_progressive_variant(kind);
        let topo = Topology3D::build_from_grid(
            &circuit,
            foundry,
            tiers,
            cols,
            rows_g,
            &hints,
            ABLATION_ROUTING_SCALE,
        );
        let _compiled = CompiledSilicon::compile_with_blocks(
            &circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("Ablation variant failed CompiledSilicon::compile");
        let compile_ms = timer.elapsed_ms();

        let row = evaluate_ablation_row(label, &circuit, &topo, foundry, compile_ms, bare_t, bare_fmax);
        if bare_t.is_none() {
            bare_t = Some(row.total_transistors);
            bare_fmax = Some(row.signoff_fmax_mhz);
        }
        rows.push(row);
    }

    // Variant 7: Full MiniIntelCore (+ BPU + TLB/MMU + 2xSIMD + RingNoC + DMA/IO) on 2-Tier 3D V-Cache!
    {
        let timer = WallTimer::start();
        let core = MiniIntelCore::build();
        let topo = core.topology3d_vcache(foundry, ABLATION_ROUTING_SCALE);
        let _compiled = CompiledSilicon::compile_with_blocks(
            &core.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )
        .expect("MiniIntelCore failed CompiledSilicon::compile");
        let compile_ms = timer.elapsed_ms();

        let row = evaluate_ablation_row(
            "7. Full MiniIntelCore (+ BPU + TLB/MMU + 2xSIMD + RingNoC + DMA/IO)",
            &core.circuit,
            &topo,
            foundry,
            compile_ms,
            bare_t,
            bare_fmax,
        );
        rows.push(row);
    }

    rows
}

/// Compare real-transistor `RingNoC4` (Intel Client 4-Stop Ring Bus) vs `MeshNoC2x2`
/// (2x2 XY Dimension-Ordered Mesh NoC) across transistors, critical path depth, Fmax,
/// and extracted physical wirelength between 4 registered endpoint tiles!
pub fn compare_ring_vs_mesh_noc(foundry: FoundrySpec) -> [NoCComparisonRow; 2] {
    let evaluate_noc = |is_mesh: bool| -> NoCComparisonRow {
        let timer = WallTimer::start();

        // Measure standalone NoC transistor count first
        let raw_noc_transistors = {
            let mut b = CircuitBuilder::new(if is_mesh { "RawMeshNoC" } else { "RawRingNoC" });
            let clk = b.input("clk");
            let rst_n = b.input("rst_n");
            let d = [
                b.input_bus::<8>("d0"),
                b.input_bus::<8>("d1"),
                b.input_bus::<8>("d2"),
                b.input_bus::<8>("d3"),
            ];
            if is_mesh {
                let dst = [
                    b.input_bus::<2>("xy0"),
                    b.input_bus::<2>("xy1"),
                    b.input_bus::<2>("xy2"),
                    b.input_bus::<2>("xy3"),
                ];
                let out = MeshNoC2x2::wire(&mut b, clk, rst_n, d, dst);
                for i in 0..4 {
                    b.output_bus(&format!("out_{i}"), out.delivered[i]);
                }
            } else {
                let en = b.input_bus::<4>("en");
                let out = RingNoC4::wire(&mut b, clk, rst_n, en, d);
                for i in 0..4 {
                    b.output_bus(&format!("out_{i}"), out.ring_stops[i]);
                }
            }
            b.build().transistor_count()
        };

        // Build 4-endpoint registered fabric around the NoC so Topology3D extracts real inter-block wires
        let mut b = CircuitBuilder::new(if is_mesh {
            "MeshNoC2x2_Fabric"
        } else {
            "RingNoC4_Fabric"
        });
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let src_in: [Bus<8>; 4] = std::array::from_fn(|i| b.input_bus::<8>(&format!("src_{i}")));
        let src_reg: [Bus<8>; 4] = std::array::from_fn(|i| {
            b.with_scope(&format!("ep_{i}"), |b| {
                Reg::<8>::wire(b, clk, rst_n, src_in[i]).q
            })
        });

        let noc_out: [Bus<8>; 4] = if is_mesh {
            let dst_xy: [Bus<2>; 4] =
                std::array::from_fn(|i| b.input_bus::<2>(&format!("dst_xy_{i}")));
            MeshNoC2x2::wire(&mut b, clk, rst_n, src_reg, dst_xy).delivered
        } else {
            let inject_en = b.input_bus::<4>("inject_en");
            RingNoC4::wire(&mut b, clk, rst_n, inject_en, src_reg).ring_stops
        };

        for i in 0..4 {
            let latched = b.with_scope(&format!("ep_{i}"), |b| {
                Reg::<8>::wire(b, clk, rst_n, noc_out[i]).q
            });
            b.output_bus(&format!("ep_out_{i}"), latched);
        }

        let circuit = b.build();
        let noc_scope = if is_mesh {
            "mesh_noc_2x2"
        } else {
            "ring_noc_4stop"
        };
        let hints = vec![
            PlacementHint {
                scope_match: "ep_0".into(),
                label: "Tile (0,0)".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "ep_1".into(),
                label: "Tile (1,0)".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "ep_2".into(),
                label: "Tile (0,1)".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 0,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "ep_3".into(),
                label: "Tile (1,1)".into(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: noc_scope.into(),
                label: if is_mesh {
                    "MeshNoC 2x2".into()
                } else {
                    "RingNoC 4-Stop".into()
                },
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 1,
                grid_y: 0,
                grid_w: 1,
                grid_h: 2,
            },
        ];

        let topo = Topology3D::build_from_grid(
            &circuit,
            foundry,
            1,
            3,
            2,
            &hints,
            ABLATION_ROUTING_SCALE,
        );
        let _compiled =
            CompiledSilicon::compile_with_blocks(&circuit, &topo.net_to_block, topo.blocks.len())
                .expect("NoC fabric failed CompiledSilicon::compile");
        let compile_time_ms = timer.elapsed_ms();

        let report = analyze_silicon(&circuit);
        let peak_power_mw = (report.total_transistors as f64 * 0.00065).max(0.5);
        let signoff = SignOffReport::evaluate(&report, &topo, foundry, peak_power_mw);

        NoCComparisonRow {
            noc_name: if is_mesh {
                "MeshNoC2x2 (2D XY Mesh)"
            } else {
                "RingNoC4 (4-Stop Ring)"
            },
            noc_transistors: raw_noc_transistors,
            fabric_total_transistors: report.total_transistors,
            critical_depth_stages: report.critical_depth_stages,
            gate_delay_ps: report.gate_delay_ps(foundry.process_node),
            wire_delay_ps: topo.critical_wire_delay_ps(),
            avg_wire_um: topo.avg_link_um,
            longest_wire_um: topo.longest_link_um,
            tt_fmax_mhz: signoff.corners[1].fmax_mhz,
            signoff_fmax_mhz: signoff.signoff_fmax_mhz,
            erc_passed: report.erc_passed(),
            compile_time_ms,
        }
    };

    [evaluate_noc(false), evaluate_noc(true)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mini_intel_core_all_subsystems_and_topologies() {
        let core = MiniIntelCore::build();
        core.verify_all_subsystems()
            .expect("MiniIntelCore subsystem verification failed");

        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let planar = core.topology3d_planar(foundry, ABLATION_ROUTING_SCALE);
        let vcache = core.topology3d_vcache(foundry, ABLATION_ROUTING_SCALE);

        assert_eq!(planar.num_tiers, 1);
        assert_eq!(vcache.num_tiers, 2);
        assert_eq!(planar.blocks.len(), 9);
        assert_eq!(vcache.blocks.len(), 9);

        // 3D V-Cache cuts 2D die footprint by 33% and creates real vertical SoIC-X bonds!
        assert!(
            vcache.footprint_um2() < planar.footprint_um2(),
            "Expected 3D V-Cache footprint ({:.1}) < Planar ({:.1})",
            vcache.footprint_um2(),
            planar.footprint_um2()
        );
        assert_eq!(planar.vertical_3d_wire_count, 0);
        assert!(
            vcache.vertical_3d_wire_count >= 20,
            "Expected >=20 real SoIC-X vertical 3D wires between Tier 0 and Tier 1 L3 V-Cache, got {}",
            vcache.vertical_3d_wire_count
        );
        assert!(
            vcache.avg_link_um < planar.avg_link_um,
            "Expected 3D V-Cache avg_link_um ({:.1}) < Planar ({:.1})",
            vcache.avg_link_um,
            planar.avg_link_um
        );
        println!(
            "  MiniIntelCore Planar vs 3D V-Cache: footprint {:.0} -> {:.0} um^2 (-{:.1}%), avg_wire {:.1} -> {:.1} um, 3D wires = {}",
            planar.footprint_um2(),
            vcache.footprint_um2(),
            (1.0 - vcache.footprint_um2() / planar.footprint_um2()) * 100.0,
            planar.avg_link_um,
            vcache.avg_link_um,
            vcache.vertical_3d_wire_count
        );
    }

    #[test]
    fn test_ablation_on_intel_18a_powervia() {
        let rows = run_cache_noc_ablation(FoundrySpec::INTEL_18A_FOVEROS3D);
        assert_eq!(rows.len(), 7);
        for row in &rows {
            assert!(row.erc_passed);
            assert!(row.signoff_all_pass);
        }
        // With Backside PowerVia (BSPDN), IR-drop stays minimal across 2 tiers!
        assert!(rows[5].signoff.ir_drop.ir_drop_pct_vdd < 1.5);
        assert!(rows[6].signoff.ir_drop.ir_drop_pct_vdd < 2.0);
    }

    #[test]
    fn test_cache_noc_ablation_7_variants_and_noc_comparison() {
        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let rows = run_cache_noc_ablation(foundry);
        assert_eq!(rows.len(), 7);

        for row in &rows {
            assert!(
                row.erc_passed,
                "ERC failed on ablation variant '{}'",
                row.variant_name
            );
            assert!(
                row.signoff_all_pass,
                "PVT SignOff failed on ablation variant '{}'",
                row.variant_name
            );
            assert!(row.total_transistors > 0);
            assert!(row.signoff_fmax_mhz > 0.0);
        }

        // Progressive transistor growth checks:
        // Bare < L1 DM < L1 2-Way < L1+L2 < L1+L2+L3 == L1+L2+L3(3D) < Full MiniIntelCore
        assert!(rows[0].total_transistors < rows[1].total_transistors);
        assert!(rows[1].total_transistors < rows[2].total_transistors);
        assert!(rows[2].total_transistors < rows[3].total_transistors);
        assert!(rows[3].total_transistors < rows[4].total_transistors);
        assert_eq!(rows[4].total_transistors, rows[5].total_transistors);
        assert!(rows[5].total_transistors < rows[6].total_transistors);

        // Variant 6 (3D V-Cache) cuts die footprint in half vs Variant 5 (Planar) with vertical SoIC-X wires!
        assert_eq!(rows[4].tiers, 1);
        assert_eq!(rows[5].tiers, 2);
        assert!(rows[5].footprint_um2 < rows[4].footprint_um2 * 0.6);
        assert!(rows[5].vertical_3d_wires >= 16);

        // RingNoC4 vs MeshNoC2x2 comparison
        let [ring, mesh] = compare_ring_vs_mesh_noc(foundry);
        assert!(ring.erc_passed && mesh.erc_passed);
        assert!(
            mesh.noc_transistors > ring.noc_transistors,
            "Expected 2-stage MeshNoC2x2 ({}) > 1-stage RingNoC4 ({})",
            mesh.noc_transistors,
            ring.noc_transistors
        );
        assert!(ring.avg_wire_um > 0.0 && mesh.avg_wire_um > 0.0);
        assert!(ring.signoff_fmax_mhz > 0.0 && mesh.signoff_fmax_mhz > 0.0);

        println!("\n=== 7-Variant Cache / 3D V-Cache / NoC / MMU / BPU Ablation ({}) ===", foundry.name);
        for r in &rows {
            println!(
                "  {:<68} | {:>6} T ({:>4.2}x) | {}T | depth={:>2} | wire={:>5.1}um | 3Dw={:>2} | TT={:>6.0} MHz | SS={:>6.0} MHz ({:>+5.1}%) | compile={:>5.1} ms",
                r.variant_name,
                r.total_transistors,
                r.transistor_overhead_x,
                r.tiers,
                r.critical_depth_stages,
                r.avg_wire_um,
                r.vertical_3d_wires,
                r.tt_fmax_mhz,
                r.signoff_fmax_mhz,
                r.slowdown_vs_bare_pct,
                r.compile_time_ms
            );
        }
        println!("\n=== RingNoC4 vs MeshNoC2x2 ===");
        for n in [&ring, &mesh] {
            println!(
                "  {:<26} | NoC={:>5} T (fabric={:>5} T) | depth={:>2} | avg_wire={:>5.1}um | TT={:>6.0} MHz | SS={:>6.0} MHz | compile={:>5.1} ms",
                n.noc_name,
                n.noc_transistors,
                n.fabric_total_transistors,
                n.critical_depth_stages,
                n.avg_wire_um,
                n.tt_fmax_mhz,
                n.signoff_fmax_mhz,
                n.compile_time_ms
            );
        }
    }
}
