//! Real-Transistor Mini-NVIDIA GPU Streaming Multiprocessor (`MiniNvidiaSm`).
//!
//! Built 100% from static CMOS NMOS/PMOS transistors (`silicon-core` + `silicon-std`),
//! zero external dependencies, 0 ERC errors, and full `wasm32-unknown-unknown` compatibility.
//!
//! Implements the five defining NVIDIA GPU SM architectural units that scalar CPUs lack:
//! 1. **SIMT Warp Scheduler & Active Thread Predication Mask (`warp_sched`)**:
//!    4 threads execute the same 3-bit instruction (`opcode: Bus<3>`) in lockstep; each lane's
//!    register write-enable is hardware-gated by `warp_mask[lane] & lane_fuse_ok[lane]`, allowing
//!    branch divergence to cleanly predicate off inactive threads.
//! 2. **4 Parallel 8-bit CUDA Cores (`cuda_lane_0 .. cuda_lane_3`)**:
//!    Each lane contains a real CMOS `AddSub<8>`, bitwise `AND`/`OR`/`XOR`, `RegWe<8>` accumulator
//!    (`r_acc`), and `RegWe<8>` operand register (`r_b`), sustaining 4 parallel 8-bit ops/cycle.
//! 3. **Dedicated 2×2 INT8 Mini Tensor Core (`tensor_core_2x2`)**:
//!    Single-cycle real-transistor 2×2 INT8 Matrix FMA (`D = A × B + C mod 256`) built from
//!    8× `ArrayMultiplierLow<8>` + 3:2 Carry-Save Adders + 4× `RippleAdder<8>` accumulators +
//!    4× 8-bit CMOS output registers (`16 INT8 ops/cycle` in the Tensor Core alone).
//! 4. **On-SM Banked Shared Memory Scratchpad (`shared_mem_8x8`)**:
//!    Fast 2-bank × 4-word (`8 × 8-bit`) static CMOS scratchpad accessible by both the warp
//!    (lane writeback & warp-wide broadcast load) and the host testbench.
//! 5. **NVIDIA-Style Spare-Lane Harvesting Fuse Router (`harvest_router`)**:
//!    Hardware fuse mask (`lane_fuse_ok: Bus<4>`) that gates defective CUDA lanes off, isolates
//!    their outputs cleanly, reroutes via a CMOS spare-lane bypass mux, and reports live healthy
//!    lane count (mirroring NVIDIA H100 harvesting 132 of 144 SMs).

use silicon_core::prelude::*;
use silicon_std::prelude::*;

/// Number of SIMT CUDA threads per warp inside one `MiniNvidiaSm`.
pub const SM_WARP_LANES: usize = 4;
/// Number of 8-bit words in the on-SM banked shared memory scratchpad.
pub const SM_SMEM_WORDS: usize = 8;
/// Peak INT8 operations per clock cycle from the 4 parallel CUDA cores.
pub const SM_CUDA_OPS_PER_CYCLE: usize = 4;
/// Peak INT8 operations per clock cycle from the 2×2 Matrix FMA Tensor Core (8 muls + 8 adds).
pub const SM_TENSOR_OPS_PER_CYCLE: usize = 16;
/// Reference NVIDIA H100 SXM5 reticle die area in mm² for die-scaling benchmarks.
pub const H100_DIE_AREA_MM2: f64 = 814.0;

/// SIMT Warp Opcodes (`opcode: Bus<3>`).
pub const SM_OP_ADD: u8 = 0; // r_acc <= r_acc + op_b
pub const SM_OP_SUB: u8 = 1; // r_acc <= r_acc - op_b
pub const SM_OP_AND: u8 = 2; // r_acc <= r_acc & op_b
pub const SM_OP_OR: u8 = 3; // r_acc <= r_acc | op_b
pub const SM_OP_XOR: u8 = 4; // r_acc <= r_acc ^ op_b
pub const SM_OP_LOAD_ACC: u8 = 5; // r_acc <= lane_in
pub const SM_OP_LOAD_B: u8 = 6; // r_b   <= lane_in (holds r_acc)
pub const SM_OP_LOAD_SMEM: u8 = 7; // r_acc <= smem_rdata (warp-wide broadcast)

silicon_module! {
    /// Single 8-bit Real-Transistor CUDA Core Lane (`AddSub<8>` + `AND`/`OR`/`XOR` + `r_acc` + `r_b`).
    pub module CudaCoreLane (name = "cuda_core") {
        inputs CudaCoreLaneIn {
            clk: Signal,
            rst_n: Signal,
            acc_we: Signal,
            b_we: Signal,
            opcode: Bus<3>,
            use_imm: Signal,
            lane_in: Bus<8>,
            smem_rdata: Bus<8>,
        }
        outputs CudaCoreLaneOut {
            r_acc: Bus<8>,
            r_b: Bus<8>,
            flag_z: Signal,
            flag_c: Signal,
        }
        build(cir, inp) {
            let acc_d = cir.bus::<8>("acc_d");
            let r_acc = cir.with_scope("r_acc", |cir| {
                RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.acc_we, acc_d).q
            });
            let r_b = cir.with_scope("r_b", |cir| {
                RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.b_we, inp.lane_in).q
            });

            let op_b = mux2_bus(cir, inp.use_imm, r_b, inp.lane_in);
            let addsub = AddSub::<8>::wire(cir, r_acc, op_b, inp.opcode.bit::<0>());

            let (and_res, or_res, xor_res) = cir.with_scope("bitwise", |cir| {
                let a = r_acc.zip_with(op_b, |x, y| and2(cir, x, y));
                let o = r_acc.zip_with(op_b, |x, y| or2(cir, x, y));
                let x = r_acc.zip_with(op_b, |x, y| xor2(cir, x, y));
                (a, o, x)
            });

            cir.with_scope("wb_mux", |cir| {
                let lo_sel = inp.opcode.slice::<0, 2>();
                let m_lo = mux4_bus(cir, lo_sel, [addsub.result, addsub.result, and_res, or_res]);
                let m_hi = mux4_bus(cir, lo_sel, [xor_res, inp.lane_in, r_acc, inp.smem_rdata]);
                let op2 = inp.opcode.bit::<2>();
                let op2_n = inv(cir, op2);
                for i in 0..8 {
                    let y_n = aoi22(cir, m_lo.0[i], op2_n, m_hi.0[i], op2);
                    cir.pmos(y_n, Signal::VDD, acc_d.0[i]);
                    cir.nmos(y_n, Signal::GND, acc_d.0[i]);
                }
            });

            CudaCoreLaneOut {
                r_acc,
                r_b,
                flag_z: addsub.zero,
                flag_c: addsub.carry,
            }
        }
    }
}

silicon_module! {
    /// 8×8-bit Banked Static CMOS On-SM Shared Memory Scratchpad (2 banks × 4 words,
    /// 64 real 7474 DFFs + banked decoder + 8:1 CMOS read mux).
    pub module SharedMem8x8 (name = "shared_mem_8x8") {
        inputs SharedMem8x8In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<3>,
            wdata: Bus<8>,
        }
        outputs SharedMem8x8Out {
            words: [Bus<8>; 8],
            rdata: Bus<8>,
        }
        build(cir, inp) {
            let dec_lo = Decoder2::wire(cir, inp.addr.slice::<0, 2>()).one_hot;
            let bank_sel = inp.addr.bit::<2>();
            let bank_sel_n = inv(cir, bank_sel);
            let we_bank0 = and2(cir, inp.we, bank_sel_n);
            let we_bank1 = and2(cir, inp.we, bank_sel);
            let words: [Bus<8>; 8] = std::array::from_fn(|i| {
                let bank_we = if i < 4 { we_bank0 } else { we_bank1 };
                let en = and2(cir, bank_we, dec_lo.0[i & 3]);
                RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
            });
            let rdata = cir.with_scope("read_mux", |cir| mux8_bus(cir, inp.addr, words));
            SharedMem8x8Out { words, rdata }
        }
    }
}

silicon_module! {
    /// Single-Cycle 2×2 INT8 Matrix FMA Tensor Core (`D = A × B + C mod 256`).
    ///
    /// Uses 8× `ArrayMultiplierLow<8>` + 3:2 Carry-Save Adders + 4× `RippleAdder<8>` accumulators
    /// + 4× 8-bit CMOS output registers (`RegWe<8>`), delivering 16 INT8 ops/cycle.
    pub module TensorCore2x2 (name = "tensor_core_2x2") {
        inputs TensorCore2x2In {
            clk: Signal,
            rst_n: Signal,
            en: Signal,
            a00: Bus<8>,
            a01: Bus<8>,
            a10: Bus<8>,
            a11: Bus<8>,
            b00: Bus<8>,
            b01: Bus<8>,
            b10: Bus<8>,
            b11: Bus<8>,
            c00: Bus<8>,
            c01: Bus<8>,
            c10: Bus<8>,
            c11: Bus<8>,
        }
        outputs TensorCore2x2Out {
            d00: Bus<8>,
            d01: Bus<8>,
            d10: Bus<8>,
            d11: Bus<8>,
        }
        build(cir, inp) {
            let a = [[inp.a00, inp.a01], [inp.a10, inp.a11]];
            let b = [[inp.b00, inp.b01], [inp.b10, inp.b11]];
            let c = [[inp.c00, inp.c01], [inp.c10, inp.c11]];

            let mut d = [[Bus::<8>::constant(0); 2]; 2];
            for r in 0..2 {
                for col in 0..2 {
                    d[r][col] = cir.with_scope(&format!("fma_{r}_{col}"), |cir| {
                        let p0 = ArrayMultiplierLow::<8>::wire(cir, a[r][0], b[0][col]).prod;
                        let p1 = ArrayMultiplierLow::<8>::wire(cir, a[r][1], b[1][col]).prod;
                        let acc_c = c[r][col];

                        // Fused 3-operand Carry-Save Adder (p0 + p1 + C) feeding RippleAdder<8>
                        // cuts critical path by one full ripple-carry stage, matching real Tensor Cores.
                        let mut csa_s = [Signal::GND; 8];
                        let mut csa_c = [Signal::GND; 8];
                        for bit in 0..7 {
                            let (s, co) = mirror_full_adder(cir, p0.0[bit], p1.0[bit], acc_c.0[bit]);
                            csa_s[bit] = s;
                            csa_c[bit + 1] = co;
                        }
                        let p01_7 = xor2(cir, p0.0[7], p1.0[7]);
                        csa_s[7] = xor2(cir, p01_7, acc_c.0[7]);

                        let sum = RippleAdder::<8>::wire(
                            cir,
                            Bus::new(csa_s),
                            Bus::new(csa_c),
                            Signal::GND,
                        )
                        .sum;
                        RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.en, sum).q
                    });
                }
            }

            TensorCore2x2Out {
                d00: d[0][0],
                d01: d[0][1],
                d10: d[1][0],
                d11: d[1][1],
            }
        }
    }
}

/// Measured silicon & architectural benchmark report for [`MiniNvidiaSm`].
#[derive(Clone, Debug)]
pub struct NvidiaSmBench {
    pub transistors: usize,
    pub pmos_count: usize,
    pub nmos_count: usize,
    pub critical_depth_stages: usize,
    pub compile_ms: f64,
    pub die_area_mm2: f64,
    pub tt_fmax_mhz: f64,
    pub ss_fmax_mhz: f64,
    pub signoff_passed: bool,
    pub cuda_peak_gops: f64,
    pub tensor_peak_gops: f64,
    pub combined_peak_gops: f64,
    pub power_mw: f64,
    pub gops_per_mm2: f64,
    pub gops_per_watt: f64,
    pub sms_per_h100_die: f64,
    pub h100_equivalent_tops: f64,
}

impl NvidiaSmBench {
    /// Convert into a `CustomChipBenchmark` for direct apples-to-apples comparison against
    /// NVIDIA H100, Apple M1, Intel i9-14900K, AMD Ryzen 9 7950X, and Cerebras WSE-3.
    pub fn to_custom_benchmark(&self) -> CustomChipBenchmark {
        CustomChipBenchmark {
            name: "MiniNvidiaSm (4C+TC2x2)".to_string(),
            node: FoundrySpec::TSMC_N3E_SOIC3D.name.to_string(),
            transistors: self.transistors,
            die_area_mm2: self.die_area_mm2,
            fmax_ghz: self.ss_fmax_mhz / 1000.0,
            power_watts: (self.power_mw * 1e-3).max(1e-9),
            peak_gops: self.combined_peak_gops,
        }
    }
}

/// Complete Real-Transistor Mini-NVIDIA GPU Streaming Multiprocessor (`MiniNvidiaSm`).
pub struct MiniNvidiaSm {
    pub circuit: Circuit,
    pub clk: Signal,
    pub rst_n: Signal,

    // SIMT Warp Scheduler inputs
    pub warp_en: Signal,
    pub opcode: Bus<3>,
    pub warp_mask: Bus<4>,
    pub use_imm: Signal,
    pub lane_in: [Bus<8>; SM_WARP_LANES],

    // NVIDIA-style Spare-Lane Harvesting Fuse Mask (`1 = healthy`, `0 = defective/fused off`)
    pub lane_fuse_ok: Bus<4>,

    // Dedicated 2×2 INT8 Tensor Core inputs
    pub tc_en: Signal,
    pub tc_a: [[Bus<8>; 2]; 2],
    pub tc_b: [[Bus<8>; 2]; 2],
    pub tc_c: [[Bus<8>; 2]; 2],

    // On-SM Shared Memory Scratchpad inputs
    pub smem_we: Signal,
    pub smem_from_warp: Signal,
    pub smem_src_lane: Bus<2>,
    pub smem_addr: Bus<3>,
    pub smem_wdata: Bus<8>,

    // Primary outputs & probes
    pub cuda_out: [Bus<8>; SM_WARP_LANES],
    pub harvest_bypass_out: [Bus<8>; SM_WARP_LANES],
    pub cuda_raw_acc: [Bus<8>; SM_WARP_LANES],
    pub cuda_raw_b: [Bus<8>; SM_WARP_LANES],
    pub cuda_flag_z: [Signal; SM_WARP_LANES],
    pub cuda_flag_c: [Signal; SM_WARP_LANES],
    pub tc_d: [[Bus<8>; 2]; 2],
    pub smem_rdata: Bus<8>,
    pub smem_words: [Bus<8>; SM_SMEM_WORDS],
    pub healthy_lane_count: Bus<3>,
    pub sm_healthy: Signal,
    pub warp_any_active: Signal,
}

impl MiniNvidiaSm {
    /// Construct the full real-transistor `MiniNvidiaSm` CMOS netlist.
    pub fn build() -> Self {
        let mut b = CircuitBuilder::new("MiniNvidiaSm");

        let clk = b.input("clk");
        let rst_n = b.input("rst_n");

        // SIMT Warp Scheduler & lane inputs
        let warp_en = b.input("warp_en");
        let opcode = b.input_bus::<3>("opcode");
        let warp_mask = b.input_bus::<4>("warp_mask");
        let use_imm = b.input("use_imm");
        let lane_in: [Bus<8>; SM_WARP_LANES] =
            std::array::from_fn(|i| b.input_bus::<8>(&format!("lane_in_{i}")));

        // Spare-lane defect harvesting fuse mask
        let lane_fuse_ok = b.input_bus::<4>("lane_fuse_ok");

        // Tensor Core 2×2 INT8 inputs
        let tc_en = b.input("tc_en");
        let tc_a: [[Bus<8>; 2]; 2] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input_bus::<8>(&format!("tc_a_{r}_{c}")))
        });
        let tc_b: [[Bus<8>; 2]; 2] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input_bus::<8>(&format!("tc_b_{r}_{c}")))
        });
        let tc_c: [[Bus<8>; 2]; 2] = std::array::from_fn(|r| {
            std::array::from_fn(|c| b.input_bus::<8>(&format!("tc_c_{r}_{c}")))
        });

        // Shared Memory Scratchpad inputs
        let smem_we = b.input("smem_we");
        let smem_from_warp = b.input("smem_from_warp");
        let smem_src_lane = b.input_bus::<2>("smem_src_lane");
        let smem_addr = b.input_bus::<3>("smem_addr");
        let smem_wdata = b.input_bus::<8>("smem_wdata");

        // 1. SIMT Warp Scheduler & Active Thread Predication (`warp_sched`)
        let (acc_we, b_we, tc_exec, warp_any_active, fuse_buf) = b.with_scope("warp_sched", |b| {
            // Decode SM_OP_LOAD_B (6 = 0b110): writes r_b and holds r_acc
            let op0_n = inv(b, opcode.bit::<0>());
            let op12 = and2(b, opcode.bit::<1>(), opcode.bit::<2>());
            let is_load_b = and2(b, op12, op0_n);
            let not_load_b = inv(b, is_load_b);

            let mut acc_we_arr = [Signal::GND; SM_WARP_LANES];
            let mut b_we_arr = [Signal::GND; SM_WARP_LANES];
            let mut lane_act = [Signal::GND; SM_WARP_LANES];
            let mut fuse_b = [Signal::GND; SM_WARP_LANES];

            for i in 0..SM_WARP_LANES {
                // Buffer fuse mask inside scheduler for clean distribution to harvest_router
                let f_n = inv(b, lane_fuse_ok.0[i]);
                let f_ok = inv(b, f_n);
                fuse_b[i] = f_ok;

                let act = and2(b, warp_mask.0[i], f_ok);
                lane_act[i] = act;
                let run = and2(b, warp_en, act);
                acc_we_arr[i] = and2(b, run, not_load_b);
                b_we_arr[i] = and2(b, run, is_load_b);
            }

            let any_active = or4(b, lane_act[0], lane_act[1], lane_act[2], lane_act[3]);

            // Buffer Tensor Core execute enable from scheduler -> tensor_core_2x2
            let tc_en_n = inv(b, tc_en);
            let tc_exec_sig = inv(b, tc_en_n);

            (acc_we_arr, b_we_arr, tc_exec_sig, any_active, Bus::new(fuse_b))
        });

        // Pre-allocate warp-to-shared-memory writeback bus (driven by harvest_router, consumed by shared_mem_8x8)
        let warp_smem_wb = b.with_scope("harvest_router", |b| b.bus::<8>("warp_smem_wb"));

        // 2. On-SM Banked Shared Memory Scratchpad (`shared_mem_8x8`)
        let (smem_words, smem_rdata) = b.with_scope("shared_mem_8x8", |b| {
            let eff_wdata = mux2_bus(b, smem_from_warp, smem_wdata, warp_smem_wb);
            let smem = SharedMem8x8::wire(b, clk, rst_n, smem_we, smem_addr, eff_wdata);
            (smem.words, smem.rdata)
        });

        // 3. 4 Parallel 8-bit CUDA Cores (`cuda_lane_0 .. cuda_lane_3`)
        let mut cuda_raw_acc = [Bus::<8>::constant(0); SM_WARP_LANES];
        let mut cuda_raw_b = [Bus::<8>::constant(0); SM_WARP_LANES];
        let mut cuda_flag_z = [Signal::GND; SM_WARP_LANES];
        let mut cuda_flag_c = [Signal::GND; SM_WARP_LANES];

        for i in 0..SM_WARP_LANES {
            let lane = b.with_scope(&format!("cuda_lane_{i}"), |b| {
                CudaCoreLane::wire(
                    b,
                    clk,
                    rst_n,
                    acc_we[i],
                    b_we[i],
                    opcode,
                    use_imm,
                    lane_in[i],
                    smem_rdata,
                )
            });
            cuda_raw_acc[i] = lane.r_acc;
            cuda_raw_b[i] = lane.r_b;
            cuda_flag_z[i] = lane.flag_z;
            cuda_flag_c[i] = lane.flag_c;
        }

        // 4. NVIDIA-Style Spare-Lane Harvesting Fuse Router (`harvest_router`)
        let (cuda_out, harvest_bypass_out, healthy_lane_count, sm_healthy) =
            b.with_scope("harvest_router", |b| {
                let mut isolated = [Bus::<8>::constant(0); SM_WARP_LANES];
                let mut bypassed = [Bus::<8>::constant(0); SM_WARP_LANES];

                for i in 0..SM_WARP_LANES {
                    // Clean defect isolation: defective lane is zero-masked so no faults leak out
                    isolated[i] = mux2_bus(b, fuse_buf.0[i], Bus::<8>::constant(0), cuda_raw_acc[i]);

                    // Spare-lane bypass mux: if lane i is fused off, automatically route nearest healthy neighbor
                    let n1 = (i + 1) & 3;
                    let n2 = (i + 2) & 3;
                    let n3 = (i + 3) & 3;
                    let fb3 = mux2_bus(b, fuse_buf.0[n3], Bus::<8>::constant(0), cuda_raw_acc[n3]);
                    let fb2 = mux2_bus(b, fuse_buf.0[n2], fb3, cuda_raw_acc[n2]);
                    let fb1 = mux2_bus(b, fuse_buf.0[n1], fb2, cuda_raw_acc[n1]);
                    bypassed[i] = mux2_bus(b, fuse_buf.0[i], fb1, cuda_raw_acc[i]);
                }

                // Drive warp-to-shared-memory writeback bus from selected harvested lane
                let lo_wb = mux2_bus(b, smem_src_lane.bit::<0>(), isolated[0], isolated[1]);
                let hi_wb = mux2_bus(b, smem_src_lane.bit::<0>(), isolated[2], isolated[3]);
                let sel1 = smem_src_lane.bit::<1>();
                let sel1_n = inv(b, sel1);
                for bit in 0..8 {
                    let y_n = aoi22(b, lo_wb.0[bit], sel1_n, hi_wb.0[bit], sel1);
                    b.pmos(y_n, Signal::VDD, warp_smem_wb.0[bit]);
                    b.nmos(y_n, Signal::GND, warp_smem_wb.0[bit]);
                }

                // Hardware 4-bit popcount of healthy lanes (`0..=4`)
                let ha0 = HalfAdder::wire(b, fuse_buf.0[0], fuse_buf.0[1]);
                let ha1 = HalfAdder::wire(b, fuse_buf.0[2], fuse_buf.0[3]);
                let ha_lo = HalfAdder::wire(b, ha0.sum, ha1.sum);
                let ha_hi = HalfAdder::wire(b, ha0.carry, ha1.carry);
                let ha_mid = HalfAdder::wire(b, ha_hi.sum, ha_lo.carry);
                let cnt_b2 = or2(b, ha_hi.carry, ha_mid.carry);
                let count = Bus::new([ha_lo.sum, ha_mid.sum, cnt_b2]);

                let healthy = or4(b, fuse_buf.0[0], fuse_buf.0[1], fuse_buf.0[2], fuse_buf.0[3]);

                (isolated, bypassed, count, healthy)
            });

        // 5. Dedicated 2×2 INT8 Matrix FMA Tensor Core (`tensor_core_2x2`)
        let tc = TensorCore2x2::wire(
            &mut b,
            clk,
            rst_n,
            tc_exec,
            tc_a[0][0],
            tc_a[0][1],
            tc_a[1][0],
            tc_a[1][1],
            tc_b[0][0],
            tc_b[0][1],
            tc_b[1][0],
            tc_b[1][1],
            tc_c[0][0],
            tc_c[0][1],
            tc_c[1][0],
            tc_c[1][1],
        );
        let tc_d = [[tc.d00, tc.d01], [tc.d10, tc.d11]];

        // Primary outputs
        for i in 0..SM_WARP_LANES {
            b.output_bus(&format!("cuda_out_{i}"), cuda_out[i]);
            b.output_bus(&format!("harvest_bypass_{i}"), harvest_bypass_out[i]);
            b.probe_bus(&format!("cuda_raw_acc_{i}"), cuda_raw_acc[i]);
            b.probe_bus(&format!("cuda_raw_b_{i}"), cuda_raw_b[i]);
            b.probe_bus(&format!("cuda_flag_z_{i}"), Bus::new([cuda_flag_z[i]]));
            b.probe_bus(&format!("cuda_flag_c_{i}"), Bus::new([cuda_flag_c[i]]));
        }
        for r in 0..2 {
            for c in 0..2 {
                b.output_bus(&format!("tc_d_{r}_{c}"), tc_d[r][c]);
            }
        }
        b.output_bus("smem_rdata", smem_rdata);
        b.output_bus("healthy_lane_count", healthy_lane_count);
        b.output("sm_healthy", sm_healthy);
        b.output("warp_any_active", warp_any_active);

        for (w, &bus) in smem_words.iter().enumerate() {
            b.probe_bus(&format!("smem_{w}"), bus);
        }

        Self {
            circuit: b.build(),
            clk,
            rst_n,
            warp_en,
            opcode,
            warp_mask,
            use_imm,
            lane_in,
            lane_fuse_ok,
            tc_en,
            tc_a,
            tc_b,
            tc_c,
            smem_we,
            smem_from_warp,
            smem_src_lane,
            smem_addr,
            smem_wdata,
            cuda_out,
            harvest_bypass_out,
            cuda_raw_acc,
            cuda_raw_b,
            cuda_flag_z,
            cuda_flag_c,
            tc_d,
            smem_rdata,
            smem_words,
            healthy_lane_count,
            sm_healthy,
            warp_any_active,
        }
    }

    /// Build the 1-tier 4×3 SM die floorplan:
    /// - Row 0: `Warp Scheduler` (2×1) + `Shared Mem 8×8` (2×1)
    /// - Row 1: `CUDA Core 0` .. `CUDA Core 3` (4 × 1×1)
    /// - Row 2: `Tensor Core 2×2` (3×1) + `Harvest Router` (1×1)
    pub fn topology3d(&self, foundry: FoundrySpec, routing_scale: f64) -> Topology3D {
        let hints = [
            PlacementHint {
                scope_match: "warp_sched".to_string(),
                label: "Warp Scheduler".to_string(),
                role: BlockRole::Control,
                tier_z: 0,
                grid_x: 0,
                grid_y: 0,
                grid_w: 2,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "shared_mem_8x8".to_string(),
                label: "Shared Mem 8x8".to_string(),
                role: BlockRole::Memory,
                tier_z: 0,
                grid_x: 2,
                grid_y: 0,
                grid_w: 2,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "cuda_lane_0".to_string(),
                label: "CUDA Core 0".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 0,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "cuda_lane_1".to_string(),
                label: "CUDA Core 1".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 1,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "cuda_lane_2".to_string(),
                label: "CUDA Core 2".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 2,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "cuda_lane_3".to_string(),
                label: "CUDA Core 3".to_string(),
                role: BlockRole::Compute,
                tier_z: 0,
                grid_x: 3,
                grid_y: 1,
                grid_w: 1,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "tensor_core_2x2".to_string(),
                label: "Tensor Core 2x2".to_string(),
                role: BlockRole::SystolicPE,
                tier_z: 0,
                grid_x: 0,
                grid_y: 2,
                grid_w: 3,
                grid_h: 1,
            },
            PlacementHint {
                scope_match: "harvest_router".to_string(),
                label: "Harvest Router".to_string(),
                role: BlockRole::Router,
                tier_z: 0,
                grid_x: 3,
                grid_y: 2,
                grid_w: 1,
                grid_h: 1,
            },
        ];

        Topology3D::build_from_grid(&self.circuit, foundry, 1, 4, 3, &hints, routing_scale)
    }

    /// Asynchronously reset all SM registers (4 CUDA lanes, Tensor Core outputs, Shared Memory)
    /// and initialize all 4 lane harvesting fuses healthy (`lane_fuse_ok = 0b1111`).
    pub fn reset_fast(&self, sim: &mut FastSiliconSim) {
        sim.set_input(self.clk, false);
        sim.set_input(self.rst_n, false);
        sim.set_input(self.warp_en, false);
        sim.set_bus(self.opcode, 0);
        sim.set_bus(self.warp_mask, 0b1111);
        sim.set_input(self.use_imm, false);
        for i in 0..SM_WARP_LANES {
            sim.set_bus(self.lane_in[i], 0);
        }
        sim.set_bus(self.lane_fuse_ok, 0b1111);
        sim.set_input(self.tc_en, false);
        for r in 0..2 {
            for c in 0..2 {
                sim.set_bus(self.tc_a[r][c], 0);
                sim.set_bus(self.tc_b[r][c], 0);
                sim.set_bus(self.tc_c[r][c], 0);
            }
        }
        sim.set_input(self.smem_we, false);
        sim.set_input(self.smem_from_warp, false);
        sim.set_bus(self.smem_src_lane, 0);
        sim.set_bus(self.smem_addr, 0);
        sim.set_bus(self.smem_wdata, 0);
        sim.settle();

        sim.set_input(self.rst_n, true);
        sim.settle();
    }

    /// Program the 4-bit hardware spare-lane harvesting fuse mask (`bit i = 1`: lane healthy, `0`: fused off).
    #[inline]
    pub fn set_lane_fuse_ok(&self, sim: &mut FastSiliconSim, fuse_mask: u8) {
        sim.set_bus(self.lane_fuse_ok, (fuse_mask & 0x0F) as u64);
        sim.settle();
    }

    /// Execute one lockstep SIMT warp instruction across all 4 CUDA lanes under predication `warp_mask`.
    /// Returns the harvested CUDA lane outputs `[lane0, lane1, lane2, lane3]`.
    #[inline]
    pub fn step_warp(
        &self,
        sim: &mut FastSiliconSim,
        opcode: u8,
        warp_mask: u8,
        lane_in: [u8; SM_WARP_LANES],
        use_imm: bool,
        instrumented: bool,
    ) -> [u8; SM_WARP_LANES] {
        sim.set_input(self.warp_en, true);
        sim.set_input(self.tc_en, false);
        sim.set_input(self.smem_we, false);
        sim.set_bus(self.opcode, (opcode & 0x07) as u64);
        sim.set_bus(self.warp_mask, (warp_mask & 0x0F) as u64);
        sim.set_input(self.use_imm, use_imm);
        for i in 0..SM_WARP_LANES {
            sim.set_bus(self.lane_in[i], lane_in[i] as u64);
        }
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        sim.set_input(self.warp_en, false);
        self.read_cuda_out(sim)
    }

    /// Execute a single-cycle 2×2 INT8 Matrix FMA (`D = A × B + C mod 256`) on the real-transistor Tensor Core.
    #[inline]
    pub fn step_tensor_core(
        &self,
        sim: &mut FastSiliconSim,
        a: [[u8; 2]; 2],
        b: [[u8; 2]; 2],
        c: [[u8; 2]; 2],
        instrumented: bool,
    ) -> [[u8; 2]; 2] {
        sim.set_input(self.warp_en, false);
        sim.set_input(self.smem_we, false);
        sim.set_input(self.tc_en, true);
        for r in 0..2 {
            for col in 0..2 {
                sim.set_bus(self.tc_a[r][col], a[r][col] as u64);
                sim.set_bus(self.tc_b[r][col], b[r][col] as u64);
                sim.set_bus(self.tc_c[r][col], c[r][col] as u64);
            }
        }
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        sim.set_input(self.tc_en, false);
        self.read_tensor_out(sim)
    }

    /// Write an 8-bit byte directly into `shared_mem_8x8[addr]` (`addr` in `0..8`).
    #[inline]
    pub fn smem_write(
        &self,
        sim: &mut FastSiliconSim,
        addr: u8,
        data: u8,
        instrumented: bool,
    ) {
        sim.set_input(self.warp_en, false);
        sim.set_input(self.tc_en, false);
        sim.set_input(self.smem_from_warp, false);
        sim.set_input(self.smem_we, true);
        sim.set_bus(self.smem_addr, (addr & 0x07) as u64);
        sim.set_bus(self.smem_wdata, data as u64);
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        sim.set_input(self.smem_we, false);
        sim.settle();
    }

    /// Store a harvested CUDA lane's accumulator directly into `shared_mem_8x8[addr]`.
    #[inline]
    pub fn smem_write_from_lane(
        &self,
        sim: &mut FastSiliconSim,
        addr: u8,
        lane: u8,
        instrumented: bool,
    ) {
        sim.set_input(self.warp_en, false);
        sim.set_input(self.tc_en, false);
        sim.set_input(self.smem_from_warp, true);
        sim.set_bus(self.smem_src_lane, (lane & 0x03) as u64);
        sim.set_input(self.smem_we, true);
        sim.set_bus(self.smem_addr, (addr & 0x07) as u64);
        if instrumented {
            sim.settle_instrumented();
            sim.clock_tick_instrumented(self.clk);
        } else {
            sim.settle();
            sim.clock_tick(self.clk);
        }
        sim.set_input(self.smem_we, false);
        sim.set_input(self.smem_from_warp, false);
        sim.settle();
    }

    /// Read `shared_mem_8x8[addr]` combinationally via the 8:1 CMOS read mux.
    #[inline]
    pub fn smem_read(&self, sim: &mut FastSiliconSim, addr: u8) -> u8 {
        sim.set_bus(self.smem_addr, (addr & 0x07) as u64);
        sim.settle();
        sim.get_bus(self.smem_rdata) as u8
    }

    /// Read the 4 harvested (defect-isolated) CUDA lane outputs.
    #[inline]
    pub fn read_cuda_out(&self, sim: &FastSiliconSim) -> [u8; SM_WARP_LANES] {
        std::array::from_fn(|i| sim.get_bus(self.cuda_out[i]) as u8)
    }

    /// Read the 4 spare-lane bypassed CUDA outputs from `harvest_router`.
    #[inline]
    pub fn read_harvest_bypass_out(&self, sim: &FastSiliconSim) -> [u8; SM_WARP_LANES] {
        std::array::from_fn(|i| sim.get_bus(self.harvest_bypass_out[i]) as u8)
    }

    /// Read the raw internal `r_acc` registers of all 4 CUDA lanes.
    #[inline]
    pub fn read_raw_acc(&self, sim: &FastSiliconSim) -> [u8; SM_WARP_LANES] {
        std::array::from_fn(|i| sim.get_bus(self.cuda_raw_acc[i]) as u8)
    }

    /// Read the raw internal `r_b` operand registers of all 4 CUDA lanes.
    #[inline]
    pub fn read_raw_b(&self, sim: &FastSiliconSim) -> [u8; SM_WARP_LANES] {
        std::array::from_fn(|i| sim.get_bus(self.cuda_raw_b[i]) as u8)
    }

    /// Read the 2×2 Tensor Core output register matrix `D`.
    #[inline]
    pub fn read_tensor_out(&self, sim: &FastSiliconSim) -> [[u8; 2]; 2] {
        std::array::from_fn(|r| std::array::from_fn(|c| sim.get_bus(self.tc_d[r][c]) as u8))
    }

    /// Read the hardware popcount of healthy CUDA lanes (`0..=4`).
    #[inline]
    pub fn read_healthy_lane_count(&self, sim: &FastSiliconSim) -> u8 {
        sim.get_bus(self.healthy_lane_count) as u8
    }

    /// Prove every defining NVIDIA GPU SM feature directly on compiled CMOS NMOS/PMOS transistors
    /// with `FastSiliconSim`, run full 3-corner PVT timing & IR-drop sign-off, and return [`NvidiaSmBench`]:
    ///
    /// 1. **SIMT Branch Divergence**: loads 4 threads `[10, 20, 30, 40]`, runs `ADD +5` with
    ///    `warp_mask = 0b0101` (only lanes 0 & 2 active), proving lanes 0 & 2 become `15, 35`
    ///    while masked lanes 1 & 3 stay `20, 40` (plus else-branch divergence `SUB 3` on `0b1010`).
    /// 2. **Tensor Core 2×2 INT8 FMA**: computes `D = A × B + C` in 1 single clock cycle in real
    ///    CMOS transistors across multiple matrices (including 8-bit wrap-around) and verifies all
    ///    4 elements match exact matrix multiply-accumulate.
    /// 3. **Shared Memory Scratchpad**: verifies banked 8×8-bit host read/write, warp lane store,
    ///    and warp-wide broadcast load (`SM_OP_LOAD_SMEM`).
    /// 4. **Spare-Lane Harvesting**: fuses off a defective CUDA lane (`lane_fuse_ok = 0b1101`),
    ///    verifying hardware write-gating, clean output isolation, spare-lane bypass routing, and
    ///    exact hardware healthy-lane popcount (`3`).
    pub fn verify_gpu_features(&self) -> Result<NvidiaSmBench, String> {
        let report = analyze_silicon(&self.circuit);
        if !report.erc_passed() {
            return Err(format!(
                "MiniNvidiaSm ERC failed: shorted={}, floating_gates={}, undriven_outputs={}",
                report.shorted_transistors,
                report.floating_gates.len(),
                report.undriven_outputs.len()
            ));
        }

        let foundry = FoundrySpec::TSMC_N3E_SOIC3D;
        let topo = self.topology3d(foundry, 2.0);

        #[cfg(not(target_arch = "wasm32"))]
        let t_compile = std::time::Instant::now();
        let compiled = CompiledSilicon::compile_with_blocks(
            &self.circuit,
            &topo.net_to_block,
            topo.blocks.len(),
        )?;
        #[cfg(not(target_arch = "wasm32"))]
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;
        #[cfg(target_arch = "wasm32")]
        let compile_ms = 0.0;

        let mut sim = FastSiliconSim::from_compiled(compiled);
        self.reset_fast(&mut sim);
        sim.clear_block_toggles();
        let mut active_cycles: u64 = 0;

        // ---------------------------------------------------------------------
        // 1. SIMT Branch Divergence Verification
        // ---------------------------------------------------------------------
        let loaded = self.step_warp(&mut sim, SM_OP_LOAD_ACC, 0b1111, [10, 20, 30, 40], false, true);
        active_cycles += 1;
        if loaded != [10, 20, 30, 40] {
            return Err(format!(
                "SIMT LOAD_ACC failed: expected [10, 20, 30, 40], got {loaded:?}"
            ));
        }

        // Load operand register r_b = 5 across all 4 threads
        let after_load_b = self.step_warp(&mut sim, SM_OP_LOAD_B, 0b1111, [5, 5, 5, 5], false, true);
        active_cycles += 1;
        if after_load_b != [10, 20, 30, 40] || self.read_raw_b(&sim) != [5, 5, 5, 5] {
            return Err(format!(
                "SIMT LOAD_B failed: r_acc={after_load_b:?}, r_b={:?}",
                self.read_raw_b(&sim)
            ));
        }

        // Divergent IF-branch: warp_mask = 0b0101 -> ONLY lanes 0 & 2 execute ADD +5!
        let diverged = self.step_warp(&mut sim, SM_OP_ADD, 0b0101, [0, 0, 0, 0], false, true);
        active_cycles += 1;
        if diverged != [15, 20, 35, 40] {
            return Err(format!(
                "SIMT Branch Divergence failed (warp_mask=0b0101, ADD +5): expected [15, 20, 35, 40], got {diverged:?}"
            ));
        }

        // Divergent ELSE-branch: warp_mask = 0b1010 -> ONLY lanes 1 & 3 execute SUB -3 (via immediate)!
        let else_branch = self.step_warp(&mut sim, SM_OP_SUB, 0b1010, [3, 3, 3, 3], true, true);
        active_cycles += 1;
        if else_branch != [15, 17, 35, 37] {
            return Err(format!(
                "SIMT Else-Branch Divergence failed (warp_mask=0b1010, SUB 3): expected [15, 17, 35, 37], got {else_branch:?}"
            ));
        }

        // ---------------------------------------------------------------------
        // 2. Dedicated Tensor Core 2×2 INT8 Matrix FMA (`D = A × B + C`)
        // ---------------------------------------------------------------------
        let tc_cases: [([[u8; 2]; 2], [[u8; 2]; 2], [[u8; 2]; 2]); 2] = [
            ([[3, 5], [7, 2]], [[4, 6], [1, 8]], [[10, 20], [30, 40]]),
            (
                [[19, 23], [11, 29]],
                [[13, 17], [7, 31]],
                [[200, 150], [250, 99]],
            ),
        ];
        for (idx, (a, b, c)) in tc_cases.iter().enumerate() {
            let hw_d = self.step_tensor_core(&mut sim, *a, *b, *c, true);
            active_cycles += 1;
            let sw_d: [[u8; 2]; 2] = std::array::from_fn(|r| {
                std::array::from_fn(|col| {
                    a[r][0]
                        .wrapping_mul(b[0][col])
                        .wrapping_add(a[r][1].wrapping_mul(b[1][col]))
                        .wrapping_add(c[r][col])
                })
            });
            if hw_d != sw_d {
                return Err(format!(
                    "Tensor Core 2x2 FMA mismatch on case {idx}: expected {sw_d:?}, got {hw_d:?}"
                ));
            }
        }

        // ---------------------------------------------------------------------
        // 3. On-SM Banked Shared Memory Scratchpad (`shared_mem_8x8`)
        // ---------------------------------------------------------------------
        let smem_pattern: [(u8, u8); 4] = [(0, 0xA5), (3, 0x5C), (4, 0x99), (7, 0xE1)];
        for &(addr, val) in &smem_pattern {
            self.smem_write(&mut sim, addr, val, true);
            active_cycles += 1;
        }
        for &(addr, expected) in &smem_pattern {
            let got = self.smem_read(&mut sim, addr);
            if got != expected {
                return Err(format!(
                    "SharedMem8x8 read mismatch at addr {addr}: expected {expected:#04X}, got {got:#04X}"
                ));
            }
        }

        // Warp lane 2 (value 35) stores into shared_mem_8x8[5], then broadcasts to lanes 0 & 3!
        self.smem_write_from_lane(&mut sim, 5, 2, true);
        active_cycles += 1;
        let smem5 = self.smem_read(&mut sim, 5);
        if smem5 != 35 {
            return Err(format!(
                "SharedMem8x8 warp-store mismatch at addr 5: expected 35, got {smem5}"
            ));
        }
        let after_bcast =
            self.step_warp(&mut sim, SM_OP_LOAD_SMEM, 0b1001, [0; 4], false, true);
        active_cycles += 1;
        if after_bcast != [35, 17, 35, 35] {
            return Err(format!(
                "SharedMem8x8 warp broadcast failed: expected [35, 17, 35, 35], got {after_bcast:?}"
            ));
        }

        // ---------------------------------------------------------------------
        // 4. NVIDIA-Style Spare-Lane Harvesting Fuse Mask (`lane_fuse_ok`)
        // ---------------------------------------------------------------------
        // Fuse off defective CUDA lane 1 (`0b1101`: lanes 0, 2, 3 healthy; lane 1 defective)
        self.set_lane_fuse_ok(&mut sim, 0b1101);
        let healthy_cnt = self.read_healthy_lane_count(&sim);
        if healthy_cnt != 3 {
            return Err(format!(
                "Harvest Router healthy_lane_count mismatch: expected 3, got {healthy_cnt}"
            ));
        }
        let iso_out = self.read_cuda_out(&sim);
        let bypass_out = self.read_harvest_bypass_out(&sim);
        if iso_out != [35, 0, 35, 35] || bypass_out != [35, 35, 35, 35] {
            return Err(format!(
                "Harvest Router mux mismatch: isolated={iso_out:?}, bypass={bypass_out:?}"
            ));
        }

        // Attempt ADD +10 across all lanes (`0b1111`): fused-off lane 1 MUST stay write-gated (17)!
        let after_harvest_add =
            self.step_warp(&mut sim, SM_OP_ADD, 0b1111, [10, 10, 10, 10], true, true);
        active_cycles += 1;
        let raw_after = self.read_raw_acc(&sim);
        if raw_after != [45, 17, 45, 45] || after_harvest_add != [45, 0, 45, 45] {
            return Err(format!(
                "Harvest fuse write-gating failed: raw={raw_after:?}, cuda_out={after_harvest_add:?}"
            ));
        }
        self.set_lane_fuse_ok(&mut sim, 0b1111);

        // ---------------------------------------------------------------------
        // 5. PVT Multi-Corner Sign-Off & Power / Compute Density Benchmarking
        // ---------------------------------------------------------------------
        let est_fmax_mhz =
            report.estimated_fmax_mhz(foundry.process_node, topo.critical_wire_delay_ps());
        let mut thermal = Thermal3DEngine::new(&topo, 8, 8);
        thermal.target_freq_mhz = est_fmax_mhz;
        thermal.effective_freq_mhz = est_fmax_mhz;
        thermal.step(&topo, &sim.block_toggles, active_cycles, 0.05);
        let initial_power_mw = thermal.total_power_mw.max(0.05);

        let signoff = SignOffReport::evaluate(&report, &topo, foundry, initial_power_mw);
        let tt_fmax_mhz = signoff.corners[1].fmax_mhz;
        let ss_fmax_mhz = signoff.signoff_fmax_mhz;

        // Re-evaluate power at exact SS Sign-Off Fmax for self-consistent GOPS/W!
        let mut thermal_ss = Thermal3DEngine::new(&topo, 8, 8);
        thermal_ss.target_freq_mhz = ss_fmax_mhz;
        thermal_ss.effective_freq_mhz = ss_fmax_mhz;
        thermal_ss.step(&topo, &sim.block_toggles, active_cycles, 0.05);
        let power_mw = thermal_ss.total_power_mw.max(1e-4);

        let die_area_mm2 = topo.footprint_um2() * 1e-6;
        let cuda_peak_gops = (SM_CUDA_OPS_PER_CYCLE as f64) * ss_fmax_mhz / 1000.0;
        let tensor_peak_gops = (SM_TENSOR_OPS_PER_CYCLE as f64) * ss_fmax_mhz / 1000.0;
        let combined_peak_gops = cuda_peak_gops + tensor_peak_gops;
        let gops_per_mm2 = combined_peak_gops / die_area_mm2.max(1e-9);
        let gops_per_watt = combined_peak_gops / (power_mw * 1e-3);
        let sms_per_h100_die = H100_DIE_AREA_MM2 / die_area_mm2.max(1e-9);
        let h100_equivalent_tops = (sms_per_h100_die * combined_peak_gops) / 1000.0;

        Ok(NvidiaSmBench {
            transistors: report.total_transistors,
            pmos_count: report.pmos_count,
            nmos_count: report.nmos_count,
            critical_depth_stages: report.critical_depth_stages,
            compile_ms,
            die_area_mm2,
            tt_fmax_mhz,
            ss_fmax_mhz,
            signoff_passed: signoff.all_corners_pass,
            cuda_peak_gops,
            tensor_peak_gops,
            combined_peak_gops,
            power_mw,
            gops_per_mm2,
            gops_per_watt,
            sms_per_h100_die,
            h100_equivalent_tops,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mini_nvidia_sm_full_gpu_verification_and_topology() {
        let sm = MiniNvidiaSm::build();
        let bench = sm
            .verify_gpu_features()
            .expect("MiniNvidiaSm GPU feature verification failed");

        assert!(
            bench.transistors >= 15_000,
            "Expected >=15K real CMOS transistors, got {}",
            bench.transistors
        );
        assert!(bench.tt_fmax_mhz > 500.0, "Unexpected TT Fmax: {}", bench.tt_fmax_mhz);
        assert!(bench.ss_fmax_mhz > 300.0, "Unexpected SS Fmax: {}", bench.ss_fmax_mhz);
        assert!(bench.signoff_passed, "3-corner PVT & IR-drop sign-off should pass");
        assert!(bench.cuda_peak_gops > 1.0);
        assert!(bench.tensor_peak_gops > 4.0);
        assert!(bench.gops_per_mm2 > 1_000.0);
        assert!(bench.gops_per_watt > 100.0);
        assert!(bench.sms_per_h100_die > 1_000.0);

        let topo = sm.topology3d(FoundrySpec::TSMC_N3E_SOIC3D, 2.0);
        assert_eq!(topo.num_tiers, 1);
        assert_eq!(topo.blocks.len(), 8);
        assert!(
            topo.blocks.iter().all(|b| b.transistors() > 0),
            "Every SM floorplan block must contain real CMOS transistors"
        );
        assert!(
            topo.links.len() >= 10,
            "Expected rich SM inter-block interconnect links, got {}",
            topo.links.len()
        );
    }

    #[test]
    fn test_mini_nvidia_sm_bitwise_ops_and_multi_fault_harvesting() {
        let sm = MiniNvidiaSm::build();
        let mut sim = FastSiliconSim::new(&sm.circuit).expect("Failed to compile MiniNvidiaSm");
        sm.reset_fast(&mut sim);

        // Load initial values and exercise AND, OR, XOR under selective warp predication
        assert_eq!(
            sm.step_warp(&mut sim, SM_OP_LOAD_ACC, 0b1111, [0xF0, 0x0F, 0xAA, 0x55], false, false),
            [0xF0, 0x0F, 0xAA, 0x55]
        );
        assert_eq!(
            sm.step_warp(&mut sim, SM_OP_AND, 0b0011, [0x3C, 0x3C, 0x3C, 0x3C], true, false),
            [0x30, 0x0C, 0xAA, 0x55]
        );
        assert_eq!(
            sm.step_warp(&mut sim, SM_OP_OR, 0b1100, [0x0F, 0x0F, 0x0F, 0x0F], true, false),
            [0x30, 0x0C, 0xAF, 0x5F]
        );
        assert_eq!(
            sm.step_warp(&mut sim, SM_OP_XOR, 0b1111, [0xFF, 0xFF, 0xFF, 0xFF], true, false),
            [0xCF, 0xF3, 0x50, 0xA0]
        );

        // Multi-lane defect harvesting: fuse off lanes 0 and 1 (`lane_fuse_ok = 0b1100`)
        sm.set_lane_fuse_ok(&mut sim, 0b1100);
        assert_eq!(sm.read_healthy_lane_count(&sim), 2);
        assert!(sim.get(sm.sm_healthy));
        assert_eq!(sm.read_cuda_out(&sim), [0, 0, 0x50, 0xA0]);
        // Lane 0 bypasses to lane 2 (nearest healthy cyclic neighbor); lane 1 bypasses to lane 2!
        assert_eq!(sm.read_harvest_bypass_out(&sim), [0x50, 0x50, 0x50, 0xA0]);

        // Fuse off all 4 lanes (`0b0000`) -> sm_healthy becomes false, count == 0
        sm.set_lane_fuse_ok(&mut sim, 0b0000);
        assert_eq!(sm.read_healthy_lane_count(&sim), 0);
        assert!(!sim.get(sm.sm_healthy));
        assert_eq!(sm.read_cuda_out(&sim), [0, 0, 0, 0]);
        assert_eq!(sm.read_harvest_bypass_out(&sim), [0, 0, 0, 0]);
    }
}
