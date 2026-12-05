# 1:1 Industrial Silicon Feature Matrix: Intel vs AMD vs Apple vs NVIDIA vs Cerebras vs `ce-silicon`

Every subsystem marked **✅ Built (MOSFETs)** is implemented all the way down to individual NMOS/PMOS transistors in `ce-silicon`, verified with 0 ERC errors, and compiled cleanly to both native x86/ARM64 and `wasm32-unknown-unknown`.

---

## 1. Intel / AMD / Apple CPU Features

| Industrial CPU Feature | Intel i9 / Xeon | AMD Ryzen / EPYC | Apple M1–M4 | `ce-silicon` Status | Crate / Module |
|---|---|---|---|---|---|
| **64-Bit Parallel-Prefix Adder (Kogge-Stone `O(log₂ W)`)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (`W = 8/16/32/64`) | `silicon-std::l5_scalable::prefix_adder` |
| **8 / 16 / 64-Bit RISC Datapath & Barrel Shifter** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (`SiCore-8/16/64`) | `silicon-cpu::{sicore8, arch_sicore16, arch_64bit}` |
| **Hardware Combinational Array Multiplier (`O(W²)`)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (`4/8/16-bit`) | `silicon-std::l2_math::ArrayMultiplierLow` |
| **Hardware Divider (Restoring / SRT)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (8-bit restoring) | `silicon-std::l2_math::RestoringDivider8` |
| **L1 Direct-Mapped Cache (Tag + Valid + Hit)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (`W = 8..64`) | `l4_subsystems::CacheL1Direct4x8`, `l5_scalable` |
| **L1 2-Way Set-Associative Cache + LRU** | ✅ (8–12 way) | ✅ (8 way) | ✅ (8 way) | **✅ Built (MOSFETs)** (2-way + LRU) | `silicon-std::l4_subsystems::CacheL1Assoc2Way` |
| **L2 Unified Cache + L3 Shared Cache Hierarchy** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (L1→L2→L3 priority mux) | `silicon-std::l4_subsystems::{CacheBankL2, CacheBankL3}` |
| **3D Stacked L3 V-Cache (SoIC-X Hybrid Bond)** | ❌ (Foveros base) | ✅ **Ryzen X3D** | ❌ | **✅ Built (MOSFETs)** (Tier-1 SoIC-X V-Cache) | `arch_intel_like::MiniIntelCore::topology3d_vcache` |
| **2-Bit Saturating Branch Predictor (BHT)** | ✅ (TAGE-SC-L) | ✅ (TAGE) | ✅ (TAGE) | **✅ Built (MOSFETs)** (`00..11` saturating BHT) | `silicon-std::l4_subsystems::BranchPredictor2Bit` |
| **Virtual → Physical TLB / MMU + Page Faults** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (4-entry VPN→PPN + W-prot) | `silicon-std::l4_subsystems::MiniTlbMmu4` |
| **SIMD Vector Execution (AVX / NEON)** | ✅ AVX-512 | ✅ AVX-512 | ✅ NEON/AMX | **✅ Built (MOSFETs)** (2-lane SIMD in `MiniIntelCore`) | `silicon-cpu::arch_intel_like::MiniIntelCore` |
| **Hardware Scoreboard / RAW Hazard Detection** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (4-reg busy mask) | `silicon-std::l5_scalable::HardwareScoreboard4` |
| **On-Chip CSR Telemetry (`mcycle/minstret/mcause`)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** | `silicon-std::l5_scalable::CsrTelemetryUnit` |
| **Ring Bus NoC (Client) & 2D Mesh NoC (Server)** | ✅ Ring + Mesh | ✅ Infinity Fabric | ✅ Coherent Fabric | **✅ Built (MOSFETs)** (`RingNoC4` + `MeshNoC2x2`) | `silicon-std::l4_subsystems::{RingNoC4, MeshNoC2x2}` |
| **DMA / Memory-Mapped I/O Burst Controller** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** | `silicon-std::l4_subsystems::DmaIoController` |
| **Real 6T SRAM Bitcells (Precharge + Write Override)** | ✅ | ✅ | ✅ | **✅ Built (MOSFETs)** (verified March C-) | `silicon-std::l3_memory::Sram6TBank16x8` |
| **Out-of-Order Rename + ROB + Superscalar Issue** | ✅ (6–8 wide) | ✅ (6–8 wide) | ✅ (8–10 wide) | 🔜 Next layer (compose `Scoreboard` + rename map) | Planned Layer 6 |
| **Full IEEE-754 FP32 / FP64 FMA Pipeline** | ✅ | ✅ | ✅ | 🔜 FP8 E4M3 built; FP32/64 scales via `<E, M>` | `l5_scalable::MiniFloatE4M3Mul` |
| **MESI / MOESI Multi-Core Cache Coherence** | ✅ | ✅ | ✅ | 🔜 Snoop FSM on `RingNoC4`/`MeshNoC2x2` | Planned Layer 6 |
| **DDR5 / PCIe / CXL High-Speed SerDes PHY** | ✅ | ✅ | ✅ Unified LPDDR | 🔜 Analog SerDes behavioral boundary | Planned Layer 6 |

---

## 2. NVIDIA GPU (H100 / Blackwell) Features

| NVIDIA GPU Feature | NVIDIA H100 / B200 | `ce-silicon` Status | Crate / Module |
|---|---|---|---|
| **SIMT Warp Lockstep Execution** | ✅ (32 threads/warp) | **✅ Built (MOSFETs)** (`4×8b` + `2×64b` SIMT lanes) | `arch_nvidia_gpu::MiniNvidiaSm`, `arch_64bit::MiniGpu64` |
| **Active Thread Predication Mask (Branch Divergence)** | ✅ (`exec_mask`) | **✅ Built (MOSFETs)** (hardware `warp_mask` gating) | `arch_nvidia_gpu::MiniNvidiaSm`, `arch_64bit::MiniGpu64` |
| **Dedicated Tensor Core Matrix FMA (`D = A×B + C`)** | ✅ (4th/5th Gen) | **✅ Built (MOSFETs)** (`TensorCore2x2`, 16 ops/cycle) | `arch_nvidia_gpu::TensorCore2x2` |
| **FP8 E4M3 Transformer Engine Multiplier** | ✅ (H100 FP8) | **✅ Built (MOSFETs)** (real CMOS E4M3 FP8 mul) | `silicon-std::l5_scalable::MiniFloatE4M3Mul` |
| **On-SM Banked Shared Memory Scratchpad** | ✅ (228 KB/SM) | **✅ Built (MOSFETs)** (`SharedMem8x8` + warp broadcast) | `arch_nvidia_gpu::SharedMem8x8` |
| **Spare-SM / Spare-Lane Defect Harvesting Fuse** | ✅ (132/144 SMs) | **✅ Built (MOSFETs)** (`lane_fuse_ok` bypass mux + popcount) | `arch_nvidia_gpu::MiniNvidiaSm` + `silicon-core::bist` |
| **Warp Barrier Sync & Scoreboard** | ✅ (`__syncthreads`) | **✅ Built (MOSFETs)** (`HardwareScoreboard4`) | `silicon-std::l5_scalable::HardwareScoreboard4` |
| **HBM3E 3D Stacked Memory Controller + TMA** | ✅ (3.35 TB/s) | 🔜 Async `DmaIoController` built; HBM3E PHY next | `silicon-std::l4_subsystems::DmaIoController` |
| **NVLink / NVSwitch Multi-GPU Fabric** | ✅ (900 GB/s) | 🔜 `MeshNoC2x2` built; multi-die SerDes next | `silicon-std::l4_subsystems::MeshNoC2x2` |
| **Hardware Ray-Tracing BVH Traversal Unit (RT Core)** | ✅ (GeForce/L40S) | 🔜 Composable fixed-function AABB unit | Planned |

---

## 3. Google TPU, Cerebras WSE & 3D Neuromorphic Brain Features

| Specialized Architecture Feature | Google TPU / Cerebras / Brain | `ce-silicon` Status | Crate / Module |
|---|---|---|---|
| **Weight-Stationary 2D Systolic Array (MXU)** | ✅ Google TPU v5/v6 | **✅ Built (MOSFETs)** (`SystolicPE`, 16× INT8 MACs) | `silicon-cpu::arch_tpu::MiniTpu3D` |
| **Multi-Tier 3D Stacked LLM Inference (Local SRAM)** | ✅ Cerebras WSE + 3D | **✅ Built (MOSFETs)** (4-tier SoIC-X vertical stream) | `silicon-cpu::arch_tpu::MiniTpu3D` |
| **1-Way Unidirectional `Mem↔Compute` Wave Pipeline** | Custom Lightspeed Opt | **✅ Built (MOSFETs)** (3 tiers, 5 forward-only links) | `silicon-cpu::arch_wave::WavePipeChip` |
| **3D Alternating Memory/Compute Checkerboard Brain** | Cortical Hardware | **✅ Built (MOSFETs)** (4 tiers × 4×4 = 64 tiles, 6 syn/cell) | `silicon-cpu::arch_brain::Brain3DCheckerboard` |
| **Distance-Scaled 3D Sparse Axon Addressing** | Cortical White Matter | **✅ Built (MOSFETs)** (Local `16ps` / Vert3D `15.4ps` / Axon `50.5ps`) | `silicon-cpu::arch_brain::Brain3DCheckerboard` |
| **On-Chip LBIST (`MISR32`), MBIST & Self-Assessment** | Production SoCs | **✅ Built** (`Nominal / Harvested / Throttled / Quarantined`) | `silicon-core::bist` |
| **ASML EUV Lithography + 9-Layer CIF/GDSII Masks** | TSMC / Intel Fabs | **✅ Built** (`EXE:5000 / NXE:3800E / NXT:2000i / KrF`) | `silicon-core::{lithography, mask_export}` |
