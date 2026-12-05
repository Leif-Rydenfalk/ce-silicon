# `ce-silicon`

**Zero-dependency, compile-time-safe Rust transistor-level silicon designer, 3D lightspeed/thermal/foundry validator, UV/EUV mask exporter, and ultrafast WASM + SIMD emulator.**

Every logic gate, 28T Mirror Full Adder, 6T SRAM bitcell, 32T 74HC74 D-flip-flop, systolic MAC PE, neuromorphic LIF neuron, and microprocessor is built recursively all the way down to physical **NMOS and PMOS MOSFET transistors** — with **zero external crates** across the entire workspace.

---

## Workspace Architecture

```
ce-silicon/
├── crates/
│   ├── silicon-core/   # Zero-dep core IR, Bus<const W>, silicon_module! macro, SwitchSim,
│   │                   # FastSiliconSim (scalar + 64x SIMD), SAT Formal Prover, 3D Topology &
│   │                   # Lightspeed/RC, 3D Thermal & Cooling Locations, Foundry DRC, PVT + IR-Drop,
│   │                   # ASML EUV Lithography, CIF/GDSII Mask Exporter, 120-Scenario Defects & BIST
│   ├── silicon-std/    # Recursive Layers 0–3: CMOS cells, Bus<W> datapath, Add/Sub/Mul/Div/ALU8,
│   │                   # real 6T SRAM bank, 4x8 RegFile, 16x8 & 32x8 Static CMOS RAM
│   ├── silicon-cpu/    # Layer 4 real-transistor architectures:
│   │                   #   - SiCore-8 (8-bit RISC CPU, 19.6K T)
│   │                   #   - WavePipeChip (3-tier 3D 1-way Mem<->Compute wave pipeline, 4.7K T)
│   │                   #   - CenterMemChip (Memory-in-Middle surround-compute, 9.8K T)
│   │                   #   - MiniTpu3D (4-tier 3D 8-bit systolic array / Cerebras LLM stack, 35.4K T)
│   │                   #   - Brain3DCheckerboard (4-tier 64-tile alternating neuromorphic brain, 22.2K T)
│   ├── silicon-wasm/   # Zero-dep wasm32-unknown-unknown cdylib (305 KB, no wasm-bindgen)
│   └── silicon-cli/    # Full 8-gate sign-off, benchmarks, 360-scenario defect & mask exporter CLI
├── visualizer/         # Standalone 4-View 3D Silicon CAD & Sign-Off Browser Workbench
└── docs/
    └── IDEAS-AND-ROADMAP.md
```

---

## Verified Sign-Off & Benchmark Results (Compiled & Run on `ops-1`)

### Build & Emulation Speed
- **Native Release (`silicon-cli`, fat LTO)**: `~11 s` clean (`0.01 s` incremental).
- **WASM Release (`silicon-wasm`, `wasm32-unknown-unknown`)**: `~7 s` clean → **`305 KB`** containing all 5 architectures + SAT prover + 3D thermal + EUV + defect simulator.
- **Exhaustive 64-Way SIMD Math Validation**: `Alu8` (2,544 T, all 8 ops) verifies all **524,288** vectors in **21.1 ms**.
- **64-Way Parallel CPU Farm**: **1.71–1.84 MHz aggregate** (**21.9–23.5 billion transistor-evaluations/sec**) across 64 parallel real-transistor CPUs on a single thread.
- **SAT Formal Equivalence Prover**: Mathematically proves `28T-Mirror-RippleAdder<4> == Dual-HalfAdder<4>` (UNSAT, 150 vars, 285 clauses) in **4.94 ms** and catches single-gate faults in **94 decisions**.

### Real-World Industry Comparison (Normalized per mm² & per Watt)

| Chip / Architecture | Transistors | Area (mm²) | Clock | M-T / mm² | GOPS / mm² | GOPS / W |
|---|---:|---:|---:|---:|---:|---:|
| **`SiCore-8` (8-bit RISC, TSMC N3E)** | **19.6 K** | **0.00067** | **3.36 GHz** (2.41 SS) | 29.4 | 5,049 | 518 |
| **`WavePipe 3D` (3-tier 1-Way)** | **4.7 K** | **0.00037** | **6.51 GHz** (4.75 SS) | 12.9 | 106,117 | 10,277 |
| **`MiniTPU-3D` (4-tier 16× INT8)** | **35.4 K** | **0.00078** | **4.85 GHz** (3.29 SS) | 45.4 | 198,459 | 7,048 |
| **`Brain3D` (4-tier 64-tile)** | **22.2 K** | **0.05050** | **3.16 GHz** | 0.44 | 4,005 | 23,794 |
| Apple M1 (SoC, 5nm) | 16.0 B | 119.0 | 3.20 GHz | 134.5 | 92 | 550 |
| Intel Core i9-14900K (Intel 7) | 25.0 B | 257.0 | 5.80 GHz | 97.3 | 12.5 | 12.6 |
| AMD Ryzen 9 7950X (2×CCD, 5nm) | 13.1 B | 142.0 | 5.70 GHz | 92.3 | 28.9 | 24.1 |
| NVIDIA H100 SXM5 (4N) | 80.0 B | 814.0 | 1.98 GHz | 98.3 | 2,431 | 2,827 |
| Cerebras WSE-3 (5nm Wafer) | 4.0 T | 46,225.0 | 1.10 GHz | 86.5 | 2,704 | 5,435 |

> **Honest Engineering Note**: Custom micro-cores omit L1/L2/L3 caches, PCIe/HBM PHYs, OoO rename/ROB, and 64-bit FP64 pipelines (which dominate ~95%+ of commercial SoC area). Approximately **385,629 copies** of `SiCore-8` fit inside one Intel i9-14900K die (`257 mm²`).

### 360-Scenario Monte Carlo Defect & NVIDIA-Style Tile Harvesting
- **TSMC 4N Production (`D0 = 0.08/cm²`)**: `MiniTPU-3D` improves from **88% → 100%** yield with 12.5% spare PE harvesting; `Brain3D` improves **96% → 100%**.
- **Early Fab Ramp (`0.01%` transistor fail)**: Monolithic `SiCore-8` drops to **48%**; `MiniTPU-3D` jumps **8% → 56%**; `Brain3D` (20% cortical redundancy) jumps **8% → 100%**!
- **Extreme 50% Broken Transistors**: **0%** yield on all non-TMR CMOS designs (proving quantitatively why real fabs combine `D0 < 0.1/cm²` cleanrooms with ~8–15% tile harvesting).

---

## Quickstart

```bash
# Run full 8-gate sign-off, SAT prover, EUV lithography, 360-scenario defects & benchmarks
cargo run --release -p silicon-cli

# Export SPICE (.sp), Structural Verilog (.v), ngspice BSIM4 deck (.cir), CIF masks & ASML EUV job
cargo run --release -p silicon-cli -- export out

# Compile zero-dependency WebAssembly visualizer engine
cargo build --release --target wasm32-unknown-unknown -p silicon-wasm
cp target/wasm32-unknown-unknown/release/silicon_wasm.wasm visualizer/silicon_wasm.wasm

# Serve the 4-View 3D Silicon CAD & Sign-Off Workbench
python3 -m http.server 8765 --directory visualizer
```

See [docs/IDEAS-AND-ROADMAP.md](docs/IDEAS-AND-ROADMAP.md) for the complete 7-Layer Sign-Off Pyramid, Self-Assessing BIST & Core Harvesting architecture, Retargetable Compiler roadmap, and industrial extrapolation notes.

---

## Intel / AMD Cache, 3D V-Cache, BPU, TLB & NoC Slowdown Ablation (`ops-1`, TSMC N3E)

| Variant (Real NMOS/PMOS Transistors) | MOSFETs | Tiers | Depth | TT MHz | SS Sign-Off MHz | Slowdown vs Bare | Compile ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Bare 8-bit Compute Core (`Alu8 + RegFile4x8`) | 4,554 | 1 | 51 | 3,725.6 | 2,691.3 | +0.0% | 2.08 ms |
| 2. `+ L1 Direct-Mapped Cache (4×8)` | 7,368 | 1 | 53 | 3,573.6 | 2,572.6 | +4.4% | 3.23 ms |
| 3. `+ L1 2-Way Set-Assoc Cache + LRU` | 7,466 | 1 | 53 | 3,573.6 | 2,572.2 | +4.4% | 3.21 ms |
| 4. `+ L1 (2-Way) + L2 Unified Cache (8×8)` | 12,654 | 1 | 53 | 3,532.7 | 2,529.0 | +6.0% | 5.44 ms |
| 5. `+ L1 + L2 + L3 Planar Cache (16×8)` | 22,274 | 1 | 53 | 3,532.0 | 2,495.5 | +7.3% | 9.71 ms |
| 6. `+ L1 + L2 + L3 3D V-Cache (2-Tier SoIC-X)` | 22,274 | 2 | 53 | 3,530.1 | 2,450.0 | +9.0% (`-50%` area) | 9.57 ms |
| 7. **Full `MiniIntelCore` (+ BPU + TLB + 2×SIMD + RingNoC + DMA)** | **28,672** | **2** | **59** | **3,147.5** | **2,158.2** | **+19.8%** | **12.25 ms** |

- **NoC Comparison**: `RingNoC4` (`1,384 T` raw, `10.2 µm` avg wire, `28.37 GHz` SS, `1.35 ms` compile) vs `MeshNoC2x2` (`2,712 T` raw, `14.0 µm` avg wire, `27.71 GHz` SS, `2.06 ms` compile).

## NVIDIA GPU SM & 4 → 8 → 16 → 64-Bit Scaling + Compile-Time Telemetry (`ops-1`, Release)

| Design | Bits | MOSFETs | Compiled Ops | Depth | Build ms | Compile ms | TT MHz | SS Sign-Off MHz | Verified Highlights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `AddSub<4/8/16>` | 4→16 | 182→710 | 33→129 | 16→44 | 0.02→0.04 | 0.09→0.28 | 11.6→4.3 GHz | 8.4→3.2 GHz | Linear `O(W)` scaling |
| `ArrayMultiplierLow<4/8/16>` | 4→16 | 192→3,996 | 41→737 | 14→74 | 0.02→0.19 | 0.07→1.60 | 13.2→2.6 GHz | 9.6→1.9 GHz | Exact quadratic `O(W²)` |
| `SiCore-8` | 8 | 19,600 | 3,920 | 56 | 1.15 | 7.12 | 3,298 | 2,363 | 32B RAM, Fib/Fact/Collatz |
| `SiCore-16` | 16 | 20,124 | 3,937 | 95 | 1.02 | 7.92 | 1,983 | 1,416 | `F(24)=46,368`, `8!=40,320` |
| **`MiniNvidiaSm`** | 8 | **23,390** | — | 43 | — | **9.12** | **4,201** | **3,015** | 4× CUDA + 2×2 Tensor (**60.3 GOPS**, **9,582 GOPS/W**) |
| **`SiCore-64` (Kogge-Stone CPU)** | **64** | **61,800** | **13,386** | **63** | **3.89** | **23.42** | **2,978** | **2,045** | `F(60)=1,548,008,755,920`, `1<<60`, L1+TLB+FP8 |
| **`MiniGpu-64` (2×64b SIMT)** | **64** | **60,486** | **14,421** | **55** | **2.89** | **21.12** | **3,486** | **2,355** | 64-bit masked SIMT divergence + FP8 Tensor |

See [docs/FEATURE-GAP-MATRIX.md](docs/FEATURE-GAP-MATRIX.md) for the full 1:1 feature matrix vs Intel, AMD, Apple, NVIDIA, and Cerebras.
