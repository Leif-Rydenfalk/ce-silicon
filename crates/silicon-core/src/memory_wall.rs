//! Real-World LLM Memory Wall, Reticle Limit & Bytes-Moved-Per-Token Roofline Engine!
//!
//! Zero-dependency, honest silicon physics for real LLM scale (`100M`, `1B`, `7B`, `70B` parameters):
//! - Models real foundry on-chip SRAM macro densities (`TSMC N3E ~4.0 MB/mm²`, `Intel 18A ~4.2 MB/mm²`,
//!   `130nm ~0.015 MB/mm²`) and the physical ASML single-shot EUV reticle limit (`858 mm²`).
//! - Proves quantitatively why single-user (`batch=1`) LLM decode is **memory-bandwidth-bound** once
//!   weights exceed on-chip SRAM, computing exact **systolic array idle %** and **real wall-clock tok/s**
//!   across `Apple M1 LPDDR5X`, `DDR5-6400`, `Alveo U280 HBM2`, `RTX/GDDR6`, `H100 HBM3e`,
//!   `Groq multi-chip SRAM`, and `Cerebras wafer-scale SRAM`.
//! - Compares 5 model architectures on **bytes-read-per-token** & **arithmetic intensity** (`FLOP/byte`):
//!   1. Dense FP16 MHA (standard baseline)
//!   2. Dense W4A8 MHA (`llama.cpp Q4` / `MLX 4-bit` peer)
//!   3. Dense W4A8 + YOCO + DeepSeek MLA INT8 (`ce-llm` v1)
//!   4. Ternary 1.58-bit (`BitNet`) + YOCO + MLA INT8
//!   5. **Co-Designed Frontier**: Ternary 1.58-bit + Sparse MoE (2-of-8 active) + YOCO + MLA INT8!

/// Real LLM scale specification (`100M`, `1B`, `7B`, `70B`).
#[derive(Clone, Debug)]
pub struct LlmScaleSpec {
    pub name: &'static str,
    pub total_params: u64,
    pub d_model: usize,
    pub n_layers: usize,
    pub ctx_len: usize,
    pub d_latent_mla: usize,
}

pub const REAL_LLM_SCALES: &[LlmScaleSpec] = &[
    LlmScaleSpec {
        name: "100M Edge LLM",
        total_params: 100_000_000,
        d_model: 768,
        n_layers: 12,
        ctx_len: 2048,
        d_latent_mla: 96,
    },
    LlmScaleSpec {
        name: "1B Small LLM",
        total_params: 1_000_000_000,
        d_model: 2048,
        n_layers: 22,
        ctx_len: 4096,
        d_latent_mla: 192,
    },
    LlmScaleSpec {
        name: "7B Standard LLM",
        total_params: 7_000_000_000,
        d_model: 4096,
        n_layers: 32,
        ctx_len: 8192,
        d_latent_mla: 512,
    },
    LlmScaleSpec {
        name: "70B Frontier LLM",
        total_params: 70_000_000_000,
        d_model: 8192,
        n_layers: 80,
        ctx_len: 8192,
        d_latent_mla: 512,
    },
];

/// Model-side compression & routing architecture that directly reduces **bytes-moved-per-token**!
#[derive(Copy, Clone, Debug)]
pub struct ModelCompressionArch {
    pub id: &'static str,
    pub name: &'static str,
    /// Bits per stored weight (`16.0` FP16, `4.25` W4+scales, `1.60` Ternary 1.58-bit packed)
    pub bits_per_weight: f64,
    /// Fraction of parameters read per token (`1.0` dense, `0.28` for Sparse 2-of-8 MoE + dense attn!)
    pub active_param_fraction: f64,
    /// Uses YOCO (1 shared KV layer) + DeepSeek MLA INT8 latent?
    pub use_yoco_mla_i8: bool,
}

pub const MODEL_ARCH_CANDIDATES: &[ModelCompressionArch] = &[
    ModelCompressionArch {
        id: "dense-fp16-mha",
        name: "Dense FP16 + MHA (Baseline)",
        bits_per_weight: 16.0,
        active_param_fraction: 1.0,
        use_yoco_mla_i8: false,
    },
    ModelCompressionArch {
        id: "dense-w4-mha",
        name: "Dense W4 + MHA (llama.cpp/MLX)",
        bits_per_weight: 4.5, // 4-bit + group scales
        active_param_fraction: 1.0,
        use_yoco_mla_i8: false,
    },
    ModelCompressionArch {
        id: "w4-yoco-mla",
        name: "W4 + YOCO + MLA (ce-llm v1)",
        bits_per_weight: 4.25,
        active_param_fraction: 1.0,
        use_yoco_mla_i8: true,
    },
    ModelCompressionArch {
        id: "ternary-yoco-mla",
        name: "Ternary 1.58b + YOCO + MLA",
        bits_per_weight: 1.60, // 5 trits packed per byte (1.6 bits/weight!)
        active_param_fraction: 1.0,
        use_yoco_mla_i8: true,
    },
    ModelCompressionArch {
        id: "ternary-moe-mla",
        name: "Ternary 1.58b + 2/8 MoE + MLA",
        bits_per_weight: 1.60,
        active_param_fraction: 0.30, // ~25% FFN experts active + 100% attention -> ~30% total params read!
        use_yoco_mla_i8: true,
    },
];

/// Real hardware memory hierarchy target!
#[derive(Copy, Clone, Debug)]
pub struct HardwareMemoryTarget {
    pub name: &'static str,
    /// Sustained real memory bandwidth (GB/s)
    pub mem_bw_gb_s: f64,
    /// Peak low-bit compute throughput (TOPS)
    pub peak_tops: f64,
    /// On-chip SRAM capacity per chip (MB)
    pub on_chip_sram_mb: f64,
    /// Off-chip DRAM/HBM capacity (GB), 0.0 if SRAM-only
    pub off_chip_mem_gb: f64,
    /// Effective die power (W)
    pub power_w: f64,
    /// Max single-chip reticle area (mm²)
    pub reticle_mm2: f64,
    /// Effective SRAM density on this node (MB/mm²)
    pub sram_mb_per_mm2: f64,
}

pub const HARDWARE_TARGETS: &[HardwareMemoryTarget] = &[
    HardwareMemoryTarget {
        name: "Apple M1 (LPDDR5X 68GB/s)",
        mem_bw_gb_s: 68.0,
        peak_tops: 11.0,
        on_chip_sram_mb: 16.0,
        off_chip_mem_gb: 16.0,
        power_w: 15.0,
        reticle_mm2: 858.0,
        sram_mb_per_mm2: 2.8,
    },
    HardwareMemoryTarget {
        name: "AMD Alveo U280 FPGA (HBM2)",
        mem_bw_gb_s: 410.0, // Real sustained HBM2 (~89% of 460 GB/s peak)
        peak_tops: 24.5,
        on_chip_sram_mb: 41.0, // BRAM + URAM on VU37P
        off_chip_mem_gb: 8.0,
        power_w: 110.0,
        reticle_mm2: 858.0,
        sram_mb_per_mm2: 0.6,
    },
    HardwareMemoryTarget {
        name: "SiCore-AI32 1-Chip (N3E+HBM3e)",
        mem_bw_gb_s: 3_000.0, // 4-stack HBM3e sustained (~90% of 3.35 TB/s)
        peak_tops: 1_800.0,   // Reticle-scale W4A8/Ternary systolic tiles on N3E
        on_chip_sram_mb: 256.0, // 64 mm² of 4 MB/mm² N3E SRAM
        off_chip_mem_gb: 64.0,
        power_w: 220.0,
        reticle_mm2: 858.0,
        sram_mb_per_mm2: 4.0,
    },
    HardwareMemoryTarget {
        name: "NVIDIA H100 SXM5 (HBM3)",
        mem_bw_gb_s: 3_000.0, // Real sustained (~90% of 3.35 TB/s)
        peak_tops: 1_979.0,
        on_chip_sram_mb: 50.0,
        off_chip_mem_gb: 80.0,
        power_w: 700.0,
        reticle_mm2: 858.0,
        sram_mb_per_mm2: 3.2,
    },
    HardwareMemoryTarget {
        name: "Groq-Style 8x SRAM Chain (N3E)",
        mem_bw_gb_s: 64_000.0, // 8x 256MB SRAM chips = 2 GB SRAM @ 8 TB/s each!
        peak_tops: 3_200.0,
        on_chip_sram_mb: 2_048.0,
        off_chip_mem_gb: 0.0,
        power_w: 1_600.0,
        reticle_mm2: 858.0,
        sram_mb_per_mm2: 4.0,
    },
    HardwareMemoryTarget {
        name: "Cerebras Wafer SRAM (46225mm2)",
        mem_bw_gb_s: 21_000_000.0, // 21 PB/s wafer-scale on-chip SRAM!
        peak_tops: 125_000.0,
        on_chip_sram_mb: 44_000.0, // 44 GB on-wafer SRAM
        off_chip_mem_gb: 0.0,
        power_w: 23_000.0,
        reticle_mm2: 46_225.0,
        sram_mb_per_mm2: 2.5,
    },
];

/// Honest Roofline + Reticle-Limit analysis result for a `(Scale, ModelArch, Hardware, Batch)` tuple!
#[derive(Clone, Debug)]
pub struct MemoryWallRow {
    pub scale_name: &'static str,
    pub model_arch: &'static str,
    pub hardware_name: &'static str,
    pub batch_size: usize,
    pub total_weight_mb: f64,
    pub kv_cache_mb: f64,
    /// Pure N3E SRAM area required to hold all weights on-chip (`total_weight_mb / 4.0 MB/mm²`)
    pub n3e_sram_area_mm2: f64,
    /// Number of 858 mm² single-shot reticles needed if SRAM-only!
    pub sram_only_reticles_needed: f64,
    pub fits_on_chip_sram: bool,
    pub fits_in_hardware: bool,
    /// Exact bytes moved from memory per generated token (active weights + KV cache read!)
    pub bytes_moved_per_tok: f64,
    /// Exact compute ops (2 * active MACs) per token
    pub ops_per_tok: f64,
    /// Arithmetic intensity (`ops / byte`) at this batch size!
    pub arithmetic_intensity: f64,
    /// Honest Roofline-bounded decode throughput (`tok/s` per user at `batch_size`)
    pub honest_tok_per_sec: f64,
    /// Aggregate system throughput (`batch * tok/s`)
    pub aggregate_tok_per_sec: f64,
    /// Percentage of time the systolic compute array sits IDLE waiting on memory pins!
    pub systolic_idle_pct: f64,
    /// Energy per generated token (`mJ/tok`)
    pub mj_per_tok: f64,
    pub bottleneck: &'static str,
}

/// Evaluate the exact Memory Wall & Reticle physics for one `(scale, arch, hw, batch)` point!
pub fn evaluate_memory_wall(
    scale: &LlmScaleSpec,
    arch: &ModelCompressionArch,
    hw: &HardwareMemoryTarget,
    batch_size: usize,
) -> MemoryWallRow {
    let b = batch_size.max(1) as f64;
    let total_weight_bytes = (scale.total_params as f64) * (arch.bits_per_weight / 8.0);
    let total_weight_mb = total_weight_bytes / (1024.0 * 1024.0);

    // KV Cache bytes for 1 sequence of length `ctx_len`:
    // - Standard MHA FP16: `2 (K,V) * L * ctx * d * 2 bytes`
    // - YOCO + DeepSeek MLA INT8: `1 shared layer * ctx * d_latent * 1 byte`
    let kv_bytes_per_seq = if arch.use_yoco_mla_i8 {
        (scale.ctx_len * scale.d_latent_mla) as f64
    } else {
        (2 * scale.n_layers * scale.ctx_len * scale.d_model * 2) as f64
    };
    let kv_cache_mb = (kv_bytes_per_seq * b) / (1024.0 * 1024.0);

    let n3e_sram_area_mm2 = total_weight_mb / hw.sram_mb_per_mm2.max(0.01);
    let sram_only_reticles_needed = n3e_sram_area_mm2 / (hw.reticle_mm2 * 0.70); // max 70% of reticle can be SRAM
    let total_mem_mb = total_weight_mb + kv_cache_mb;
    let fits_on_chip_sram = total_mem_mb <= hw.on_chip_sram_mb;
    let fits_in_hardware =
        fits_on_chip_sram || (total_mem_mb / 1024.0) <= hw.off_chip_mem_gb;

    // Bytes moved per step for `batch = B`:
    // Weights are read ONCE and reused across all `B` tokens in the batch; KV cache is read per sequence!
    let active_weight_bytes = total_weight_bytes * arch.active_param_fraction;
    let bytes_per_step_batch = active_weight_bytes + kv_bytes_per_seq * b;
    let bytes_moved_per_tok = bytes_per_step_batch / b;

    // Compute ops per token: `2 * active_params` + attention ops (`2 * L * ctx * d_att`)
    let att_dim = if arch.use_yoco_mla_i8 {
        scale.d_latent_mla
    } else {
        scale.d_model
    };
    let ops_per_tok =
        2.0 * (scale.total_params as f64) * arch.active_param_fraction
            + 2.0 * (scale.n_layers * scale.ctx_len * att_dim) as f64;
    let total_ops_batch = ops_per_tok * b;

    let arithmetic_intensity = total_ops_batch / bytes_per_step_batch.max(1.0);

    // Effective memory bandwidth: if model fits in on-chip SRAM, use 10x SRAM BW (capped by hardware SRAM);
    // otherwise we hit the off-chip memory wall (`hw.mem_bw_gb_s`)!
    let eff_bw_bytes_s = if fits_on_chip_sram {
        // On-chip SRAM bandwidth scales ~15x higher than off-chip DRAM/HBM!
        (hw.mem_bw_gb_s * 12.0).max(8_000.0) * 1e9
    } else {
        hw.mem_bw_gb_s * 1e9
    };

    let mem_time_s = bytes_per_step_batch / eff_bw_bytes_s;
    let comp_time_s = total_ops_batch / (hw.peak_tops * 1e12);

    let (step_time_s, bottleneck) = if !fits_in_hardware {
        (f64::INFINITY, "OOM / EXCEEDS MEM")
    } else if mem_time_s >= comp_time_s {
        (mem_time_s, if fits_on_chip_sram { "ON-CHIP SRAM BW" } else { "MEMORY WALL (PIN BW)" })
    } else {
        (comp_time_s, "COMPUTE BOUND")
    };

    let honest_tok_per_sec = if step_time_s.is_finite() {
        1.0 / step_time_s
    } else {
        0.0
    };
    let aggregate_tok_per_sec = honest_tok_per_sec * b;
    let systolic_idle_pct = if step_time_s.is_finite() && step_time_s > 0.0 {
        ((1.0 - (comp_time_s / step_time_s)).clamp(0.0, 1.0)) * 100.0
    } else {
        100.0
    };
    let mj_per_tok = if aggregate_tok_per_sec > 0.0 {
        (hw.power_w * 1e3) / aggregate_tok_per_sec
    } else {
        f64::INFINITY
    };

    MemoryWallRow {
        scale_name: scale.name,
        model_arch: arch.name,
        hardware_name: hw.name,
        batch_size,
        total_weight_mb,
        kv_cache_mb,
        n3e_sram_area_mm2,
        sram_only_reticles_needed,
        fits_on_chip_sram,
        fits_in_hardware,
        bytes_moved_per_tok,
        ops_per_tok,
        arithmetic_intensity,
        honest_tok_per_sec,
        aggregate_tok_per_sec,
        systolic_idle_pct,
        mj_per_tok,
        bottleneck,
    }
}

/// Generate the full Model-Side Bytes-Moved-Per-Token sweep at `100M`, `1B`, and `7B` on Apple M1
/// and HBM3e hardware — exposing the exact Memory Wall and proving what architectural wins actually
/// speed up real LLMs!
pub fn run_memory_wall_analysis(batch_size: usize) -> (Vec<MemoryWallRow>, Vec<MemoryWallRow>) {
    // Table 1: Model-side co-design ablation on Apple M1 (68 GB/s) at 100M, 1B, and 7B!
    let m1 = &HARDWARE_TARGETS[0];
    let mut model_rows = Vec::new();
    for scale in &REAL_LLM_SCALES[0..3] {
        for arch in MODEL_ARCH_CANDIDATES {
            model_rows.push(evaluate_memory_wall(scale, arch, m1, batch_size));
        }
    }

    // Table 2: Hardware comparison for 1B & 7B using our best model arch (`Ternary 1.58b + 2/8 MoE + MLA`)!
    let best_arch = &MODEL_ARCH_CANDIDATES[4];
    let mut hw_rows = Vec::new();
    for scale in &REAL_LLM_SCALES[1..3] {
        for hw in HARDWARE_TARGETS {
            hw_rows.push(evaluate_memory_wall(scale, best_arch, hw, batch_size));
        }
    }

    (model_rows, hw_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_real_sram_reticle_wall_at_1b_and_7b() {
        let s1b = &REAL_LLM_SCALES[1]; // 1B
        let s7b = &REAL_LLM_SCALES[2]; // 7B
        let w4 = &MODEL_ARCH_CANDIDATES[2]; // W4 + YOCO + MLA
        let n3e = &HARDWARE_TARGETS[2]; // N3E 4 MB/mm²

        let r1b = evaluate_memory_wall(s1b, w4, n3e, 1);
        let r7b = evaluate_memory_wall(s7b, w4, n3e, 1);

        // 1B W4 ~506 MB -> ~126 mm² pure N3E SRAM
        assert!(r1b.n3e_sram_area_mm2 > 110.0 && r1b.n3e_sram_area_mm2 < 150.0);
        // 7B W4 ~3.5 GB -> ~886 mm² pure N3E SRAM -> EXCEEDS 858 mm² single reticle!
        assert!(r7b.n3e_sram_area_mm2 > 858.0, "7B W4 MUST exceed single 858mm² reticle!");
        // Batch=1 decode on HBM3e MUST be memory-wall-bound with >95% systolic idle!
        assert!(r7b.systolic_idle_pct > 95.0);
    }

    #[test]
    fn ternary_moe_mla_slashes_bytes_per_token_at_7b() {
        let s7b = &REAL_LLM_SCALES[2];
        let fp16 = &MODEL_ARCH_CANDIDATES[0];
        let dense_w4 = &MODEL_ARCH_CANDIDATES[1];
        let frontier = &MODEL_ARCH_CANDIDATES[4];
        let h100 = &HARDWARE_TARGETS[3];

        let r_fp16 = evaluate_memory_wall(s7b, fp16, h100, 1);
        let r_w4 = evaluate_memory_wall(s7b, dense_w4, h100, 1);
        let r_front = evaluate_memory_wall(s7b, frontier, h100, 1);

        assert!(r_front.bytes_moved_per_tok < r_fp16.bytes_moved_per_tok / 10.0);
        assert!(r_front.bytes_moved_per_tok < r_w4.bytes_moved_per_tok / 3.0);
        assert!(r_front.honest_tok_per_sec > r_w4.honest_tok_per_sec * 3.0);
    }
}
