/// Published real-world industry silicon reference specs for honest apples-to-apples benchmarking
/// (normalized per mm^2 of silicon area, per Watt, and per transistor!).
#[derive(Copy, Clone, Debug)]
pub struct ReferenceHardware {
    pub name: &'static str,
    pub fab_node: &'static str,
    pub transistors_billions: f64,
    pub die_area_mm2: f64,
    pub clock_ghz: f64,
    pub tdp_watts: f64,
    /// Peak effective 8-bit/integer/AI compute throughput in GOPS (1 TOPS = 1000 GOPS).
    pub peak_gops: f64,
    /// Real production defect-harvesting ratio (e.g. NVIDIA H100 harvests 132/144 SMs = 91.7%).
    pub active_tile_harvest_pct: f64,
    pub role: &'static str,
}

impl ReferenceHardware {
    pub const INDUSTRY_REFS: &'static [ReferenceHardware] = &[
        ReferenceHardware {
            name: "Apple M1 (SoC)",
            fab_node: "TSMC N5 (5nm)",
            transistors_billions: 16.0,
            die_area_mm2: 119.0,
            clock_ghz: 3.20,
            tdp_watts: 20.0,
            peak_gops: 11_000.0, // 11 TOPS Neural Engine + ~2.6 TFLOPS GPU
            active_tile_harvest_pct: 94.0,
            role: "ARM SoC + NPU",
        },
        ReferenceHardware {
            name: "Intel Core i9-14900K",
            fab_node: "Intel 7 (10nm ESF)",
            transistors_billions: 25.0,
            die_area_mm2: 257.0,
            clock_ghz: 5.80,
            tdp_watts: 253.0,
            peak_gops: 3_200.0, // ~3.2 TOPS AVX2/VNNI scalar+vector CPU
            active_tile_harvest_pct: 100.0,
            role: "x86 Desktop CPU (24C)",
        },
        ReferenceHardware {
            name: "AMD Ryzen 9 7950X (2xCCD)",
            fab_node: "TSMC N5 (5nm)",
            transistors_billions: 13.1,
            die_area_mm2: 142.0, // 2 x 71 mm^2 compute chiplets
            clock_ghz: 5.70,
            tdp_watts: 170.0,
            peak_gops: 4_100.0, // AVX-512 VNNI across 16 Zen4 cores
            active_tile_harvest_pct: 100.0,
            role: "x86 Chiplet CPU (16C)",
        },
        ReferenceHardware {
            name: "NVIDIA H100 SXM5",
            fab_node: "TSMC 4N (4nm)",
            transistors_billions: 80.0,
            die_area_mm2: 814.0,
            clock_ghz: 1.98,
            tdp_watts: 700.0,
            peak_gops: 1_979_000.0, // 1,979 INT8 dense TOPS (Tensor Cores)
            active_tile_harvest_pct: 91.7, // 132 of 144 SMs harvested!
            role: "AI GPU (132/144 SMs)",
        },
        ReferenceHardware {
            name: "Cerebras WSE-3 (Wafer)",
            fab_node: "TSMC N5 Wafer-Scale",
            transistors_billions: 4_000.0,
            die_area_mm2: 46_225.0,
            clock_ghz: 1.10,
            tdp_watts: 23_000.0,
            peak_gops: 125_000_000.0, // 125 PFLOPS AI sparse/FP16 across 900k cores!
            active_tile_harvest_pct: 98.5, // ~1.5% spare cores routed around fab defects
            role: "Wafer-Scale AI Engine",
        },
    ];

    /// Transistor density in Million transistors per mm^2.
    pub fn mt_per_mm2(&self) -> f64 {
        (self.transistors_billions * 1_000.0) / self.die_area_mm2
    }

    /// Compute density in GOPS per mm^2 of silicon.
    pub fn gops_per_mm2(&self) -> f64 {
        self.peak_gops / self.die_area_mm2
    }

    /// Energy efficiency in GOPS per Watt.
    pub fn gops_per_watt(&self) -> f64 {
        self.peak_gops / self.tdp_watts
    }
}

/// Measured benchmark metrics of one of our custom `ce-silicon` transistor chips.
#[derive(Clone, Debug)]
pub struct CustomChipBenchmark {
    pub name: String,
    pub node: String,
    pub transistors: usize,
    pub die_area_mm2: f64,
    pub fmax_ghz: f64,
    pub power_watts: f64,
    pub peak_gops: f64,
}

impl CustomChipBenchmark {
    pub fn mt_per_mm2(&self) -> f64 {
        (self.transistors as f64 / 1e6) / self.die_area_mm2.max(1e-9)
    }

    pub fn gops_per_mm2(&self) -> f64 {
        self.peak_gops / self.die_area_mm2.max(1e-9)
    }

    pub fn gops_per_watt(&self) -> f64 {
        self.peak_gops / self.power_watts.max(1e-9)
    }

    /// How many copies of this custom core would fit inside a single 257 mm^2 Intel i9-14900K die!
    pub fn cores_per_intel_die(&self) -> f64 {
        257.0 / self.die_area_mm2.max(1e-9)
    }

    /// How many copies would fit inside an 814 mm^2 NVIDIA H100 reticle!
    pub fn cores_per_h100_die(&self) -> f64 {
        814.0 / self.die_area_mm2.max(1e-9)
    }

    pub fn format_comparison_table(chips: &[CustomChipBenchmark]) -> String {
        use std::fmt::Write as _;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "  {:<28} | {:>10} | {:>10} | {:>8} | {:>11} | {:>11} | {:>10}",
            "Chip / Architecture", "Transistors", "Area mm^2", "Clock", "M-T/mm^2", "GOPS/mm^2", "GOPS/W"
        );
        let _ = writeln!(
            s,
            "  {:-<28}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<11}-+-{:-<11}-+-{:-<10}",
            "", "", "", "", "", "", ""
        );
        for c in chips {
            let t_str = if c.transistors >= 1_000_000 {
                format!("{:.2}M", c.transistors as f64 / 1e6)
            } else {
                format!("{:.1}K", c.transistors as f64 / 1e3)
            };
            let _ = writeln!(
                s,
                "  {:<28} | {:>10} | {:>10.5} | {:>5.2}GHz | {:>11.2} | {:>11.1} | {:>10.1}",
                c.name,
                t_str,
                c.die_area_mm2,
                c.fmax_ghz,
                c.mt_per_mm2(),
                c.gops_per_mm2(),
                c.gops_per_watt()
            );
        }
        let _ = writeln!(
            s,
            "  {:-<28}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<11}-+-{:-<11}-+-{:-<10}",
            "", "", "", "", "", "", ""
        );
        for r in ReferenceHardware::INDUSTRY_REFS {
            let t_str = if r.transistors_billions >= 1000.0 {
                format!("{:.1}T", r.transistors_billions / 1000.0)
            } else {
                format!("{:.1}B", r.transistors_billions)
            };
            let _ = writeln!(
                s,
                "  {:<28} | {:>10} | {:>10.1} | {:>5.2}GHz | {:>11.2} | {:>11.1} | {:>10.1}",
                r.name,
                t_str,
                r.die_area_mm2,
                r.clock_ghz,
                r.mt_per_mm2(),
                r.gops_per_mm2(),
                r.gops_per_watt()
            );
        }
        s
    }
}
