use crate::netlist::ProcessNode;

/// Real-world 2025/2026 semiconductor foundry manufacturing specification.
/// Prevents silicon experiments from inventing impossible / sci-fi fabrication methods!
#[derive(Copy, Clone, Debug)]
pub struct FoundrySpec {
    pub id: u8,
    pub name: &'static str,
    pub process_node: ProcessNode,
    /// Maximum single-shot EUV/DUV reticle exposure area (mm^2). Standard ASML scanner = 26x33 = 858 mm^2.
    pub max_reticle_mm2: f64,
    /// Whether scribe-line reticle stitching (Cerebras WSE style) is supported on 300mm wafer.
    pub supports_wafer_scale_stitching: bool,
    /// Minimum vertical Cu-Cu Hybrid Bond pitch (um) for wafer-on-wafer 3D stacking (TSMC SoIC-X / Foveros Direct = 9 um).
    pub hybrid_bond_pitch_um: f64,
    /// Minimum Through-Silicon Via (TSV) pitch (um) passing through thinned silicon substrate (~35-45 um).
    pub tsv_pitch_um: f64,
    /// Thinned silicon wafer tier thickness (um) in a 3D stack (25-50 um in production today).
    pub tier_thickness_um: f64,
    /// Inter-tier bonding oxide / TIM thermal resistance (K * cm^2 / W).
    pub intertier_rth_k_cm2_per_w: f64,
    /// Maximum manufacturable active logic tiers in 3D stack today.
    pub max_logic_tiers: usize,
    /// Maximum total stacked tiers (including SRAM/HBM memory tiers).
    pub max_total_tiers: usize,
    /// Backside power delivery network (BSPDN / PowerVia) available?
    pub backside_power_delivery: bool,
    /// Defect density D0 (defects per cm^2) for Murphy/Negative-Binomial wafer yield modeling.
    pub defect_density_cm2: f64,
    /// Processed 300mm wafer cost in USD.
    pub wafer_cost_usd: f64,
    /// Manufacturing step flow summary.
    pub process_flow: &'static [&'static str],
}

impl FoundrySpec {
    pub const TSMC_N3E_SOIC3D: FoundrySpec = FoundrySpec {
        id: 0,
        name: "TSMC N3E + SoIC-X 3D Hybrid Bond",
        process_node: ProcessNode::FINFET_7NM, // Conservative 7nm-class FO4/area scaled for N3E margin
        max_reticle_mm2: 858.0,
        supports_wafer_scale_stitching: false,
        hybrid_bond_pitch_um: 9.0,
        tsv_pitch_um: 40.0,
        tier_thickness_um: 30.0,
        intertier_rth_k_cm2_per_w: 0.12,
        max_logic_tiers: 4,
        max_total_tiers: 8,
        backside_power_delivery: false,
        defect_density_cm2: 0.08,
        wafer_cost_usd: 18_500.0,
        process_flow: &[
            "1. EUV 13.5nm Lithography (FEOL FinFET CMOS transistors)",
            "2. BEOL 15-layer Cu/low-k interconnect metallization",
            "3. Backside wafer grinding & CMP thinning to 30 um",
            "4. Bosch DRIE TSV etch (5 um dia, 40 um pitch) + Cu electroplating",
            "5. SoIC-X dielectric plasma activation & 9 um pitch Cu-Cu hybrid bonding",
            "6. Post-bond anneal (300C), dicing, TIM + coldplate/microchannel lid attach",
        ],
    };

    pub const INTEL_18A_FOVEROS3D: FoundrySpec = FoundrySpec {
        id: 1,
        name: "Intel 18A + Foveros Direct 3D (PowerVia)",
        process_node: ProcessNode::FINFET_7NM,
        max_reticle_mm2: 858.0,
        supports_wafer_scale_stitching: false,
        hybrid_bond_pitch_um: 9.0,
        tsv_pitch_um: 36.0,
        tier_thickness_um: 28.0,
        intertier_rth_k_cm2_per_w: 0.11,
        max_logic_tiers: 4,
        max_total_tiers: 8,
        backside_power_delivery: true,
        defect_density_cm2: 0.09,
        wafer_cost_usd: 17_000.0,
        process_flow: &[
            "1. EUV RibbonFET (GAA) FEOL transistor fabrication",
            "2. PowerVia Backside Power Delivery (separates power rails from signal metal)",
            "3. Frontside signal BEOL routing (low-RC upper metal layers)",
            "4. Wafer thinning to 28 um + 36 um pitch TSV array",
            "5. Foveros Direct 9 um Cu-Cu hybrid bonding across 3D tiers",
            "6. Integrated heat spreader + liquid/microchannel manifold bonding",
        ],
    };

    pub const CEREBRAS_WSE_5NM: FoundrySpec = FoundrySpec {
        id: 2,
        name: "TSMC 5nm Wafer-Scale Reticle-Stitched (WSE)",
        process_node: ProcessNode::FINFET_7NM,
        max_reticle_mm2: 46_225.0, // 215mm x 215mm full 300mm wafer square!
        supports_wafer_scale_stitching: true,
        hybrid_bond_pitch_um: 9.0,
        tsv_pitch_um: 45.0,
        tier_thickness_um: 35.0,
        intertier_rth_k_cm2_per_w: 0.14,
        max_logic_tiers: 2,
        max_total_tiers: 4,
        backside_power_delivery: false,
        defect_density_cm2: 0.06,
        wafer_cost_usd: 16_000.0,
        process_flow: &[
            "1. EUV 5nm FEOL logic + dense local SRAM array across 84 reticles",
            "2. Scribe-line lithography stitching bridging reticle boundaries on 300mm wafer",
            "3. Spare redundant core fabric routing around manufacturing defects",
            "4. Vertical PCB + elastomeric connector power delivery (15-20 kW wafer feed)",
            "5. Full-wafer direct-to-silicon coldplate microchannel water cooling assembly",
        ],
    };

    pub const SKY130_OPEN: FoundrySpec = FoundrySpec {
        id: 3,
        name: "SkyWater 130nm Open-Source Monolithic",
        process_node: ProcessNode::SKY130_130NM,
        max_reticle_mm2: 400.0,
        supports_wafer_scale_stitching: false,
        hybrid_bond_pitch_um: 100.0,
        tsv_pitch_um: 100.0,
        tier_thickness_um: 300.0,
        intertier_rth_k_cm2_per_w: 0.50,
        max_logic_tiers: 1,
        max_total_tiers: 1,
        backside_power_delivery: false,
        defect_density_cm2: 0.04,
        wafer_cost_usd: 1_200.0,
        process_flow: &[
            "1. 193nm/248nm DUV Lithography FEOL 130nm Bulk CMOS",
            "2. Local interconnect (LI1) + 5 Aluminum/Copper BEOL metal layers",
            "3. Monolithic 200mm wafer passivation & wirebond/flip-chip bumping",
            "4. QFN / BGA package assembly with passive or air-cooled heatsink",
        ],
    };

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::TSMC_N3E_SOIC3D,
            1 => Self::INTEL_18A_FOVEROS3D,
            2 => Self::CEREBRAS_WSE_5NM,
            _ => Self::SKY130_OPEN,
        }
    }

    /// Maximum vertical hybrid-bond links per mm^2 (optionally reduced by microchannel keep-out).
    pub fn max_vertical_links_per_mm2(&self, has_intertier_microchannels: bool) -> f64 {
        let pitch_mm = self.hybrid_bond_pitch_um * 1e-3;
        let raw = 1.0 / (pitch_mm * pitch_mm);
        if has_intertier_microchannels {
            raw * 0.62 // 38% area reserved for etched silicon fluidic channels & seals
        } else {
            raw * 0.85 // 15% power/ground bump overhead
        }
    }
}

/// Complete real-foundry Design Rule Check (DRC) & manufacturability report.
#[derive(Clone, Debug)]
pub struct FoundryDrcReport {
    pub foundry_name: &'static str,
    pub passed: bool,
    pub violations: Vec<String>,
    pub warnings: Vec<String>,
    pub tier_count: usize,
    pub footprint_mm2: f64,
    pub total_silicon_mm2: f64,
    pub vertical_links: usize,
    pub vertical_density_per_mm2: f64,
    pub max_vertical_density_per_mm2: f64,
    pub tsv_area_overhead_pct: f64,
    pub yield_pct: f64,
    pub good_dies_per_wafer: usize,
    pub est_cost_per_good_die_usd: f64,
}

impl FoundryDrcReport {
    pub fn evaluate(
        foundry: FoundrySpec,
        tier_count: usize,
        footprint_um2: f64,
        vertical_links: usize,
        has_intertier_microchannels: bool,
        peak_temp_c: f64,
    ) -> Self {
        let mut violations = Vec::new();
        let mut warnings = Vec::new();

        let footprint_mm2 = footprint_um2 * 1e-6;
        let total_silicon_mm2 = footprint_mm2 * (tier_count as f64);

        // 1. Stack tier count check
        if tier_count > foundry.max_total_tiers {
            violations.push(format!(
                "Stack has {tier_count} tiers > foundry max {} tiers ({})",
                foundry.max_total_tiers, foundry.name
            ));
        } else if tier_count > foundry.max_logic_tiers {
            warnings.push(format!(
                "Stack uses {tier_count} tiers (> {} pure-logic tiers; upper tiers must be memory-dominant)",
                foundry.max_logic_tiers
            ));
        }

        // 2. Reticle limit check
        if footprint_mm2 > foundry.max_reticle_mm2 {
            violations.push(format!(
                "Footprint {:.2} mm^2 exceeds reticle limit {:.1} mm^2",
                footprint_mm2, foundry.max_reticle_mm2
            ));
        }

        // 3. Vertical 3D interconnect density (SoIC-X hybrid bond pitch constraint)
        let max_dens = foundry.max_vertical_links_per_mm2(has_intertier_microchannels);
        let eff_area_mm2 = footprint_mm2.max(1e-4);
        let vertical_density_per_mm2 = (vertical_links as f64) / eff_area_mm2;
        if tier_count > 1 && vertical_density_per_mm2 > max_dens {
            violations.push(format!(
                "Vertical 3D link density {:.0}/mm^2 exceeds SoIC hybrid-bond limit {:.0}/mm^2 (pitch {} um)",
                vertical_density_per_mm2, max_dens, foundry.hybrid_bond_pitch_um
            ));
        }

        // 4. TSV silicon keep-out area overhead (each TSV + 8um KOZ ~ 170 um^2)
        let tsv_area_um2 = (vertical_links as f64) * 170.0;
        let tsv_area_overhead_pct = if tier_count > 1 {
            (tsv_area_um2 / footprint_um2.max(1.0) * 100.0).min(100.0)
        } else {
            0.0
        };
        if tier_count > 1 && tsv_area_overhead_pct > 25.0 {
            warnings.push(format!(
                "High TSV keep-out overhead ({:.1}% of die area); consider coarser 3D bus serialization",
                tsv_area_overhead_pct
            ));
        }

        // 5. Thermal feasibility check
        if peak_temp_c > 105.0 {
            violations.push(format!(
                "Thermal DRC FAIL: Peak Tj {:.1}C > 105.0C max junction limit (upgrade cooling or reduce clock)",
                peak_temp_c
            ));
        } else if peak_temp_c > 90.0 {
            warnings.push(format!(
                "Thermal margin tight: Peak Tj {:.1}C (target <90C for sustained turbo)",
                peak_temp_c
            ));
        }

        // 6. Negative-Binomial Wafer Yield Model (alpha = 2.0) + 3D Known-Good-Die bonding yield (98.5%/tier)
        let area_cm2 = footprint_mm2 * 0.01;
        let single_tier_yield = (1.0 + foundry.defect_density_cm2 * area_cm2 / 2.0).powf(-2.0);
        let bond_yield = if tier_count > 1 {
            0.985f64.powi((tier_count - 1) as i32)
        } else {
            1.0
        };
        // Using Known-Good-Die (KGD) wafer-to-die bonding: stack yield = single_tier_yield * bond_yield
        let yield_frac = (single_tier_yield * bond_yield).clamp(0.01, 0.998);
        let yield_pct = yield_frac * 100.0;

        // Usable 300mm wafer area ~ 65,000 mm^2 (with edge exclusion)
        let gross_per_wafer = (65_000.0 / footprint_mm2.max(0.25)).floor().max(1.0);
        let good_dies_per_wafer = (gross_per_wafer * single_tier_yield).floor().max(1.0) as usize;
        let cost_per_tier_die = foundry.wafer_cost_usd / (good_dies_per_wafer as f64);
        let bonding_overhead_usd = if tier_count > 1 {
            (tier_count as f64 - 1.0) * 1.80
        } else {
            0.0
        };
        let est_cost_per_good_die_usd =
            (cost_per_tier_die * (tier_count as f64) + bonding_overhead_usd) / bond_yield;

        Self {
            foundry_name: foundry.name,
            passed: violations.is_empty(),
            violations,
            warnings,
            tier_count,
            footprint_mm2,
            total_silicon_mm2,
            vertical_links,
            vertical_density_per_mm2,
            max_vertical_density_per_mm2: max_dens,
            tsv_area_overhead_pct,
            yield_pct,
            good_dies_per_wafer,
            est_cost_per_good_die_usd,
        }
    }
}
