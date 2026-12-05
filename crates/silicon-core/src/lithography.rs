use crate::netlist::Circuit;

/// Real-world photolithography scanner hardware (ASML EUV, High-NA EUV, ArFi DUV, KrF DUV).
#[derive(Copy, Clone, Debug)]
pub struct LithographyScanner {
    pub id: u8,
    pub name: &'static str,
    /// Light wavelength lambda in nanometers (13.5nm EUV, 193nm ArFi, 248nm KrF).
    pub wavelength_nm: f64,
    /// Numerical Aperture (NA).
    pub numerical_aperture: f64,
    /// Process factor k1 (physical Rayleigh theoretical limit = 0.25; production = 0.28..0.38).
    pub k1_factor: f64,
    /// Depth-of-Focus factor k2 (~0.5).
    pub k2_factor: f64,
    /// EUV photon shot-noise stochastic edge-placement error 3-sigma (nm).
    pub stochastic_epe_nm: f64,
    /// Wafer exposure throughput (300mm wafers per hour).
    pub wafers_per_hour: f64,
    /// Approximate scanner capital cost (millions USD).
    pub scanner_cost_musd: f64,
    /// Mask set cost for full reticle stack (millions USD).
    pub mask_set_cost_musd: f64,
}

impl LithographyScanner {
    pub const ASML_EXE_5000_HIGH_NA_EUV: LithographyScanner = LithographyScanner {
        id: 0,
        name: "ASML Twinscan EXE:5000 (0.55 High-NA EUV)",
        wavelength_nm: 13.5,
        numerical_aperture: 0.55,
        k1_factor: 0.32,
        k2_factor: 0.50,
        stochastic_epe_nm: 1.4,
        wafers_per_hour: 185.0,
        scanner_cost_musd: 380.0,
        mask_set_cost_musd: 28.0,
    };

    pub const ASML_NXE_3800E_EUV: LithographyScanner = LithographyScanner {
        id: 1,
        name: "ASML Twinscan NXE:3800E (0.33 NA EUV)",
        wavelength_nm: 13.5,
        numerical_aperture: 0.33,
        k1_factor: 0.30,
        k2_factor: 0.50,
        stochastic_epe_nm: 1.8,
        wafers_per_hour: 220.0,
        scanner_cost_musd: 185.0,
        mask_set_cost_musd: 22.0,
    };

    pub const ASML_NXT_2000I_ARFI_DUV: LithographyScanner = LithographyScanner {
        id: 2,
        name: "ASML Twinscan NXT:2000i (193nm ArFi Immersion DUV)",
        wavelength_nm: 193.0,
        numerical_aperture: 1.35,
        k1_factor: 0.28,
        k2_factor: 0.50,
        stochastic_epe_nm: 0.6,
        wafers_per_hour: 295.0,
        scanner_cost_musd: 75.0,
        mask_set_cost_musd: 6.5,
    };

    pub const DUV_248NM_KRF: LithographyScanner = LithographyScanner {
        id: 3,
        name: "248nm KrF Dry DUV (SkyWater 130nm Class)",
        wavelength_nm: 248.0,
        numerical_aperture: 0.68,
        k1_factor: 0.35,
        k2_factor: 0.50,
        stochastic_epe_nm: 0.3,
        wafers_per_hour: 240.0,
        scanner_cost_musd: 14.0,
        mask_set_cost_musd: 0.18,
    };

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::ASML_EXE_5000_HIGH_NA_EUV,
            1 => Self::ASML_NXE_3800E_EUV,
            2 => Self::ASML_NXT_2000I_ARFI_DUV,
            _ => Self::DUV_248NM_KRF,
        }
    }

    /// Rayleigh single-exposure minimum resolvable half-pitch (Critical Dimension `CD_min` in nm):
    /// `CD_min = k1 * (lambda / NA)`
    #[inline]
    pub fn rayleigh_cd_min_nm(&self) -> f64 {
        self.k1_factor * (self.wavelength_nm / self.numerical_aperture)
    }

    /// Rayleigh Depth of Focus (`DOF = k2 * lambda / NA^2`) in nm.
    #[inline]
    pub fn depth_of_focus_nm(&self) -> f64 {
        self.k2_factor * (self.wavelength_nm / (self.numerical_aperture * self.numerical_aperture))
    }
}

/// Real physical lithography inspection report for a transistor netlist on a specific UV scanner!
#[derive(Clone, Debug)]
pub struct LithographyReport {
    pub scanner_name: &'static str,
    pub wavelength_nm: f64,
    pub rayleigh_cd_min_nm: f64,
    pub depth_of_focus_nm: f64,
    pub design_min_gate_nm: f64,
    pub design_min_pitch_nm: f64,
    /// 1 = single exposure, 2 = SADP double patterning, 4 = SAQP quad patterning, 0 = impossible!
    pub patterning_passes_needed: u8,
    pub epe_margin_pct: f64,
    pub resolvable: bool,
    pub notes: String,
}

impl LithographyReport {
    /// Inspect every MOSFET feature dimension in `circuit` scaled to `target_node_nm`
    /// against a real UV lithography scanner's Rayleigh diffraction & stochastic EPE limits!
    pub fn analyze(circuit: &Circuit, target_node_nm: f64, scanner: LithographyScanner) -> Self {
        let cd_min = scanner.rayleigh_cd_min_nm();
        let dof = scanner.depth_of_focus_nm();

        // Real physical transistor gate length & contacted poly pitch (CPP) at the target node:
        // (e.g. 7nm FinFET has physical gate length ~18nm, M1 half-pitch ~18-20nm;
        //  28nm planar has gate ~28nm, M1 half-pitch ~45nm; 130nm has gate 130nm, M1 half-pitch ~170nm)
        let min_l_ratio = circuit
            .transistors
            .iter()
            .map(|t| t.length_nm as f64 / 50.0)
            .fold(f64::INFINITY, f64::min)
            .clamp(0.5, 4.0);

        let (phys_gate_nm, m1_half_pitch_nm) = if target_node_nm <= 10.0 {
            (16.0 * min_l_ratio, 18.0)
        } else if target_node_nm <= 32.0 {
            (28.0 * min_l_ratio, 45.0)
        } else {
            (target_node_nm * min_l_ratio, target_node_nm * 1.30)
        };

        let ratio = cd_min / m1_half_pitch_nm;
        let (passes, resolvable, notes) = if ratio <= 1.05 {
            (
                1,
                true,
                format!(
                    "Single-exposure cleanly resolved (M1 half-pitch {:.1}nm >= Rayleigh CD {:.1}nm)",
                    m1_half_pitch_nm, cd_min
                ),
            )
        } else if ratio <= 2.1 {
            (
                2,
                true,
                format!(
                    "Requires SADP Double-Patterning (2 masks; CD {:.1}nm > pitch {:.1}nm)",
                    cd_min, m1_half_pitch_nm
                ),
            )
        } else if ratio <= 4.1 {
            (
                4,
                true,
                format!(
                    "Requires SAQP Quad-Patterning (4 masks, high overlay cost; CD {:.1}nm vs {:.1}nm)",
                    cd_min, m1_half_pitch_nm
                ),
            )
        } else {
            (
                0,
                false,
                format!(
                    "UNRESOLVABLE on {} (Rayleigh limit {:.1}nm >> target {:.1}nm; upgrade to EUV!)",
                    scanner.name, cd_min, m1_half_pitch_nm
                ),
            )
        };

        let epe_margin_pct = ((phys_gate_nm - scanner.stochastic_epe_nm * 2.0) / phys_gate_nm * 100.0)
            .clamp(0.0, 99.9);

        Self {
            scanner_name: scanner.name,
            wavelength_nm: scanner.wavelength_nm,
            rayleigh_cd_min_nm: cd_min,
            depth_of_focus_nm: dof,
            design_min_gate_nm: phys_gate_nm,
            design_min_pitch_nm: m1_half_pitch_nm,
            patterning_passes_needed: passes,
            epe_margin_pct,
            resolvable,
            notes,
        }
    }
}
