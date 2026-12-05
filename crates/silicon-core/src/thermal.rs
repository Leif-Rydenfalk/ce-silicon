use crate::topology::DieTopology;

/// Physical cooling solution attached to the silicon package / IHS.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CoolingSystem {
    /// Aluminum passive fin heatsink (natural convection, high thermal resistance).
    PassiveHeatsink = 0,
    /// Forced-air copper tower + PWM fan.
    ActiveAirFan = 1,
    /// Closed-loop microchannel liquid cooling coldplate.
    LiquidCooler = 2,
    /// Liquid Nitrogen (LN2) open-pot cryogenic cooling (-196C sink!).
    CryogenicLN2 = 3,
}

impl CoolingSystem {
    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::PassiveHeatsink,
            1 => Self::ActiveAirFan,
            2 => Self::LiquidCooler,
            _ => Self::CryogenicLN2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::PassiveHeatsink => "Passive Heatsink",
            Self::ActiveAirFan => "Active Air Fan",
            Self::LiquidCooler => "Liquid Microchannel",
            Self::CryogenicLN2 => "Cryogenic LN2 (-196C)",
        }
    }

    /// Effective convective heat-transfer conductance `h_eff` (W / (cm^2 * K)) from silicon die to sink.
    pub fn conductance_w_per_cm2_k(self) -> f64 {
        match self {
            Self::PassiveHeatsink => 0.16,
            Self::ActiveAirFan => 0.58,
            Self::LiquidCooler => 1.85,
            Self::CryogenicLN2 => 4.20,
        }
    }

    /// Cooling sink temperature offset or override (Celsius).
    pub fn sink_temp_c(self, ambient_c: f64) -> f64 {
        match self {
            Self::CryogenicLN2 => -196.0,
            _ => ambient_c,
        }
    }
}

/// Real-time 2D Finite-Difference Silicon Die Thermal & Cooling Simulator!
///
/// Solves the 2D transient heat equation across the silicon die:
/// `C_th * dT/dt = q_dyn(x,y) + q_leak(T) + k_Si * laplacian(T) - h_cool * (T - T_sink)`
///
/// Driven by REAL per-block transistor toggle telemetry from `FastSiliconSim`!
pub struct ThermalEngine {
    pub grid_w: usize,
    pub grid_h: usize,
    /// Temperature grid in degrees Celsius (`grid_w * grid_h`).
    pub temp_c: Vec<f32>,
    temp_next: Vec<f32>,
    /// Live local power density per cell in W/cm^2 (for inspection).
    pub power_density_w_cm2: Vec<f32>,
    /// Mapping from each thermal grid cell to the DieBlock covering its center (`u16::MAX` if margin).
    cell_to_block: Vec<u16>,
    block_cell_counts: Vec<usize>,

    pub cooling: CoolingSystem,
    pub ambient_c: f64,
    pub target_freq_mhz: f64,
    pub effective_freq_mhz: f64,
    pub tj_max_c: f64,
    pub throttled: bool,

    // Aggregate power & temperature telemetry
    pub dynamic_power_mw: f64,
    pub leakage_power_mw: f64,
    pub total_power_mw: f64,
    pub peak_temp_c: f64,
    pub avg_temp_c: f64,
    pub peak_power_density_w_cm2: f64,
}

impl ThermalEngine {
    pub fn new(topo: &DieTopology, grid_w: usize, grid_h: usize) -> Self {
        let total = grid_w * grid_h;
        let ambient = 25.0;
        let mut cell_to_block = vec![u16::MAX; total];
        let mut block_cell_counts = vec![0usize; topo.blocks.len()];

        for gy in 0..grid_h {
            let py = ((gy as f64) + 0.5) / (grid_h as f64) * topo.die_h_um;
            for gx in 0..grid_w {
                let px = ((gx as f64) + 0.5) / (grid_w as f64) * topo.die_w_um;
                let mut found = u16::MAX;
                for blk in &topo.blocks {
                    if px >= blk.x_um
                        && px <= blk.x_um + blk.w_um
                        && py >= blk.y_um
                        && py <= blk.y_um + blk.h_um
                    {
                        found = blk.id;
                        break;
                    }
                }
                // Fallback to nearest block center if pixel landed in routing channel
                if found == u16::MAX && !topo.blocks.is_empty() {
                    let mut best_d = f64::MAX;
                    for blk in &topo.blocks {
                        let dx = px - blk.cx();
                        let dy = py - blk.cy();
                        let d2 = dx * dx + dy * dy;
                        if d2 < best_d {
                            best_d = d2;
                            found = blk.id;
                        }
                    }
                }
                cell_to_block[gy * grid_w + gx] = found;
                if found != u16::MAX {
                    block_cell_counts[found as usize] += 1;
                }
            }
        }

        Self {
            grid_w,
            grid_h,
            temp_c: vec![ambient as f32; total],
            temp_next: vec![ambient as f32; total],
            power_density_w_cm2: vec![0.0; total],
            cell_to_block,
            block_cell_counts,
            cooling: CoolingSystem::ActiveAirFan,
            ambient_c: ambient,
            target_freq_mhz: 800.0,
            effective_freq_mhz: 800.0,
            tj_max_c: 105.0,
            throttled: false,
            dynamic_power_mw: 0.0,
            leakage_power_mw: 0.0,
            total_power_mw: 0.0,
            peak_temp_c: ambient,
            avg_temp_c: ambient,
            peak_power_density_w_cm2: 0.0,
        }
    }

    pub fn rebind_topology(&mut self, topo: &DieTopology) {
        let mut next = Self::new(topo, self.grid_w, self.grid_h);
        next.cooling = self.cooling;
        next.ambient_c = self.ambient_c;
        next.target_freq_mhz = self.target_freq_mhz;
        next.effective_freq_mhz = self.target_freq_mhz;
        next.tj_max_c = self.tj_max_c;
        *self = next;
    }

    /// Advance 2D thermal diffusion & cooling physics by `dt_s` seconds using the real per-block
    /// transistor toggle counts collected over `cycles_simulated` clock cycles!
    pub fn step(
        &mut self,
        topo: &DieTopology,
        block_toggles: &[u64],
        cycles_simulated: u64,
        dt_s: f64,
    ) {
        let cycles = cycles_simulated.max(1) as f64;
        let node = topo.node;

        // Automatic thermal throttling above Tj_max (real DVFS protection!)
        let prev_peak = self.peak_temp_c;
        if prev_peak > self.tj_max_c {
            let excess = (prev_peak - self.tj_max_c).min(40.0);
            let throttle_factor = (1.0 - excess * 0.02).clamp(0.20, 1.0);
            self.effective_freq_mhz = self.target_freq_mhz * throttle_factor;
            self.throttled = true;
        } else if prev_peak < self.tj_max_c - 3.0 {
            self.effective_freq_mhz = self.target_freq_mhz;
            self.throttled = false;
        }

        let freq_hz = self.effective_freq_mhz * 1e6;
        // Voltage scaling (DVFS): higher clock above 500MHz gently boosts Vdd, increasing P ~ V^2
        let v_scale = (1.0 + ((self.effective_freq_mhz - 400.0).max(0.0) / 3500.0) * 0.35).min(1.45);
        let v_sq = v_scale * v_scale;

        // Compute dynamic switching power (W) and static base leakage (W) per functional block
        let n_blocks = topo.blocks.len();
        let mut blk_dyn_w = vec![0.0f64; n_blocks];
        let mut blk_area_cm2 = vec![1e-6f64; n_blocks];
        let mut total_dyn_w = 0.0;

        for (i, blk) in topo.blocks.iter().enumerate() {
            let toggles_per_cycle = if i < block_toggles.len() {
                block_toggles[i] as f64 / cycles
            } else {
                0.0
            };
            // E_toggle [fJ] = 1e-15 J; P_dyn [W] = toggles/cycle * E_toggle * V_scale^2 * f_clk
            let p_dyn = toggles_per_cycle * (node.toggle_energy_fj * 1e-15) * v_sq * freq_hz;
            blk_dyn_w[i] = p_dyn;
            total_dyn_w += p_dyn;
            // 1 cm^2 = 1e8 um^2; include lateral silicon substrate + copper IHS heat-spreading footprint
            blk_area_cm2[i] = (blk.area_um2 * 1e-8 * 105.0).max(1e-7);
        }

        let h_cool = self.cooling.conductance_w_per_cm2_k();
        let t_sink = self.cooling.sink_temp_c(self.ambient_c);

        // Silicon thermal capacitance per unit area (~0.075 J / (cm^2 * K) for 450um silicon wafer)
        // Use responsive visualization time constant so engineers see real thermal convergence in seconds!
        let c_th_eff = 0.28; // J / (cm^2 * K)
        let substeps = 4;
        let sub_dt = (dt_s.clamp(0.001, 0.1)) / substeps as f64;
        let diff_coeff = 0.19; // Lateral Fourier heat conduction coupling across neighboring die tiles

        let gw = self.grid_w;
        let gh = self.grid_h;
        let mut total_leak_w = 0.0;
        let mut peak_pd = 0.0f64;

        for step_idx in 0..substeps {
            if step_idx == substeps - 1 {
                total_leak_w = 0.0;
                peak_pd = 0.0;
            }
            for gy in 0..gh {
                for gx in 0..gw {
                    let idx = gy * gw + gx;
                    let t_cur = self.temp_c[idx] as f64;
                    let bid = self.cell_to_block[idx];

                    let (q_dyn_cm2, q_leak_cm2, cell_leak_w) = if bid != u16::MAX {
                        let bi = bid as usize;
                        let blk = &topo.blocks[bi];
                        let n_cells = self.block_cell_counts[bi].max(1) as f64;
                        let area = blk_area_cm2[bi];
                        let qd = blk_dyn_w[bi] / area;

                        // Exponential CMOS subthreshold leakage doubling every ~18C (thermal runaway physics!)
                        let leak_temp_factor = (((t_cur - 25.0) / 22.0).clamp(-10.0, 6.0)).exp();
                        let blk_leak_w = (blk.transistors() as f64)
                            * (node.leakage_nw_per_t_25c * 1e-9)
                            * v_scale
                            * leak_temp_factor;
                        let ql = blk_leak_w / area;
                        (qd, ql, blk_leak_w / n_cells)
                    } else {
                        (0.0, 0.0, 0.0)
                    };

                    let q_total = q_dyn_cm2 + q_leak_cm2;
                    if step_idx == substeps - 1 {
                        total_leak_w += cell_leak_w;
                        self.power_density_w_cm2[idx] = q_total as f32;
                        if q_total > peak_pd {
                            peak_pd = q_total;
                        }
                    }

                    // 2D 5-point discrete Laplacian (Fourier lateral heat diffusion in silicon!)
                    let t_l = self.temp_c[gy * gw + gx.saturating_sub(1)] as f64;
                    let t_r = self.temp_c[gy * gw + (gx + 1).min(gw - 1)] as f64;
                    let t_u = self.temp_c[gy.saturating_sub(1) * gw + gx] as f64;
                    let t_d = self.temp_c[(gy + 1).min(gh - 1) * gw + gx] as f64;
                    let laplacian = (t_l + t_r + t_u + t_d) - 4.0 * t_cur;

                    // Convective cooling to heatsink / liquid / LN2
                    let q_cool = h_cool * (t_cur - t_sink);
                    let dt_temp = ((q_total - q_cool) / c_th_eff) * sub_dt + diff_coeff * laplacian;
                    self.temp_next[idx] = (t_cur + dt_temp).clamp(-196.0, 220.0) as f32;
                }
            }
            std::mem::swap(&mut self.temp_c, &mut self.temp_next);
        }

        let mut peak = f64::NEG_INFINITY;
        let mut sum = 0.0;
        for &t in &self.temp_c {
            let tf = t as f64;
            if tf > peak {
                peak = tf;
            }
            sum += tf;
        }
        self.peak_temp_c = peak;
        self.avg_temp_c = sum / (self.temp_c.len() as f64);
        self.dynamic_power_mw = total_dyn_w * 1e3;
        self.leakage_power_mw = total_leak_w * 1e3;
        self.total_power_mw = (total_dyn_w + total_leak_w) * 1e3;
        self.peak_power_density_w_cm2 = peak_pd;
    }
}
