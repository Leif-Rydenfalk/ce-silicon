use crate::foundry::{FoundryDrcReport, FoundrySpec};
use crate::netlist::{Circuit, MosKind};

/// Semantic role of a placed silicon block (for color-coding, thermal & topology visualization).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockRole {
    Compute = 0,
    Memory = 1,
    Control = 2,
    Router = 3,
    Neuron = 4,
    Synapse = 5,
    SystolicPE = 6,
}

/// Physical 3D block placement on a specific silicon wafer tier `tier_z` (`0..num_tiers`).
#[derive(Clone, Debug)]
pub struct Block3D {
    pub id: u16,
    pub name: String,
    pub role: BlockRole,
    pub tier_z: usize,
    pub pmos: usize,
    pub nmos: usize,
    pub x_um: f64,
    pub y_um: f64,
    pub w_um: f64,
    pub h_um: f64,
    pub area_um2: f64,
}

impl Block3D {
    #[inline]
    pub fn transistors(&self) -> usize {
        self.pmos + self.nmos
    }
    #[inline]
    pub fn cx(&self) -> f64 {
        self.x_um + self.w_um * 0.5
    }
    #[inline]
    pub fn cy(&self) -> f64 {
        self.y_um + self.h_um * 0.5
    }
}

/// Directed 3D physical interconnect link (horizontal metal + optional vertical TSV/SoIC-X hybrid bond!).
#[derive(Clone, Debug)]
pub struct Link3D {
    pub src_block: u16,
    pub dst_block: u16,
    pub src_tier: usize,
    pub dst_tier: usize,
    pub wire_count: usize,
    pub manhattan_xy_um: f64,
    pub vertical_z_um: f64,
    pub total_len_um: f64,
    /// Speed-of-light EM flight time `L / (c / sqrt(epsilon_r))` (ps).
    pub lightspeed_ps: f64,
    /// Metal RC + TSV/SoIC vertical capacitance delay (ps).
    pub rc_delay_ps: f64,
    pub total_delay_ps: f64,
    /// True if signal crosses between vertical 3D silicon tiers via TSV / hybrid bond.
    pub is_vertical_3d: bool,
    /// True if this link is a long-range cortical axon / global express bus.
    pub is_long_range: bool,
}

/// Physical location and architecture of the cooling hardware on the 3D silicon stack!
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CoolingLocation3D {
    /// Standard top-mounted heatsink / liquid coldplate on Tier Z-1 (bottom tiers conduct heat UP through stack!).
    TopColdplate = 0,
    /// Dual-sided coldplates on both Top (Tier Z-1) and Bottom (Tier 0) of the stack.
    DualSideColdplate = 1,
    /// Real silicon-etched microfluidic water channels between EVERY stacked wafer tier!
    InterTierMicrochannels = 2,
    /// Two-phase dielectric immersion cooling enclosing outer package faces + fins.
    TwoPhaseImmersion = 3,
}

impl CoolingLocation3D {
    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::TopColdplate,
            1 => Self::DualSideColdplate,
            2 => Self::InterTierMicrochannels,
            _ => Self::TwoPhaseImmersion,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::TopColdplate => "Top Coldplate (Tier Z-1)",
            Self::DualSideColdplate => "Dual-Side Coldplate (Top + Bot)",
            Self::InterTierMicrochannels => "Inter-Tier Silicon Microchannels",
            Self::TwoPhaseImmersion => "Two-Phase Dielectric Immersion",
        }
    }

    /// Effective convective heat transfer coefficient `h` (W / (cm^2 * K)) at cooled faces.
    pub fn surface_h_w_per_cm2_k(self) -> f64 {
        match self {
            Self::TopColdplate => 1.45,
            Self::DualSideColdplate => 1.45,
            Self::InterTierMicrochannels => 2.85, // Direct water-to-silicon microfluidic heat removal!
            Self::TwoPhaseImmersion => 2.20,
        }
    }

    pub fn has_microchannels(self) -> bool {
        self == Self::InterTierMicrochannels
    }
}

/// Complete Multi-Layer 3D Silicon Topology with explicit tier placements, 3D speed-of-light routing,
/// and foundry constraint awareness.
#[derive(Clone, Debug)]
pub struct Topology3D {
    pub foundry: FoundrySpec,
    pub num_tiers: usize,
    pub die_w_um: f64,
    pub die_h_um: f64,
    pub tier_thickness_um: f64,
    pub blocks: Vec<Block3D>,
    pub links: Vec<Link3D>,
    pub net_to_block: Vec<u16>,
    pub longest_link_um: f64,
    pub avg_link_um: f64,
    pub max_lightspeed_ps: f64,
    pub max_rc_ps: f64,
    pub vertical_3d_wire_count: usize,
    pub total_wire_um: f64,
}

/// Blueprint hint for placing a scope prefix at an explicit 3D `(tier_z, gx, gy)` grid slot or explicit rect.
#[derive(Clone, Debug)]
pub struct PlacementHint {
    pub scope_match: String,
    pub label: String,
    pub role: BlockRole,
    pub tier_z: usize,
    pub grid_x: usize,
    pub grid_y: usize,
    pub grid_w: usize,
    pub grid_h: usize,
}

impl Topology3D {
    /// Build a 3D multi-tier topology from a real transistor `Circuit` and structured grid `hints`!
    /// Each hint assigns a module scope to a physical 3D slot `(grid_x, grid_y, tier_z)` on a `cols x rows` wafer grid.
    pub fn build_from_grid(
        circuit: &Circuit,
        foundry: FoundrySpec,
        num_tiers: usize,
        cols: usize,
        rows: usize,
        hints: &[PlacementHint],
        routing_scale: f64,
    ) -> Self {
        let scale = routing_scale.max(1.0);
        let node = foundry.process_node;

        // Count PMOS/NMOS per hint block by matching scope prefixes
        let n_blocks = hints.len();
        let mut pmos_cnt = vec![0usize; n_blocks];
        let mut nmos_cnt = vec![0usize; n_blocks];
        let mut scope_to_blk = vec![0u16; circuit.scopes.len()];

        for (sid, spath) in circuit.scopes.iter().enumerate() {
            let mut matched = 0u16;
            let mut best_len = 0usize;
            for (bi, h) in hints.iter().enumerate() {
                if spath.contains(&h.scope_match) && h.scope_match.len() >= best_len {
                    matched = bi as u16;
                    best_len = h.scope_match.len();
                }
            }
            scope_to_blk[sid] = matched;
        }

        for t in &circuit.transistors {
            let bi = scope_to_blk[t.scope_id as usize] as usize;
            match t.kind {
                MosKind::Pmos => pmos_cnt[bi] += 1,
                MosKind::Nmos => nmos_cnt[bi] += 1,
            }
        }

        // Compute realistic physical cell pitch from peak per-slot transistor area!
        let mut max_slot_area = 40.0f64;
        for (bi, h) in hints.iter().enumerate() {
            let t_cnt = (pmos_cnt[bi] + nmos_cnt[bi]).max(16) as f64;
            let area = t_cnt * node.um2_per_transistor * scale * scale;
            let slots = (h.grid_w * h.grid_h).max(1) as f64;
            max_slot_area = max_slot_area.max(area / slots);
        }
        let cell_pitch_um = (max_slot_area * 1.15).sqrt().max(6.0);
        let die_w_um = cell_pitch_um * (cols as f64);
        let die_h_um = cell_pitch_um * (rows as f64);

        let mut blocks = Vec::with_capacity(n_blocks);
        for (bi, h) in hints.iter().enumerate() {
            let margin = cell_pitch_um * 0.05;
            let x_um = h.grid_x as f64 * cell_pitch_um + margin;
            let y_um = h.grid_y as f64 * cell_pitch_um + margin;
            let w_um = (h.grid_w as f64 * cell_pitch_um - 2.0 * margin).max(2.0);
            let h_um = (h.grid_h as f64 * cell_pitch_um - 2.0 * margin).max(2.0);
            blocks.push(Block3D {
                id: bi as u16,
                name: h.label.clone(),
                role: h.role,
                tier_z: h.tier_z.min(num_tiers.saturating_sub(1)),
                pmos: pmos_cnt[bi],
                nmos: nmos_cnt[bi],
                x_um,
                y_um,
                w_um,
                h_um,
                area_um2: w_um * h_um,
            });
        }

        let net_to_block: Vec<u16> = circuit
            .net_scope
            .iter()
            .map(|&sid| scope_to_blk[sid as usize])
            .collect();

        // Extract REAL inter-block 3D interconnects directly from the MOSFET netlist!
        let mut net_driver_blk = vec![u16::MAX; circuit.net_count()];
        for t in &circuit.transistors {
            let b = scope_to_blk[t.scope_id as usize];
            if !t.drain.is_supply() && net_driver_blk[t.drain.index()] == u16::MAX {
                net_driver_blk[t.drain.index()] = b;
            }
            if !t.source.is_supply() && net_driver_blk[t.source.index()] == u16::MAX {
                net_driver_blk[t.source.index()] = b;
            }
        }

        use std::collections::BTreeMap;
        let mut pair_wires: BTreeMap<(u16, u16), usize> = BTreeMap::new();
        let mut seen: BTreeMap<(u32, u16), ()> = BTreeMap::new();
        for t in &circuit.transistors {
            if t.gate.is_supply() {
                continue;
            }
            let src_b = net_driver_blk[t.gate.index()];
            let dst_b = scope_to_blk[t.scope_id as usize];
            if src_b != u16::MAX && src_b != dst_b && seen.insert((t.gate.0, dst_b), ()).is_none() {
                *pair_wires.entry((src_b, dst_b)).or_insert(0) += 1;
            }
        }

        let v_em = node.lightspeed_um_per_ps();
        let tier_z_um = foundry.tier_thickness_um;
        let mut links = Vec::with_capacity(pair_wires.len());
        let mut longest_link_um = 0.0f64;
        let mut sum_link_um = 0.0f64;
        let mut max_lightspeed_ps = 0.0f64;
        let mut max_rc_ps = 0.0f64;
        let mut vertical_3d_wire_count = 0usize;
        let mut total_wire_um = 0.0f64;

        for ((sb, db), wires) in pair_wires {
            let a = &blocks[sb as usize];
            let c = &blocks[db as usize];
            let manhattan_xy_um = (a.cx() - c.cx()).abs() + (a.cy() - c.cy()).abs();
            let dz_tiers = a.tier_z.abs_diff(c.tier_z);
            let is_vertical_3d = dz_tiers > 0;
            // Face-to-face hybrid bond for 1-tier hop is ~2um Cu bond; passing through substrate uses thinned TSV (30um)!
            let vertical_z_um = if dz_tiers == 0 {
                0.0
            } else if dz_tiers == 1 {
                tier_z_um * 0.55
            } else {
                dz_tiers as f64 * tier_z_um
            };
            let total_len_um = manhattan_xy_um + vertical_z_um;
            let lightspeed_ps = total_len_um / v_em;

            // Horizontal metal RC + vertical TSV/SoIC RC (~1.6 ps per tier hop)
            let c_xy_ff = node.wire_c_ff_per_um * manhattan_xy_um;
            let r_xy_ohm = node.wire_r_ohm_per_um * manhattan_xy_um;
            let rc_xy_ps = (0.38 * r_xy_ohm * c_xy_ff + 420.0 * c_xy_ff) * 1e-3;
            let rc_z_ps = (dz_tiers as f64) * 1.6;
            let rc_delay_ps = rc_xy_ps + rc_z_ps;
            let total_delay_ps = lightspeed_ps + rc_delay_ps;

            if is_vertical_3d {
                vertical_3d_wire_count += wires;
            }
            let is_long_range = manhattan_xy_um > cell_pitch_um * 2.1 || dz_tiers >= 2;
            longest_link_um = longest_link_um.max(total_len_um);
            sum_link_um += total_len_um;
            max_lightspeed_ps = max_lightspeed_ps.max(lightspeed_ps);
            max_rc_ps = max_rc_ps.max(rc_delay_ps);
            total_wire_um += total_len_um * wires as f64;

            links.push(Link3D {
                src_block: sb,
                dst_block: db,
                src_tier: a.tier_z,
                dst_tier: c.tier_z,
                wire_count: wires,
                manhattan_xy_um,
                vertical_z_um,
                total_len_um,
                lightspeed_ps,
                rc_delay_ps,
                total_delay_ps,
                is_vertical_3d,
                is_long_range,
            });
        }

        let avg_link_um = if links.is_empty() {
            0.0
        } else {
            sum_link_um / (links.len() as f64)
        };
        links.sort_by(|a, b| b.wire_count.cmp(&a.wire_count));

        Self {
            foundry,
            num_tiers: num_tiers.max(1),
            die_w_um,
            die_h_um,
            tier_thickness_um: tier_z_um,
            blocks,
            links,
            net_to_block,
            longest_link_um,
            avg_link_um,
            max_lightspeed_ps,
            max_rc_ps,
            vertical_3d_wire_count,
            total_wire_um,
        }
    }

    pub fn footprint_um2(&self) -> f64 {
        self.die_w_um * self.die_h_um
    }

    pub fn critical_wire_delay_ps(&self) -> f64 {
        (self.max_lightspeed_ps + self.max_rc_ps) * 1.6
    }

    pub fn foundry_drc(
        &self,
        cooling_loc: CoolingLocation3D,
        peak_temp_c: f64,
    ) -> FoundryDrcReport {
        FoundryDrcReport::evaluate(
            self.foundry,
            self.num_tiers,
            self.footprint_um2(),
            self.vertical_3d_wire_count,
            cooling_loc.has_microchannels(),
            peak_temp_c,
        )
    }
}

/// Real-Time 3D Multi-Tier Silicon Thermal & Cooling Location Solver!
/// Solves `grid_w x grid_h x num_tiers` voxels including inter-tier bonding thermal resistance!
pub struct Thermal3DEngine {
    pub grid_w: usize,
    pub grid_h: usize,
    pub num_tiers: usize,
    /// Flattened 3D temperature field `[tier * (grid_w * grid_h) + gy * grid_w + gx]` in Celsius.
    pub temp_c: Vec<f32>,
    temp_next: Vec<f32>,
    voxel_to_block: Vec<u16>,

    pub cooling_loc: CoolingLocation3D,
    pub ambient_c: f64,
    pub target_freq_mhz: f64,
    pub effective_freq_mhz: f64,
    pub tj_max_c: f64,
    pub throttled: bool,

    pub tier_peak_c: Vec<f32>,
    pub peak_temp_c: f64,
    pub avg_temp_c: f64,
    pub dynamic_power_mw: f64,
    pub leakage_power_mw: f64,
    pub total_power_mw: f64,
}

impl Thermal3DEngine {
    pub fn new(topo: &Topology3D, grid_w: usize, grid_h: usize) -> Self {
        let nz = topo.num_tiers.max(1);
        let total = grid_w * grid_h * nz;
        let ambient = 25.0;
        let mut voxel_to_block = vec![u16::MAX; total];

        for tz in 0..nz {
            for gy in 0..grid_h {
                let py = (gy as f64 + 0.5) / (grid_h as f64) * topo.die_h_um;
                for gx in 0..grid_w {
                    let px = (gx as f64 + 0.5) / (grid_w as f64) * topo.die_w_um;
                    let mut best = u16::MAX;
                    for blk in &topo.blocks {
                        if blk.tier_z == tz
                            && px >= blk.x_um
                            && px <= blk.x_um + blk.w_um
                            && py >= blk.y_um
                            && py <= blk.y_um + blk.h_um
                        {
                            best = blk.id;
                            break;
                        }
                    }
                    voxel_to_block[tz * grid_w * grid_h + gy * grid_w + gx] = best;
                }
            }
        }

        Self {
            grid_w,
            grid_h,
            num_tiers: nz,
            temp_c: vec![ambient as f32; total],
            temp_next: vec![ambient as f32; total],
            voxel_to_block,
            cooling_loc: CoolingLocation3D::TopColdplate,
            ambient_c: ambient,
            target_freq_mhz: 1200.0,
            effective_freq_mhz: 1200.0,
            tj_max_c: 105.0,
            throttled: false,
            tier_peak_c: vec![ambient as f32; nz],
            peak_temp_c: ambient,
            avg_temp_c: ambient,
            dynamic_power_mw: 0.0,
            leakage_power_mw: 0.0,
            total_power_mw: 0.0,
        }
    }

    pub fn step(
        &mut self,
        topo: &Topology3D,
        block_toggles: &[u64],
        cycles: u64,
        dt_s: f64,
    ) {
        let cyc = cycles.max(1) as f64;
        let node = topo.foundry.process_node;

        if self.peak_temp_c > self.tj_max_c {
            let excess = (self.peak_temp_c - self.tj_max_c).min(40.0);
            self.effective_freq_mhz = self.target_freq_mhz * (1.0 - excess * 0.02).clamp(0.20, 1.0);
            self.throttled = true;
        } else if self.peak_temp_c < self.tj_max_c - 3.0 {
            self.effective_freq_mhz = self.target_freq_mhz;
            self.throttled = false;
        }

        let freq_hz = self.effective_freq_mhz * 1e6;
        let v_scale = (1.0 + ((self.effective_freq_mhz - 500.0).max(0.0) / 3500.0) * 0.32).min(1.42);
        let v_sq = v_scale * v_scale;

        let nb = topo.blocks.len();
        let mut blk_dyn_w = vec![0.0f64; nb];
        let mut blk_area_cm2 = vec![1e-6f64; nb];
        let mut total_dyn_w = 0.0;

        for (i, blk) in topo.blocks.iter().enumerate() {
            let t_per_c = if i < block_toggles.len() {
                block_toggles[i] as f64 / cyc
            } else {
                0.0
            };
            let p_dyn = t_per_c * (node.toggle_energy_fj * 1e-15) * v_sq * freq_hz;
            blk_dyn_w[i] = p_dyn;
            total_dyn_w += p_dyn;
            // Realistic lateral spreader footprint factor
            blk_area_cm2[i] = (blk.area_um2 * 1e-8 * 85.0).max(1e-7);
        }

        let gw = self.grid_w;
        let gh = self.grid_h;
        let nz = self.num_tiers;
        let slice_len = gw * gh;

        let h_surf = self.cooling_loc.surface_h_w_per_cm2_k();
        // Vertical thermal conductance between adjacent 3D tiers: `1 / R_bond` (W / (cm^2 * K))
        let k_z = (1.0 / topo.foundry.intertier_rth_k_cm2_per_w.max(0.05)).min(10.0);
        let c_th = 0.30;
        // CFL-safe adaptive substepping prevents explicit-Euler numerical blowup at high k_z + microchannel h_surf
        let clamped_dt = dt_s.clamp(0.001, 0.1);
        let max_rate = (h_surf + 2.0 * k_z) / c_th;
        let substeps = ((clamped_dt * max_rate * 4.0).ceil() as usize).clamp(8, 32);
        let sub_dt = clamped_dt / substeps as f64;
        let diff_xy = (0.16 * (4.0 / substeps as f64)).min(0.12);

        let mut total_leak_w = 0.0;
        for step_i in 0..substeps {
            if step_i == substeps - 1 {
                total_leak_w = 0.0;
            }
            for tz in 0..nz {
                let base = tz * slice_len;
                // Determine physical convective cooling coefficient at THIS exact tier z!
                let h_tier = match self.cooling_loc {
                    CoolingLocation3D::TopColdplate => {
                        if tz == nz - 1 { h_surf } else { 0.04 } // Bottom/mid tiers must conduct UP to top!
                    }
                    CoolingLocation3D::DualSideColdplate => {
                        if tz == nz - 1 || tz == 0 { h_surf } else { 0.05 }
                    }
                    CoolingLocation3D::InterTierMicrochannels => {
                        h_surf // Every single tier has direct silicon-etched microfluidic cooling!
                    }
                    CoolingLocation3D::TwoPhaseImmersion => {
                        if tz == nz - 1 || tz == 0 { h_surf } else { h_surf * 0.45 }
                    }
                };

                for gy in 0..gh {
                    for gx in 0..gw {
                        let idx = base + gy * gw + gx;
                        let t_cur = self.temp_c[idx] as f64;
                        let bid = self.voxel_to_block[idx];

                        let (q_gen, leak_share) = if bid != u16::MAX {
                            let bi = bid as usize;
                            let blk = &topo.blocks[bi];
                            let area = blk_area_cm2[bi];
                            let qd = blk_dyn_w[bi] / area;
                            let leak_f = (((t_cur - 25.0) / 22.0).clamp(-8.0, 6.0)).exp();
                            let p_leak = (blk.transistors() as f64)
                                * (node.leakage_nw_per_t_25c * 1e-9)
                                * v_scale
                                * leak_f;
                            (qd + p_leak / area, p_leak / ((slice_len / nb.max(1)).max(1) as f64))
                        } else {
                            (0.0, 0.0)
                        };
                        if step_i == substeps - 1 {
                            total_leak_w += leak_share;
                        }

                        // Lateral 2D conduction inside tier `tz`
                        let tl = self.temp_c[base + gy * gw + gx.saturating_sub(1)] as f64;
                        let tr = self.temp_c[base + gy * gw + (gx + 1).min(gw - 1)] as f64;
                        let tu = self.temp_c[base + gy.saturating_sub(1) * gw + gx] as f64;
                        let td = self.temp_c[base + (gy + 1).min(gh - 1) * gw + gx] as f64;
                        let lap_xy = (tl + tr + tu + td) - 4.0 * t_cur;

                        // Vertical 3D conduction across hybrid-bond interfaces to tiers `tz-1` and `tz+1`!
                        let mut q_z = 0.0;
                        if tz > 0 {
                            let t_below = self.temp_c[(tz - 1) * slice_len + gy * gw + gx] as f64;
                            q_z += k_z * (t_below - t_cur);
                        }
                        if tz + 1 < nz {
                            let t_above = self.temp_c[(tz + 1) * slice_len + gy * gw + gx] as f64;
                            q_z += k_z * (t_above - t_cur);
                        }

                        let q_cool = h_tier * (t_cur - self.ambient_c);
                        let dt_t = ((q_gen + q_z - q_cool) / c_th) * sub_dt + diff_xy * lap_xy;
                        self.temp_next[idx] = (t_cur + dt_t).clamp(-196.0, 220.0) as f32;
                    }
                }
            }
            std::mem::swap(&mut self.temp_c, &mut self.temp_next);
        }

        let mut overall_peak = f64::NEG_INFINITY;
        let mut sum = 0.0;
        for tz in 0..nz {
            let mut tp = f64::NEG_INFINITY;
            let base = tz * slice_len;
            for i in 0..slice_len {
                let v = self.temp_c[base + i] as f64;
                if v > tp { tp = v; }
                if v > overall_peak { overall_peak = v; }
                sum += v;
            }
            self.tier_peak_c[tz] = tp as f32;
        }
        self.peak_temp_c = overall_peak;
        self.avg_temp_c = sum / (self.temp_c.len() as f64);
        self.dynamic_power_mw = total_dyn_w * 1e3;
        self.leakage_power_mw = total_leak_w * 1e3;
        self.total_power_mw = (total_dyn_w + total_leak_w) * 1e3;
    }

    pub fn tier_slice(&self, tier_z: usize) -> &[f32] {
        let tz = tier_z.min(self.num_tiers.saturating_sub(1));
        let len = self.grid_w * self.grid_h;
        &self.temp_c[tz * len..(tz + 1) * len]
    }
}
