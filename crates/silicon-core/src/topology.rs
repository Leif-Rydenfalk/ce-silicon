use crate::netlist::{Circuit, MosKind, ProcessNode};
use std::collections::BTreeMap;

/// A placed functional silicon block on the 2D physical die (coordinates in micrometers).
#[derive(Clone, Debug)]
pub struct DieBlock {
    pub id: u16,
    pub name: String,
    pub pmos: usize,
    pub nmos: usize,
    pub x_um: f64,
    pub y_um: f64,
    pub w_um: f64,
    pub h_um: f64,
    pub area_um2: f64,
}

impl DieBlock {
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

/// A physical inter-block interconnect bus between two functional silicon modules on the die,
/// with exact Manhattan length, electromagnetic speed-of-light flight time, and Elmore RC delay!
#[derive(Clone, Debug)]
pub struct InterconnectLink {
    pub src_block: u16,
    pub dst_block: u16,
    pub wire_count: usize,
    pub manhattan_um: f64,
    /// Electromagnetic speed-of-light propagation delay (`L / (c / sqrt(epsilon_r))`) in picoseconds!
    pub lightspeed_ps: f64,
    /// Distributed metal Elmore RC wire delay (`0.38 * R * C * L^2`) in picoseconds!
    pub rc_delay_ps: f64,
    /// Total interconnect propagation delay (`lightspeed_ps + rc_delay_ps`) in picoseconds.
    pub total_delay_ps: f64,
}

/// Complete 2D Physical Silicon Die Topology, Floorplan, and Speed-of-Light Interconnect Analysis.
#[derive(Clone, Debug)]
pub struct DieTopology {
    pub node: ProcessNode,
    pub die_w_um: f64,
    pub die_h_um: f64,
    pub total_area_um2: f64,
    pub blocks: Vec<DieBlock>,
    pub links: Vec<InterconnectLink>,
    /// Mapping from every `NetId` to its owning `DieBlock` index (used for live thermal heatmaps!).
    pub net_to_block: Vec<u16>,
    pub longest_wire_um: f64,
    pub max_lightspeed_ps: f64,
    pub max_rc_wire_ps: f64,
    pub total_wire_length_um: f64,
    /// Distance an electromagnetic signal travels in silicon in 1 nanosecond (at 1 GHz clock).
    pub lightspeed_horizon_1ghz_mm: f64,
}

impl DieTopology {
    /// Synthesize a physical 2D silicon die floorplan from the hierarchical transistor netlist,
    /// route inter-module wires, and compute speed-of-light & Elmore RC interconnect physics!
    ///
    /// `routing_scale` lets engineers model chiplet / macro spacing (`1.0` = tight monolithic core,
    /// `>1.0` = larger die / chiplet interconnect distance).
    pub fn build(circuit: &Circuit, node: ProcessNode, hierarchy_depth: usize, routing_scale: f64) -> Self {
        let scale = routing_scale.max(1.0);

        // 1. Group transistors by hierarchical functional block name
        let mut block_counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for t in &circuit.transistors {
            let full = &circuit.scopes[t.scope_id as usize];
            let key = scope_key(full, hierarchy_depth);
            let e = block_counts.entry(key).or_insert((0, 0));
            match t.kind {
                MosKind::Pmos => e.0 += 1,
                MosKind::Nmos => e.1 += 1,
            }
        }

        let mut blocks: Vec<DieBlock> = block_counts
            .into_iter()
            .enumerate()
            .map(|(i, (name, (pmos, nmos)))| {
                let area = ((pmos + nmos).max(1) as f64) * node.um2_per_transistor * scale * scale;
                DieBlock {
                    id: i as u16,
                    name,
                    pmos,
                    nmos,
                    x_um: 0.0,
                    y_um: 0.0,
                    w_um: 0.0,
                    h_um: 0.0,
                    area_um2: area,
                }
            })
            .collect();

        // Sort largest blocks first for clean squarified treemap placement, then re-assign IDs
        blocks.sort_by(|a, b| b.area_um2.total_cmp(&a.area_um2));
        for (i, blk) in blocks.iter_mut().enumerate() {
            blk.id = i as u16;
        }

        let total_area_um2: f64 = blocks.iter().map(|b| b.area_um2).sum::<f64>().max(1.0);
        // Slightly wide 4:3 silicon die aspect ratio
        let die_w_um = (total_area_um2 * 1.32).sqrt();
        let die_h_um = total_area_um2 / die_w_um;

        // 2. Recursive Binary Space Partitioning (Slice-and-Dice balanced area treemap)
        let n_blk = blocks.len();
        if n_blk > 0 {
            let indices: Vec<usize> = (0..n_blk).collect();
            layout_partition(&mut blocks, &indices, 0.0, 0.0, die_w_um, die_h_um);
        }

        // Apply small routing channel inset (4% margin per block) for realistic metal spacing
        for blk in &mut blocks {
            let mx = blk.w_um * 0.03;
            let my = blk.h_um * 0.03;
            blk.x_um += mx;
            blk.y_um += my;
            blk.w_um = (blk.w_um - 2.0 * mx).max(0.5);
            blk.h_um = (blk.h_um - 2.0 * my).max(0.5);
        }

        // Map scope_id -> block_id and net_id -> block_id
        let mut name_to_id: BTreeMap<&str, u16> = BTreeMap::new();
        for blk in &blocks {
            name_to_id.insert(blk.name.as_str(), blk.id);
        }
        let scope_to_block: Vec<u16> = circuit
            .scopes
            .iter()
            .map(|s| {
                let k = scope_key(s, hierarchy_depth);
                *name_to_id.get(k.as_str()).unwrap_or(&0)
            })
            .collect();

        let net_to_block: Vec<u16> = circuit
            .net_scope
            .iter()
            .map(|&sid| scope_to_block[sid as usize])
            .collect();

        // 3. Extract real inter-block wiring topology from actual MOSFET drain/source -> gate connections!
        // Determine driver block of each net (first transistor channel attached to net)
        let mut net_driver_block = vec![u16::MAX; circuit.net_count()];
        for t in &circuit.transistors {
            let b = scope_to_block[t.scope_id as usize];
            if !t.drain.is_supply() && net_driver_block[t.drain.index()] == u16::MAX {
                net_driver_block[t.drain.index()] = b;
            }
            if !t.source.is_supply() && net_driver_block[t.source.index()] == u16::MAX {
                net_driver_block[t.source.index()] = b;
            }
        }

        let mut pair_wires: BTreeMap<(u16, u16), usize> = BTreeMap::new();
        let mut seen_net_pair: BTreeMap<(u32, u16), ()> = BTreeMap::new();
        for t in &circuit.transistors {
            let g = t.gate;
            if g.is_supply() {
                continue;
            }
            let src_b = net_driver_block[g.index()];
            let dst_b = scope_to_block[t.scope_id as usize];
            if src_b != u16::MAX && src_b != dst_b {
                if seen_net_pair.insert((g.0, dst_b), ()).is_none() {
                    *pair_wires.entry((src_b, dst_b)).or_insert(0) += 1;
                }
            }
        }

        // 4. Compute exact Manhattan wirelength, speed-of-light delay, and Elmore RC delay for each link!
        let v_em = node.lightspeed_um_per_ps();
        let mut links = Vec::with_capacity(pair_wires.len());
        let mut longest_wire_um = 0.0f64;
        let mut max_lightspeed_ps = 0.0f64;
        let mut max_rc_wire_ps = 0.0f64;
        let mut total_wire_length_um = 0.0f64;

        for ((src_b, dst_b), wire_count) in pair_wires {
            let a = &blocks[src_b as usize];
            let c = &blocks[dst_b as usize];
            let manhattan_um = (a.cx() - c.cx()).abs() + (a.cy() - c.cy()).abs();
            let lightspeed_ps = manhattan_um / v_em;
            // Distributed RC Elmore delay: 0.38 * R(ohm/um) * C(fF/um) * L^2 -> result in fS -> /1000 = ps!
            // Plus driver resistance (~450 Ohm * C_wire * L in fF -> /1000 = ps)
            let c_total_ff = node.wire_c_ff_per_um * manhattan_um;
            let r_total_ohm = node.wire_r_ohm_per_um * manhattan_um;
            let rc_delay_ps = (0.38 * r_total_ohm * c_total_ff + 450.0 * c_total_ff) * 1e-3;
            let total_delay_ps = lightspeed_ps + rc_delay_ps;

            longest_wire_um = longest_wire_um.max(manhattan_um);
            max_lightspeed_ps = max_lightspeed_ps.max(lightspeed_ps);
            max_rc_wire_ps = max_rc_wire_ps.max(rc_delay_ps);
            total_wire_length_um += manhattan_um * wire_count as f64;

            links.push(InterconnectLink {
                src_block: src_b,
                dst_block: dst_b,
                wire_count,
                manhattan_um,
                lightspeed_ps,
                rc_delay_ps,
                total_delay_ps,
            });
        }

        // Sort links heaviest first for crisp visualization
        links.sort_by(|a, b| b.wire_count.cmp(&a.wire_count));

        // Distance EM wave travels in 1ns (1000 ps): v_em [um/ps] * 1000 [ps] / 1000 [um/mm] = v_em [mm]!
        let lightspeed_horizon_1ghz_mm = v_em;

        Self {
            node,
            die_w_um,
            die_h_um,
            total_area_um2,
            blocks,
            links,
            net_to_block,
            longest_wire_um,
            max_lightspeed_ps,
            max_rc_wire_ps,
            total_wire_length_um,
            lightspeed_horizon_1ghz_mm,
        }
    }

    /// Estimated worst-case interconnect wire penalty along critical path (2.5x longest macro hop).
    pub fn critical_wire_delay_ps(&self) -> f64 {
        (self.max_lightspeed_ps + self.max_rc_wire_ps) * 2.5
    }
}

fn scope_key(full: &str, max_depth: usize) -> String {
    let parts: Vec<&str> = full.split('/').collect();
    if parts.len() <= 1 {
        return parts[0].to_string();
    }
    let start = 1; // strip root chip name for cleaner labels
    let end = (start + max_depth).min(parts.len());
    parts[start..end].join("/")
}

fn layout_partition(
    blocks: &mut [DieBlock],
    indices: &[usize],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) {
    if indices.is_empty() {
        return;
    }
    if indices.len() == 1 {
        let b = &mut blocks[indices[0]];
        b.x_um = x;
        b.y_um = y;
        b.w_um = w;
        b.h_um = h;
        return;
    }

    let total: f64 = indices.iter().map(|&i| blocks[i].area_um2).sum();
    let half = total * 0.5;
    let mut acc = 0.0;
    let mut split = 1;
    for (pos, &idx) in indices.iter().enumerate() {
        acc += blocks[idx].area_um2;
        if acc >= half || pos + 1 == indices.len() - 1 {
            split = (pos + 1).min(indices.len() - 1);
            break;
        }
    }
    let left_area: f64 = indices[..split].iter().map(|&i| blocks[i].area_um2).sum();
    let frac = (left_area / total).clamp(0.12, 0.88);

    if w >= h {
        let lw = w * frac;
        layout_partition(blocks, &indices[..split], x, y, lw, h);
        layout_partition(blocks, &indices[split..], x + lw, y, w - lw, h);
    } else {
        let lh = h * frac;
        layout_partition(blocks, &indices[..split], x, y, w, lh);
        layout_partition(blocks, &indices[split..], x, y + lh, w, h - lh);
    }
}
