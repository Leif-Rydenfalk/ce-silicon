use crate::types::{Bus, Signal, SiliconModule};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Unique identifier for an electrical net (wire) in the silicon design.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NetId(pub u32);

impl NetId {
    pub const VDD: NetId = NetId(0);
    pub const GND: NetId = NetId(1);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn is_supply(self) -> bool {
        self.0 <= 1
    }
}

/// MOSFET polarity.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MosKind {
    Pmos,
    Nmos,
}

/// Relative transistor drive strength (reflects W/L channel sizing).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum DriveStrength {
    HighZ = 0,
    Charge = 1,
    Weak = 2,
    Medium = 3,
    Strong = 4,
    Supply = 5,
}

/// Physical MOSFET transistor instance in the silicon netlist.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Mosfet {
    pub kind: MosKind,
    pub gate: NetId,
    pub source: NetId,
    pub drain: NetId,
    pub strength: DriveStrength,
    pub width_nm: u16,
    pub length_nm: u16,
    pub scope_id: u32,
}

/// Physical semiconductor process node parameters for area, speed-of-light, RC interconnect,
/// dynamic power, and thermal leakage physics!
#[derive(Copy, Clone, Debug)]
pub struct ProcessNode {
    pub id: u8,
    pub name: &'static str,
    pub feature_nm: f64,
    /// Average silicon die area per transistor in um^2 (including standard-cell routing pitch).
    pub um2_per_transistor: f64,
    /// Intrinsic FO4 CMOS stage delay in picoseconds.
    pub fo4_delay_ps: f64,
    /// Inter-layer dielectric relative permittivity (SiO2 = 3.9, low-k = 2.7).
    /// Determines electromagnetic speed of light in silicon wires: `v_em = c / sqrt(epsilon_r)`.
    pub epsilon_r: f64,
    /// Intermediate metal wire resistance in Ohms per micrometer.
    pub wire_r_ohm_per_um: f64,
    /// Intermediate metal wire capacitance in femtofarads per micrometer.
    pub wire_c_ff_per_um: f64,
    /// Nominal supply voltage (V).
    pub vdd_volts: f64,
    /// Average switching energy per transistor toggle at nominal Vdd (fJ).
    pub toggle_energy_fj: f64,
    /// Subthreshold static leakage power per transistor at 25C (nW).
    pub leakage_nw_per_t_25c: f64,
}

impl ProcessNode {
    pub const SKY130_130NM: ProcessNode = ProcessNode {
        id: 0,
        name: "SkyWater 130nm",
        feature_nm: 130.0,
        um2_per_transistor: 1.85,
        fo4_delay_ps: 65.0,
        epsilon_r: 3.9,
        wire_r_ohm_per_um: 0.14,
        wire_c_ff_per_um: 0.22,
        vdd_volts: 1.8,
        toggle_energy_fj: 12.0,
        leakage_nw_per_t_25c: 1.2,
    };

    pub const CMOS_28NM: ProcessNode = ProcessNode {
        id: 1,
        name: "28nm Bulk CMOS",
        feature_nm: 28.0,
        um2_per_transistor: 0.095,
        fo4_delay_ps: 15.0,
        epsilon_r: 3.1,
        wire_r_ohm_per_um: 0.65,
        wire_c_ff_per_um: 0.19,
        vdd_volts: 0.95,
        toggle_energy_fj: 1.6,
        leakage_nw_per_t_25c: 8.5,
    };

    pub const FINFET_7NM: ProcessNode = ProcessNode {
        id: 2,
        name: "7nm FinFET",
        feature_nm: 7.0,
        um2_per_transistor: 0.014,
        fo4_delay_ps: 5.5,
        epsilon_r: 2.7,
        wire_r_ohm_per_um: 3.2,
        wire_c_ff_per_um: 0.17,
        vdd_volts: 0.75,
        toggle_energy_fj: 0.32,
        leakage_nw_per_t_25c: 16.0,
    };

    pub fn from_id(id: u8) -> Self {
        match id {
            0 => Self::SKY130_130NM,
            1 => Self::CMOS_28NM,
            _ => Self::FINFET_7NM,
        }
    }

    /// Speed of light in the chip's interconnect dielectric (`c / sqrt(epsilon_r)`), in um/ps!
    #[inline]
    pub fn lightspeed_um_per_ps(&self) -> f64 {
        const C_VACUUM_UM_PER_PS: f64 = 299.792_458;
        C_VACUUM_UM_PER_PS / self.epsilon_r.sqrt()
    }
}

/// A named primary port or probe bus on the silicon chip.
#[derive(Clone, Debug)]
pub struct Port {
    pub name: String,
    pub nets: Vec<NetId>,
}

/// Complete transistor-level silicon netlist with hierarchical module tree.
#[derive(Clone, Debug)]
pub struct Circuit {
    pub name: String,
    pub net_names: Vec<String>,
    pub net_scope: Vec<u32>,
    pub transistors: Vec<Mosfet>,
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    pub probes: Vec<Port>,
    pub scopes: Vec<String>,
}

impl Circuit {
    pub fn net_count(&self) -> usize {
        self.net_names.len()
    }

    pub fn transistor_count(&self) -> usize {
        self.transistors.len()
    }

    pub fn pmos_count(&self) -> usize {
        self.transistors
            .iter()
            .filter(|t| t.kind == MosKind::Pmos)
            .count()
    }

    pub fn nmos_count(&self) -> usize {
        self.transistors
            .iter()
            .filter(|t| t.kind == MosKind::Nmos)
            .count()
    }

    pub fn input_net_set(&self) -> Vec<bool> {
        let mut set = vec![false; self.net_count()];
        for p in &self.inputs {
            for &n in &p.nets {
                set[n.index()] = true;
            }
        }
        set
    }

    pub fn output_net_set(&self) -> Vec<bool> {
        let mut set = vec![false; self.net_count()];
        for p in &self.outputs {
            for &n in &p.nets {
                set[n.index()] = true;
            }
        }
        set
    }

    pub fn scope_breakdown(&self, max_depth: usize) -> BTreeMap<String, (usize, usize)> {
        let mut map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for t in &self.transistors {
            let full = &self.scopes[t.scope_id as usize];
            let key = full
                .split('/')
                .take(max_depth)
                .collect::<Vec<_>>()
                .join("/");
            let entry = map.entry(key).or_insert((0, 0));
            match t.kind {
                MosKind::Pmos => entry.0 += 1,
                MosKind::Nmos => entry.1 += 1,
            }
        }
        map
    }

    pub fn estimated_area_um2(&self, node: ProcessNode) -> f64 {
        self.transistor_count() as f64 * node.um2_per_transistor
    }

    pub fn to_spice(&self) -> String {
        let mut out = String::with_capacity(self.transistors.len() * 64 + 512);
        let _ = writeln!(out, "* ce-silicon SPICE netlist: {}", self.name);
        let _ = writeln!(
            out,
            "* Transistors: {} ({} PMOS, {} NMOS) | Nets: {}",
            self.transistor_count(),
            self.pmos_count(),
            self.nmos_count(),
            self.net_count()
        );
        let mut port_list = vec!["VDD".to_string(), "GND".to_string()];
        for p in self.inputs.iter().chain(self.outputs.iter()) {
            for &n in &p.nets {
                port_list.push(sanitize_id(&self.net_names[n.index()]));
            }
        }
        let _ = writeln!(
            out,
            ".SUBCKT {} {}",
            sanitize_id(&self.name),
            port_list.join(" ")
        );
        for (idx, t) in self.transistors.iter().enumerate() {
            let (prefix, model, bulk) = match t.kind {
                MosKind::Pmos => ("MP", "PMOS_STD", "VDD"),
                MosKind::Nmos => ("MN", "NMOS_STD", "GND"),
            };
            let d = sanitize_id(&self.net_names[t.drain.index()]);
            let g = sanitize_id(&self.net_names[t.gate.index()]);
            let s = sanitize_id(&self.net_names[t.source.index()]);
            let _ = writeln!(
                out,
                "{}{} {} {} {} {} {} W={}n L={}n",
                prefix, idx, d, g, s, bulk, model, t.width_nm, t.length_nm
            );
        }
        let _ = writeln!(out, ".ENDS {}", sanitize_id(&self.name));
        out
    }

    pub fn to_verilog(&self) -> String {
        let mut out = String::with_capacity(self.transistors.len() * 56 + 512);
        let _ = writeln!(
            out,
            "// ce-silicon structural switch-level Verilog: {}",
            self.name
        );
        let _ = writeln!(
            out,
            "// Transistors: {} ({} PMOS, {} NMOS) | Nets: {}",
            self.transistor_count(),
            self.pmos_count(),
            self.nmos_count(),
            self.net_count()
        );
        let mut decls = Vec::new();
        for p in &self.inputs {
            for &n in &p.nets {
                decls.push(format!(
                    "input wire {}",
                    sanitize_id(&self.net_names[n.index()])
                ));
            }
        }
        for p in &self.outputs {
            for &n in &p.nets {
                decls.push(format!(
                    "output wire {}",
                    sanitize_id(&self.net_names[n.index()])
                ));
            }
        }
        let _ = writeln!(
            out,
            "module {} (\n    {}\n);",
            sanitize_id(&self.name),
            decls.join(",\n    ")
        );
        let _ = writeln!(out, "    supply1 VDD;");
        let _ = writeln!(out, "    supply0 GND;");
        let in_set = self.input_net_set();
        let out_set = self.output_net_set();
        for (i, name) in self.net_names.iter().enumerate().skip(2) {
            if !in_set[i] && !out_set[i] {
                let _ = writeln!(out, "    wire {};", sanitize_id(name));
            }
        }
        for (idx, t) in self.transistors.iter().enumerate() {
            let prim = match t.kind {
                MosKind::Pmos => "pmos",
                MosKind::Nmos => "nmos",
            };
            let d = sanitize_id(&self.net_names[t.drain.index()]);
            let s = sanitize_id(&self.net_names[t.source.index()]);
            let g = sanitize_id(&self.net_names[t.gate.index()]);
            let _ = writeln!(out, "    {} t{} ({}, {}, {});", prim, idx, d, s, g);
        }
        let _ = writeln!(out, "endmodule");
        out
    }
}

fn sanitize_id(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, ch) in s.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("net");
    }
    out
}

/// Hierarchical, compile-time-safe builder for CMOS silicon designs.
pub struct CircuitBuilder {
    name: String,
    net_names: Vec<String>,
    net_scope: Vec<u32>,
    transistors: Vec<Mosfet>,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    probes: Vec<Port>,
    scopes: Vec<String>,
    scope_stack: Vec<String>,
    current_scope_id: u32,
    auto_net_counter: u32,
}

impl CircuitBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        let root = name.into();
        let scopes = vec![root.clone()];
        Self {
            name: root.clone(),
            net_names: vec!["VDD".to_string(), "GND".to_string()],
            net_scope: vec![0, 0],
            transistors: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            probes: Vec::new(),
            scopes,
            scope_stack: vec![root],
            current_scope_id: 0,
            auto_net_counter: 0,
        }
    }

    pub fn push_scope(&mut self, name: &str) {
        self.scope_stack.push(name.to_string());
        let path = self.scope_stack.join("/");
        if let Some(pos) = self.scopes.iter().position(|s| s == &path) {
            self.current_scope_id = pos as u32;
        } else {
            self.current_scope_id = self.scopes.len() as u32;
            self.scopes.push(path);
        }
    }

    pub fn pop_scope(&mut self) {
        if self.scope_stack.len() > 1 {
            self.scope_stack.pop();
            let path = self.scope_stack.join("/");
            self.current_scope_id = self
                .scopes
                .iter()
                .position(|s| s == &path)
                .unwrap_or(0) as u32;
        }
    }

    pub fn with_scope<R>(&mut self, name: &str, f: impl FnOnce(&mut Self) -> R) -> R {
        self.push_scope(name);
        let r = f(self);
        self.pop_scope();
        r
    }

    /// Instantiate any recursive compile-time-safe `SiliconModule` inside its own hierarchical scope!
    #[inline]
    pub fn instantiate<M: SiliconModule>(&mut self, inputs: M::Inputs) -> M::Outputs {
        self.with_scope(M::NAME, |b| M::build(b, inputs))
    }

    #[inline]
    pub fn instantiate_named<M: SiliconModule>(
        &mut self,
        instance_name: &str,
        inputs: M::Inputs,
    ) -> M::Outputs {
        self.with_scope(instance_name, |b| M::build(b, inputs))
    }

    pub fn signal(&mut self, local_name: &str) -> Signal {
        Signal(self.net(local_name))
    }

    pub fn anon_signal(&mut self) -> Signal {
        Signal(self.anon_net())
    }

    pub fn net(&mut self, local_name: &str) -> NetId {
        let id = NetId(self.net_names.len() as u32);
        let prefix = &self.scopes[self.current_scope_id as usize];
        self.net_names.push(format!("{prefix}/{local_name}"));
        self.net_scope.push(self.current_scope_id);
        id
    }

    pub fn anon_net(&mut self) -> NetId {
        let n = self.auto_net_counter;
        self.auto_net_counter += 1;
        let id = NetId(self.net_names.len() as u32);
        self.net_names.push(format!("n{n}"));
        self.net_scope.push(self.current_scope_id);
        id
    }

    /// Allocate a compile-time-typed internal `Bus<W>`.
    pub fn bus<const W: usize>(&mut self, local_name: &str) -> Bus<W> {
        Bus::from_fn(|i| Signal(self.net(&format!("{local_name}_{i}"))))
    }

    /// Declare a 1-bit primary chip input.
    pub fn input(&mut self, name: &str) -> Signal {
        let id = NetId(self.net_names.len() as u32);
        self.net_names.push(name.to_string());
        self.net_scope.push(0);
        self.inputs.push(Port {
            name: name.to_string(),
            nets: vec![id],
        });
        Signal(id)
    }

    /// Declare a compile-time-typed `Bus<W>` primary chip input.
    pub fn input_bus<const W: usize>(&mut self, name: &str) -> Bus<W> {
        let mut nets = Vec::with_capacity(W);
        let bus = Bus::from_fn(|i| {
            let id = NetId(self.net_names.len() as u32);
            self.net_names.push(format!("{name}_{i}"));
            self.net_scope.push(0);
            nets.push(id);
            Signal(id)
        });
        self.inputs.push(Port {
            name: name.to_string(),
            nets,
        });
        bus
    }

    pub fn output(&mut self, name: &str, sig: Signal) {
        self.outputs.push(Port {
            name: name.to_string(),
            nets: vec![sig.0],
        });
    }

    pub fn output_bus<const W: usize>(&mut self, name: &str, bus: Bus<W>) {
        self.outputs.push(Port {
            name: name.to_string(),
            nets: bus.to_net_vec(),
        });
    }

    pub fn probe_bus<const W: usize>(&mut self, name: &str, bus: Bus<W>) {
        self.probes.push(Port {
            name: name.to_string(),
            nets: bus.to_net_vec(),
        });
    }

    #[inline]
    pub fn pmos(&mut self, gate: Signal, source: Signal, drain: Signal) {
        self.pmos_sized(gate, source, drain, DriveStrength::Strong, 260, 50);
    }

    #[inline]
    pub fn nmos(&mut self, gate: Signal, source: Signal, drain: Signal) {
        self.nmos_sized(gate, source, drain, DriveStrength::Strong, 180, 50);
    }

    #[inline]
    pub fn pmos_sized(
        &mut self,
        gate: Signal,
        source: Signal,
        drain: Signal,
        strength: DriveStrength,
        width_nm: u16,
        length_nm: u16,
    ) {
        self.transistors.push(Mosfet {
            kind: MosKind::Pmos,
            gate: gate.0,
            source: source.0,
            drain: drain.0,
            strength,
            width_nm,
            length_nm,
            scope_id: self.current_scope_id,
        });
    }

    #[inline]
    pub fn nmos_sized(
        &mut self,
        gate: Signal,
        source: Signal,
        drain: Signal,
        strength: DriveStrength,
        width_nm: u16,
        length_nm: u16,
    ) {
        self.transistors.push(Mosfet {
            kind: MosKind::Nmos,
            gate: gate.0,
            source: source.0,
            drain: drain.0,
            strength,
            width_nm,
            length_nm,
            scope_id: self.current_scope_id,
        });
    }

    pub fn build(self) -> Circuit {
        Circuit {
            name: self.name,
            net_names: self.net_names,
            net_scope: self.net_scope,
            transistors: self.transistors,
            inputs: self.inputs,
            outputs: self.outputs,
            probes: self.probes,
            scopes: self.scopes,
        }
    }
}
