use crate::netlist::{Circuit, DriveStrength, MosKind, NetId};
use crate::types::{Bus, Signal};

/// 4-state digital logic value on a silicon net.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LogicVal {
    Low = 0,
    High = 1,
    Z = 2,
    X = 3,
}

impl LogicVal {
    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            LogicVal::High
        } else {
            LogicVal::Low
        }
    }

    #[inline]
    pub const fn as_vcd_char(self) -> char {
        match self {
            LogicVal::Low => '0',
            LogicVal::High => '1',
            LogicVal::Z => 'z',
            LogicVal::X => 'x',
        }
    }
}

/// Ground-truth event-driven Bryant strength-based MOSFET switch-level simulator.
pub struct SwitchSim {
    num_nets: usize,
    t_kind: Vec<MosKind>,
    t_gate: Vec<u32>,
    t_src: Vec<u32>,
    t_dst: Vec<u32>,
    t_str: Vec<DriveStrength>,

    gate_off: Vec<u32>,
    gate_list: Vec<u32>,

    chan_off: Vec<u32>,
    chan_other: Vec<u32>,
    chan_tid: Vec<u32>,

    is_input: Vec<bool>,
    pub vals: Vec<LogicVal>,

    dirty_queue: Vec<u32>,
    in_queue: Vec<bool>,
    visited_gen: Vec<u32>,
    gen_counter: u32,
    comp_nets: Vec<u32>,
    def_up: Vec<DriveStrength>,
    def_dn: Vec<DriveStrength>,
    pos_up: Vec<DriveStrength>,
    pos_dn: Vec<DriveStrength>,

    pub total_toggles: u64,
    pub total_evals: u64,
    pub contention_events: u64,
}

impl SwitchSim {
    pub fn new(circuit: &Circuit) -> Self {
        let num_nets = circuit.net_count();
        let num_t = circuit.transistor_count();

        let mut t_kind = Vec::with_capacity(num_t);
        let mut t_gate = Vec::with_capacity(num_t);
        let mut t_src = Vec::with_capacity(num_t);
        let mut t_dst = Vec::with_capacity(num_t);
        let mut t_str = Vec::with_capacity(num_t);

        let mut gate_deg = vec![0u32; num_nets];
        let mut chan_deg = vec![0u32; num_nets];

        for t in &circuit.transistors {
            t_kind.push(t.kind);
            t_gate.push(t.gate.0);
            t_src.push(t.source.0);
            t_dst.push(t.drain.0);
            t_str.push(t.strength);

            gate_deg[t.gate.index()] += 1;
            chan_deg[t.source.index()] += 1;
            chan_deg[t.drain.index()] += 1;
        }

        let mut gate_off = vec![0u32; num_nets + 1];
        for i in 0..num_nets {
            gate_off[i + 1] = gate_off[i] + gate_deg[i];
        }
        let mut gate_list = vec![0u32; gate_off[num_nets] as usize];
        let mut gate_cur = gate_off[..num_nets].to_vec();
        for (tid, t) in circuit.transistors.iter().enumerate() {
            let g = t.gate.index();
            gate_list[gate_cur[g] as usize] = tid as u32;
            gate_cur[g] += 1;
        }

        let mut chan_off = vec![0u32; num_nets + 1];
        for i in 0..num_nets {
            chan_off[i + 1] = chan_off[i] + chan_deg[i];
        }
        let total_chan = chan_off[num_nets] as usize;
        let mut chan_other = vec![0u32; total_chan];
        let mut chan_tid = vec![0u32; total_chan];
        let mut chan_cur = chan_off[..num_nets].to_vec();
        for (tid, t) in circuit.transistors.iter().enumerate() {
            let s = t.source.index();
            let d = t.drain.index();
            let ps = chan_cur[s] as usize;
            chan_other[ps] = d as u32;
            chan_tid[ps] = tid as u32;
            chan_cur[s] += 1;

            let pd = chan_cur[d] as usize;
            chan_other[pd] = s as u32;
            chan_tid[pd] = tid as u32;
            chan_cur[d] += 1;
        }

        let is_input = circuit.input_net_set();
        let mut vals = vec![LogicVal::Z; num_nets];
        vals[NetId::VDD.index()] = LogicVal::High;
        vals[NetId::GND.index()] = LogicVal::Low;
        for (i, &inp) in is_input.iter().enumerate() {
            if inp {
                vals[i] = LogicVal::Low;
            }
        }

        Self {
            num_nets,
            t_kind,
            t_gate,
            t_src,
            t_dst,
            t_str,
            gate_off,
            gate_list,
            chan_off,
            chan_other,
            chan_tid,
            is_input,
            vals,
            dirty_queue: Vec::with_capacity(num_nets),
            in_queue: vec![false; num_nets],
            visited_gen: vec![0; num_nets],
            gen_counter: 1,
            comp_nets: Vec::with_capacity(64),
            def_up: vec![DriveStrength::HighZ; num_nets],
            def_dn: vec![DriveStrength::HighZ; num_nets],
            pos_up: vec![DriveStrength::HighZ; num_nets],
            pos_dn: vec![DriveStrength::HighZ; num_nets],
            total_toggles: 0,
            total_evals: 0,
            contention_events: 0,
        }
    }

    #[inline]
    fn is_fixed_driver(&self, net: usize) -> bool {
        net <= 1 || self.is_input[net]
    }

    #[inline]
    fn enqueue(&mut self, net: u32) {
        let idx = net as usize;
        if !self.is_fixed_driver(idx) && !self.in_queue[idx] {
            self.in_queue[idx] = true;
            self.dirty_queue.push(net);
        }
    }

    pub fn force_signal(&mut self, sig: Signal, val: LogicVal) {
        let idx = sig.0.index();
        self.vals[idx] = val;
        self.enqueue_fanout(idx);
    }

    #[inline]
    pub fn set_input(&mut self, sig: Signal, val: bool) {
        let idx = sig.0.index();
        let v = LogicVal::from_bool(val);
        if self.vals[idx] != v {
            self.vals[idx] = v;
            self.enqueue_fanout(idx);
            let c_start = self.chan_off[idx] as usize;
            let c_end = self.chan_off[idx + 1] as usize;
            for p in c_start..c_end {
                self.enqueue(self.chan_other[p]);
            }
        }
    }

    pub fn set_bus<const W: usize>(&mut self, bus: Bus<W>, value: u64) {
        for i in 0..W {
            self.set_input(bus.0[i], ((value >> i) & 1) != 0);
        }
    }

    #[inline]
    pub fn get(&self, sig: Signal) -> LogicVal {
        self.vals[sig.0.index()]
    }

    #[inline]
    pub fn get_bool(&self, sig: Signal) -> bool {
        self.vals[sig.0.index()] == LogicVal::High
    }

    pub fn get_bus<const W: usize>(&self, bus: Bus<W>) -> Result<u64, String> {
        let mut out = 0u64;
        for i in 0..W {
            match self.vals[bus.0[i].0.index()] {
                LogicVal::Low => {}
                LogicVal::High => out |= 1u64 << i,
                other => {
                    return Err(format!(
                        "Bus bit {i} (net {}) non-binary: {:?}",
                        bus.0[i].0 .0, other
                    ))
                }
            }
        }
        Ok(out)
    }

    #[inline]
    fn enqueue_fanout(&mut self, net_idx: usize) {
        let start = self.gate_off[net_idx] as usize;
        let end = self.gate_off[net_idx + 1] as usize;
        for p in start..end {
            let tid = self.gate_list[p] as usize;
            self.enqueue(self.t_src[tid]);
            self.enqueue(self.t_dst[tid]);
        }
    }

    pub fn enqueue_all(&mut self) {
        for i in 2..self.num_nets {
            if !self.is_input[i] {
                self.enqueue(i as u32);
            }
        }
    }

    #[inline]
    fn mos_conduction(&self, tid: usize) -> u8 {
        let gval = self.vals[self.t_gate[tid] as usize];
        match (self.t_kind[tid], gval) {
            (MosKind::Nmos, LogicVal::High) | (MosKind::Pmos, LogicVal::Low) => 2,
            (MosKind::Nmos, LogicVal::Low) | (MosKind::Pmos, LogicVal::High) => 0,
            _ => 1,
        }
    }

    pub fn settle(&mut self, max_steps: usize) -> usize {
        let mut steps = 0usize;
        let mut head = 0usize;

        while head < self.dirty_queue.len() && steps < max_steps {
            let seed = self.dirty_queue[head];
            head += 1;
            let seed_idx = seed as usize;
            self.in_queue[seed_idx] = false;
            if self.is_fixed_driver(seed_idx) {
                continue;
            }

            self.gen_counter = self.gen_counter.wrapping_add(1);
            if self.gen_counter == 0 {
                self.visited_gen.fill(0);
                self.gen_counter = 1;
            }
            let cur_gen = self.gen_counter;

            self.comp_nets.clear();
            self.visited_gen[seed_idx] = cur_gen;
            self.comp_nets.push(seed);

            let mut bfs = 0;
            while bfs < self.comp_nets.len() {
                let u = self.comp_nets[bfs] as usize;
                bfs += 1;
                let c_start = self.chan_off[u] as usize;
                let c_end = self.chan_off[u + 1] as usize;
                for p in c_start..c_end {
                    let tid = self.chan_tid[p] as usize;
                    if self.mos_conduction(tid) == 0 {
                        continue;
                    }
                    let v = self.chan_other[p] as usize;
                    if !self.is_fixed_driver(v) && self.visited_gen[v] != cur_gen {
                        self.visited_gen[v] = cur_gen;
                        self.comp_nets.push(v as u32);
                        if self.in_queue[v] {
                            self.in_queue[v] = false;
                        }
                    }
                }
            }

            for i in 0..self.comp_nets.len() {
                let u = self.comp_nets[i] as usize;
                let mut du = DriveStrength::HighZ;
                let mut dd = DriveStrength::HighZ;
                let mut pu = DriveStrength::HighZ;
                let mut pd = DriveStrength::HighZ;

                let c_start = self.chan_off[u] as usize;
                let c_end = self.chan_off[u + 1] as usize;
                for p in c_start..c_end {
                    let v = self.chan_other[p] as usize;
                    if !self.is_fixed_driver(v) {
                        continue;
                    }
                    let tid = self.chan_tid[p] as usize;
                    let cond = self.mos_conduction(tid);
                    if cond == 0 {
                        continue;
                    }
                    let s = self.t_str[tid];
                    match self.vals[v] {
                        LogicVal::High => {
                            if cond == 2 && s > du {
                                du = s;
                            }
                            if s > pu {
                                pu = s;
                            }
                        }
                        LogicVal::Low => {
                            if cond == 2 && s > dd {
                                dd = s;
                            }
                            if s > pd {
                                pd = s;
                            }
                        }
                        LogicVal::X => {
                            if s > pu {
                                pu = s;
                            }
                            if s > pd {
                                pd = s;
                            }
                        }
                        LogicVal::Z => {}
                    }
                }

                self.def_up[u] = du;
                self.def_dn[u] = dd;
                self.pos_up[u] = pu;
                self.pos_dn[u] = pd;
            }

            if self.comp_nets.len() > 1 {
                loop {
                    let mut changed = false;
                    for i in 0..self.comp_nets.len() {
                        let u = self.comp_nets[i] as usize;
                        let du_u = self.def_up[u];
                        let dd_u = self.def_dn[u];
                        let pu_u = self.pos_up[u];
                        let pd_u = self.pos_dn[u];

                        let c_start = self.chan_off[u] as usize;
                        let c_end = self.chan_off[u + 1] as usize;
                        for p in c_start..c_end {
                            let v = self.chan_other[p] as usize;
                            if self.visited_gen[v] != cur_gen {
                                continue;
                            }
                            let tid = self.chan_tid[p] as usize;
                            let cond = self.mos_conduction(tid);
                            if cond == 0 {
                                continue;
                            }
                            let ts = self.t_str[tid];
                            if cond == 2 {
                                let ndu = du_u.min(ts);
                                if ndu > self.def_up[v] {
                                    self.def_up[v] = ndu;
                                    changed = true;
                                }
                                let ndd = dd_u.min(ts);
                                if ndd > self.def_dn[v] {
                                    self.def_dn[v] = ndd;
                                    changed = true;
                                }
                            }
                            let npu = pu_u.min(ts);
                            if npu > self.pos_up[v] {
                                self.pos_up[v] = npu;
                                changed = true;
                            }
                            let npd = pd_u.min(ts);
                            if npd > self.pos_dn[v] {
                                self.pos_dn[v] = npd;
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }

            let comp_len = self.comp_nets.len();
            self.total_evals += comp_len as u64;
            steps += 1;

            for i in 0..comp_len {
                let u = self.comp_nets[i] as usize;
                let du = self.def_up[u];
                let dd = self.def_dn[u];
                let pu = self.pos_up[u];
                let pd = self.pos_dn[u];

                let new_val = if du > pd && du > DriveStrength::HighZ {
                    LogicVal::High
                } else if dd > pu && dd > DriveStrength::HighZ {
                    LogicVal::Low
                } else if du == dd && du > DriveStrength::HighZ {
                    self.contention_events += 1;
                    LogicVal::X
                } else if pu > DriveStrength::HighZ || pd > DriveStrength::HighZ {
                    LogicVal::X
                } else {
                    match self.vals[u] {
                        LogicVal::High => LogicVal::High,
                        LogicVal::Low => LogicVal::Low,
                        other => other,
                    }
                };

                if new_val != self.vals[u] {
                    self.vals[u] = new_val;
                    self.total_toggles += 1;
                    self.enqueue_fanout(u);
                }
            }
        }

        if head >= self.dirty_queue.len() {
            self.dirty_queue.clear();
        } else {
            self.dirty_queue.drain(0..head);
        }
        steps
    }

    pub fn reset_telemetry(&mut self) {
        self.total_toggles = 0;
        self.total_evals = 0;
        self.contention_events = 0;
    }
}
