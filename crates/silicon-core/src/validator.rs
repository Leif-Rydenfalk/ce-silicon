use crate::netlist::{Circuit, MosKind, ProcessNode};

/// Electrical Rule Check (ERC) & Static Timing Analysis (STA) report.
#[derive(Clone, Debug)]
pub struct SiliconReport {
    pub name: String,
    pub total_transistors: usize,
    pub pmos_count: usize,
    pub nmos_count: usize,
    pub total_nets: usize,
    pub ccc_count: usize,
    pub stateful_scc_count: usize,
    pub max_fanout: usize,
    pub max_fanout_net: String,
    pub shorted_transistors: usize,
    pub floating_gates: Vec<String>,
    pub undriven_outputs: Vec<String>,
    pub critical_depth_stages: usize,
}

impl SiliconReport {
    pub fn erc_passed(&self) -> bool {
        self.shorted_transistors == 0
            && self.floating_gates.is_empty()
            && self.undriven_outputs.is_empty()
    }

    pub fn gate_delay_ps(&self, node: ProcessNode) -> f64 {
        self.critical_depth_stages as f64 * node.fo4_delay_ps * 0.85
    }

    pub fn estimated_fmax_mhz(&self, node: ProcessNode, extra_wire_ps: f64) -> f64 {
        let total_ps = (self.gate_delay_ps(node) + extra_wire_ps).max(1.0);
        1_000_000.0 / (total_ps * 1.15)
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

pub fn analyze_silicon(circuit: &Circuit) -> SiliconReport {
    let n_nets = circuit.net_count();
    let in_set = circuit.input_net_set();

    let mut gate_fanout = vec![0usize; n_nets];
    let mut has_channel = vec![false; n_nets];
    let mut has_gate = vec![false; n_nets];
    let mut shorted_transistors = 0usize;
    let mut pmos_count = 0usize;
    let mut nmos_count = 0usize;
    let mut uf = UnionFind::new(n_nets);

    for t in &circuit.transistors {
        match t.kind {
            MosKind::Pmos => pmos_count += 1,
            MosKind::Nmos => nmos_count += 1,
        }
        if t.source == t.drain {
            shorted_transistors += 1;
        }
        gate_fanout[t.gate.index()] += 1;
        has_gate[t.gate.index()] = true;
        has_channel[t.source.index()] = true;
        has_channel[t.drain.index()] = true;

        let s = t.source.index();
        let d = t.drain.index();
        if s > 1 && d > 1 && !in_set[s] && !in_set[d] {
            uf.union(s, d);
        }
    }

    let mut floating_gates = Vec::new();
    for i in 2..n_nets {
        if has_gate[i] && !in_set[i] && !has_channel[i] {
            floating_gates.push(circuit.net_names[i].clone());
        }
    }

    let mut undriven_outputs = Vec::new();
    for p in &circuit.outputs {
        for &n in &p.nets {
            let idx = n.index();
            if idx > 1 && !in_set[idx] && !has_channel[idx] {
                undriven_outputs.push(circuit.net_names[idx].clone());
            }
        }
    }

    let mut max_fanout = 0usize;
    let mut max_fanout_net = String::from("<none>");
    for i in 2..n_nets {
        if gate_fanout[i] > max_fanout {
            max_fanout = gate_fanout[i];
            max_fanout_net = circuit.net_names[i].clone();
        }
    }

    let mut root_to_ccc = vec![u32::MAX; n_nets];
    let mut ccc_count = 0usize;
    let mut net_to_ccc = vec![u32::MAX; n_nets];
    for i in 2..n_nets {
        if !in_set[i] && has_channel[i] {
            let r = uf.find(i);
            if root_to_ccc[r] == u32::MAX {
                root_to_ccc[r] = ccc_count as u32;
                ccc_count += 1;
            }
            net_to_ccc[i] = root_to_ccc[r];
        }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); ccc_count];
    for t in &circuit.transistors {
        let src_ccc = net_to_ccc[t.gate.index()];
        if src_ccc == u32::MAX {
            continue;
        }
        let dst_ccc = if net_to_ccc[t.source.index()] != u32::MAX {
            net_to_ccc[t.source.index()]
        } else {
            net_to_ccc[t.drain.index()]
        };
        if dst_ccc != u32::MAX {
            adj[src_ccc as usize].push(dst_ccc as usize);
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    // Detect 2-cycle latch nodes (real sequential boundaries!) so combinational STA accurately
    // measures register-to-register critical path depth!
    let mut is_latch = vec![false; ccc_count];
    for u in 0..ccc_count {
        for &v in &adj[u] {
            if adj[v].binary_search(&u).is_ok() || u == v {
                is_latch[u] = true;
                is_latch[v] = true;
            }
        }
    }
    let stateful_scc_count = is_latch.iter().filter(|&&x| x).count() / 2;

    // Topological longest combinational path outside latch nodes
    let mut indeg = vec![0usize; ccc_count];
    for u in 0..ccc_count {
        if is_latch[u] {
            continue;
        }
        for &v in &adj[u] {
            if !is_latch[v] {
                indeg[v] += 1;
            }
        }
    }
    let mut q = Vec::with_capacity(ccc_count);
    let mut depth = vec![1usize; ccc_count];
    for u in 0..ccc_count {
        if !is_latch[u] && indeg[u] == 0 {
            q.push(u);
        }
    }
    let mut best_depth = 0usize;
    let mut head = 0;
    while head < q.len() {
        let u = q[head];
        head += 1;
        if depth[u] > best_depth {
            best_depth = depth[u];
        }
        for &v in &adj[u] {
            if !is_latch[v] {
                if depth[u] + 1 > depth[v] {
                    depth[v] = depth[u] + 1;
                }
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push(v);
                }
            }
        }
    }

    SiliconReport {
        name: circuit.name.clone(),
        total_transistors: circuit.transistor_count(),
        pmos_count,
        nmos_count,
        total_nets: n_nets,
        ccc_count,
        stateful_scc_count,
        max_fanout,
        max_fanout_net,
        shorted_transistors,
        floating_gates,
        undriven_outputs,
        critical_depth_stages: best_depth,
    }
}

/// Iterative Tarjan's Strongly Connected Components (reverse topological order).
pub fn tarjan_scc(n: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    let mut sccs = Vec::new();

    for start in 0..n {
        if indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_edge)) = call_stack.last_mut() {
            let v = *v;
            if *next_edge < adj[v].len() {
                let w = adj[v][*next_edge];
                *next_edge += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v]);
                }
                if lowlink[v] == indices[v] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}
