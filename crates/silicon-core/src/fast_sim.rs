use crate::netlist::{Circuit, MosKind, NetId};
use crate::types::{Bus, Signal};
use crate::validator::tarjan_scc;

/// Native compiled silicon op extracted directly from raw NMOS/PMOS transistor CCCs.
#[derive(Copy, Clone, Debug)]
pub enum FastOp {
    Const { dst: u32, val: bool },
    Copy { dst: u32, a: u32 },
    Not { dst: u32, a: u32 },
    And2 { dst: u32, a: u32, b: u32 },
    Nand2 { dst: u32, a: u32, b: u32 },
    Or2 { dst: u32, a: u32, b: u32 },
    Nor2 { dst: u32, a: u32, b: u32 },
    Xor2 { dst: u32, a: u32, b: u32 },
    Xnor2 { dst: u32, a: u32, b: u32 },
    And3 { dst: u32, a: u32, b: u32, c: u32 },
    Nand3 { dst: u32, a: u32, b: u32, c: u32 },
    Or3 { dst: u32, a: u32, b: u32, c: u32 },
    Nor3 { dst: u32, a: u32, b: u32, c: u32 },
    Maj3 { dst: u32, a: u32, b: u32, c: u32 },
    InvMaj3 { dst: u32, a: u32, b: u32, c: u32 },
    Nand4 { dst: u32, a: u32, b: u32, c: u32, d: u32 },
    Nor4 { dst: u32, a: u32, b: u32, c: u32, d: u32 },
    Aoi21 { dst: u32, a: u32, b: u32, c: u32 },
    Oai21 { dst: u32, a: u32, b: u32, c: u32 },
    Aoi22 { dst: u32, a: u32, b: u32, c: u32, d: u32 },
    MirrorSumN { dst: u32, a: u32, b: u32, c: u32, d: u32 },
    Lut2 { dst: u32, a: u32, b: u32, tt: u8 },
    Lut3 { dst: u32, a: u32, b: u32, c: u32, tt: u8 },
    Lut4 { dst: u32, a: u32, b: u32, c: u32, d: u32, tt: u16 },
    Lut6 { dst: u32, ins: [u32; 6], n_ins: u8, tt: u64 },
}

impl FastOp {
    #[inline(always)]
    pub fn dst(&self) -> u32 {
        match *self {
            FastOp::Const { dst, .. }
            | FastOp::Copy { dst, .. }
            | FastOp::Not { dst, .. }
            | FastOp::And2 { dst, .. }
            | FastOp::Nand2 { dst, .. }
            | FastOp::Or2 { dst, .. }
            | FastOp::Nor2 { dst, .. }
            | FastOp::Xor2 { dst, .. }
            | FastOp::Xnor2 { dst, .. }
            | FastOp::And3 { dst, .. }
            | FastOp::Nand3 { dst, .. }
            | FastOp::Or3 { dst, .. }
            | FastOp::Nor3 { dst, .. }
            | FastOp::Maj3 { dst, .. }
            | FastOp::InvMaj3 { dst, .. }
            | FastOp::Nand4 { dst, .. }
            | FastOp::Nor4 { dst, .. }
            | FastOp::Aoi21 { dst, .. }
            | FastOp::Oai21 { dst, .. }
            | FastOp::Aoi22 { dst, .. }
            | FastOp::MirrorSumN { dst, .. }
            | FastOp::Lut2 { dst, .. }
            | FastOp::Lut3 { dst, .. }
            | FastOp::Lut4 { dst, .. }
            | FastOp::Lut6 { dst, .. } => dst,
        }
    }

    pub fn input_nets(&self) -> Vec<u32> {
        match *self {
            FastOp::Const { .. } => Vec::new(),
            FastOp::Copy { a, .. } | FastOp::Not { a, .. } => vec![a],
            FastOp::And2 { a, b, .. }
            | FastOp::Nand2 { a, b, .. }
            | FastOp::Or2 { a, b, .. }
            | FastOp::Nor2 { a, b, .. }
            | FastOp::Xor2 { a, b, .. }
            | FastOp::Xnor2 { a, b, .. }
            | FastOp::Lut2 { a, b, .. } => vec![a, b],
            FastOp::And3 { a, b, c, .. }
            | FastOp::Nand3 { a, b, c, .. }
            | FastOp::Or3 { a, b, c, .. }
            | FastOp::Nor3 { a, b, c, .. }
            | FastOp::Maj3 { a, b, c, .. }
            | FastOp::InvMaj3 { a, b, c, .. }
            | FastOp::Aoi21 { a, b, c, .. }
            | FastOp::Oai21 { a, b, c, .. }
            | FastOp::Lut3 { a, b, c, .. } => vec![a, b, c],
            FastOp::Nand4 { a, b, c, d, .. }
            | FastOp::Nor4 { a, b, c, d, .. }
            | FastOp::Aoi22 { a, b, c, d, .. }
            | FastOp::MirrorSumN { a, b, c, d, .. }
            | FastOp::Lut4 { a, b, c, d, .. } => vec![a, b, c, d],
            FastOp::Lut6 { ins, n_ins, .. } => ins[..(n_ins as usize).min(6)].to_vec(),
        }
    }

    #[inline(always)]
    fn eval_scalar(&self, v: &[u8]) -> u8 {
        match *self {
            FastOp::Const { val, .. } => val as u8,
            FastOp::Copy { a, .. } => v[a as usize],
            FastOp::Not { a, .. } => v[a as usize] ^ 1,
            FastOp::And2 { a, b, .. } => v[a as usize] & v[b as usize],
            FastOp::Nand2 { a, b, .. } => (v[a as usize] & v[b as usize]) ^ 1,
            FastOp::Or2 { a, b, .. } => v[a as usize] | v[b as usize],
            FastOp::Nor2 { a, b, .. } => (v[a as usize] | v[b as usize]) ^ 1,
            FastOp::Xor2 { a, b, .. } => v[a as usize] ^ v[b as usize],
            FastOp::Xnor2 { a, b, .. } => (v[a as usize] ^ v[b as usize]) ^ 1,
            FastOp::And3 { a, b, c, .. } => v[a as usize] & v[b as usize] & v[c as usize],
            FastOp::Nand3 { a, b, c, .. } => (v[a as usize] & v[b as usize] & v[c as usize]) ^ 1,
            FastOp::Or3 { a, b, c, .. } => v[a as usize] | v[b as usize] | v[c as usize],
            FastOp::Nor3 { a, b, c, .. } => (v[a as usize] | v[b as usize] | v[c as usize]) ^ 1,
            FastOp::Maj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                (va & vb) | (vc & (va | vb))
            }
            FastOp::InvMaj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                ((va & vb) | (vc & (va | vb))) ^ 1
            }
            FastOp::Nand4 { a, b, c, d, .. } => {
                (v[a as usize] & v[b as usize] & v[c as usize] & v[d as usize]) ^ 1
            }
            FastOp::Nor4 { a, b, c, d, .. } => {
                (v[a as usize] | v[b as usize] | v[c as usize] | v[d as usize]) ^ 1
            }
            FastOp::Aoi21 { a, b, c, .. } => ((v[a as usize] & v[b as usize]) | v[c as usize]) ^ 1,
            FastOp::Oai21 { a, b, c, .. } => ((v[a as usize] | v[b as usize]) & v[c as usize]) ^ 1,
            FastOp::Aoi22 { a, b, c, d, .. } => {
                ((v[a as usize] & v[b as usize]) | (v[c as usize] & v[d as usize])) ^ 1
            }
            FastOp::MirrorSumN { a, b, c, d, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let vd = v[d as usize];
                ((va & vb & vc) | (vd & (va | vb | vc))) ^ 1
            }
            FastOp::Lut2 { a, b, tt, .. } => {
                let idx = v[a as usize] | (v[b as usize] << 1);
                (tt >> idx) & 1
            }
            FastOp::Lut3 { a, b, c, tt, .. } => {
                let idx = v[a as usize] | (v[b as usize] << 1) | (v[c as usize] << 2);
                (tt >> idx) & 1
            }
            FastOp::Lut4 { a, b, c, d, tt, .. } => {
                let idx = v[a as usize]
                    | (v[b as usize] << 1)
                    | (v[c as usize] << 2)
                    | (v[d as usize] << 3);
                ((tt >> idx) & 1) as u8
            }
            FastOp::Lut6 { ins, n_ins, tt, .. } => {
                let mut idx = 0u32;
                for i in 0..(n_ins as usize) {
                    idx |= (v[ins[i] as usize] as u32) << i;
                }
                ((tt >> idx) & 1) as u8
            }
        }
    }

    #[inline(always)]
    fn eval_simd64(&self, v: &[u64]) -> u64 {
        match *self {
            FastOp::Const { val, .. } => {
                if val {
                    u64::MAX
                } else {
                    0
                }
            }
            FastOp::Copy { a, .. } => v[a as usize],
            FastOp::Not { a, .. } => !v[a as usize],
            FastOp::And2 { a, b, .. } => v[a as usize] & v[b as usize],
            FastOp::Nand2 { a, b, .. } => !(v[a as usize] & v[b as usize]),
            FastOp::Or2 { a, b, .. } => v[a as usize] | v[b as usize],
            FastOp::Nor2 { a, b, .. } => !(v[a as usize] | v[b as usize]),
            FastOp::Xor2 { a, b, .. } => v[a as usize] ^ v[b as usize],
            FastOp::Xnor2 { a, b, .. } => !(v[a as usize] ^ v[b as usize]),
            FastOp::And3 { a, b, c, .. } => v[a as usize] & v[b as usize] & v[c as usize],
            FastOp::Nand3 { a, b, c, .. } => !(v[a as usize] & v[b as usize] & v[c as usize]),
            FastOp::Or3 { a, b, c, .. } => v[a as usize] | v[b as usize] | v[c as usize],
            FastOp::Nor3 { a, b, c, .. } => !(v[a as usize] | v[b as usize] | v[c as usize]),
            FastOp::Maj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                (va & vb) | (vc & (va | vb))
            }
            FastOp::InvMaj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                !((va & vb) | (vc & (va | vb)))
            }
            FastOp::Nand4 { a, b, c, d, .. } => {
                !(v[a as usize] & v[b as usize] & v[c as usize] & v[d as usize])
            }
            FastOp::Nor4 { a, b, c, d, .. } => {
                !(v[a as usize] | v[b as usize] | v[c as usize] | v[d as usize])
            }
            FastOp::Aoi21 { a, b, c, .. } => !((v[a as usize] & v[b as usize]) | v[c as usize]),
            FastOp::Oai21 { a, b, c, .. } => !((v[a as usize] | v[b as usize]) & v[c as usize]),
            FastOp::Aoi22 { a, b, c, d, .. } => {
                !((v[a as usize] & v[b as usize]) | (v[c as usize] & v[d as usize]))
            }
            FastOp::MirrorSumN { a, b, c, d, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let vd = v[d as usize];
                !((va & vb & vc) | (vd & (va | vb | vc)))
            }
            FastOp::Lut2 { a, b, tt, .. } => eval_lut2_simd(v[a as usize], v[b as usize], tt),
            FastOp::Lut3 { a, b, c, tt, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let lo = eval_lut2_simd(va, vb, tt & 0xF);
                let hi = eval_lut2_simd(va, vb, (tt >> 4) & 0xF);
                (lo & !vc) | (hi & vc)
            }
            FastOp::Lut4 { a, b, c, d, tt, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let vd = v[d as usize];
                let f0 = eval_lut2_simd(va, vb, (tt & 0xF) as u8);
                let f1 = eval_lut2_simd(va, vb, ((tt >> 4) & 0xF) as u8);
                let f2 = eval_lut2_simd(va, vb, ((tt >> 8) & 0xF) as u8);
                let f3 = eval_lut2_simd(va, vb, ((tt >> 12) & 0xF) as u8);
                let lo = (f0 & !vc) | (f1 & vc);
                let hi = (f2 & !vc) | (f3 & vc);
                (lo & !vd) | (hi & vd)
            }
            FastOp::Lut6 { ins, n_ins, tt, .. } => {
                let mut out = 0u64;
                let combos = 1usize << n_ins;
                for m in 0..combos {
                    if ((tt >> m) & 1) == 0 {
                        continue;
                    }
                    let mut term = u64::MAX;
                    for i in 0..(n_ins as usize) {
                        let vi = v[ins[i] as usize];
                        if ((m >> i) & 1) != 0 {
                            term &= vi;
                        } else {
                            term &= !vi;
                        }
                    }
                    out |= term;
                }
                out
            }
        }
    }

    /// 128-way bit-parallel evaluation (`u128` -> compiles directly to ARM64 NEON / x86 SSE2 bitwise ops!).
    #[inline(always)]
    fn eval_simd128(&self, v: &[u128]) -> u128 {
        match *self {
            FastOp::Const { val, .. } => {
                if val {
                    u128::MAX
                } else {
                    0
                }
            }
            FastOp::Copy { a, .. } => v[a as usize],
            FastOp::Not { a, .. } => !v[a as usize],
            FastOp::And2 { a, b, .. } => v[a as usize] & v[b as usize],
            FastOp::Nand2 { a, b, .. } => !(v[a as usize] & v[b as usize]),
            FastOp::Or2 { a, b, .. } => v[a as usize] | v[b as usize],
            FastOp::Nor2 { a, b, .. } => !(v[a as usize] | v[b as usize]),
            FastOp::Xor2 { a, b, .. } => v[a as usize] ^ v[b as usize],
            FastOp::Xnor2 { a, b, .. } => !(v[a as usize] ^ v[b as usize]),
            FastOp::And3 { a, b, c, .. } => v[a as usize] & v[b as usize] & v[c as usize],
            FastOp::Nand3 { a, b, c, .. } => !(v[a as usize] & v[b as usize] & v[c as usize]),
            FastOp::Or3 { a, b, c, .. } => v[a as usize] | v[b as usize] | v[c as usize],
            FastOp::Nor3 { a, b, c, .. } => !(v[a as usize] | v[b as usize] | v[c as usize]),
            FastOp::Maj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                (va & vb) | (vc & (va | vb))
            }
            FastOp::InvMaj3 { a, b, c, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                !((va & vb) | (vc & (va | vb)))
            }
            FastOp::Nand4 { a, b, c, d, .. } => {
                !(v[a as usize] & v[b as usize] & v[c as usize] & v[d as usize])
            }
            FastOp::Nor4 { a, b, c, d, .. } => {
                !(v[a as usize] | v[b as usize] | v[c as usize] | v[d as usize])
            }
            FastOp::Aoi21 { a, b, c, .. } => !((v[a as usize] & v[b as usize]) | v[c as usize]),
            FastOp::Oai21 { a, b, c, .. } => !((v[a as usize] | v[b as usize]) & v[c as usize]),
            FastOp::Aoi22 { a, b, c, d, .. } => {
                !((v[a as usize] & v[b as usize]) | (v[c as usize] & v[d as usize]))
            }
            FastOp::MirrorSumN { a, b, c, d, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let vd = v[d as usize];
                !((va & vb & vc) | (vd & (va | vb | vc)))
            }
            FastOp::Lut2 { a, b, tt, .. } => eval_lut2_simd128(v[a as usize], v[b as usize], tt),
            FastOp::Lut3 { a, b, c, tt, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let lo = eval_lut2_simd128(va, vb, tt & 0xF);
                let hi = eval_lut2_simd128(va, vb, (tt >> 4) & 0xF);
                (lo & !vc) | (hi & vc)
            }
            FastOp::Lut4 { a, b, c, d, tt, .. } => {
                let va = v[a as usize];
                let vb = v[b as usize];
                let vc = v[c as usize];
                let vd = v[d as usize];
                let f0 = eval_lut2_simd128(va, vb, (tt & 0xF) as u8);
                let f1 = eval_lut2_simd128(va, vb, ((tt >> 4) & 0xF) as u8);
                let f2 = eval_lut2_simd128(va, vb, ((tt >> 8) & 0xF) as u8);
                let f3 = eval_lut2_simd128(va, vb, ((tt >> 12) & 0xF) as u8);
                let lo = (f0 & !vc) | (f1 & vc);
                let hi = (f2 & !vc) | (f3 & vc);
                (lo & !vd) | (hi & vd)
            }
            FastOp::Lut6 { ins, n_ins, tt, .. } => {
                let mut out = 0u128;
                let combos = 1usize << n_ins;
                for m in 0..combos {
                    if ((tt >> m) & 1) == 0 {
                        continue;
                    }
                    let mut term = u128::MAX;
                    for i in 0..(n_ins as usize) {
                        let vi = v[ins[i] as usize];
                        if ((m >> i) & 1) != 0 {
                            term &= vi;
                        } else {
                            term &= !vi;
                        }
                    }
                    out |= term;
                }
                out
            }
        }
    }
}

#[inline(always)]
fn eval_lut2_simd(a: u64, b: u64, tt: u8) -> u64 {
    let mut out = 0u64;
    if (tt & 1) != 0 {
        out |= !a & !b;
    }
    if (tt & 2) != 0 {
        out |= a & !b;
    }
    if (tt & 4) != 0 {
        out |= !a & b;
    }
    if (tt & 8) != 0 {
        out |= a & b;
    }
    out
}

#[inline(always)]
fn eval_lut2_simd128(a: u128, b: u128, tt: u8) -> u128 {
    let mut out = 0u128;
    if (tt & 1) != 0 {
        out |= !a & !b;
    }
    if (tt & 2) != 0 {
        out |= a & !b;
    }
    if (tt & 4) != 0 {
        out |= !a & b;
    }
    if (tt & 8) != 0 {
        out |= a & b;
    }
    out
}

#[derive(Clone, Debug)]
pub struct LatchGroup {
    pub ops: Vec<FastOp>,
    pub block_ids: Vec<u16>,
    pub transistor_weights: Vec<u8>,
}

/// Compiled silicon blueprint extracted directly from raw NMOS/PMOS transistors.
#[derive(Clone, Debug)]
pub struct CompiledSilicon {
    pub name: String,
    pub num_nets: usize,
    pub num_transistors: usize,
    pub latch_groups: Vec<LatchGroup>,
    pub comb_ops: Vec<FastOp>,
    /// Block index for each op in `comb_ops` (maps directly to physical floorplan blocks for live heatmaps!).
    pub comb_block_ids: Vec<u16>,
    /// Exact MOSFET count represented by each op (used to convert gate toggles -> real transistor switching energy!).
    pub comb_t_weights: Vec<u8>,
    pub num_blocks: usize,
}

impl CompiledSilicon {
    pub fn compile(circuit: &Circuit) -> Result<Self, String> {
        Self::compile_with_blocks(circuit, &[], 0)
    }

    /// Compile with optional mapping `net_to_block[net_id] -> floorplan_block_id` for live thermal telemetry!
    pub fn compile_with_blocks(
        circuit: &Circuit,
        net_to_block: &[u16],
        num_blocks: usize,
    ) -> Result<Self, String> {
        let n_nets = circuit.net_count();
        let in_set = circuit.input_net_set();
        let out_set = circuit.output_net_set();
        let mut probe_set = vec![false; n_nets];
        for p in &circuit.probes {
            for &n in &p.nets {
                probe_set[n.index()] = true;
            }
        }

        let mut observable = vec![false; n_nets];
        let mut has_channel = vec![false; n_nets];
        for i in 0..n_nets {
            if out_set[i] || probe_set[i] {
                observable[i] = true;
            }
        }

        let mut parent: Vec<usize> = (0..n_nets).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }

        for t in &circuit.transistors {
            observable[t.gate.index()] = true;
            let s = t.source.index();
            let d = t.drain.index();
            has_channel[s] = true;
            has_channel[d] = true;
            if s > 1 && d > 1 && !in_set[s] && !in_set[d] {
                let rs = find(&mut parent, s);
                let rd = find(&mut parent, d);
                if rs != rd {
                    parent[rs] = rd;
                }
            }
        }

        let mut root_to_ccc = vec![u32::MAX; n_nets];
        let mut net_to_ccc = vec![u32::MAX; n_nets];
        let mut ccc_nets: Vec<Vec<u32>> = Vec::new();
        for i in 2..n_nets {
            if !in_set[i] && has_channel[i] {
                let r = find(&mut parent, i);
                if root_to_ccc[r] == u32::MAX {
                    root_to_ccc[r] = ccc_nets.len() as u32;
                    ccc_nets.push(Vec::new());
                }
                let cid = root_to_ccc[r];
                net_to_ccc[i] = cid;
                ccc_nets[cid as usize].push(i as u32);
            }
        }
        let n_ccc = ccc_nets.len();

        let mut ccc_trans: Vec<Vec<usize>> = vec![Vec::new(); n_ccc];
        for (tid, t) in circuit.transistors.iter().enumerate() {
            let cs = net_to_ccc[t.source.index()];
            let cd = net_to_ccc[t.drain.index()];
            let cid = if cs != u32::MAX { cs } else { cd };
            if cid != u32::MAX {
                ccc_trans[cid as usize].push(tid);
            }
        }

        let mut ccc_ops: Vec<Vec<FastOp>> = vec![Vec::new(); n_ccc];
        let mut ccc_gate_inputs: Vec<Vec<u32>> = vec![Vec::new(); n_ccc];
        let mut ccc_t_count: Vec<u8> = vec![0; n_ccc];

        for cid in 0..n_ccc {
            let nets = &ccc_nets[cid];
            let tids = &ccc_trans[cid];
            ccc_t_count[cid] = tids.len().min(255) as u8;

            let mut gates: Vec<u32> = Vec::new();
            for &tid in tids {
                let g = circuit.transistors[tid].gate.0;
                if g > 1 && !gates.contains(&g) {
                    gates.push(g);
                }
            }
            gates.sort_unstable();

            let outs: Vec<u32> = nets
                .iter()
                .copied()
                .filter(|&n| observable[n as usize])
                .collect();

            if outs.is_empty() {
                continue;
            }
            if gates.len() > 6 {
                return Err(format!(
                    "CCC {cid} (net `{}`) has {} gate inputs (>6 limit)",
                    circuit.net_names[outs[0] as usize],
                    gates.len()
                ));
            }
            ccc_ops[cid] = extract_ccc_ops(circuit, nets, tids, &gates, &outs)?;
            ccc_gate_inputs[cid] = gates;
        }

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_ccc];
        for dst in 0..n_ccc {
            for &g in &ccc_gate_inputs[dst] {
                let src = net_to_ccc[g as usize];
                if src != u32::MAX && src as usize != dst {
                    adj[src as usize].push(dst);
                }
            }
        }
        for list in &mut adj {
            list.sort_unstable();
            list.dedup();
        }

        let mut is_latch_ccc = vec![false; n_ccc];
        for u in 0..n_ccc {
            for &v in &adj[u] {
                if adj[v].binary_search(&u).is_ok() {
                    is_latch_ccc[u] = true;
                    is_latch_ccc[v] = true;
                }
            }
            for &g in &ccc_gate_inputs[u] {
                if net_to_ccc[g as usize] == u as u32 {
                    is_latch_ccc[u] = true;
                }
            }
        }

        let block_for_net = |net_id: u32| -> u16 {
            let idx = net_id as usize;
            if idx < net_to_block.len() {
                net_to_block[idx]
            } else {
                0
            }
        };

        let latch_ids: Vec<usize> = (0..n_ccc).filter(|&i| is_latch_ccc[i]).collect();
        let mut ccc_to_lidx = vec![usize::MAX; n_ccc];
        for (li, &cid) in latch_ids.iter().enumerate() {
            ccc_to_lidx[cid] = li;
        }
        let mut latch_adj: Vec<Vec<usize>> = vec![Vec::new(); latch_ids.len()];
        for (li, &cid) in latch_ids.iter().enumerate() {
            for &v in &adj[cid] {
                let ldst = ccc_to_lidx[v];
                if ldst != usize::MAX {
                    latch_adj[li].push(ldst);
                }
            }
        }
        let latch_sccs = tarjan_scc(latch_ids.len(), &latch_adj);
        let mut latch_groups = Vec::with_capacity(latch_sccs.len());
        for scc in latch_sccs.into_iter().rev() {
            let mut ops = Vec::new();
            let mut block_ids = Vec::new();
            let mut transistor_weights = Vec::new();
            for li in scc {
                let cid = latch_ids[li];
                for &op in &ccc_ops[cid] {
                    ops.push(op);
                    block_ids.push(block_for_net(op.dst()));
                    transistor_weights.push(ccc_t_count[cid]);
                }
            }
            if !ops.is_empty() {
                latch_groups.push(LatchGroup {
                    ops,
                    block_ids,
                    transistor_weights,
                });
            }
        }

        let mut indeg = vec![0usize; n_ccc];
        for u in 0..n_ccc {
            if is_latch_ccc[u] {
                continue;
            }
            for &v in &adj[u] {
                if !is_latch_ccc[v] {
                    indeg[v] += 1;
                }
            }
        }

        let mut queue = Vec::with_capacity(n_ccc);
        for u in 0..n_ccc {
            if !is_latch_ccc[u] && indeg[u] == 0 {
                queue.push(u);
            }
        }

        let mut comb_ops = Vec::with_capacity(n_ccc);
        let mut comb_block_ids = Vec::with_capacity(n_ccc);
        let mut comb_t_weights = Vec::with_capacity(n_ccc);
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &op in &ccc_ops[u] {
                comb_ops.push(op);
                comb_block_ids.push(block_for_net(op.dst()));
                comb_t_weights.push(ccc_t_count[u]);
            }
            for &v in &adj[u] {
                if !is_latch_ccc[v] {
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        queue.push(v);
                    }
                }
            }
        }

        Ok(Self {
            name: circuit.name.clone(),
            num_nets: n_nets,
            num_transistors: circuit.transistor_count(),
            latch_groups,
            comb_ops,
            comb_block_ids,
            comb_t_weights,
            num_blocks: num_blocks.max(1),
        })
    }

    pub fn op_count(&self) -> usize {
        self.comb_ops.len()
            + self
                .latch_groups
                .iter()
                .map(|g| g.ops.len())
                .sum::<usize>()
    }
}

fn extract_ccc_ops(
    circuit: &Circuit,
    nets: &[u32],
    tids: &[usize],
    gates: &[u32],
    outs: &[u32],
) -> Result<Vec<FastOp>, String> {
    let k = gates.len();
    let combos = 1usize << k;
    let m = nets.len();
    let local_idx = |g: u32| -> Option<usize> { nets.iter().position(|&n| n == g) };

    let mut tts = vec![0u64; outs.len()];
    let mut reach_vdd = vec![false; m];
    let mut reach_gnd = vec![false; m];

    for mask in 0..combos {
        reach_vdd.fill(false);
        reach_gnd.fill(false);

        let is_on = |tid: usize| -> bool {
            let t = &circuit.transistors[tid];
            let g_val = if t.gate == NetId::VDD {
                true
            } else if t.gate == NetId::GND {
                false
            } else {
                let pos = gates.binary_search(&t.gate.0).unwrap();
                ((mask >> pos) & 1) != 0
            };
            match t.kind {
                MosKind::Nmos => g_val,
                MosKind::Pmos => !g_val,
            }
        };

        for &tid in tids {
            if !is_on(tid) {
                continue;
            }
            let t = &circuit.transistors[tid];
            if t.source == NetId::VDD {
                if let Some(li) = local_idx(t.drain.0) {
                    reach_vdd[li] = true;
                }
            } else if t.drain == NetId::VDD {
                if let Some(li) = local_idx(t.source.0) {
                    reach_vdd[li] = true;
                }
            }
            if t.source == NetId::GND {
                if let Some(li) = local_idx(t.drain.0) {
                    reach_gnd[li] = true;
                }
            } else if t.drain == NetId::GND {
                if let Some(li) = local_idx(t.source.0) {
                    reach_gnd[li] = true;
                }
            }
        }

        loop {
            let mut changed = false;
            for &tid in tids {
                if !is_on(tid) {
                    continue;
                }
                let t = &circuit.transistors[tid];
                if let (Some(ls), Some(ld)) = (local_idx(t.source.0), local_idx(t.drain.0)) {
                    if reach_vdd[ls] && !reach_vdd[ld] {
                        reach_vdd[ld] = true;
                        changed = true;
                    }
                    if reach_vdd[ld] && !reach_vdd[ls] {
                        reach_vdd[ls] = true;
                        changed = true;
                    }
                    if reach_gnd[ls] && !reach_gnd[ld] {
                        reach_gnd[ld] = true;
                        changed = true;
                    }
                    if reach_gnd[ld] && !reach_gnd[ls] {
                        reach_gnd[ls] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        for (oi, &out_net) in outs.iter().enumerate() {
            let li = local_idx(out_net).unwrap();
            let hi = reach_vdd[li];
            let lo = reach_gnd[li];
            if hi && lo {
                return Err(format!(
                    "ERC SHORT CIRCUIT compiling net `{}` at mask {mask:#b}",
                    circuit.net_names[out_net as usize]
                ));
            }
            if !hi && !lo {
                return Err(format!(
                    "ERC FLOATING OUTPUT compiling net `{}` at mask {mask:#b}",
                    circuit.net_names[out_net as usize]
                ));
            }
            if hi {
                tts[oi] |= 1u64 << mask;
            }
        }
    }

    let mut ops = Vec::with_capacity(outs.len());
    for (oi, &dst) in outs.iter().enumerate() {
        ops.push(specialize_op(dst, gates, tts[oi]));
    }
    Ok(ops)
}

fn specialize_op(dst: u32, g: &[u32], tt: u64) -> FastOp {
    match g.len() {
        0 => FastOp::Const { dst, val: (tt & 1) != 0 },
        1 => match tt & 0b11 {
            0b00 => FastOp::Const { dst, val: false },
            0b11 => FastOp::Const { dst, val: true },
            0b01 => FastOp::Not { dst, a: g[0] },
            0b10 => FastOp::Copy { dst, a: g[0] },
            _ => unreachable!(),
        },
        2 => match tt & 0xF {
            0b1000 => FastOp::And2 { dst, a: g[0], b: g[1] },
            0b0111 => FastOp::Nand2 { dst, a: g[0], b: g[1] },
            0b1110 => FastOp::Or2 { dst, a: g[0], b: g[1] },
            0b0001 => FastOp::Nor2 { dst, a: g[0], b: g[1] },
            0b0110 => FastOp::Xor2 { dst, a: g[0], b: g[1] },
            0b1001 => FastOp::Xnor2 { dst, a: g[0], b: g[1] },
            _ => FastOp::Lut2 { dst, a: g[0], b: g[1], tt: tt as u8 },
        },
        3 => match tt & 0xFF {
            0b1000_0000 => FastOp::And3 { dst, a: g[0], b: g[1], c: g[2] },
            0b0111_1111 => FastOp::Nand3 { dst, a: g[0], b: g[1], c: g[2] },
            0b1111_1110 => FastOp::Or3 { dst, a: g[0], b: g[1], c: g[2] },
            0b0000_0001 => FastOp::Nor3 { dst, a: g[0], b: g[1], c: g[2] },
            0b1110_1000 => FastOp::Maj3 { dst, a: g[0], b: g[1], c: g[2] },
            0b0001_0111 => FastOp::InvMaj3 { dst, a: g[0], b: g[1], c: g[2] },
            // AOI21 permutations: !((a&b)|c)
            0b0000_0111 => FastOp::Aoi21 { dst, a: g[0], b: g[1], c: g[2] },
            0b0001_0011 => FastOp::Aoi21 { dst, a: g[0], b: g[2], c: g[1] },
            0b0001_0101 => FastOp::Aoi21 { dst, a: g[1], b: g[2], c: g[0] },
            // OAI21 permutations: !((a|b)&c)
            0b0001_1111 => FastOp::Oai21 { dst, a: g[0], b: g[1], c: g[2] },
            0b0011_0111 => FastOp::Oai21 { dst, a: g[0], b: g[2], c: g[1] },
            0b0101_0111 => FastOp::Oai21 { dst, a: g[1], b: g[2], c: g[0] },
            _ => FastOp::Lut3 { dst, a: g[0], b: g[1], c: g[2], tt: tt as u8 },
        },
        4 => {
            let t16 = (tt & 0xFFFF) as u16;
            if t16 == 0x7FFF {
                return FastOp::Nand4 { dst, a: g[0], b: g[1], c: g[2], d: g[3] };
            }
            if t16 == 0x0001 {
                return FastOp::Nor4 { dst, a: g[0], b: g[1], c: g[2], d: g[3] };
            }
            for (a, b, c, d, pat) in [
                (g[0], g[1], g[2], g[3], 0x0777u16),
                (g[0], g[2], g[1], g[3], 0x135Fu16),
                (g[0], g[3], g[1], g[2], 0x153Fu16),
            ] {
                if t16 == pat {
                    return FastOp::Aoi22 { dst, a, b, c, d };
                }
            }
            for w_pos in 0..4 {
                let mut expected = 0u16;
                for m in 0..16 {
                    let w = (m >> w_pos) & 1;
                    let mut all_ones = 1;
                    let mut any_one = 0;
                    for bit in 0..4 {
                        if bit != w_pos {
                            let b = (m >> bit) & 1;
                            all_ones &= b;
                            any_one |= b;
                        }
                    }
                    let out = if (all_ones | (w & any_one)) == 0 { 1 } else { 0 };
                    expected |= out << m;
                }
                if t16 == expected {
                    let others: Vec<u32> = (0..4).filter(|&i| i != w_pos).map(|i| g[i]).collect();
                    return FastOp::MirrorSumN {
                        dst,
                        a: others[0],
                        b: others[1],
                        c: others[2],
                        d: g[w_pos],
                    };
                }
            }
            FastOp::Lut4 { dst, a: g[0], b: g[1], c: g[2], d: g[3], tt: t16 }
        }
        n => {
            let mut ins = [0u32; 6];
            for i in 0..n {
                ins[i] = g[i];
            }
            FastOp::Lut6 { dst, ins, n_ins: n as u8, tt }
        }
    }
}

/// Ultrafast Scalar Compiled Silicon Emulator with optional live per-block toggle tracking!
pub struct FastSiliconSim {
    pub program: CompiledSilicon,
    pub vals: Vec<u8>,
    pub block_toggles: Vec<u64>,
    pub total_toggles: u64,
}

impl FastSiliconSim {
    pub fn new(circuit: &Circuit) -> Result<Self, String> {
        let program = CompiledSilicon::compile(circuit)?;
        Ok(Self::from_compiled(program))
    }

    pub fn from_compiled(program: CompiledSilicon) -> Self {
        let nb = program.num_blocks;
        let mut vals = vec![0u8; program.num_nets];
        vals[NetId::VDD.index()] = 1;
        vals[NetId::GND.index()] = 0;
        Self {
            program,
            vals,
            block_toggles: vec![0u64; nb],
            total_toggles: 0,
        }
    }

    #[inline(always)]
    pub fn set_input(&mut self, sig: Signal, val: bool) {
        self.vals[sig.0.index()] = val as u8;
    }

    #[inline(always)]
    pub fn set_bus<const W: usize>(&mut self, bus: Bus<W>, value: u64) {
        for i in 0..W {
            self.vals[bus.0[i].0.index()] = ((value >> i) & 1) as u8;
        }
    }

    #[inline(always)]
    pub fn get(&self, sig: Signal) -> bool {
        self.vals[sig.0.index()] != 0
    }

    #[inline(always)]
    pub fn get_bus<const W: usize>(&self, bus: Bus<W>) -> u64 {
        let mut out = 0u64;
        for i in 0..W {
            out |= (self.vals[bus.0[i].0.index()] as u64) << i;
        }
        out
    }

    pub fn clear_block_toggles(&mut self) {
        self.block_toggles.fill(0);
    }

    #[inline]
    pub fn eval_comb(&mut self) {
        let vals = &mut self.vals;
        for op in &self.program.comb_ops {
            let r = op.eval_scalar(vals);
            vals[op.dst() as usize] = r;
        }
    }

    /// Evaluate combinational DAG while recording exact per-block transistor toggles for live thermal physics!
    #[inline]
    pub fn eval_comb_instrumented(&mut self) {
        let vals = &mut self.vals;
        let toggles = &mut self.block_toggles;
        let mut tot = 0u64;
        for ((op, &bid), &tw) in self
            .program
            .comb_ops
            .iter()
            .zip(self.program.comb_block_ids.iter())
            .zip(self.program.comb_t_weights.iter())
        {
            let dst = op.dst() as usize;
            let r = op.eval_scalar(vals);
            if vals[dst] != r {
                vals[dst] = r;
                let w = tw as u64;
                toggles[bid as usize] += w;
                tot += w;
            }
        }
        self.total_toggles += tot;
    }

    #[inline]
    fn eval_latches(&mut self, instrumented: bool) -> bool {
        let mut any_changed = false;
        let vals = &mut self.vals;
        let toggles = &mut self.block_toggles;
        let mut tot = 0u64;
        for grp in &self.program.latch_groups {
            for _ in 0..8 {
                let mut grp_changed = false;
                for i in 0..grp.ops.len() {
                    let op = &grp.ops[i];
                    let dst = op.dst() as usize;
                    let r = op.eval_scalar(vals);
                    if vals[dst] != r {
                        vals[dst] = r;
                        grp_changed = true;
                        any_changed = true;
                        if instrumented {
                            let w = grp.transistor_weights[i] as u64;
                            toggles[grp.block_ids[i] as usize] += w;
                            tot += w;
                        }
                    }
                }
                if !grp_changed {
                    break;
                }
            }
        }
        self.total_toggles += tot;
        any_changed
    }

    #[inline]
    pub fn settle(&mut self) {
        if self.program.latch_groups.is_empty() {
            self.eval_comb();
            return;
        }
        let _ = self.eval_latches(false);
        self.eval_comb();
        for _ in 0..4 {
            if !self.eval_latches(false) {
                break;
            }
            self.eval_comb();
        }
    }

    #[inline]
    pub fn settle_instrumented(&mut self) {
        if self.program.latch_groups.is_empty() {
            self.eval_comb_instrumented();
            return;
        }
        let _ = self.eval_latches(true);
        self.eval_comb_instrumented();
        for _ in 0..4 {
            if !self.eval_latches(true) {
                break;
            }
            self.eval_comb_instrumented();
        }
    }

    #[inline]
    pub fn clock_tick(&mut self, clk: Signal) {
        self.vals[clk.0.index()] = 1;
        let _ = self.eval_latches(false);
        self.eval_comb();
        self.vals[clk.0.index()] = 0;
        let _ = self.eval_latches(false);
    }

    #[inline]
    pub fn clock_tick_instrumented(&mut self, clk: Signal) {
        self.vals[clk.0.index()] = 1;
        let _ = self.eval_latches(true);
        self.eval_comb_instrumented();
        self.vals[clk.0.index()] = 0;
        let _ = self.eval_latches(true);
    }
}

/// 64-Way Bit-Parallel SIMD Silicon Emulator!
pub struct Simd64SiliconSim {
    pub program: CompiledSilicon,
    pub vals: Vec<u64>,
}

impl Simd64SiliconSim {
    pub fn new(circuit: &Circuit) -> Result<Self, String> {
        let program = CompiledSilicon::compile(circuit)?;
        Ok(Self::from_compiled(program))
    }

    pub fn from_compiled(program: CompiledSilicon) -> Self {
        let mut vals = vec![0u64; program.num_nets];
        vals[NetId::VDD.index()] = u64::MAX;
        vals[NetId::GND.index()] = 0;
        Self { program, vals }
    }

    #[inline(always)]
    pub fn set_input_all(&mut self, sig: Signal, val: bool) {
        self.vals[sig.0.index()] = if val { u64::MAX } else { 0 };
    }

    #[inline(always)]
    pub fn set_input_lanes(&mut self, sig: Signal, lanes_mask: u64) {
        self.vals[sig.0.index()] = lanes_mask;
    }

    pub fn set_bus_lanes<const W: usize>(&mut self, bus: Bus<W>, lane_values: &[u64; 64]) {
        for bit in 0..W {
            let mut mask = 0u64;
            for lane in 0..64 {
                mask |= ((lane_values[lane] >> bit) & 1) << lane;
            }
            self.vals[bus.0[bit].0.index()] = mask;
        }
    }

    pub fn set_bus_all<const W: usize>(&mut self, bus: Bus<W>, value: u64) {
        for bit in 0..W {
            self.vals[bus.0[bit].0.index()] = if ((value >> bit) & 1) != 0 {
                u64::MAX
            } else {
                0
            };
        }
    }

    pub fn get_bus_lanes<const W: usize>(&self, bus: Bus<W>) -> [u64; 64] {
        let mut out = [0u64; 64];
        for bit in 0..W {
            let mask = self.vals[bus.0[bit].0.index()];
            for lane in 0..64 {
                out[lane] |= ((mask >> lane) & 1) << bit;
            }
        }
        out
    }

    #[inline(always)]
    pub fn get_lane(&self, sig: Signal, lane: usize) -> bool {
        ((self.vals[sig.0.index()] >> lane) & 1) != 0
    }

    #[inline]
    pub fn eval_comb(&mut self) {
        let vals = &mut self.vals;
        for op in &self.program.comb_ops {
            let r = op.eval_simd64(vals);
            vals[op.dst() as usize] = r;
        }
    }

    #[inline]
    fn eval_latches(&mut self) -> bool {
        let mut any_changed = false;
        let vals = &mut self.vals;
        for grp in &self.program.latch_groups {
            for _ in 0..8 {
                let mut grp_changed = false;
                for op in &grp.ops {
                    let dst = op.dst() as usize;
                    let r = op.eval_simd64(vals);
                    if vals[dst] != r {
                        vals[dst] = r;
                        grp_changed = true;
                        any_changed = true;
                    }
                }
                if !grp_changed {
                    break;
                }
            }
        }
        any_changed
    }

    #[inline]
    pub fn settle(&mut self) {
        if self.program.latch_groups.is_empty() {
            self.eval_comb();
            return;
        }
        let _ = self.eval_latches();
        self.eval_comb();
        for _ in 0..4 {
            if !self.eval_latches() {
                break;
            }
            self.eval_comb();
        }
    }

    #[inline]
    pub fn clock_tick(&mut self, clk: Signal) {
        self.vals[clk.0.index()] = u64::MAX;
        let _ = self.eval_latches();
        self.eval_comb();
        self.vals[clk.0.index()] = 0;
        let _ = self.eval_latches();
    }
}

/// 128-Way Bit-Parallel SIMD Silicon Emulator (`u128` -> native ARM64 NEON / x86 SSE2 registers, zero deps)!
/// Evaluates **128 independent real-transistor chips in parallel per thread**!
pub struct Simd128SiliconSim {
    pub program: CompiledSilicon,
    pub vals: Vec<u128>,
}

impl Simd128SiliconSim {
    pub fn new(circuit: &Circuit) -> Result<Self, String> {
        let program = CompiledSilicon::compile(circuit)?;
        Ok(Self::from_compiled(program))
    }

    pub fn from_compiled(program: CompiledSilicon) -> Self {
        let mut vals = vec![0u128; program.num_nets];
        vals[NetId::VDD.index()] = u128::MAX;
        vals[NetId::GND.index()] = 0;
        Self { program, vals }
    }

    #[inline(always)]
    pub fn set_input_all(&mut self, sig: Signal, val: bool) {
        self.vals[sig.0.index()] = if val { u128::MAX } else { 0 };
    }

    #[inline(always)]
    pub fn set_input_lanes(&mut self, sig: Signal, lanes_mask: u128) {
        self.vals[sig.0.index()] = lanes_mask;
    }

    pub fn set_bus_lanes<const W: usize>(&mut self, bus: Bus<W>, lane_values: &[u64; 128]) {
        for bit in 0..W {
            let mut mask = 0u128;
            for lane in 0..128 {
                mask |= (((lane_values[lane] >> bit) & 1) as u128) << lane;
            }
            self.vals[bus.0[bit].0.index()] = mask;
        }
    }

    pub fn set_bus_all<const W: usize>(&mut self, bus: Bus<W>, value: u64) {
        for bit in 0..W {
            self.vals[bus.0[bit].0.index()] = if ((value >> bit) & 1) != 0 {
                u128::MAX
            } else {
                0
            };
        }
    }

    pub fn get_bus_lanes<const W: usize>(&self, bus: Bus<W>) -> [u64; 128] {
        let mut out = [0u64; 128];
        for bit in 0..W {
            let mask = self.vals[bus.0[bit].0.index()];
            for lane in 0..128 {
                out[lane] |= (((mask >> lane) & 1) as u64) << bit;
            }
        }
        out
    }

    #[inline(always)]
    pub fn get_lane(&self, sig: Signal, lane: usize) -> bool {
        ((self.vals[sig.0.index()] >> lane) & 1) != 0
    }

    #[inline]
    pub fn eval_comb(&mut self) {
        let vals = &mut self.vals;
        for op in &self.program.comb_ops {
            let r = op.eval_simd128(vals);
            vals[op.dst() as usize] = r;
        }
    }

    #[inline]
    fn eval_latches(&mut self) -> bool {
        let mut any_changed = false;
        let vals = &mut self.vals;
        for grp in &self.program.latch_groups {
            for _ in 0..8 {
                let mut grp_changed = false;
                for op in &grp.ops {
                    let dst = op.dst() as usize;
                    let r = op.eval_simd128(vals);
                    if vals[dst] != r {
                        vals[dst] = r;
                        grp_changed = true;
                        any_changed = true;
                    }
                }
                if !grp_changed {
                    break;
                }
            }
        }
        any_changed
    }

    #[inline]
    pub fn settle(&mut self) {
        if self.program.latch_groups.is_empty() {
            self.eval_comb();
            return;
        }
        let _ = self.eval_latches();
        self.eval_comb();
        for _ in 0..4 {
            if !self.eval_latches() {
                break;
            }
            self.eval_comb();
        }
    }

    #[inline]
    pub fn clock_tick(&mut self, clk: Signal) {
        self.vals[clk.0.index()] = u128::MAX;
        let _ = self.eval_latches();
        self.eval_comb();
        self.vals[clk.0.index()] = 0;
        let _ = self.eval_latches();
    }
}

/// Telemetry returned by a multi-core `FastSimFarm` parallel real-transistor wafer benchmark!
#[derive(Clone, Debug)]
pub struct FastSimFarmReport {
    pub num_threads: usize,
    pub parallel_chips: usize,
    pub cycles_per_chip: usize,
    pub total_chip_cycles: u64,
    pub total_transistor_evals: u64,
    pub elapsed_secs: f64,
    pub aggregate_mhz: f64,
    pub billion_tevals_per_sec: f64,
    pub checksum: u64,
}

/// Zero-Dependency Multi-Core 128-Way Parallel Real-Transistor Silicon Farm (`std::thread::scope`)!
/// Executes `num_threads × 128` independent real-transistor chips simultaneously across all CPU cores
/// (e.g., 16 threads × 128 NEON lanes = **2,048 parallel real-transistor chips** on `foreman-ops-1`!).
pub struct FastSimFarm;

impl FastSimFarm {
    /// Benchmark `num_threads × 128` parallel real-transistor chips running `cycles_per_chip` cycles each.
    /// `init_worker` initializes per-thread `Simd128SiliconSim` inputs before timing starts.
    pub fn benchmark_parallel_cycles<F>(
        program: &CompiledSilicon,
        clk: Signal,
        num_threads: usize,
        cycles_per_chip: usize,
        init_worker: F,
    ) -> FastSimFarmReport
    where
        F: Fn(usize, &mut Simd128SiliconSim) + Sync,
    {
        let threads = num_threads.max(1);
        let init_ref = &init_worker;
        let mut workers: Vec<Simd128SiliconSim> = (0..threads)
            .map(|tid| {
                let mut sim = Simd128SiliconSim::from_compiled(program.clone());
                init_ref(tid, &mut sim);
                sim.settle();
                sim
            })
            .collect();

        let t0 = std::time::Instant::now();
        let checksum: u64 = std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .iter_mut()
                .map(|sim| {
                    s.spawn(move || {
                        for _ in 0..cycles_per_chip {
                            sim.clock_tick(clk);
                        }
                        // Fold state into a non-optimizable checksum so LLVM never elides the work!
                        let mut acc = 0u64;
                        for &w in sim.vals.iter().step_by(17) {
                            acc ^= (w as u64) ^ ((w >> 64) as u64);
                        }
                        acc
                    })
                })
                .collect();
            handles
                .into_iter()
                .fold(0u64, |acc, h| acc ^ h.join().expect("FastSimFarm worker panicked"))
        });
        let elapsed_secs = t0.elapsed().as_secs_f64().max(1e-9);
        let parallel_chips = threads * 128;
        let total_chip_cycles = (parallel_chips as u64) * (cycles_per_chip as u64);
        let total_transistor_evals = total_chip_cycles * (program.num_transistors as u64);
        let aggregate_mhz = (total_chip_cycles as f64 / elapsed_secs) / 1e6;
        let billion_tevals_per_sec = (total_transistor_evals as f64 / elapsed_secs) / 1e9;

        FastSimFarmReport {
            num_threads: threads,
            parallel_chips,
            cycles_per_chip,
            total_chip_cycles,
            total_transistor_evals,
            elapsed_secs,
            aggregate_mhz,
            billion_tevals_per_sec,
            checksum,
        }
    }
}

#[cfg(test)]
mod simd128_tests {
    use super::*;
    use crate::netlist::CircuitBuilder;

    #[test]
    fn simd128_matches_scalar_and_simd64_bit_exact() {
        // Build a real CMOS 2-input NAND + XOR + Inverter chain from raw NMOS/PMOS MOSFETs
        let mut b = CircuitBuilder::new("Simd128ParityTest");
        let a = b.input_bus::<4>("a");
        let c = b.input_bus::<4>("c");
        let mut out_bits = [Signal::GND; 4];
        for i in 0..4 {
            // Static CMOS NAND2(a[i], c[i])
            let n_mid = b.signal(&format!("nmid_{i}"));
            let nand_out = b.signal(&format!("nand_{i}"));
            b.pmos(a.0[i], Signal::VDD, nand_out);
            b.pmos(c.0[i], Signal::VDD, nand_out);
            b.nmos(a.0[i], n_mid, nand_out);
            b.nmos(c.0[i], Signal::GND, n_mid);
            // Invert -> AND2
            let and_out = b.signal(&format!("and_{i}"));
            b.pmos(nand_out, Signal::VDD, and_out);
            b.nmos(nand_out, Signal::GND, and_out);
            out_bits[i] = and_out;
        }
        let out = Bus::new(out_bits);
        b.output_bus("out", out);
        let cir = b.build();

        let prog = CompiledSilicon::compile(&cir).expect("compile");
        let mut scalar = FastSiliconSim::from_compiled(prog.clone());
        let mut sim64 = Simd64SiliconSim::from_compiled(prog.clone());
        let mut sim128 = Simd128SiliconSim::from_compiled(prog);

        let mut a128 = [0u64; 128];
        let mut c128 = [0u64; 128];
        let mut a64 = [0u64; 64];
        let mut c64 = [0u64; 64];
        for lane in 0..128 {
            a128[lane] = (lane as u64) & 0xF;
            c128[lane] = ((lane as u64) >> 3) & 0xF;
            if lane < 64 {
                a64[lane] = a128[lane];
                c64[lane] = c128[lane];
            }
        }
        sim64.set_bus_lanes(a, &a64);
        sim64.set_bus_lanes(c, &c64);
        sim64.settle();
        let out64 = sim64.get_bus_lanes(out);

        sim128.set_bus_lanes(a, &a128);
        sim128.set_bus_lanes(c, &c128);
        sim128.settle();
        let out128 = sim128.get_bus_lanes(out);

        for lane in 0..128 {
            scalar.set_bus(a, a128[lane]);
            scalar.set_bus(c, c128[lane]);
            scalar.settle();
            let expected = scalar.get_bus(out);
            assert_eq!(out128[lane], expected, "Simd128 lane {lane} mismatch!");
            assert_eq!(out128[lane], a128[lane] & c128[lane]);
            if lane < 64 {
                assert_eq!(out64[lane], expected, "Simd64 lane {lane} mismatch!");
            }
        }
    }
}
