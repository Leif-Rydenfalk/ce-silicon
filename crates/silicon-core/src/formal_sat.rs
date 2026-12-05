//! Zero-dependency Tseitin CNF + DPLL SAT Formal Equivalence Prover!
//!
//! Mathematically PROVES across ALL `2^N` input combinations that a transistor-extracted
//! `CompiledSilicon` circuit matches a golden specification (or another netlist), returning
//! either `ProvenEquivalent` (UNSAT) or a concrete counterexample input vector (SAT).

use crate::fast_sim::{CompiledSilicon, FastOp};
use crate::netlist::NetId;

/// Signed literal: `+v` = variable `v` true, `-v` = variable `v` false (`v >= 1`).
pub type Lit = i32;

/// Zero-dependency CNF formula builder + DPLL solver with unit propagation.
#[derive(Clone, Debug, Default)]
pub struct SatSolver {
    pub num_vars: u32,
    pub clauses: Vec<Vec<Lit>>,
}

impl SatSolver {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn fresh_var(&mut self) -> Lit {
        self.num_vars += 1;
        self.num_vars as Lit
    }

    #[inline]
    pub fn add_clause(&mut self, c: Vec<Lit>) {
        self.clauses.push(c);
    }

    /// Tseitin encoding: `y <=> !a`
    pub fn add_not(&mut self, y: Lit, a: Lit) {
        self.add_clause(vec![-y, -a]);
        self.add_clause(vec![y, a]);
    }

    /// Tseitin encoding: `y <=> a`
    pub fn add_copy(&mut self, y: Lit, a: Lit) {
        self.add_clause(vec![-y, a]);
        self.add_clause(vec![y, -a]);
    }

    /// Tseitin encoding: `y <=> (a & b)`
    pub fn add_and2(&mut self, y: Lit, a: Lit, b: Lit) {
        self.add_clause(vec![-y, a]);
        self.add_clause(vec![-y, b]);
        self.add_clause(vec![y, -a, -b]);
    }

    /// Tseitin encoding: `y <=> (a | b)`
    pub fn add_or2(&mut self, y: Lit, a: Lit, b: Lit) {
        self.add_clause(vec![y, -a]);
        self.add_clause(vec![y, -b]);
        self.add_clause(vec![-y, a, b]);
    }

    /// Tseitin encoding: `y <=> (a ^ b)`
    pub fn add_xor2(&mut self, y: Lit, a: Lit, b: Lit) {
        self.add_clause(vec![-y, a, b]);
        self.add_clause(vec![-y, -a, -b]);
        self.add_clause(vec![y, -a, b]);
        self.add_clause(vec![y, a, -b]);
    }

    /// Generic Tseitin encoding for ANY `k`-input truth table `tt` (exact!).
    pub fn add_lut(&mut self, y: Lit, ins: &[Lit], tt: u64) {
        let combos = 1usize << ins.len();
        for m in 0..combos {
            let out_hi = ((tt >> m) & 1) != 0;
            let mut clause = Vec::with_capacity(ins.len() + 1);
            clause.push(if out_hi { y } else { -y });
            for (bit, &v) in ins.iter().enumerate() {
                if ((m >> bit) & 1) != 0 {
                    clause.push(-v);
                } else {
                    clause.push(v);
                }
            }
            self.add_clause(clause);
        }
    }

    /// Encode an entire combinational `CompiledSilicon` into CNF, returning `net_vars[net_id] -> Lit`.
    pub fn encode_circuit(&mut self, comp: &CompiledSilicon, shared_inputs: &[(NetId, Lit)]) -> Vec<Lit> {
        let mut map = vec![0 as Lit; comp.num_nets];
        // VDD = true, GND = false
        let vdd = self.fresh_var();
        let gnd = self.fresh_var();
        self.add_clause(vec![vdd]);
        self.add_clause(vec![-gnd]);
        map[NetId::VDD.index()] = vdd;
        map[NetId::GND.index()] = gnd;

        for &(net, lit) in shared_inputs {
            map[net.index()] = lit;
        }
        // Allocate fresh vars for any remaining nets
        for i in 2..comp.num_nets {
            if map[i] == 0 {
                map[i] = self.fresh_var();
            }
        }

        for op in &comp.comb_ops {
            let y = map[op.dst() as usize];
            match *op {
                FastOp::Const { val, .. } => {
                    self.add_clause(vec![if val { y } else { -y }]);
                }
                FastOp::Copy { a, .. } => self.add_copy(y, map[a as usize]),
                FastOp::Not { a, .. } => self.add_not(y, map[a as usize]),
                FastOp::And2 { a, b, .. } => self.add_and2(y, map[a as usize], map[b as usize]),
                FastOp::Nand2 { a, b, .. } => self.add_and2(-y, map[a as usize], map[b as usize]),
                FastOp::Or2 { a, b, .. } => self.add_or2(y, map[a as usize], map[b as usize]),
                FastOp::Nor2 { a, b, .. } => self.add_or2(-y, map[a as usize], map[b as usize]),
                FastOp::Xor2 { a, b, .. } => self.add_xor2(y, map[a as usize], map[b as usize]),
                FastOp::Xnor2 { a, b, .. } => self.add_xor2(-y, map[a as usize], map[b as usize]),
                FastOp::And3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b1000_0000);
                }
                FastOp::Nand3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b0111_1111);
                }
                FastOp::Or3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b1111_1110);
                }
                FastOp::Nor3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b0000_0001);
                }
                FastOp::Maj3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b1110_1000);
                }
                FastOp::InvMaj3 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b0001_0111);
                }
                FastOp::Aoi21 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b0000_0111);
                }
                FastOp::Oai21 { a, b, c, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], 0b0001_1111);
                }
                FastOp::Nand4 { a, b, c, d, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize], map[d as usize]], 0x7FFF);
                }
                FastOp::Nor4 { a, b, c, d, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize], map[d as usize]], 0x0001);
                }
                FastOp::Aoi22 { a, b, c, d, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize], map[d as usize]], 0x0777);
                }
                FastOp::MirrorSumN { a, b, c, d, .. } => {
                    // !((a&b&c) | (d&(a|b|c)))
                    let mut tt = 0u64;
                    for m in 0..16 {
                        let va = (m & 1) != 0;
                        let vb = ((m >> 1) & 1) != 0;
                        let vc = ((m >> 2) & 1) != 0;
                        let vd = ((m >> 3) & 1) != 0;
                        let out = !((va && vb && vc) || (vd && (va || vb || vc)));
                        if out {
                            tt |= 1u64 << m;
                        }
                    }
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize], map[d as usize]], tt);
                }
                FastOp::Lut2 { a, b, tt, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize]], tt as u64);
                }
                FastOp::Lut3 { a, b, c, tt, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize]], tt as u64);
                }
                FastOp::Lut4 { a, b, c, d, tt, .. } => {
                    self.add_lut(y, &[map[a as usize], map[b as usize], map[c as usize], map[d as usize]], tt as u64);
                }
                FastOp::Lut6 { ins, n_ins, tt, .. } => {
                    let lits: Vec<Lit> = (0..n_ins as usize).map(|i| map[ins[i] as usize]).collect();
                    self.add_lut(y, &lits, tt);
                }
            }
        }
        map
    }

    /// Solve CNF via DPLL with iterative unit propagation & decision stack.
    /// Returns `Some(assignment)` (`assignment[var] = 1` true, `-1` false) if SAT, `None` if UNSAT!
    pub fn solve(&self, max_decisions: usize) -> SatResult {
        let n = self.num_vars as usize;
        let mut assign = vec![0i8; n + 1]; // 0 = unassigned, 1 = true, -1 = false
        let mut decisions = 0usize;
        match self.dpll(&mut assign, &mut decisions, max_decisions) {
            DpllStatus::Sat => SatResult::Sat { model: assign, decisions },
            DpllStatus::Unsat => SatResult::Unsat { decisions },
            DpllStatus::BudgetExceeded => SatResult::Unknown { decisions },
        }
    }

    fn dpll(&self, assign: &mut [i8], decisions: &mut usize, max_decisions: usize) -> DpllStatus {
        let mut trail: Vec<usize> = Vec::new();
        // Unit propagation loop
        loop {
            let mut propagated = false;
            for cl in &self.clauses {
                let mut sat = false;
                let mut unassigned_lit: Lit = 0;
                let mut unassigned_cnt = 0;
                for &lit in cl {
                    let v = lit.unsigned_abs() as usize;
                    let val = assign[v];
                    if (val == 1 && lit > 0) || (val == -1 && lit < 0) {
                        sat = true;
                        break;
                    } else if val == 0 {
                        unassigned_lit = lit;
                        unassigned_cnt += 1;
                    }
                }
                if sat {
                    continue;
                }
                if unassigned_cnt == 0 {
                    // Conflict -> undo trail
                    for v in trail {
                        assign[v] = 0;
                    }
                    return DpllStatus::Unsat;
                }
                if unassigned_cnt == 1 {
                    let v = unassigned_lit.unsigned_abs() as usize;
                    assign[v] = if unassigned_lit > 0 { 1 } else { -1 };
                    trail.push(v);
                    propagated = true;
                }
            }
            if !propagated {
                break;
            }
        }

        // Choose first unassigned variable from first unsatisfied clause (targeted branching!)
        let mut pick_var = 0usize;
        for cl in &self.clauses {
            let mut sat = false;
            let mut first_un = 0usize;
            for &lit in cl {
                let v = lit.unsigned_abs() as usize;
                let val = assign[v];
                if (val == 1 && lit > 0) || (val == -1 && lit < 0) {
                    sat = true;
                    break;
                } else if val == 0 && first_un == 0 {
                    first_un = v;
                }
            }
            if !sat {
                pick_var = first_un;
                break;
            }
        }

        if pick_var == 0 {
            return DpllStatus::Sat;
        }
        if *decisions >= max_decisions {
            for v in trail {
                assign[v] = 0;
            }
            return DpllStatus::BudgetExceeded;
        }
        *decisions += 1;

        for branch in [1i8, -1i8] {
            assign[pick_var] = branch;
            match self.dpll(assign, decisions, max_decisions) {
                DpllStatus::Sat => return DpllStatus::Sat,
                DpllStatus::BudgetExceeded => {
                    assign[pick_var] = 0;
                    for v in trail {
                        assign[v] = 0;
                    }
                    return DpllStatus::BudgetExceeded;
                }
                DpllStatus::Unsat => {}
            }
        }

        assign[pick_var] = 0;
        for v in trail {
            assign[v] = 0;
        }
        DpllStatus::Unsat
    }

    /// Export standard DIMACS `.cnf` format for external industrial SAT solvers (Kissat / CaDiCaL / Z3).
    pub fn to_dimacs(&self) -> String {
        use std::fmt::Write as _;
        let mut out = format!("p cnf {} {}\n", self.num_vars, self.clauses.len());
        for cl in &self.clauses {
            for &lit in cl {
                let _ = write!(out, "{lit} ");
            }
            out.push_str("0\n");
        }
        out
    }
}

enum DpllStatus {
    Sat,
    Unsat,
    BudgetExceeded,
}

#[derive(Clone, Debug)]
pub enum SatResult {
    /// Mathematically PROVEN equivalent across all `2^N` input combinations!
    Unsat { decisions: usize },
    /// Counterexample found!
    Sat { model: Vec<i8>, decisions: usize },
    /// Decision budget reached.
    Unknown { decisions: usize },
}

/// Formal Equivalence Proof report comparing two transistor circuits (`A` vs `B`) on identical I/O!
#[derive(Clone, Debug)]
pub struct FormalEquivReport {
    pub label: String,
    pub num_inputs: usize,
    pub cnf_vars: u32,
    pub cnf_clauses: usize,
    pub decisions: usize,
    pub proven_equivalent: bool,
    pub counterexample: Option<Vec<bool>>,
}

/// Formally PROVE equivalence between two compiled transistor circuits `comp_a` and `comp_b`
/// by constructing a miter CNF (`OR_i (out_a[i] XOR out_b[i])`) and proving UNSAT!
pub fn prove_combinational_equivalence(
    label: &str,
    comp_a: &CompiledSilicon,
    in_a: &[NetId],
    out_a: &[NetId],
    comp_b: &CompiledSilicon,
    in_b: &[NetId],
    out_b: &[NetId],
) -> FormalEquivReport {
    assert_eq!(in_a.len(), in_b.len());
    assert_eq!(out_a.len(), out_b.len());

    let mut sat = SatSolver::new();
    let shared_in_vars: Vec<Lit> = (0..in_a.len()).map(|_| sat.fresh_var()).collect();
    let pairs_a: Vec<(NetId, Lit)> = in_a.iter().copied().zip(shared_in_vars.iter().copied()).collect();
    let pairs_b: Vec<(NetId, Lit)> = in_b.iter().copied().zip(shared_in_vars.iter().copied()).collect();

    let map_a = sat.encode_circuit(comp_a, &pairs_a);
    let map_b = sat.encode_circuit(comp_b, &pairs_b);

    // Miter: assert AT LEAST ONE output bit differs!
    let mut diffs = Vec::with_capacity(out_a.len());
    for i in 0..out_a.len() {
        let d = sat.fresh_var();
        sat.add_xor2(d, map_a[out_a[i].index()], map_b[out_b[i].index()]);
        diffs.push(d);
    }
    sat.add_clause(diffs);

    let cnf_vars = sat.num_vars;
    let cnf_clauses = sat.clauses.len();
    match sat.solve(200_000) {
        SatResult::Unsat { decisions } => FormalEquivReport {
            label: label.to_string(),
            num_inputs: in_a.len(),
            cnf_vars,
            cnf_clauses,
            decisions,
            proven_equivalent: true,
            counterexample: None,
        },
        SatResult::Sat { model, decisions } => {
            let cex = shared_in_vars
                .iter()
                .map(|&v| model[v as usize] == 1)
                .collect();
            FormalEquivReport {
                label: label.to_string(),
                num_inputs: in_a.len(),
                cnf_vars,
                cnf_clauses,
                decisions,
                proven_equivalent: false,
                counterexample: Some(cex),
            }
        }
        SatResult::Unknown { decisions } => FormalEquivReport {
            label: label.to_string(),
            num_inputs: in_a.len(),
            cnf_vars,
            cnf_clauses,
            decisions,
            proven_equivalent: false,
            counterexample: None,
        },
    }
}
