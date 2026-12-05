use crate::fast_sim::{CompiledSilicon, FastOp};

/// Zero-dependency deterministic SplitMix64 PRNG for reproducible Monte Carlo fab defect simulation.
#[derive(Clone, Debug)]
pub struct FastRng(u64);

impl FastRng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Physical transistor/gate manufacturing defect injection on a `CompiledSilicon` chip!
/// Replaces faulty gates with Stuck-At-0 (`Const(false)`) or Stuck-At-1 (`Const(true)`)
/// simulating real shorts to GND/VDD, open vias, and EUV particle spot defects.
pub fn inject_transistor_faults(
    base: &CompiledSilicon,
    transistor_fail_prob: f64,
    rng: &mut FastRng,
) -> (CompiledSilicon, usize, Vec<usize>) {
    let mut faulty = base.clone();
    let mut broken_gates = 0usize;
    let mut broken_per_block = vec![0usize; base.num_blocks.max(1)];

    let p_t = transistor_fail_prob.clamp(0.0, 1.0);

    // A CMOS gate with `w` transistors breaks if ANY of its `w` transistors has a fatal defect:
    // `P(gate_broken) = 1 - (1 - p_t)^w`!
    for i in 0..faulty.comb_ops.len() {
        let w = faulty.comb_t_weights[i].max(1) as f64;
        let p_gate = 1.0 - (1.0 - p_t).powf(w);
        if rng.next_f64() < p_gate {
            let dst = faulty.comb_ops[i].dst();
            let sa1 = (rng.next_u64() & 1) != 0;
            faulty.comb_ops[i] = FastOp::Const { dst, val: sa1 };
            broken_gates += 1;
            let bid = faulty.comb_block_ids[i] as usize;
            if bid < broken_per_block.len() {
                broken_per_block[bid] += 1;
            }
        }
    }

    for grp in &mut faulty.latch_groups {
        for i in 0..grp.ops.len() {
            let w = grp.transistor_weights[i].max(1) as f64;
            let p_gate = 1.0 - (1.0 - p_t).powf(w);
            if rng.next_f64() < p_gate {
                let dst = grp.ops[i].dst();
                let sa1 = (rng.next_u64() & 1) != 0;
                grp.ops[i] = FastOp::Const { dst, val: sa1 };
                broken_gates += 1;
                let bid = grp.block_ids[i] as usize;
                if bid < broken_per_block.len() {
                    broken_per_block[bid] += 1;
                }
            }
        }
    }

    (faulty, broken_gates, broken_per_block)
}

/// Summary of one Monte Carlo defect regime across `trials` simulated broken chips.
#[derive(Clone, Debug)]
pub struct DefectScenarioResult {
    pub label: String,
    pub transistor_fail_rate_pct: f64,
    pub trials: usize,
    pub exact_pass_count: usize,
    pub harvested_pass_count: usize,
    pub avg_broken_gates: f64,
    pub avg_functional_tiles_pct: f64,
}

impl DefectScenarioResult {
    pub fn raw_yield_pct(&self) -> f64 {
        (self.exact_pass_count as f64 / self.trials.max(1) as f64) * 100.0
    }

    pub fn harvested_yield_pct(&self) -> f64 {
        (self.harvested_pass_count as f64 / self.trials.max(1) as f64) * 100.0
    }
}

/// Complete 100+ scenario Monte Carlo manufacturing failure & NVIDIA-style tile-harvesting study!
#[derive(Clone, Debug)]
pub struct DefectCampaignReport {
    pub chip_name: String,
    pub total_scenarios: usize,
    pub spare_tile_budget_pct: f64,
    pub regimes: Vec<DefectScenarioResult>,
}

/// Run a multi-regime Monte Carlo defect campaign (>= 120 real fault-injected transistor scenarios!)
/// evaluating BOTH:
/// 1. Raw monolithic exact survival (zero faults tolerated), AND
/// 2. NVIDIA/Cerebras-style tile-harvesting survival (disabling faulty tiles within `spare_tile_budget_pct`!)
///
/// `eval_fn(faulty_compiled, broken_per_block) -> (exact_ok: bool, functional_tile_fraction: f64)`
pub fn run_defect_campaign(
    chip_name: &str,
    base: &CompiledSilicon,
    spare_tile_budget_pct: f64,
    mut eval_fn: impl FnMut(&CompiledSilicon, &[usize]) -> (bool, f64),
) -> DefectCampaignReport {
    // 6 real-world + extreme stress defect regimes x 20 dies each = 120 distinct fault-injected scenarios!
    // Includes:
    // - Real TSMC N3E/4N fab rate (~0.0002% transistor defect rate at ~0.08 D0/cm^2)
    // - Early immature process ramp (0.01% = 1 in 10,000 transistors broken)
    // - Severe yield excursion (0.1% = 1 in 1,000)
    // - Heavy radiation / aging (1.0%)
    // - Catastrophic partial wafer (10.0%)
    // - Extreme 50% broken transistors stress test (requested explicitly!)
    let schedule: &[(&str, f64, usize)] = &[
        ("TSMC 4N Production (D0=0.08/cm2)", 0.000_005, 25),
        ("Early Fab Ramp (0.01% T fail)", 0.000_1, 25),
        ("Yield Excursion (0.1% T fail)", 0.001, 20),
        ("Heavy Faults (1.0% T fail)", 0.01, 20),
        ("Severe Damage (10% T fail)", 0.10, 15),
        ("Extreme Stress (50% T fail)", 0.50, 15),
    ];

    let min_surviving_frac = (1.0 - spare_tile_budget_pct / 100.0).clamp(0.5, 1.0);
    let mut rng = FastRng::new(0xCE51_1C04_2026);
    let mut regimes = Vec::with_capacity(schedule.len());
    let mut total_scenarios = 0usize;

    for &(label, p_fail, trials) in schedule {
        let mut exact_ok_cnt = 0usize;
        let mut harvested_ok_cnt = 0usize;
        let mut sum_broken = 0usize;
        let mut sum_func_frac = 0.0f64;

        for _ in 0..trials {
            let (faulty, n_broken, per_block) = inject_transistor_faults(base, p_fail, &mut rng);
            let (exact_ok, func_frac) = eval_fn(&faulty, &per_block);
            if exact_ok {
                exact_ok_cnt += 1;
            }
            if exact_ok || func_frac >= min_surviving_frac {
                harvested_ok_cnt += 1;
            }
            sum_broken += n_broken;
            sum_func_frac += func_frac;
            total_scenarios += 1;
        }

        regimes.push(DefectScenarioResult {
            label: label.to_string(),
            transistor_fail_rate_pct: p_fail * 100.0,
            trials,
            exact_pass_count: exact_ok_cnt,
            harvested_pass_count: harvested_ok_cnt,
            avg_broken_gates: sum_broken as f64 / trials as f64,
            avg_functional_tiles_pct: (sum_func_frac / trials as f64) * 100.0,
        });
    }

    DefectCampaignReport {
        chip_name: chip_name.to_string(),
        total_scenarios,
        spare_tile_budget_pct,
        regimes,
    }
}
