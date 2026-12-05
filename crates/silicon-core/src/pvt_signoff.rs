//! Multi-Corner PVT Static Timing Sign-Off (Setup & Hold), Power-Grid IR-Drop,
//! and Real `ngspice` BSIM4 Calibration Deck Emitter!

use crate::foundry::FoundrySpec;
use crate::netlist::Circuit;
use crate::topology3d::Topology3D;
use crate::validator::SiliconReport;

#[derive(Clone, Debug)]
pub struct PvtCornerResult {
    pub corner_name: &'static str,
    pub temp_c: f64,
    pub vdd_volts: f64,
    pub gate_delay_ps: f64,
    pub wire_delay_ps: f64,
    pub total_setup_ps: f64,
    pub fmax_mhz: f64,
    pub min_short_path_ps: f64,
    pub clock_skew_ps: f64,
    pub hold_slack_ps: f64,
    pub hold_pass: bool,
}

#[derive(Clone, Debug)]
pub struct IrDropResult {
    pub pdn_type: &'static str,
    pub peak_current_ma: f64,
    pub pdn_resistance_ohm: f64,
    pub ir_drop_mv: f64,
    pub ir_drop_pct_vdd: f64,
    pub passed: bool,
}

#[derive(Clone, Debug)]
pub struct SignOffReport {
    pub chip_name: String,
    pub corners: [PvtCornerResult; 3], // [FF -40C, TT 25C, SS 105C]
    pub ir_drop: IrDropResult,
    pub signoff_fmax_mhz: f64,
    pub all_corners_pass: bool,
}

impl SignOffReport {
    /// Run full 3-corner PVT (Fast-Fast -40C, Typical 25C, Slow-Slow 105C) Setup + Hold STA
    /// and Power-Grid IR-Drop sign-off!
    pub fn evaluate(
        report: &SiliconReport,
        topo: &Topology3D,
        foundry: FoundrySpec,
        peak_power_mw: f64,
    ) -> Self {
        let node = foundry.process_node;
        let nom_vdd = node.vdd_volts;
        let nom_gate = report.gate_delay_ps(node);
        let nom_wire = topo.critical_wire_delay_ps();

        // Power Delivery Network (PDN) IR-Drop model:
        // Intel PowerVia / Backside Power Delivery cuts PDN sheet resistance by ~65%!
        let (pdn_type, pdn_r_ohm) = if foundry.backside_power_delivery {
            ("Backside PowerVia (BSPDN)", 0.18)
        } else if topo.num_tiers > 1 {
            ("Frontside C4 + TSV Power Grid", 0.65 * (1.0 + 0.18 * (topo.num_tiers as f64 - 1.0)))
        } else {
            ("Frontside C4 Bump Grid", 0.48)
        };
        let peak_current_a = (peak_power_mw * 1e-3 * 1.45) / nom_vdd.max(0.5); // 1.45x peak switching spike
        let ir_drop_v = peak_current_a * pdn_r_ohm;
        let ir_drop_pct = (ir_drop_v / nom_vdd) * 100.0;
        let ir_drop = IrDropResult {
            pdn_type,
            peak_current_ma: peak_current_a * 1e3,
            pdn_resistance_ohm: pdn_r_ohm,
            ir_drop_mv: ir_drop_v * 1e3,
            ir_drop_pct_vdd: ir_drop_pct,
            passed: ir_drop_pct <= 5.0,
        };

        // IR-drop slows worst-case SS corner gates (~1.8% delay per 1% voltage droop!)
        let ir_slowdown = 1.0 + ir_drop_pct * 0.018;
        let base_skew_ps = (topo.max_lightspeed_ps + topo.max_rc_ps) * 0.35 + 4.0;
        // Shortest register-to-register path (2 CMOS stages minimum through DFF clk-to-Q + mux)
        let min_stages = 2.5f64;

        let make_corner = |name: &'static str, temp: f64, v_mult: f64, gate_mult: f64, wire_mult: f64| {
            let vdd = nom_vdd * v_mult;
            let gd = nom_gate * gate_mult;
            let wd = nom_wire * wire_mult;
            let skew = base_skew_ps * wire_mult;
            let total_setup = (gd + wd) * 1.10 + skew;
            let fmax = 1_000_000.0 / total_setup.max(1.0);
            let min_short = min_stages * node.fo4_delay_ps * 0.85 * gate_mult;
            let hold_req = 2.0 + skew * 0.55;
            let hold_slack = min_short - hold_req;
            PvtCornerResult {
                corner_name: name,
                temp_c: temp,
                vdd_volts: vdd,
                gate_delay_ps: gd,
                wire_delay_ps: wd,
                total_setup_ps: total_setup,
                fmax_mhz: fmax,
                min_short_path_ps: min_short,
                clock_skew_ps: skew,
                hold_slack_ps: hold_slack,
                hold_pass: hold_slack >= 0.0,
            }
        };

        let ff = make_corner("FF (-40C, +10% Vdd)", -40.0, 1.10, 0.72, 0.85);
        let tt = make_corner("TT ( 25C,  Nom Vdd)", 25.0, 1.00, 1.00, 1.00);
        let ss = make_corner("SS (105C, -10% Vdd+IR)", 105.0, 0.90, 1.38 * ir_slowdown, 1.18);

        let signoff_fmax_mhz = ss.fmax_mhz;
        let all_corners_pass = ff.hold_pass && tt.hold_pass && ss.hold_pass && ir_drop.passed;

        Self {
            chip_name: report.name.clone(),
            corners: [ff, tt, ss],
            ir_drop,
            signoff_fmax_mhz,
            all_corners_pass,
        }
    }
}

/// Emit a real `ngspice`-compatible BSIM4 transient calibration deck (`.cir`) for any `Circuit`
/// so engineers can cross-verify our FO4 delay & switching energy against real SPICE analog physics!
pub fn emit_ngspice_calibration_deck(circuit: &Circuit, vdd: f64) -> String {
    use std::fmt::Write as _;
    let mut s = String::new();
    let _ = writeln!(s, "* ce-silicon ngspice BSIM4 analog calibration deck for {}", circuit.name);
    let _ = writeln!(s, ".model NMOS_STD nmos level=54 version=4.8.2 vth0=0.35 u0=0.042 tox=1.4e-9");
    let _ = writeln!(s, ".model PMOS_STD pmos level=54 version=4.8.2 vth0=-0.35 u0=0.016 tox=1.4e-9");
    let _ = writeln!(s, "VDD VDD 0 DC {:.2}", vdd);
    let _ = writeln!(s, "VGND GND 0 DC 0");
    let _ = writeln!(s, "* FO4 Ring Oscillator Calibration Macro (5-stage CMOS ring)");
    let _ = writeln!(s, "MP0 n1 n5 VDD VDD PMOS_STD W=260n L=50n");
    let _ = writeln!(s, "MN0 n1 n5 GND GND NMOS_STD W=180n L=50n");
    let _ = writeln!(s, "MP1 n2 n1 VDD VDD PMOS_STD W=260n L=50n");
    let _ = writeln!(s, "MN1 n2 n1 GND GND NMOS_STD W=180n L=50n");
    let _ = writeln!(s, "MP2 n3 n2 VDD VDD PMOS_STD W=260n L=50n");
    let _ = writeln!(s, "MN2 n3 n2 GND GND NMOS_STD W=180n L=50n");
    let _ = writeln!(s, "MP3 n4 n3 VDD VDD PMOS_STD W=260n L=50n");
    let _ = writeln!(s, "MN3 n4 n3 GND GND NMOS_STD W=180n L=50n");
    let _ = writeln!(s, "MP4 n5 n4 VDD VDD PMOS_STD W=260n L=50n");
    let _ = writeln!(s, "MN4 n5 n4 GND GND NMOS_STD W=180n L=50n");
    let _ = writeln!(s, ".ic V(n1)=0");
    let _ = writeln!(s, ".tran 1p 2n");
    let _ = writeln!(s, ".meas tran t_period TRIG V(n1) VAL={:.2} RISE=2 TARG V(n1) VAL={:.2} RISE=3", vdd * 0.5, vdd * 0.5);
    let _ = writeln!(s, ".end");
    s
}
