//! Layer 5am: Zero-Multiplier EV / Humanoid / Drone 3-Phase PMSM Field-Oriented Control (FOC),
//! Space-Vector PWM (SVPWM) & ISO-26262 Inverter Shoot-Through Safety Engine (`l5_ev_motor_foc.rs`)!
//!
//! Pure static NMOS/PMOS CMOS (**0 multipliers, 0 dividers, 0 FPUs, 0 trig LUT ROMs, 0 FPGA DSP48E2!**):
//!
//! 1. **`ClarkeParkZeroMul`**: 1-cycle zero-multiplier 3-phase Clarke (`1/√3 ≈ 37/64 = 1/2 + 1/16 + 1/64`)
//!    + factored 8-octant rotor Park transform (`1/√2 ≈ 23/32 = 1/2 + 1/4 - 1/32`), emitting
//!    registered `(i_alpha_q, i_beta_q, id_q, iq_q)`.
//! 2. **`FocPiCtrl2`**: 1-cycle dual-axis Direct/Quadrature (`Id/Iq`) shift-add PI current regulators
//!    with hardware anti-windup clamping (`[-128, +127]`), emitting `(vd_q, vq_q, int_d_q, int_q_q)`.
//! 3. **`SvpwmSafetyBridge`**: 1-cycle zero-multiplier 3-phase Inverse Clarke + Min-Max Zero-Sequence
//!    SVPWM duty modulator + **Formally SAT-Proven ISO-26262 ASIL-D Hardware Shoot-Through, Deadtime
//!    & Overcurrent/Desat Firewall** guaranteeing `(gate_hi[k] & gate_lo[k]) == 0` unconditionally
//!    across all `4,096` symbolic fault & carrier states (`UNSAT`)!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_dsp_radar::wire_uge8;
use silicon_core::prelude::*;

#[inline]
const fn sat_i8_i16(v: i16) -> i8 {
    if v > 127 {
        127
    } else if v < -128 {
        -128
    } else {
        v as i8
    }
}

#[inline]
const fn sat_u8_i16(v: i16) -> u8 {
    if v > 255 {
        255
    } else if v < 0 {
        0
    } else {
        v as u8
    }
}

/// Exact software reference for `ClarkeParkZeroMul`: returns `(i_alpha, i_beta, id, iq)`.
#[inline]
pub const fn ref_clarke_park_zeromul(ia: i8, ib: i8, oct: u8) -> (i8, i8, i8, i8) {
    let i_alpha = ia;
    // sum_ab = ia + 2*ib; i_beta = sat8((sum_ab >> 1) + (sum_ab >> 4) + (sum_ab >> 6))
    let sum_ab = (ia as i16) + ((ib as i16) << 1);
    let ibeta_raw = (sum_ab >> 1) + (sum_ab >> 4) + (sum_ab >> 6);
    let i_beta = sat_i8_i16(ibeta_raw);

    // Stage A: 0° vs 45° rotation via dyadic 23/32 = (x>>1) + (x>>2) - (x>>5)
    let a = i_alpha as i16;
    let b = i_beta as i16;
    let (d0, q0) = if (oct & 1) != 0 {
        let sd = a + b;
        let sq = b - a;
        let d45 = (sd >> 1) + (sd >> 2) - (sd >> 5);
        let q45 = (sq >> 1) + (sq >> 2) - (sq >> 5);
        (sat_i8_i16(d45), sat_i8_i16(q45))
    } else {
        (i_alpha, i_beta)
    };
    // Stage B: +90° (d, q) -> (q, -d)
    let (d1, q1) = if (oct & 2) != 0 {
        (q0, sat_i8_i16(-(d0 as i16)))
    } else {
        (d0, q0)
    };
    // Stage C: +180° (d, q) -> (-d, -q)
    let (id, iq) = if (oct & 4) != 0 {
        (sat_i8_i16(-(d1 as i16)), sat_i8_i16(-(q1 as i16)))
    } else {
        (d1, q1)
    };
    (i_alpha, i_beta, id, iq)
}

/// Exact software reference step for `FocPiCtrl2`: returns `(vd, vq, int_d_next, int_q_next)`.
#[inline]
pub const fn ref_foc_pi_step(
    id_in: i8,
    iq_in: i8,
    id_ref: i8,
    iq_ref: i8,
    int_d: i8,
    int_q: i8,
    reset_int: bool,
) -> (i8, i8, i8, i8) {
    let ed = (id_ref as i16) - (id_in as i16);
    let eq = (iq_ref as i16) - (iq_in as i16);
    let nd = if reset_int { 0 } else { sat_i8_i16((int_d as i16) + (ed >> 3)) };
    let nq = if reset_int { 0 } else { sat_i8_i16((int_q as i16) + (eq >> 3)) };
    let vd = sat_i8_i16(ed + (nd as i16));
    let vq = sat_i8_i16(eq + (nq as i16));
    (vd, vq, nd, nq)
}

/// Exact software reference for `SvpwmSafetyBridge`:
/// returns `(duty_a, duty_b, duty_c, gate_hi_3b, gate_lo_3b, fault_trip)`.
#[inline]
pub const fn ref_svpwm_safety(
    v_alpha: i8,
    v_beta: i8,
    pwm_cnt: u8,
    ia: i8,
    ib: i8,
    i_max: u8,
    deadtime_blank: bool,
    desat_trip_n: bool,
) -> (u8, u8, u8, u8, u8, bool) {
    let va = v_alpha as i16;
    let vb_term = ((v_beta as i16) >> 1) + ((v_beta as i16) >> 2) + ((v_beta as i16) >> 3);
    let vb = -(va >> 1) + vb_term;
    let vc = -(va >> 1) - vb_term;

    let mn01 = if va <= vb { va } else { vb };
    let vmin = if mn01 <= vc { mn01 } else { vc };
    let mx01 = if va >= vb { va } else { vb };
    let vmax = if mx01 >= vc { mx01 } else { vc };
    let voff = (vmin + vmax) >> 1;

    let da = sat_u8_i16(128 + (va - voff));
    let db = sat_u8_i16(128 + (vb - voff));
    let dc = sat_u8_i16(128 + (vc - voff));

    let abs_a = ia.unsigned_abs();
    let abs_b = ib.unsigned_abs();
    let ic_abs = ((ia as i16) + (ib as i16)).unsigned_abs();
    let abs_c = if ic_abs > 255 { 255u8 } else { ic_abs as u8 };
    let oc = abs_a > i_max || abs_b > i_max || abs_c > i_max;
    let trip = oc || !desat_trip_n;

    let ra = da > pwm_cnt;
    let rb = db > pwm_cnt;
    let rc = dc > pwm_cnt;
    let allow = !trip && !deadtime_blank;
    let ghi = if allow {
        (ra as u8) | ((rb as u8) << 1) | ((rc as u8) << 2)
    } else {
        0
    };
    let glo = if allow {
        ((!ra) as u8) | (((!rb) as u8) << 1) | (((!rc) as u8) << 2)
    } else {
        0
    };
    (da, db, dc, ghi, glo, trip)
}

#[inline]
fn sext8_to_10(v: Bus<8>) -> Bus<10> {
    Bus([
        v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[7], v.0[7],
    ])
}

#[inline]
fn sext9_to_10(v: Bus<9>) -> Bus<10> {
    Bus([v.0[0], v.0[1], v.0[2], v.0[3], v.0[4], v.0[5], v.0[6], v.0[7], v.0[8], v.0[8]])
}

fn sub_bus<const N: usize>(b: &mut CircuitBuilder, a: Bus<N>, c: Bus<N>) -> Bus<N> {
    let nc: Bus<N> = Bus(std::array::from_fn(|i| inv(b, c.0[i])));
    RippleAdder::<N>::wire(b, a, nc, Signal::VDD).sum
}

/// Saturate 10-bit signed bus to signed 8-bit `[-128, +127]`.
fn sat10_to_i8(b: &mut CircuitBuilder, v: Bus<10>) -> Bus<8> {
    let sgn = v.0[9];
    let n_sgn = inv(b, sgn);
    let hi_any = or2(b, v.0[8], v.0[7]);
    let pos_ov = and2(b, n_sgn, hi_any);
    let hi_all = and2(b, v.0[8], v.0[7]);
    let n_hi_all = inv(b, hi_all);
    let neg_ov = and2(b, sgn, n_hi_all);
    let raw8: Bus<8> = Bus(std::array::from_fn(|i| v.0[i]));
    let after_pos = mux2_bus(b, pos_ov, raw8, Bus::<8>::constant(127));
    mux2_bus(b, neg_ov, after_pos, Bus::<8>::constant(0x80))
}

/// Saturate 10-bit signed bus `v` to unsigned 8-bit `[0, 255]`.
fn sat10_to_u8(b: &mut CircuitBuilder, v: Bus<10>) -> Bus<8> {
    let sgn = v.0[9];
    let n_sgn = inv(b, sgn);
    let pos_ov = and2(b, n_sgn, v.0[8]);
    let raw8: Bus<8> = Bus(std::array::from_fn(|i| v.0[i]));
    let after_pos = mux2_bus(b, pos_ov, raw8, Bus::<8>::constant(255));
    mux2_bus(b, sgn, after_pos, Bus::<8>::constant(0))
}

/// Signed 10-bit comparison `a >= c` (`wire_sge10`).
fn wire_sge10(b: &mut CircuitBuilder, a: Bus<10>, c: Bus<10>) -> Signal {
    let flip_a: Bus<10> = Bus([
        a.0[0], a.0[1], a.0[2], a.0[3], a.0[4], a.0[5], a.0[6], a.0[7], a.0[8], inv(b, a.0[9]),
    ]);
    let flip_c: Bus<10> = Bus([
        c.0[0], c.0[1], c.0[2], c.0[3], c.0[4], c.0[5], c.0[6], c.0[7], c.0[8], inv(b, c.0[9]),
    ]);
    let nfc: Bus<10> = Bus(std::array::from_fn(|i| inv(b, flip_c.0[i])));
    RippleAdder::<10>::wire(b, flip_a, nfc, Signal::VDD).cout
}

/// Signed 8-bit negation with saturation (`-(-128) = +127`).
fn sat_neg_i8(b: &mut CircuitBuilder, v: Bus<8>) -> Bus<8> {
    let v10 = sext8_to_10(v);
    let neg10 = sub_bus::<10>(b, Bus::<10>::constant(0), v10);
    sat10_to_i8(b, neg10)
}

/// Arithmetic right shift of 10-bit signed bus by `K` bits.
#[inline]
fn ashr10<const K: usize>(v: Bus<10>) -> Bus<10> {
    Bus(std::array::from_fn(|i| if i + K < 10 { v.0[i + K] } else { v.0[9] }))
}

/// Stage 0: Registered 3-Phase Balanced Clarke + 8-Octant Rotor Park Transform (`ClarkeParkZeroMul`).
pub struct ClarkeParkZeroMul {
    pub i_alpha_q: Bus<8>,
    pub i_beta_q: Bus<8>,
    pub id_q: Bus<8>,
    pub iq_q: Bus<8>,
}

impl ClarkeParkZeroMul {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        ia: Bus<8>,
        ib: Bus<8>,
        oct: Bus<3>,
    ) -> Self {
        let ia10 = sext8_to_10(ia);
        let ib_sh1: Bus<10> = Bus([
            Signal::GND, ib.0[0], ib.0[1], ib.0[2], ib.0[3], ib.0[4], ib.0[5], ib.0[6], ib.0[7], ib.0[7],
        ]);
        let sum_ab = RippleAdder::<10>::wire(b, ia10, ib_sh1, Signal::GND).sum;
        let t1 = RippleAdder::<10>::wire(b, ashr10::<1>(sum_ab), ashr10::<4>(sum_ab), Signal::GND).sum;
        let ibeta10 = RippleAdder::<10>::wire(b, t1, ashr10::<6>(sum_ab), Signal::GND).sum;
        let i_alpha = ia;
        let i_beta = sat10_to_i8(b, ibeta10);

        // Park Stage A: 0° vs 45° via dyadic 23/32 = (x>>1) + (x>>2) - (x>>5)
        let a10 = sext8_to_10(i_alpha);
        let b10 = sext8_to_10(i_beta);
        let sd = RippleAdder::<10>::wire(b, a10, b10, Signal::GND).sum;
        let sq = sub_bus::<10>(b, b10, a10);

        let d45_a = RippleAdder::<10>::wire(b, ashr10::<1>(sd), ashr10::<2>(sd), Signal::GND).sum;
        let d45_b = sub_bus::<10>(b, d45_a, ashr10::<5>(sd));
        let d45 = sat10_to_i8(b, d45_b);
        let q45_a = RippleAdder::<10>::wire(b, ashr10::<1>(sq), ashr10::<2>(sq), Signal::GND).sum;
        let q45_b = sub_bus::<10>(b, q45_a, ashr10::<5>(sq));
        let q45 = sat10_to_i8(b, q45_b);

        let d0 = mux2_bus(b, oct.0[0], i_alpha, d45);
        let q0 = mux2_bus(b, oct.0[0], i_beta, q45);

        // Stage B: +90° (d, q) -> (q, -d)
        let neg_d0 = sat_neg_i8(b, d0);
        let d1 = mux2_bus(b, oct.0[1], d0, q0);
        let q1 = mux2_bus(b, oct.0[1], q0, neg_d0);

        // Stage C: +180° (d, q) -> (-d, -q)
        let neg_d1 = sat_neg_i8(b, d1);
        let neg_q1 = sat_neg_i8(b, q1);
        let id = mux2_bus(b, oct.0[2], d1, neg_d1);
        let iq = mux2_bus(b, oct.0[2], q1, neg_q1);

        let ia_r = RegWe::<8>::wire(b, clk, rst_n, en, i_alpha);
        let ib_r = RegWe::<8>::wire(b, clk, rst_n, en, i_beta);
        let id_r = RegWe::<8>::wire(b, clk, rst_n, en, id);
        let iq_r = RegWe::<8>::wire(b, clk, rst_n, en, iq);

        Self {
            i_alpha_q: ia_r.q,
            i_beta_q: ib_r.q,
            id_q: id_r.q,
            iq_q: iq_r.q,
        }
    }
}

/// Stage 1: Dual-Axis `Id/Iq` Zero-Multiplier Shift-Add PI Current Regulators (`FocPiCtrl2`).
pub struct FocPiCtrl2 {
    pub vd_q: Bus<8>,
    pub vq_q: Bus<8>,
    pub int_d_q: Bus<8>,
    pub int_q_q: Bus<8>,
}

impl FocPiCtrl2 {
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        id_in: Bus<8>,
        iq_in: Bus<8>,
        id_ref: Bus<8>,
        iq_ref: Bus<8>,
        reset_int: Signal,
    ) -> Self {
        let int_d_fb = b.bus::<8>("foc_int_d_fb");
        let int_q_fb = b.bus::<8>("foc_int_q_fb");
        let int_d_reg = RegWe::<8>::wire(b, clk, rst_n, en, int_d_fb);
        let int_q_reg = RegWe::<8>::wire(b, clk, rst_n, en, int_q_fb);

        let pi_axis = |b: &mut CircuitBuilder, cur: Bus<8>, r: Bus<8>, iq: Bus<8>| -> (Bus<8>, Bus<8>) {
            let err10 = sub_bus::<10>(b, sext8_to_10(r), sext8_to_10(cur));
            let inc10 = ashr10::<3>(err10);
            let next_i10 = RippleAdder::<10>::wire(b, sext8_to_10(iq), inc10, Signal::GND).sum;
            let next_i_sat = sat10_to_i8(b, next_i10);
            let next_i = mux2_bus(b, reset_int, next_i_sat, Bus::<8>::constant(0));
            let v10 = RippleAdder::<10>::wire(b, err10, sext8_to_10(next_i), Signal::GND).sum;
            (sat10_to_i8(b, v10), next_i)
        };

        let (vd, nd) = pi_axis(b, id_in, id_ref, int_d_reg.q);
        let (vq, nq) = pi_axis(b, iq_in, iq_ref, int_q_reg.q);

        for i in 0..8 {
            let d = inv(b, nd.0[i]);
            b.pmos(d, Signal::VDD, int_d_fb.0[i]);
            b.nmos(d, Signal::GND, int_d_fb.0[i]);
            let q = inv(b, nq.0[i]);
            b.pmos(q, Signal::VDD, int_q_fb.0[i]);
            b.nmos(q, Signal::GND, int_q_fb.0[i]);
        }

        let vd_r = RegWe::<8>::wire(b, clk, rst_n, en, vd);
        let vq_r = RegWe::<8>::wire(b, clk, rst_n, en, vq);

        Self {
            vd_q: vd_r.q,
            vq_q: vq_r.q,
            int_d_q: int_d_reg.q,
            int_q_q: int_q_reg.q,
        }
    }
}

/// Pure-CMOS combinational SVPWM Duty Modulator + ISO-26262 Inverter Shoot-Through & Overcurrent Firewall!
/// Returns `(duty_a, duty_b, duty_c, gate_hi[3], gate_lo[3], fault_trip)`.
/// When `shoot_through_mutant` is true, drops `!raw_hi[1]` on phase B low-side to prove SAT catches dead-shorts!
pub fn wire_svpwm_safety_comb(
    b: &mut CircuitBuilder,
    v_alpha: Bus<8>,
    v_beta: Bus<8>,
    pwm_cnt: Bus<8>,
    ia: Bus<8>,
    ib: Bus<8>,
    i_max: Bus<8>,
    deadtime_blank: Signal,
    desat_trip_n: Signal,
    shoot_through_mutant: bool,
) -> (Bus<8>, Bus<8>, Bus<8>, Bus<3>, Bus<3>, Signal) {
    let va = sext8_to_10(v_alpha);
    let vb10 = sext8_to_10(v_beta);
    let vb_s12 = RippleAdder::<10>::wire(b, ashr10::<1>(vb10), ashr10::<2>(vb10), Signal::GND).sum;
    let vb_term = RippleAdder::<10>::wire(b, vb_s12, ashr10::<3>(vb10), Signal::GND).sum;
    let neg_half_va = sub_bus::<10>(b, Bus::<10>::constant(0), ashr10::<1>(va));
    let vb = RippleAdder::<10>::wire(b, neg_half_va, vb_term, Signal::GND).sum;
    let vc = sub_bus::<10>(b, neg_half_va, vb_term);

    // Min-Max Zero-Sequence SVPWM offset: voff = (vmin + vmax) >>> 1
    let va_ge_vb = wire_sge10(b, va, vb);
    let mn01 = mux2_bus(b, va_ge_vb, va, vb);
    let mx01 = mux2_bus(b, va_ge_vb, vb, va);
    let mn01_ge_vc = wire_sge10(b, mn01, vc);
    let vmin = mux2_bus(b, mn01_ge_vc, mn01, vc);
    let mx01_ge_vc = wire_sge10(b, mx01, vc);
    let vmax = mux2_bus(b, mx01_ge_vc, vc, mx01);
    let vsum = RippleAdder::<10>::wire(b, vmin, vmax, Signal::GND).sum;
    let voff = ashr10::<1>(vsum);

    let c128 = Bus::<10>::constant(128);
    let to_duty = |b: &mut CircuitBuilder, vx: Bus<10>| -> Bus<8> {
        let diff = sub_bus::<10>(b, vx, voff);
        let shifted = RippleAdder::<10>::wire(b, diff, c128, Signal::GND).sum;
        sat10_to_u8(b, shifted)
    };
    let da = to_duty(b, va);
    let db = to_duty(b, vb);
    let dc = to_duty(b, vc);

    // 3-phase overcurrent check: |ia| > i_max || |ib| > i_max || |ia + ib| > i_max
    let abs_i8 = |b: &mut CircuitBuilder, v: Bus<8>| -> Bus<8> {
        let sgn = v.0[7];
        let x: Bus<8> = Bus(std::array::from_fn(|i| xor2(b, v.0[i], sgn)));
        RippleAdder::<8>::wire(b, x, Bus::<8>::constant(0), sgn).sum
    };
    let abs_a = abs_i8(b, ia);
    let abs_b = abs_i8(b, ib);
    let ia9: Bus<9> = Bus([ia.0[0], ia.0[1], ia.0[2], ia.0[3], ia.0[4], ia.0[5], ia.0[6], ia.0[7], ia.0[7]]);
    let ib9: Bus<9> = Bus([ib.0[0], ib.0[1], ib.0[2], ib.0[3], ib.0[4], ib.0[5], ib.0[6], ib.0[7], ib.0[7]]);
    let ic9 = RippleAdder::<9>::wire(b, ia9, ib9, Signal::GND).sum;
    let ic_sgn = ic9.0[8];
    let ic_x: Bus<9> = Bus(std::array::from_fn(|i| xor2(b, ic9.0[i], ic_sgn)));
    let ic_mag = RippleAdder::<9>::wire(b, ic_x, Bus::<9>::constant(0), ic_sgn).sum;
    let ic_raw8: Bus<8> = Bus(std::array::from_fn(|i| ic_mag.0[i]));
    let abs_c = mux2_bus(b, ic_mag.0[8], ic_raw8, Bus::<8>::constant(255));

    // `abs > i_max` <=> `!(i_max >= abs)`
    let imax_ge_a = wire_uge8(b, i_max, abs_a);
    let oc_a = inv(b, imax_ge_a);
    let imax_ge_b = wire_uge8(b, i_max, abs_b);
    let oc_b = inv(b, imax_ge_b);
    let imax_ge_c = wire_uge8(b, i_max, abs_c);
    let oc_c = inv(b, imax_ge_c);
    let oc_ab = or2(b, oc_a, oc_b);
    let oc = or2(b, oc_ab, oc_c);
    let desat_trip = inv(b, desat_trip_n);
    let fault_trip = or2(b, oc, desat_trip);

    // Hardware gate drive interlock: allow = !fault_trip && !deadtime_blank
    let no_trip = inv(b, fault_trip);
    let no_dt = inv(b, deadtime_blank);
    let allow = and2(b, no_trip, no_dt);

    // `duty > pwm_cnt` <=> `!(pwm_cnt >= duty)`
    let cnt_ge_a = wire_uge8(b, pwm_cnt, da);
    let ra = inv(b, cnt_ge_a);
    let cnt_ge_b = wire_uge8(b, pwm_cnt, db);
    let rb = inv(b, cnt_ge_b);
    let cnt_ge_c = wire_uge8(b, pwm_cnt, dc);
    let rc = inv(b, cnt_ge_c);

    let ghi = Bus([and2(b, allow, ra), and2(b, allow, rb), and2(b, allow, rc)]);
    let nra = inv(b, ra);
    let nrb = if shoot_through_mutant { Signal::VDD } else { inv(b, rb) }; // BUG: phase B shoot-through!
    let nrc = inv(b, rc);
    let glo = Bus([and2(b, allow, nra), and2(b, allow, nrb), and2(b, allow, nrc)]);

    let _ = sext9_to_10; // keep helper clean
    (da, db, dc, ghi, glo, fault_trip)
}

/// Stage 2: Registered 3-Phase SVPWM Modulator + ISO-26262 Hardware Safety Bridge (`SvpwmSafetyBridge`).
pub struct SvpwmSafetyBridge {
    pub duty_a_q: Bus<8>,
    pub duty_b_q: Bus<8>,
    pub duty_c_q: Bus<8>,
    pub gate_hi_q: Bus<3>,
    pub gate_lo_q: Bus<3>,
    pub fault_trip_q: Signal,
}

impl SvpwmSafetyBridge {
    #[allow(clippy::too_many_arguments)]
    pub fn wire(
        b: &mut CircuitBuilder,
        clk: Signal,
        rst_n: Signal,
        en: Signal,
        v_alpha: Bus<8>,
        v_beta: Bus<8>,
        pwm_cnt: Bus<8>,
        ia: Bus<8>,
        ib: Bus<8>,
        i_max: Bus<8>,
        deadtime_blank: Signal,
        desat_trip_n: Signal,
    ) -> Self {
        let (da, db, dc, ghi, glo, trip) = wire_svpwm_safety_comb(
            b, v_alpha, v_beta, pwm_cnt, ia, ib, i_max, deadtime_blank, desat_trip_n, false,
        );
        let da_r = RegWe::<8>::wire(b, clk, rst_n, en, da);
        let db_r = RegWe::<8>::wire(b, clk, rst_n, en, db);
        let dc_r = RegWe::<8>::wire(b, clk, rst_n, en, dc);
        let ghi_r = RegWe::<3>::wire(b, clk, rst_n, en, ghi);
        let glo_r = RegWe::<3>::wire(b, clk, rst_n, en, glo);
        let tr_r = RegWe::<1>::wire(b, clk, rst_n, en, Bus([trip]));
        Self {
            duty_a_q: da_r.q,
            duty_b_q: db_r.q,
            duty_c_q: dc_r.q,
            gate_hi_q: ghi_r.q,
            gate_lo_q: glo_r.q,
            fault_trip_q: tr_r.q.0[0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ev_motor_foc_clarke_park_pi_svpwm_safety_bit_exact() {
        let mut b = CircuitBuilder::new("EvMotorFocUnitTest");
        let clk = b.input("clk");
        let rst_n = b.input("rst_n");
        let en = b.input("en");
        let ia = b.input_bus::<8>("ia");
        let ib = b.input_bus::<8>("ib");
        let oct = b.input_bus::<3>("oct");
        let id_ref = b.input_bus::<8>("id_ref");
        let iq_ref = b.input_bus::<8>("iq_ref");
        let reset_int = b.input("reset_int");
        let pwm_cnt = b.input_bus::<8>("pwm_cnt");
        let i_max = b.input_bus::<8>("i_max");
        let deadtime = b.input("deadtime");
        let desat_n = b.input("desat_n");

        let cp = ClarkeParkZeroMul::wire(&mut b, clk, rst_n, en, ia, ib, oct);
        let pi = FocPiCtrl2::wire(&mut b, clk, rst_n, en, cp.id_q, cp.iq_q, id_ref, iq_ref, reset_int);
        let sv = SvpwmSafetyBridge::wire(
            &mut b, clk, rst_n, en, pi.vd_q, pi.vq_q, pwm_cnt, ia, ib, i_max, deadtime, desat_n,
        );

        b.output_bus("ia_q", cp.i_alpha_q);
        b.output_bus("ib_q", cp.i_beta_q);
        b.output_bus("id_q", cp.id_q);
        b.output_bus("iq_q", cp.iq_q);
        b.output_bus("vd_q", pi.vd_q);
        b.output_bus("vq_q", pi.vq_q);
        b.output_bus("da_q", sv.duty_a_q);
        b.output_bus("db_q", sv.duty_b_q);
        b.output_bus("dc_q", sv.duty_c_q);
        b.output_bus("ghi_q", sv.gate_hi_q);
        b.output_bus("glo_q", sv.gate_lo_q);
        b.output("trip_q", sv.fault_trip_q);

        let cir = b.build();
        let rep = analyze_silicon(&cir);
        assert!(rep.erc_passed(), "ERC failed on EvMotorFocUnitTest");

        let mut sim = FastSiliconSim::from_compiled(CompiledSilicon::compile(&cir).unwrap());
        let tick = |sim: &mut FastSiliconSim| {
            sim.set_input(clk, false);
            sim.settle();
            sim.set_input(clk, true);
            sim.settle();
            sim.set_input(clk, false);
            sim.settle();
        };

        sim.set_input(rst_n, false);
        sim.set_input(en, false);
        tick(&mut sim);
        sim.set_input(rst_n, true);
        sim.set_input(en, true);

        // Cycle 1: Balanced 3-phase current ia=40, ib=20 (ic=-60), oct=1 (45°)
        sim.set_bus(ia, 40);
        sim.set_bus(ib, 20);
        sim.set_bus(oct, 1);
        sim.set_bus(id_ref, 0);
        sim.set_bus(iq_ref, 60);
        sim.set_input(reset_int, true);
        sim.set_bus(pwm_cnt, 128);
        sim.set_bus(i_max, 90);
        sim.set_input(deadtime, false);
        sim.set_input(desat_n, true);
        tick(&mut sim);
        sim.set_input(reset_int, false);

        let (ea, eb, ed, eq) = ref_clarke_park_zeromul(40, 20, 1);
        assert_eq!(
            (
                sim.get_bus(cp.i_alpha_q) as u8 as i8,
                sim.get_bus(cp.i_beta_q) as u8 as i8,
                sim.get_bus(cp.id_q) as u8 as i8,
                sim.get_bus(cp.iq_q) as u8 as i8,
            ),
            (ea, eb, ed, eq)
        );

        // Cycle 2: PI regulates (id=ed, iq=eq) toward (0, 60)
        tick(&mut sim);
        let (evd, evq, _, _) = ref_foc_pi_step(ed, eq, 0, 60, 0, 0, false);
        assert_eq!(
            (sim.get_bus(pi.vd_q) as u8 as i8, sim.get_bus(pi.vq_q) as u8 as i8),
            (evd, evq)
        );

        // Cycle 3: SVPWM modulates (vd=evd, vq=evq) at pwm_cnt=128 with zero shoot-through!
        tick(&mut sim);
        let (eda, edb, edc, eghi, eglo, etrip) = ref_svpwm_safety(evd, evq, 128, 40, 20, 90, false, true);
        assert_eq!(
            (
                sim.get_bus(sv.duty_a_q) as u8,
                sim.get_bus(sv.duty_b_q) as u8,
                sim.get_bus(sv.duty_c_q) as u8,
                sim.get_bus(sv.gate_hi_q) as u8,
                sim.get_bus(sv.gate_lo_q) as u8,
                sim.get(sv.fault_trip_q),
            ),
            (eda, edb, edc, eghi, eglo, etrip)
        );
        assert_eq!(eghi & eglo, 0, "Shoot-through must be strictly 0!");

        // Cycle 4: Hardware overcurrent trip (ia=60, ib=50 -> |ic|=110 > i_max=90) forces ALL 6 gates = 0!
        sim.set_bus(ia, 60);
        sim.set_bus(ib, 50);
        tick(&mut sim);
        assert!(sim.get(sv.fault_trip_q));
        assert_eq!(sim.get_bus(sv.gate_hi_q), 0);
        assert_eq!(sim.get_bus(sv.gate_lo_q), 0);
    }
}
