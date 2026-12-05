//! Layer 1: Compile-Time-Typed Multi-Bit Bus Datapath Components built recursively from Layer 0!

use crate::l0_cmos::{and2, dff_7474, dff_we_7474, inv, mux2_with_inv, nor4, or2};
use silicon_core::prelude::*;

silicon_module! {
    /// Compile-time width-safe 2:1 Bus Multiplexer (`Bus<W>, Bus<W> -> Bus<W>`).
    pub module Mux2Bus<const W: usize> (name = "mux2_bus") {
        inputs Mux2BusIn { sel: Signal, d0: Bus<W>, d1: Bus<W> }
        outputs Mux2BusOut { y: Bus<W> }
        build(cir, inp) {
            let sel_n = inv(cir, inp.sel);
            let y = Bus::from_fn(|i| mux2_with_inv(cir, inp.sel, sel_n, inp.d0.0[i], inp.d1.0[i]));
            Mux2BusOut { y }
        }
    }
}

pub fn mux2_bus<const W: usize>(
    b: &mut CircuitBuilder,
    sel: Signal,
    d0: Bus<W>,
    d1: Bus<W>,
) -> Bus<W> {
    let sel_n = inv(b, sel);
    Bus::from_fn(|i| mux2_with_inv(b, sel, sel_n, d0.0[i], d1.0[i]))
}

pub fn mux4_bus<const W: usize>(
    b: &mut CircuitBuilder,
    sel: Bus<2>,
    d: [Bus<W>; 4],
) -> Bus<W> {
    let m0 = mux2_bus(b, sel.bit::<0>(), d[0], d[1]);
    let m1 = mux2_bus(b, sel.bit::<0>(), d[2], d[3]);
    mux2_bus(b, sel.bit::<1>(), m0, m1)
}

pub fn mux8_bus<const W: usize>(
    b: &mut CircuitBuilder,
    sel: Bus<3>,
    d: [Bus<W>; 8],
) -> Bus<W> {
    let lo_sel = sel.slice::<0, 2>();
    let m0 = mux4_bus(b, lo_sel, [d[0], d[1], d[2], d[3]]);
    let m1 = mux4_bus(b, lo_sel, [d[4], d[5], d[6], d[7]]);
    mux2_bus(b, sel.bit::<2>(), m0, m1)
}

pub fn mux16_bus<const W: usize>(
    b: &mut CircuitBuilder,
    sel: Bus<4>,
    d: [Bus<W>; 16],
) -> Bus<W> {
    let lo_sel = sel.slice::<0, 3>();
    let m0 = mux8_bus(b, lo_sel, std::array::from_fn(|i| d[i]));
    let m1 = mux8_bus(b, lo_sel, std::array::from_fn(|i| d[i + 8]));
    mux2_bus(b, sel.bit::<3>(), m0, m1)
}

pub fn mux32_bus<const W: usize>(
    b: &mut CircuitBuilder,
    sel: Bus<5>,
    d: &[Bus<W>; 32],
) -> Bus<W> {
    let lo_sel = sel.slice::<0, 4>();
    let m0 = mux16_bus(b, lo_sel, std::array::from_fn(|i| d[i]));
    let m1 = mux16_bus(b, lo_sel, std::array::from_fn(|i| d[i + 16]));
    mux2_bus(b, sel.bit::<4>(), m0, m1)
}

silicon_module! {
    /// 2-to-4 One-Hot CMOS Decoder (`Bus<2> -> Bus<4>`).
    pub module Decoder2 (name = "decoder2") {
        inputs Decoder2In { addr: Bus<2> }
        outputs Decoder2Out { one_hot: Bus<4> }
        build(cir, inp) {
            let s0 = inp.addr.bit::<0>();
            let s1 = inp.addr.bit::<1>();
            let s0_n = inv(cir, s0);
            let s1_n = inv(cir, s1);
            let one_hot = Bus::new([
                and2(cir, s0_n, s1_n),
                and2(cir, s0, s1_n),
                and2(cir, s0_n, s1),
                and2(cir, s0, s1),
            ]);
            Decoder2Out { one_hot }
        }
    }
}

silicon_module! {
    /// Hierarchical 4-to-16 One-Hot CMOS Decoder (`Bus<4> -> Bus<16>`), built from two `Decoder2`s!
    pub module Decoder4 (name = "decoder4") {
        inputs Decoder4In { addr: Bus<4> }
        outputs Decoder4Out { one_hot: Bus<16> }
        build(cir, inp) {
            let lo = Decoder2::wire(cir, inp.addr.slice::<0, 2>()).one_hot;
            let hi = Decoder2::wire(cir, inp.addr.slice::<2, 2>()).one_hot;
            let mut out = [Signal::GND; 16];
            for h in 0..4 {
                for l in 0..4 {
                    out[h * 4 + l] = and2(cir, lo.0[l], hi.0[h]);
                }
            }
            Decoder4Out { one_hot: Bus::new(out) }
        }
    }
}

silicon_module! {
    /// Compile-time width-safe synchronous N-bit Register built from real 32T 7474 DFFs.
    pub module Reg<const W: usize> (name = "reg") {
        inputs RegIn { clk: Signal, rst_n: Signal, d: Bus<W> }
        outputs RegOut { q: Bus<W> }
        build(cir, inp) {
            let q = Bus::from_fn(|i| dff_7474(cir, inp.clk, inp.rst_n, inp.d.0[i]).0);
            RegOut { q }
        }
    }
}

silicon_module! {
    /// Compile-time width-safe synchronous N-bit Register with Write Enable (`we`).
    pub module RegWe<const W: usize> (name = "reg_we") {
        inputs RegWeIn { clk: Signal, rst_n: Signal, we: Signal, d: Bus<W> }
        outputs RegWeOut { q: Bus<W> }
        build(cir, inp) {
            let we_n = inv(cir, inp.we);
            let q = Bus::from_fn(|i| dff_we_7474(cir, inp.clk, inp.rst_n, inp.we, we_n, inp.d.0[i]));
            RegWeOut { q }
        }
    }
}

/// Balanced O(log2 W) tree bus-wide zero detector (`y = 1` iff every bit of `bus` is 0).
/// Keeps 64-bit zero-flag depth at ~6 stages instead of 128 linear stages!
pub fn is_zero<const W: usize>(b: &mut CircuitBuilder, bus: Bus<W>) -> Signal {
    if W == 8 {
        let lo = nor4(b, bus.0[0], bus.0[1], bus.0[2], bus.0[3]);
        let hi = nor4(b, bus.0[4], bus.0[5], bus.0[6], bus.0[7]);
        return and2(b, lo, hi);
    }
    let mut layer: Vec<Signal> = bus.0.to_vec();
    while layer.len() > 1 {
        let mut next = Vec::with_capacity((layer.len() + 1) / 2);
        let mut i = 0;
        while i + 1 < layer.len() {
            next.push(or2(b, layer[i], layer[i + 1]));
            i += 2;
        }
        if i < layer.len() {
            next.push(layer[i]);
        }
        layer = next;
    }
    inv(b, layer[0])
}

/// 16-bit Logical CMOS Barrel Shifter (4-stage mux tree, shift by `0..15` bits).
pub fn barrel_shift_16(
    b: &mut CircuitBuilder,
    a: Bus<16>,
    shamt: Bus<4>,
    right: bool,
) -> Bus<16> {
    let mut cur = a;
    for stage in 0..4 {
        let shift = 1usize << stage;
        let sel = shamt.0[stage];
        let sel_n = inv(b, sel);
        cur = Bus::from_fn(|i| {
            let shifted = if right {
                if i + shift < 16 {
                    cur.0[i + shift]
                } else {
                    Signal::GND
                }
            } else if i >= shift {
                cur.0[i - shift]
            } else {
                Signal::GND
            };
            mux2_with_inv(b, sel, sel_n, cur.0[i], shifted)
        });
    }
    cur
}

/// Bus-wide equality comparator (`y = 1` iff `a == b`), built from 10T XNOR2 + AND tree.
pub fn bus_eq<const W: usize>(b: &mut CircuitBuilder, a: Bus<W>, c: Bus<W>) -> Signal {
    let mut acc = crate::l0_cmos::xnor2(b, a.0[0], c.0[0]);
    for i in 1..W {
        let eq_i = crate::l0_cmos::xnor2(b, a.0[i], c.0[i]);
        acc = and2(b, acc, eq_i);
    }
    acc
}

/// 8-bit Logical CMOS Barrel Shifter (3-stage mux tree, shift by `0..7` bits).
pub fn barrel_shift_8(
    b: &mut CircuitBuilder,
    a: Bus<8>,
    shamt: Bus<3>,
    right: bool,
) -> Bus<8> {
    let mut cur = a;
    for stage in 0..3 {
        let shift = 1usize << stage;
        let sel = shamt.0[stage];
        let sel_n = inv(b, sel);
        cur = Bus::from_fn(|i| {
            let shifted = if right {
                if i + shift < 8 {
                    cur.0[i + shift]
                } else {
                    Signal::GND
                }
            } else if i >= shift {
                cur.0[i - shift]
            } else {
                Signal::GND
            };
            mux2_with_inv(b, sel, sel_n, cur.0[i], shifted)
        });
    }
    cur
}
