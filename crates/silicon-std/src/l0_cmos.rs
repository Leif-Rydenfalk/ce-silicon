//! Layer 0: Real NMOS/PMOS Transistor Standard Cells.
//! Every cell in this layer is constructed directly from physical PMOS & NMOS MOSFETs.

use silicon_core::prelude::*;

silicon_module! {
    /// 2T Static CMOS Inverter: `y = !a`
    pub module Inv (name = "inv") {
        inputs InvIn { a: Signal }
        outputs InvOut { y: Signal }
        build(b, inp) {
            let y = b.anon_signal();
            b.pmos(inp.a, Signal::VDD, y);
            b.nmos(inp.a, Signal::GND, y);
            InvOut { y }
        }
    }
}

silicon_module! {
    /// 4T Static CMOS 2-input NAND: `y = !(a & b)`
    pub module Nand2 (name = "nand2") {
        inputs Nand2In { a: Signal, b: Signal }
        outputs Nand2Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let mid = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, y);
            cir.pmos(inp.b, Signal::VDD, y);
            cir.nmos(inp.a, mid, y);
            cir.nmos(inp.b, Signal::GND, mid);
            Nand2Out { y }
        }
    }
}

silicon_module! {
    /// 6T Static CMOS 3-input NAND: `y = !(a & b & c)`
    pub module Nand3 (name = "nand3") {
        inputs Nand3In { a: Signal, b: Signal, c: Signal }
        outputs Nand3Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let m1 = cir.anon_signal();
            let m2 = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, y);
            cir.pmos(inp.b, Signal::VDD, y);
            cir.pmos(inp.c, Signal::VDD, y);
            cir.nmos(inp.a, m1, y);
            cir.nmos(inp.b, m2, m1);
            cir.nmos(inp.c, Signal::GND, m2);
            Nand3Out { y }
        }
    }
}

silicon_module! {
    /// 8T Static CMOS 4-input NAND: `y = !(a & b & c & d)`
    pub module Nand4 (name = "nand4") {
        inputs Nand4In { a: Signal, b: Signal, c: Signal, d: Signal }
        outputs Nand4Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let m1 = cir.anon_signal();
            let m2 = cir.anon_signal();
            let m3 = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, y);
            cir.pmos(inp.b, Signal::VDD, y);
            cir.pmos(inp.c, Signal::VDD, y);
            cir.pmos(inp.d, Signal::VDD, y);
            cir.nmos(inp.a, m1, y);
            cir.nmos(inp.b, m2, m1);
            cir.nmos(inp.c, m3, m2);
            cir.nmos(inp.d, Signal::GND, m3);
            Nand4Out { y }
        }
    }
}

silicon_module! {
    /// 4T Static CMOS 2-input NOR: `y = !(a | b)`
    pub module Nor2 (name = "nor2") {
        inputs Nor2In { a: Signal, b: Signal }
        outputs Nor2Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let mid = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, mid);
            cir.pmos(inp.b, mid, y);
            cir.nmos(inp.a, Signal::GND, y);
            cir.nmos(inp.b, Signal::GND, y);
            Nor2Out { y }
        }
    }
}

silicon_module! {
    /// 6T Static CMOS 3-input NOR: `y = !(a | b | c)`
    pub module Nor3 (name = "nor3") {
        inputs Nor3In { a: Signal, b: Signal, c: Signal }
        outputs Nor3Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let m1 = cir.anon_signal();
            let m2 = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, m1);
            cir.pmos(inp.b, m1, m2);
            cir.pmos(inp.c, m2, y);
            cir.nmos(inp.a, Signal::GND, y);
            cir.nmos(inp.b, Signal::GND, y);
            cir.nmos(inp.c, Signal::GND, y);
            Nor3Out { y }
        }
    }
}

silicon_module! {
    /// 8T Static CMOS 4-input NOR: `y = !(a | b | c | d)`
    pub module Nor4 (name = "nor4") {
        inputs Nor4In { a: Signal, b: Signal, c: Signal, d: Signal }
        outputs Nor4Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let m1 = cir.anon_signal();
            let m2 = cir.anon_signal();
            let m3 = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, m1);
            cir.pmos(inp.b, m1, m2);
            cir.pmos(inp.c, m2, m3);
            cir.pmos(inp.d, m3, y);
            cir.nmos(inp.a, Signal::GND, y);
            cir.nmos(inp.b, Signal::GND, y);
            cir.nmos(inp.c, Signal::GND, y);
            cir.nmos(inp.d, Signal::GND, y);
            Nor4Out { y }
        }
    }
}

silicon_module! {
    /// 6T Static CMOS AOI21 compound gate: `y = !((a & b) | c)`
    pub module Aoi21 (name = "aoi21") {
        inputs Aoi21In { a: Signal, b: Signal, c: Signal }
        outputs Aoi21Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let p_mid = cir.anon_signal();
            let n_mid = cir.anon_signal();
            // Pull-up: (PMOS(a) || PMOS(b)) in series with PMOS(c)
            cir.pmos(inp.a, Signal::VDD, p_mid);
            cir.pmos(inp.b, Signal::VDD, p_mid);
            cir.pmos(inp.c, p_mid, y);
            // Pull-down: (NMOS(a) - NMOS(b)) || NMOS(c)
            cir.nmos(inp.a, n_mid, y);
            cir.nmos(inp.b, Signal::GND, n_mid);
            cir.nmos(inp.c, Signal::GND, y);
            Aoi21Out { y }
        }
    }
}

silicon_module! {
    /// 6T Static CMOS OAI21 compound gate: `y = !((a | b) & c)`
    pub module Oai21 (name = "oai21") {
        inputs Oai21In { a: Signal, b: Signal, c: Signal }
        outputs Oai21Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let p_mid = cir.anon_signal();
            let n_mid = cir.anon_signal();
            // Pull-up: (PMOS(a) - PMOS(b)) || PMOS(c)
            cir.pmos(inp.a, Signal::VDD, p_mid);
            cir.pmos(inp.b, p_mid, y);
            cir.pmos(inp.c, Signal::VDD, y);
            // Pull-down: (NMOS(a) || NMOS(b)) in series with NMOS(c)
            cir.nmos(inp.c, n_mid, y);
            cir.nmos(inp.a, Signal::GND, n_mid);
            cir.nmos(inp.b, Signal::GND, n_mid);
            Oai21Out { y }
        }
    }
}

silicon_module! {
    /// 8T Static CMOS AOI22 compound gate: `y = !((a & b) | (c & d))`
    pub module Aoi22 (name = "aoi22") {
        inputs Aoi22In { a: Signal, b: Signal, c: Signal, d: Signal }
        outputs Aoi22Out { y: Signal }
        build(cir, inp) {
            let y = cir.anon_signal();
            let p_mid = cir.anon_signal();
            let n1 = cir.anon_signal();
            let n2 = cir.anon_signal();
            cir.pmos(inp.a, Signal::VDD, p_mid);
            cir.pmos(inp.b, Signal::VDD, p_mid);
            cir.pmos(inp.c, p_mid, y);
            cir.pmos(inp.d, p_mid, y);
            cir.nmos(inp.a, n1, y);
            cir.nmos(inp.b, Signal::GND, n1);
            cir.nmos(inp.c, n2, y);
            cir.nmos(inp.d, Signal::GND, n2);
            Aoi22Out { y }
        }
    }
}

// --- Composed basic gates built strictly from Layer 0 primitives! ---

#[inline]
pub fn inv(b: &mut CircuitBuilder, a: Signal) -> Signal {
    let y = b.anon_signal();
    b.pmos(a, Signal::VDD, y);
    b.nmos(a, Signal::GND, y);
    y
}

#[inline]
pub fn nand2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let y = b.anon_signal();
    let mid = b.anon_signal();
    b.pmos(a, Signal::VDD, y);
    b.pmos(c, Signal::VDD, y);
    b.nmos(a, mid, y);
    b.nmos(c, Signal::GND, mid);
    y
}

#[inline]
pub fn nand3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let y = b.anon_signal();
    let m1 = b.anon_signal();
    let m2 = b.anon_signal();
    b.pmos(a, Signal::VDD, y);
    b.pmos(c, Signal::VDD, y);
    b.pmos(d, Signal::VDD, y);
    b.nmos(a, m1, y);
    b.nmos(c, m2, m1);
    b.nmos(d, Signal::GND, m2);
    y
}

#[inline]
pub fn nor2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let y = b.anon_signal();
    let mid = b.anon_signal();
    b.pmos(a, Signal::VDD, mid);
    b.pmos(c, mid, y);
    b.nmos(a, Signal::GND, y);
    b.nmos(c, Signal::GND, y);
    y
}

#[inline]
pub fn nor3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let y = b.anon_signal();
    let m1 = b.anon_signal();
    let m2 = b.anon_signal();
    b.pmos(a, Signal::VDD, m1);
    b.pmos(c, m1, m2);
    b.pmos(d, m2, y);
    b.nmos(a, Signal::GND, y);
    b.nmos(c, Signal::GND, y);
    b.nmos(d, Signal::GND, y);
    y
}

#[inline]
pub fn nor4(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal, e: Signal) -> Signal {
    let y = b.anon_signal();
    let m1 = b.anon_signal();
    let m2 = b.anon_signal();
    let m3 = b.anon_signal();
    b.pmos(a, Signal::VDD, m1);
    b.pmos(c, m1, m2);
    b.pmos(d, m2, m3);
    b.pmos(e, m3, y);
    b.nmos(a, Signal::GND, y);
    b.nmos(c, Signal::GND, y);
    b.nmos(d, Signal::GND, y);
    b.nmos(e, Signal::GND, y);
    y
}

#[inline]
pub fn aoi21(b: &mut CircuitBuilder, a: Signal, bb: Signal, c: Signal) -> Signal {
    let y = b.anon_signal();
    let p_mid = b.anon_signal();
    let n_mid = b.anon_signal();
    b.pmos(a, Signal::VDD, p_mid);
    b.pmos(bb, Signal::VDD, p_mid);
    b.pmos(c, p_mid, y);
    b.nmos(a, n_mid, y);
    b.nmos(bb, Signal::GND, n_mid);
    b.nmos(c, Signal::GND, y);
    y
}

#[inline]
pub fn oai21(b: &mut CircuitBuilder, a: Signal, bb: Signal, c: Signal) -> Signal {
    let y = b.anon_signal();
    let p_mid = b.anon_signal();
    let n_mid = b.anon_signal();
    b.pmos(a, Signal::VDD, p_mid);
    b.pmos(bb, p_mid, y);
    b.pmos(c, Signal::VDD, y);
    b.nmos(c, n_mid, y);
    b.nmos(a, Signal::GND, n_mid);
    b.nmos(bb, Signal::GND, n_mid);
    y
}

#[inline]
pub fn aoi22(b: &mut CircuitBuilder, a: Signal, bb: Signal, c: Signal, d: Signal) -> Signal {
    let y = b.anon_signal();
    let p_mid = b.anon_signal();
    let n1 = b.anon_signal();
    let n2 = b.anon_signal();
    b.pmos(a, Signal::VDD, p_mid);
    b.pmos(bb, Signal::VDD, p_mid);
    b.pmos(c, p_mid, y);
    b.pmos(d, p_mid, y);
    b.nmos(a, n1, y);
    b.nmos(bb, Signal::GND, n1);
    b.nmos(c, n2, y);
    b.nmos(d, Signal::GND, n2);
    y
}

#[inline]
pub fn and2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let n = nand2(b, a, c);
    inv(b, n)
}

#[inline]
pub fn and3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let n = nand3(b, a, c, d);
    inv(b, n)
}

#[inline]
pub fn or2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let n = nor2(b, a, c);
    inv(b, n)
}

#[inline]
pub fn or3(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal) -> Signal {
    let n = nor3(b, a, c, d);
    inv(b, n)
}

#[inline]
pub fn or4(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal, e: Signal) -> Signal {
    let n = nor4(b, a, c, d, e);
    inv(b, n)
}

/// 10T Static CMOS XOR2 (`NOR2` + `AOI21`): `y = !((a & b) | !(a | b)) = a ^ b`.
/// 100% independently complementary for ALL 2^k CCC inputs — zero floating/contention states!
#[inline]
pub fn xor2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let nor_ac = nor2(b, a, c);
    aoi21(b, a, c, nor_ac)
}

/// 10T Static CMOS XNOR2 (`NAND2` + `OAI21`): `y = !((a | b) & !(a & b)) = !(a ^ b)`.
#[inline]
pub fn xnor2(b: &mut CircuitBuilder, a: Signal, c: Signal) -> Signal {
    let nand_ac = nand2(b, a, c);
    oai21(b, a, c, nand_ac)
}

#[inline]
pub fn mux2_with_inv(
    b: &mut CircuitBuilder,
    sel: Signal,
    sel_n: Signal,
    d0: Signal,
    d1: Signal,
) -> Signal {
    let y_n = aoi22(b, d0, sel_n, d1, sel);
    inv(b, y_n)
}

#[inline]
pub fn mux2(b: &mut CircuitBuilder, sel: Signal, d0: Signal, d1: Signal) -> Signal {
    let sel_n = inv(b, sel);
    mux2_with_inv(b, sel, sel_n, d0, d1)
}

silicon_module! {
    /// 16T CMOS Half Adder (`Xor2` + `And2`).
    pub module HalfAdder (name = "half_adder") {
        inputs HalfAdderIn { a: Signal, b: Signal }
        outputs HalfAdderOut { sum: Signal, carry: Signal }
        build(cir, inp) {
            let sum = xor2(cir, inp.a, inp.b);
            let carry = and2(cir, inp.a, inp.b);
            HalfAdderOut { sum, carry }
        }
    }
}

silicon_module! {
    /// Classic 28-Transistor Static CMOS Mirror Full Adder.
    /// Exact silicon topology used in real ASIC standard-cell libraries (zero contention, 2-stage carry).
    pub module MirrorFullAdder (name = "mirror_fa_28t") {
        inputs MirrorFaIn { a: Signal, b: Signal, cin: Signal }
        outputs MirrorFaOut { sum: Signal, cout: Signal }
        build(cir, inp) {
            let (sum, cout) = mirror_full_adder(cir, inp.a, inp.b, inp.cin);
            MirrorFaOut { sum, cout }
        }
    }
}

/// Inline 28T CMOS Mirror Full Adder (keeps flat scope for tight floorplanning inside adders/multipliers).
pub fn mirror_full_adder(
    b: &mut CircuitBuilder,
    a: Signal,
    bb: Signal,
    cin: Signal,
) -> (Signal, Signal) {
    // Stage 1: CO_N = !(A*B + Cin*(A + B)) [10T]
    let co_n = b.anon_signal();
    let p_ab = b.anon_signal();
    let p_cin = b.anon_signal();
    let n_ab = b.anon_signal();
    let n_cin = b.anon_signal();

    b.pmos(a, Signal::VDD, p_ab);
    b.pmos(bb, p_ab, co_n);
    b.pmos(a, Signal::VDD, p_cin);
    b.pmos(bb, Signal::VDD, p_cin);
    b.pmos(cin, p_cin, co_n);

    b.nmos(a, n_ab, co_n);
    b.nmos(bb, Signal::GND, n_ab);
    b.nmos(cin, n_cin, co_n);
    b.nmos(a, Signal::GND, n_cin);
    b.nmos(bb, Signal::GND, n_cin);

    // Stage 2: S_N = !(A*B*Cin + CO_N*(A + B + Cin)) [14T]
    let s_n = b.anon_signal();
    let p_s1 = b.anon_signal();
    let p_s2 = b.anon_signal();
    let p_or = b.anon_signal();
    let n_s1 = b.anon_signal();
    let n_s2 = b.anon_signal();
    let n_or = b.anon_signal();

    b.pmos(a, Signal::VDD, p_s1);
    b.pmos(bb, p_s1, p_s2);
    b.pmos(cin, p_s2, s_n);
    b.pmos(a, Signal::VDD, p_or);
    b.pmos(bb, Signal::VDD, p_or);
    b.pmos(cin, Signal::VDD, p_or);
    b.pmos(co_n, p_or, s_n);

    b.nmos(a, n_s1, s_n);
    b.nmos(bb, n_s2, n_s1);
    b.nmos(cin, Signal::GND, n_s2);
    b.nmos(co_n, n_or, s_n);
    b.nmos(a, Signal::GND, n_or);
    b.nmos(bb, Signal::GND, n_or);
    b.nmos(cin, Signal::GND, n_or);

    let cout = inv(b, co_n);
    let sum = inv(b, s_n);
    (sum, cout)
}

/// Real 6-Transistor (6T) CMOS SRAM Bitcell (4T weak cross-coupled inverters + 2T medium access NMOS).
pub fn sram_6t_cell(
    b: &mut CircuitBuilder,
    wl: Signal,
    bl: Signal,
    blb: Signal,
    name: &str,
) -> (Signal, Signal) {
    let q = b.signal(&format!("{name}_q"));
    let qb = b.signal(&format!("{name}_qb"));

    b.pmos_sized(q, Signal::VDD, qb, DriveStrength::Weak, 140, 100);
    b.nmos_sized(q, Signal::GND, qb, DriveStrength::Weak, 120, 100);

    b.pmos_sized(qb, Signal::VDD, q, DriveStrength::Weak, 140, 100);
    b.nmos_sized(qb, Signal::GND, q, DriveStrength::Weak, 120, 100);

    b.nmos_sized(wl, bl, q, DriveStrength::Medium, 200, 50);
    b.nmos_sized(wl, blb, qb, DriveStrength::Medium, 200, 50);

    (q, qb)
}

#[inline]
pub fn nand2_into(b: &mut CircuitBuilder, a: Signal, c: Signal, y: Signal) {
    let mid = b.anon_signal();
    b.pmos(a, Signal::VDD, y);
    b.pmos(c, Signal::VDD, y);
    b.nmos(a, mid, y);
    b.nmos(c, Signal::GND, mid);
}

#[inline]
pub fn nand3_into(b: &mut CircuitBuilder, a: Signal, c: Signal, d: Signal, y: Signal) {
    let m1 = b.anon_signal();
    let m2 = b.anon_signal();
    b.pmos(a, Signal::VDD, y);
    b.pmos(c, Signal::VDD, y);
    b.pmos(d, Signal::VDD, y);
    b.nmos(a, m1, y);
    b.nmos(c, m2, m1);
    b.nmos(d, Signal::GND, m2);
}

silicon_module! {
    /// Real 32-Transistor Static CMOS Positive-Edge-Triggered D Flip-Flop (74HC74 6-NAND topology)
    /// with asynchronous active-low reset (`rst_n = 0` forces `Q = 0, QB = 1`).
    pub module Dff7474 (name = "dff_7474") {
        inputs Dff7474In { clk: Signal, rst_n: Signal, d: Signal }
        outputs Dff7474Out { q: Signal, qb: Signal }
        build(cir, inp) {
            let (q, qb) = dff_7474(cir, inp.clk, inp.rst_n, inp.d);
            Dff7474Out { q, qb }
        }
    }
}

pub fn dff_7474(b: &mut CircuitBuilder, clk: Signal, rst_n: Signal, d: Signal) -> (Signal, Signal) {
    let g1 = b.anon_signal();
    let g2 = b.anon_signal();
    let g3 = b.anon_signal();
    let g4 = b.anon_signal();
    let q = b.anon_signal();
    let qb = b.anon_signal();
    nand2_into(b, g4, g2, g1);
    nand3_into(b, g1, clk, rst_n, g2);
    nand3_into(b, g2, clk, g4, g3);
    nand3_into(b, g3, d, rst_n, g4);
    nand2_into(b, g2, qb, q);
    nand3_into(b, g3, q, rst_n, qb);
    (q, qb)
}

/// 42T Positive-Edge-Triggered D Flip-Flop with integrated synchronous write-enable mux!
pub fn dff_we_7474(
    b: &mut CircuitBuilder,
    clk: Signal,
    rst_n: Signal,
    we: Signal,
    we_n: Signal,
    d: Signal,
) -> Signal {
    let q = b.anon_signal();
    let next_d = mux2_with_inv(b, we, we_n, q, d);
    let g1 = b.anon_signal();
    let g2 = b.anon_signal();
    let g3 = b.anon_signal();
    let g4 = b.anon_signal();
    let qb = b.anon_signal();
    nand2_into(b, g4, g2, g1);
    nand3_into(b, g1, clk, rst_n, g2);
    nand3_into(b, g2, clk, g4, g3);
    nand3_into(b, g3, next_d, rst_n, g4);
    nand2_into(b, g2, qb, q);
    nand3_into(b, g3, q, rst_n, qb);
    q
}
