//! Layer 3: Real Transistor Memory Macros (6T SRAM, Dual-Port Register File, On-Chip Static RAM).

use crate::l0_cmos::{and2, inv, sram_6t_cell};
use crate::l1_datapath::{mux16_bus, mux32_bus, mux4_bus, Decoder2, Decoder4, RegWe};
use silicon_core::prelude::*;

/// Complete real 6T SRAM macro (16 words x 8 bits = 128 real 6T cells + decoder + precharge
/// + strong tri-state write drivers + CMOS sense amplifiers).
pub struct Sram6TBank16x8 {
    pub addr: Bus<4>,
    pub wdata: Bus<8>,
    pub we: Signal,
    pub pre_n: Signal,
    pub wl_en: Signal,
    pub rdata: Bus<8>,
    pub cell_q: [[Signal; 8]; 16],
}

impl Sram6TBank16x8 {
    pub fn build(b: &mut CircuitBuilder) -> Self {
        b.with_scope("sram_6t_16x8", |b| {
            let addr = b.input_bus::<4>("addr");
            let wdata = b.input_bus::<8>("wdata");
            let we = b.input("we");
            let pre_n = b.input("pre_n");
            let wl_en = b.input("wl_en");

            let wls = b.with_scope("row_decoder", |b| {
                let raw = Decoder4::wire(b, addr).one_hot;
                raw.map(|s| and2(b, s, wl_en))
            });

            let bl = b.bus::<8>("bl");
            let blb = b.bus::<8>("blb");

            b.with_scope("precharge", |b| {
                for bit in 0..8 {
                    b.pmos_sized(pre_n, Signal::VDD, bl.0[bit], DriveStrength::Weak, 160, 50);
                    b.pmos_sized(pre_n, Signal::VDD, blb.0[bit], DriveStrength::Weak, 160, 50);
                }
            });

            b.with_scope("write_drivers", |b| {
                let we_n = inv(b, we);
                for bit in 0..8 {
                    let d = wdata.0[bit];
                    let d_n = inv(b, d);
                    let p_bl = b.anon_signal();
                    b.pmos_sized(we_n, Signal::VDD, p_bl, DriveStrength::Strong, 400, 50);
                    b.pmos_sized(d_n, p_bl, bl.0[bit], DriveStrength::Strong, 400, 50);
                    let n_bl = b.anon_signal();
                    b.nmos_sized(we, n_bl, bl.0[bit], DriveStrength::Strong, 320, 50);
                    b.nmos_sized(d_n, Signal::GND, n_bl, DriveStrength::Strong, 320, 50);

                    let p_blb = b.anon_signal();
                    b.pmos_sized(we_n, Signal::VDD, p_blb, DriveStrength::Strong, 400, 50);
                    b.pmos_sized(d, p_blb, blb.0[bit], DriveStrength::Strong, 400, 50);
                    let n_blb = b.anon_signal();
                    b.nmos_sized(we, n_blb, blb.0[bit], DriveStrength::Strong, 320, 50);
                    b.nmos_sized(d, Signal::GND, n_blb, DriveStrength::Strong, 320, 50);
                }
            });

            let mut cell_q = [[Signal::GND; 8]; 16];
            b.with_scope("bitcell_array", |b| {
                for row in 0..16 {
                    for col in 0..8 {
                        let (q, _qb) =
                            sram_6t_cell(b, wls.0[row], bl.0[col], blb.0[col], &format!("c{row}_{col}"));
                        cell_q[row][col] = q;
                    }
                }
            });

            let rdata = b.with_scope("sense_amps", |b| {
                Bus::from_fn(|bit| {
                    let i1 = inv(b, bl.0[bit]);
                    inv(b, i1)
                })
            });
            b.output_bus("rdata", rdata);

            Self {
                addr,
                wdata,
                we,
                pre_n,
                wl_en,
                rdata,
                cell_q,
            }
        })
    }
}

silicon_module! {
    /// 4 x 8-bit Dual-Read, Single-Write CMOS Register File built from Layer 1 `RegWe<8>` & `Mux4Bus`.
    pub module RegFile4x8 (name = "regfile_4x8") {
        inputs RegFile4x8In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            waddr: Bus<2>,
            wdata: Bus<8>,
            raddr_a: Bus<2>,
            raddr_b: Bus<2>,
        }
        outputs RegFile4x8Out {
            regs: [Bus<8>; 4],
            rdata_a: Bus<8>,
            rdata_b: Bus<8>,
        }
        build(cir, inp) {
            let dec = Decoder2::wire(cir, inp.waddr).one_hot;
            let regs: [Bus<8>; 4] = std::array::from_fn(|i| {
                cir.with_scope(&format!("r{i}"), |cir| {
                    let en = and2(cir, inp.we, dec.0[i]);
                    RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
                })
            });
            let rdata_a = cir.with_scope("read_a", |cir| mux4_bus(cir, inp.raddr_a, regs));
            let rdata_b = cir.with_scope("read_b", |cir| mux4_bus(cir, inp.raddr_b, regs));
            RegFile4x8Out { regs, rdata_a, rdata_b }
        }
    }
}

silicon_module! {
    /// 16 x 8-bit Synchronous Static CMOS On-Chip RAM (128 real 7474 DFFs + Decoder4 + 16:1 Read Mux).
    /// Also acts as the real-transistor 8x8 Pixel Framebuffer (`RAM[0..8]`) + Game State (`RAM[8..16]`)!
    pub module StaticRam16x8 (name = "sram_16x8") {
        inputs StaticRam16x8In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<4>,
            wdata: Bus<8>,
        }
        outputs StaticRam16x8Out {
            words: [Bus<8>; 16],
            rdata: Bus<8>,
        }
        build(cir, inp) {
            let dec = Decoder4::wire(cir, inp.addr).one_hot;
            let words: [Bus<8>; 16] = std::array::from_fn(|i| {
                let en = and2(cir, inp.we, dec.0[i]);
                RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
            });
            let rdata = cir.with_scope("read_mux", |cir| mux16_bus(cir, inp.addr, words));
            StaticRam16x8Out { words, rdata }
        }
    }
}

silicon_module! {
    /// 32 x 8-bit Synchronous Static CMOS On-Chip RAM (256 real 7474 DFFs + 5:32 Decoder + 32:1 Read Mux).
    /// Powers real-time 8x12 Silicon Tetris (`RAM[0..12]` display, `RAM[12..24]` board, `RAM[24..32]` state)!
    pub module StaticRam32x8 (name = "sram_32x8") {
        inputs StaticRam32x8In {
            clk: Signal,
            rst_n: Signal,
            we: Signal,
            addr: Bus<5>,
            wdata: Bus<8>,
        }
        outputs StaticRam32x8Out {
            words: [Bus<8>; 32],
            rdata: Bus<8>,
        }
        build(cir, inp) {
            let dec_lo = Decoder4::wire(cir, inp.addr.slice::<0, 4>()).one_hot;
            let hi = inp.addr.bit::<4>();
            let hi_n = inv(cir, hi);
            let we_lo = and2(cir, inp.we, hi_n);
            let we_hi = and2(cir, inp.we, hi);
            let words: [Bus<8>; 32] = std::array::from_fn(|i| {
                let bank_we = if i < 16 { we_lo } else { we_hi };
                let en = and2(cir, bank_we, dec_lo.0[i & 15]);
                RegWe::<8>::wire(cir, inp.clk, inp.rst_n, en, inp.wdata).q
            });
            let rdata = cir.with_scope("read_mux", |cir| mux32_bus(cir, inp.addr, &words));
            StaticRam32x8Out { words, rdata }
        }
    }
}
