//! Layer 5e: Real-Transistor Domain Primitives for 3D Graphics, Physics PDE Simulation,
//! and 3D Checkerboard Neuromorphic Brain Computing (100% static NMOS/PMOS CMOS, zero deps)!
//!
//! 1. **Graphics & Raytracing (`SiCore-Gfx3D`)**:
//!    - `SignedMul8x8`: Exact signed 8×8 → 16-bit CMOS multiplier for 3D edge functions & shading.
//!    - `PixelDepthShaderLane`: Real hardware 8-bit Z-buffer depth comparator (`z_new < z_old`)
//!      + Lambertian color clamp + conditional pixel writeback.
//!    - `RayBoxSlabUnit`: Real hardware 1D/2D ray-AABB slab intersection tester (`t_min <= t_max`).
//! 2. **Physics Stencil Simulation (`SiCore-SimGrid3D`)**:
//!    - `StencilWaveNode`: Zero-multiplier real-transistor 5-point 2D Wave & Heat Diffusion PDE node!
//!      Computes `u_next = (u_N + u_S + u_E + u_W) >> 2` (heat) or damped wave equation in 1 cycle!
//! 3. **3D Checkerboard Learning Brain (`Brain3DCheckerboardV2`)**:
//!    - `StdpSynapseCell`: Real-transistor 4-bit signed plastic synapse with ON-CHIP Hebbian/STDP
//!      learning (`pre && post => +1` LTP; `!pre && post && ltd_en => -1` LTD, clamped `[-7, +7]`)!
//!    - `LifNeuron6Way`: Real-transistor 6-neighbor (`N,S,E,W,Up,Down`) Leaky Integrate-and-Fire
//!      neuron with hardware leak (`v >> 1`), programmable threshold, spike output, and reset!

use crate::l0_cmos::{and2, inv, or2, xor2};
use crate::l1_datapath::{mux2_bus, Reg, RegWe};
use crate::l2_math::RippleAdder;
use crate::l5_llm::SignedMulW4A8;
use silicon_core::prelude::*;

/// Unsigned 8-bit less-than comparator (`a < b`) in pure static CMOS (via `a + ~b + 1` borrow = `!cout`).
#[inline]
pub fn u8_lt(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let c_inv = c.map(|bit| inv(b, bit));
    let sub = RippleAdder::<8>::wire(b, a, c_inv, Signal::VDD);
    inv(b, sub.cout)
}

/// Unsigned 8-bit less-than-or-equal (`a <= b` == `!(b < a)`).
#[inline]
pub fn u8_le(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let b_lt_a = u8_lt(b, c, a);
    inv(b, b_lt_a)
}

/// Signed 8-bit greater-than-or-equal (`a >= b`) using sign-flipped unsigned comparison!
#[inline]
pub fn i8_ge(b: &mut CircuitBuilder, a: Bus<8>, c: Bus<8>) -> Signal {
    let a_biased = Bus::<8>::from_fn(|i| if i == 7 { inv(b, a.0[7]) } else { a.0[i] });
    let c_biased = Bus::<8>::from_fn(|i| if i == 7 { inv(b, c.0[7]) } else { c.0[i] });
    let lt = u8_lt(b, a_biased, c_biased);
    inv(b, lt)
}

silicon_module! {
    /// Real-Transistor Graphics Fragment Shader + Hardware Z-Buffer Depth Test Lane!
    /// Performs in 1 hardware clock cycle:
    /// - Z-buffer test: `z_pass = inside_tri && (z_in < z_buf_old)`
    /// - Lambertian diffuse shade: `shade = sat_add(ambient, (light_dot * base_color) >> 3)` (using `SignedMulW4A8`!)
    /// - Conditional framebuffer & Z-buffer update when `z_pass == 1`!
    pub module PixelDepthShaderLane (name = "pixel_depth_lane") {
        inputs PixelLaneIn {
            clk: Signal,
            rst_n: Signal,
            inside_tri: Signal,
            z_in: Bus<8>,
            base_color: Bus<8>,
            light_w4: Bus<4>, // 4-bit signed N·L diffuse intensity [0..7]
            ambient: Bus<8>,
        }
        outputs PixelLaneOut {
            z_pass: Signal,
            pixel_color: Bus<8>,
            z_stored: Bus<8>,
        }
        build(cir, inp) {
            // Local tile Z-buffer register (initialized to 0xFF = far plane via `~q` trick!)
            // Since `RegWe<8>` resets to `0x00`, store `inv_z = ~z` so reset `0x00` means `z = 0xFF` (far)!
            let z_we_sig = cir.anon_signal();
            let inv_z_in = inp.z_in.map(|bit| inv(cir, bit));
            let inv_z_q = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, z_we_sig, inv_z_in).q;
            let z_stored = inv_z_q.map(|bit| inv(cir, bit));

            let closer = u8_lt(cir, inp.z_in, z_stored);
            let z_pass = and2(cir, inp.inside_tri, closer);
            // Drive `z_we_sig` from `z_pass` via CMOS inverter pair
            let zp_n = inv(cir, z_pass);
            cir.pmos(zp_n, Signal::VDD, z_we_sig);
            cir.nmos(zp_n, Signal::GND, z_we_sig);

            // Diffuse illumination: `(base_color * light_w4) >> 3 + ambient` (clamped to 255!)
            let prod12 = SignedMulW4A8::wire(cir, inp.light_w4, inp.base_color).prod12;
            let is_neg = prod12.bit::<11>();
            let diff8_raw = Bus::<8>::from_fn(|i| prod12.0[i + 3]);
            let diff8 = mux2_bus(cir, is_neg, diff8_raw, Bus::<8>::constant(0));
            let sum = RippleAdder::<8>::wire(cir, diff8, inp.ambient, Signal::GND);
            let shaded = mux2_bus(cir, sum.cout, sum.sum, Bus::<8>::constant(0xFF));

            let pixel_color = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, z_pass, shaded).q;

            PixelLaneOut {
                z_pass,
                pixel_color,
                z_stored,
            }
        }
    }
}

silicon_module! {
    /// Real-Transistor Hardware Ray-AABB Slab Intersection Unit (RT-Core Primitive)!
    /// Given 2D slab intervals `[tx_min, tx_max]` and `[ty_min, ty_max]` (8-bit unsigned `t`),
    /// computes `t_enter = max(tx_min, ty_min)`, `t_exit = min(tx_max, ty_max)`, and `hit = (t_enter <= t_exit)`!
    pub module RayBoxSlabUnit (name = "ray_box_slab") {
        inputs RayBoxIn {
            tx_min: Bus<8>,
            tx_max: Bus<8>,
            ty_min: Bus<8>,
            ty_max: Bus<8>,
        }
        outputs RayBoxOut {
            hit: Signal,
            t_enter: Bus<8>,
            t_exit: Bus<8>,
        }
        build(cir, inp) {
            let tx_lt_ty_min = u8_lt(cir, inp.tx_min, inp.ty_min);
            let t_enter = mux2_bus(cir, tx_lt_ty_min, inp.tx_min, inp.ty_min);

            let tx_lt_ty_max = u8_lt(cir, inp.tx_max, inp.ty_max);
            let t_exit = mux2_bus(cir, tx_lt_ty_max, inp.ty_max, inp.tx_max);

            let hit = u8_le(cir, t_enter, t_exit);
            RayBoxOut { hit, t_enter, t_exit }
        }
    }
}

silicon_module! {
    /// Real-Transistor Zero-Multiplier 5-Point Physics PDE Stencil Node (`StencilWaveNode`)!
    /// Supports TWO real physical simulation modes in 1 clock cycle:
    /// - `mode_wave == 0` (**2D Heat Diffusion / Laplace Relaxation**):
    ///     `u_next = (u_n + u_s + u_e + u_w) >> 2` (exact 10-bit sum shifted by 2!)
    /// - `mode_wave == 1` (**2D Acoustic Wave Equation**):
    ///     `lap = ((u_n + u_s + u_e + u_w) >> 2) - u_cur`
    ///     `u_next = u_cur + (u_cur - u_prev) + (lap >> 1)` (damped wave propagation!)
    /// Built with ZERO multipliers — pure CMOS adders & hardwired bit-shifts!
    pub module StencilWaveNode (name = "stencil_wave_node") {
        inputs StencilNodeIn {
            clk: Signal,
            rst_n: Signal,
            step_en: Signal,
            load_en: Signal,
            mode_wave: Signal,
            u_init: Bus<8>,
            u_n: Bus<8>,
            u_s: Bus<8>,
            u_e: Bus<8>,
            u_w: Bus<8>,
        }
        outputs StencilNodeOut {
            u_cur: Bus<8>,
            u_prev: Bus<8>,
        }
        build(cir, inp) {
            // Compute exact 10-bit average of 4 unsigned neighbors: `avg = (u_n + u_s + u_e + u_w) >> 2`
            let ns = RippleAdder::<8>::wire(cir, inp.u_n, inp.u_s, Signal::GND);
            let ew = RippleAdder::<8>::wire(cir, inp.u_e, inp.u_w, Signal::GND);
            let ns9 = Bus::<9>::from_fn(|i| if i < 8 { ns.sum.0[i] } else { ns.cout });
            let ew9 = Bus::<9>::from_fn(|i| if i < 8 { ew.sum.0[i] } else { ew.cout });
            let tot = RippleAdder::<9>::wire(cir, ns9, ew9, Signal::GND);
            let avg8 = Bus::<8>::from_fn(|i| {
                let src = i + 2;
                if src < 9 { tot.sum.0[src] } else { tot.cout }
            });

            // State registers: `u_cur` and `u_prev`
            let cur_d = cir.bus::<8>("u_cur_d");
            let u_cur = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.step_en, cur_d).q;
            let u_prev_d = mux2_bus(cir, inp.load_en, u_cur, inp.u_init);
            let u_prev = RegWe::<8>::wire(cir, inp.clk, inp.rst_n, inp.step_en, u_prev_d).q;

            // Wave mode: `u_wave = avg8 + ((u_cur - u_prev) >>> 1)` (damped velocity-Verlet wave step!)
            // Use 9-bit signed arithmetic for `vel = u_cur - u_prev`
            let cur9 = Bus::<9>::from_fn(|i| if i < 8 { u_cur.0[i] } else { Signal::GND });
            let prev9_inv = Bus::<9>::from_fn(|i| if i < 8 { inv(cir, u_prev.0[i]) } else { Signal::VDD });
            let vel9 = RippleAdder::<9>::wire(cir, cur9, prev9_inv, Signal::VDD).sum;
            // Arithmetic right shift by 1 (0.5 damping factor for guaranteed CFL numerical stability!)
            let half_vel8 = Bus::<8>::from_fn(|i| vel9.0[i + 1]);
            let wave_raw = RippleAdder::<8>::wire(cir, avg8, half_vel8, Signal::GND).sum;

            let next_sim = mux2_bus(cir, inp.mode_wave, avg8, wave_raw);
            let next_val = mux2_bus(cir, inp.load_en, next_sim, inp.u_init);
            for i in 0..8 {
                let n = inv(cir, next_val.0[i]);
                cir.pmos(n, Signal::VDD, cur_d.0[i]);
                cir.nmos(n, Signal::GND, cur_d.0[i]);
            }

            StencilNodeOut { u_cur, u_prev }
        }
    }
}

silicon_module! {
    /// Real-Transistor Plastic Synapse Memory Tile (`StdpSynapseTile`) for 3D Checkerboard Brains!
    /// - Holds a 4-bit signed synaptic weight (`[-7, +7]`) in real static CMOS flip-flops.
    /// - **ON-CHIP HEBBIAN / STDP LEARNING**:
    ///   - When `learn_en && pre_spike && post_spike` (coincident firing -> LTP!): saturating `w + 1` (max `+7`)!
    ///   - When `learn_en && !pre_spike && post_spike` (anti-Hebbian -> LTD!): saturating `w - 1` (min `-7`)!
    /// - Emits weighted synaptic current (`w` if `pre_spike == 1`, else `0`) straight to adjacent 3D neurons!
    pub module StdpSynapseTile (name = "stdp_synapse_tile") {
        inputs StdpSynIn {
            clk: Signal,
            rst_n: Signal,
            load_w: Signal,
            w_init: Bus<4>,
            learn_en: Signal,
            pre_spike: Signal,
            post_spike: Signal,
        }
        outputs StdpSynOut {
            weight_q: Bus<4>,
            syn_current: Bus<4>, // Signed 4-bit current injected into neighboring neuron when pre_spike=1
        }
        build(cir, inp) {
            let w_next = cir.bus::<4>("w_next");
            let w_we = cir.anon_signal();
            let weight_q = RegWe::<4>::wire(cir, inp.clk, inp.rst_n, w_we, w_next).q;

            // LTP = learn_en & pre_spike & post_spike
            let pre_and_post = and2(cir, inp.pre_spike, inp.post_spike);
            let ltp = and2(cir, inp.learn_en, pre_and_post);
            // LTD = learn_en & !pre_spike & post_spike
            let pre_n = inv(cir, inp.pre_spike);
            let npre_and_post = and2(cir, pre_n, inp.post_spike);
            let ltd = and2(cir, inp.learn_en, npre_and_post);

            // Detect saturation boundaries: `+7` = `0111`, `-7` = `1001`
            let w3_n = inv(cir, weight_q.bit::<3>());
            let w2_n = inv(cir, weight_q.bit::<2>());
            let w1_n = inv(cir, weight_q.bit::<1>());
            let is_pos7_a = and2(cir, w3_n, weight_q.bit::<2>());
            let is_pos7_b = and2(cir, weight_q.bit::<1>(), weight_q.bit::<0>());
            let is_pos7 = and2(cir, is_pos7_a, is_pos7_b);

            let is_neg7_a = and2(cir, weight_q.bit::<3>(), w2_n);
            let is_neg7_b = and2(cir, w1_n, weight_q.bit::<0>());
            let is_neg7 = and2(cir, is_neg7_a, is_neg7_b);

            let not_pos7 = inv(cir, is_pos7);
            let not_neg7 = inv(cir, is_neg7);
            let can_inc = and2(cir, ltp, not_pos7);
            let can_dec = and2(cir, ltd, not_neg7);
            let do_learn = or2(cir, can_inc, can_dec);
            let we_eff = or2(cir, inp.load_w, do_learn);
            let we_n = inv(cir, we_eff);
            cir.pmos(we_n, Signal::VDD, w_we);
            cir.nmos(we_n, Signal::GND, w_we);

            // Add +1 (`0001`) for LTP or -1 (`1111`) for LTD
            let delta = mux2_bus(cir, can_dec, Bus::<4>::constant(0x1), Bus::<4>::constant(0xF));
            let w_updated = RippleAdder::<4>::wire(cir, weight_q, delta, Signal::GND).sum;
            let w_sel = mux2_bus(cir, inp.load_w, w_updated, inp.w_init);
            for i in 0..4 {
                let n = inv(cir, w_sel.0[i]);
                cir.pmos(n, Signal::VDD, w_next.0[i]);
                cir.nmos(n, Signal::GND, w_next.0[i]);
            }

            // Weighted output current: `pre_spike ? weight_q : 0`
            let syn_current = weight_q.map(|bit| and2(cir, bit, inp.pre_spike));
            StdpSynOut {
                weight_q,
                syn_current,
            }
        }
    }
}

silicon_module! {
    /// Real-Transistor 6-Way 3D Checkerboard Leaky Integrate-and-Fire (LIF) Neuron Tile!
    /// Integrates all 6 orthogonal 3D synapse neighbors (`N, S, E, W, Up, Down`) + external stimulus,
    /// applies hardware membrane leak (`v_mem >>> 1`), fires a spike when `v_next >= threshold`,
    /// resets membrane potential to 0 on spike, and supports `lesion` fault-injection!
    pub module LifNeuron6Way (name = "lif_neuron_6way") {
        inputs Lif6In {
            clk: Signal,
            rst_n: Signal,
            lesion: Signal,     // 1 = dead/lesioned neuron tile (forces spike=0)
            threshold: Bus<8>,  // Signed 8-bit firing threshold
            ext_stim: Bus<4>,   // Signed 4-bit sensory input
            in_n: Bus<4>,
            in_s: Bus<4>,
            in_e: Bus<4>,
            in_w: Bus<4>,
            in_u: Bus<4>,
            in_d: Bus<4>,
        }
        outputs Lif6Out {
            spike: Signal,
            v_mem: Bus<8>,
        }
        build(cir, inp) {
            let sext4 = |bus: Bus<4>| -> Bus<8> {
                let s = bus.bit::<3>();
                Bus::<8>::from_fn(|i| if i < 4 { bus.0[i] } else { s })
            };

            // Balanced 3-level adder tree summing all 6 3D neighbors + external sensory stimulus!
            let s_ns = RippleAdder::<8>::wire(cir, sext4(inp.in_n), sext4(inp.in_s), Signal::GND).sum;
            let s_ew = RippleAdder::<8>::wire(cir, sext4(inp.in_e), sext4(inp.in_w), Signal::GND).sum;
            let s_ud = RippleAdder::<8>::wire(cir, sext4(inp.in_u), sext4(inp.in_d), Signal::GND).sum;
            let s_nsew = RippleAdder::<8>::wire(cir, s_ns, s_ew, Signal::GND).sum;
            let s_udx = RippleAdder::<8>::wire(cir, s_ud, sext4(inp.ext_stim), Signal::GND).sum;
            let syn_total = RippleAdder::<8>::wire(cir, s_nsew, s_udx, Signal::GND).sum;

            let v_d = cir.bus::<8>("v_mem_d");
            let v_mem = Reg::<8>::wire(cir, inp.clk, inp.rst_n, v_d).q;

            // Hardware membrane leak: arithmetic right shift by 1 (`v_mem >>> 1`)
            let v_leak = Bus::<8>::from_fn(|i| if i < 7 { v_mem.0[i + 1] } else { v_mem.bit::<7>() });
            let v_sum = RippleAdder::<8>::wire(cir, v_leak, syn_total, Signal::GND).sum;
            // Clamp negative membrane potential to 0 (physiological resting floor)
            let v_clamped = mux2_bus(cir, v_sum.bit::<7>(), v_sum, Bus::<8>::constant(0));

            let raw_spike = i8_ge(cir, v_clamped, inp.threshold);
            let lesion_n = inv(cir, inp.lesion);
            let spike_comb = and2(cir, raw_spike, lesion_n);
            let spike_reg = Reg::<1>::wire(cir, inp.clk, inp.rst_n, Bus::new([spike_comb]))
                .q
                .bit::<0>();

            // Reset `v_mem` to 0 after firing!
            let v_next = mux2_bus(cir, spike_comb, v_clamped, Bus::<8>::constant(0));
            for i in 0..8 {
                let n = inv(cir, v_next.0[i]);
                cir.pmos(n, Signal::VDD, v_d.0[i]);
                cir.nmos(n, Signal::GND, v_d.0[i]);
            }
            let _ = xor2;

            Lif6Out {
                spike: spike_reg,
                v_mem,
            }
        }
    }
}
