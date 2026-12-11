# SiCore-EvMotorFocTile: 10 ranked improvement ideas

Ranked by (safety or correctness value) / (effort). Status is for RTL in `out_rtl_ev_motor_foc/`.
All of this is simulation and formal-tool work on RTL; none of it is silicon.

1. **Integrator anti-windup on fault (BUILT).** While `fault_trip_q` is latched the PI integrators are held at 0
   (`reset_int | fault_trip_q` in the tile). Without it the integrators wind up against the current error while the
   gates are forced off, and the first cycles after `clear_fault` + re-enable apply a large voltage step. One OR gate.
2. **Finer rotor angle (8-bit `theta` instead of 3-bit `oct`).** 45 degree steps make FOC torque ripple of the
   order of 8 % at best. A 64-entry quarter-wave sine table, shared by Park and inverse Park, gives 1.4 degree resolution.
3. **Voltage-vector angle advance.** The inverse Park uses the same angle as the forward Park, but the voltage is applied
   roughly 1.5 PWM periods later; add `omega * delay` to the angle. Needs idea 2.
4. **Programmable dead time input** (`dead_clks[3:0]`, bounded by a fixed minimum) instead of a module parameter, so one
   tile fits gate drivers with different turn-off delays. The formal proof runs per parameter value; a minimum clamp
   keeps `dead_clks == 0` impossible.
5. **Per-phase fault cause register** (overcurrent a/b/c, desat, blank) with the latch, so the "why" is an event a person can
   read (ce-net rule 5). Small flops, no timing impact.
6. **Desat and overcurrent filter with a programmable blanking window** (2-3 clocks) to avoid nuisance trips on switching
   noise, while the unfiltered path still drops the gates combinationally. Needs a per-spec threshold.
7. **Replace the 23/32 and 37/64 constants** by 3-term CSD constants with a rounding bias, or a 12-bit internal width.
   Cuts the measured 45 degree amplitude error (+1.65 %) and the floor-shift DC bias; costs a few adders.
8. **Dual-channel redundant gate-kill** (a second, independently written overcurrent comparator in the output stage)
   so a single stuck-at fault in the trip logic cannot keep gates on; the formal harness already compares against an
   independent expression, so the second channel can reuse it.
9. **SVPWM overmodulation handling** (clamp the vector magnitude instead of per-phase saturation) to keep the angle
   correct when the PI voltages saturate.
10. **Real gate-level equivalence flow**: map the RTL with an actual liberty file and check the netlist against the RTL
    with `eqy`/`equiv_*`, and make the Rust gate model and the SV a single source (the SV is currently emitted from Rust
    strings, and the Rust reference model still describes the old behaviour).
