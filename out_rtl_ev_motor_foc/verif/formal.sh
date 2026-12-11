#!/bin/bash
# Temporal-induction proof (all cycles, not bounded) of the gate safety properties with yosys' built-in SAT solver.
# usage: formal.sh SCRATCH_DIR [DEAD] [MAX_INDUCTION_DEPTH]
# env:   TOP=tile        prove on the whole tile instead of the bridge alone
#        BRIDGE=file.sv  use another bridge file (used to check that mutants make the proof fail)
set -u
S="$1"; DEAD="${2:-2}"; K="${3:-40}"
V="$(cd "$(dirname "$0")" && pwd)"; R="$V/.."
BRIDGE="${BRIDGE:-$R/svpwm_safety_bridge.sv}"
if [ "${TOP:-bridge}" = tile ]; then
  DEF="-DTILE"; EXTRA="$R/clarke_park_zeromul.sv $R/foc_pi_ctrl2.sv $R/inv_park_zeromul.sv $R/sicore_ev_motor_foc_tile.sv"
else
  DEF=""; EXTRA=""
fi
LOG="$S/formal_${TOP:-bridge}_dead${DEAD}.log"
nice -n 19 yosys -q -l "$LOG" -p "
read_verilog -sv -formal $DEF $BRIDGE $EXTRA $V/formal_bridge.sv
chparam -set DEAD $DEAD formal_bridge
hierarchy -check -top formal_bridge
proc; flatten; opt_clean
async2sync
sat -tempinduct -maxsteps $K -prove-asserts -set-init-zero -verify
" 2>/dev/null; rc=$?
echo "TOP=${TOP:-bridge} DEAD=$DEAD yosys rc=$rc"
grep -E "Base case for induction length [0-9]+ proven|Induction step proven|SAT temporal induction proof finished|model found|FAIL" "$LOG" | tail -3
