#!/bin/bash
# Mutation check: each mutant of svpwm_safety_bridge.sv must make the formal proof fail AND be caught by
# tb_cosim + check_cosim.py. This shows the checks are not vacuous.
# usage: run_mutants.sh SCRATCH_DIR   (SCRATCH_DIR must be a folder made with mktemp -d)
set -u
S="$1"; V="$(cd "$(dirname "$0")" && pwd)"; R="$V/.."
B="$R/svpwm_safety_bridge.sv"
declare -A MUT
MUT[no_en_kill]='s/kill    = !rst_n || !en ||/kill    = !rst_n ||/'
MUT[no_latch]='s/if (trip_c)                     fault_trip_q <= 1.b1;/if (1) fault_trip_q <= trip_c;/'
MUT[clear_while_enabled]='s/else if (clear_fault \&\& !en)    fault_trip_q/else if (clear_fault)    fault_trip_q/'
MUT[no_fault_in_kill]='s/kill    = !rst_n || !en || fault_trip_q || trip_c/kill    = !rst_n || !en || trip_c/'
MUT[registered_mask_only]='s/assign gate_hi_q = kill ? 3.d0 : hi_r;/assign gate_hi_q = hi_r;/'
MUT[no_dead_time]='s/hi_r\[i\] <= 1.b0; dt_cnt\[i\] <= DT_LOAD;/hi_r[i] <= 0; lo_r[i] <= 1;/'
MUT[dead_time_one_short]='s/DT_LOAD = 4.(DEADTIME_CLKS - 1);/DT_LOAD = DEADTIME_CLKS - 2;/'
MUT[shoot_through]='s/lo_r\[i\] <= !want_hi\[i\];/lo_r[i] <= 1;/'
MUT[kill_no_reload]='s/hi_r\[i\] <= 1.b0; lo_r\[i\] <= 1.b0; dt_cnt\[i\] <= DT_LOAD;/hi_r[i] <= 1'"'"'b0; lo_r[i] <= 1'"'"'b0;/'
MUT[ignore_desat]='s/ || !desat_trip_n;/;/'
# kill_no_reload is only a violation for DEAD >= 3 (with DEAD=2 the kill cycle plus the register delay already give
# 2 off cycles), so its proof is run with DEAD=3.
NAMES="${ONLY:-${!MUT[@]}}"
for name in $NAMES; do
  D=2; [ "$name" = kill_no_reload ] && D=3
  sed "${MUT[$name]}" "$B" > "$S/mut_$name.sv"
  if cmp -s "$B" "$S/mut_$name.sv"; then echo "$name: SED DID NOT CHANGE FILE"; continue; fi
  mkdir -p "$S/f_$name"
  fres=$(BRIDGE="$S/mut_$name.sv" timeout 300 "$V/formal.sh" "$S/f_$name" $D 8 | grep -m1 rc=)
  case "$fres" in *"rc=0") f="formal: NOT CAUGHT";; *) f="formal: caught (${fres##* })";; esac
  nice -n 19 iverilog -g2012 -s tb_cosim -o "$S/mut_$name.vvp" "$V/tb_cosim.sv" "$R/clarke_park_zeromul.sv" "$R/foc_pi_ctrl2.sv" "$R/inv_park_zeromul.sv" "$S/mut_$name.sv" "$R/sicore_ev_motor_foc_tile.sv" >"$S/mut_$name.clog" 2>&1 || { echo "$name: $f | sim: compile error"; continue; }
  nice -n 19 vvp "$S/mut_$name.vvp" +log="$S/mut_$name.log" +seed=7 +cycles=30000 > "$S/mut_$name.out" 2>&1
  if grep -q GLITCH-FAIL "$S/mut_$name.out"; then echo "$name: $f | sim: CAUGHT (glitch check): $(grep -m1 GLITCH-FAIL "$S/mut_$name.out")"; continue; fi
  res=$(nice -n 19 python3 "$V/check_cosim.py" "$S/mut_$name.log" 2>&1 | tail -1 | cut -c1-60)
  case "$res" in OK*) echo "$name: $f | sim: NOT CAUGHT  <-- $res";; *) echo "$name: $f | sim: CAUGHT: $res";; esac
done
