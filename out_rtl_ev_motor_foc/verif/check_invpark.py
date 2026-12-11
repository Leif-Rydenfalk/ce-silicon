"""Checks the exhaustive inverse Park sweep against (a) the independent bit-exact model and
(b) floating point d*cos-q*sin / d*sin+q*cos with saturation, over the full circle (8 octants)."""
import sys
import foc_model as m

TOL = 6   # LSB; 23/32 vs 1/sqrt(2) is +1.65 % of up to 255 = 4.2 LSB, plus shift floors
n = bad_exact = 0; rt_max = 0
maxerr = [0.0] * 8; sat_hi = sat_lo = 0; maxerr_all = 0.0
for line in open(sys.argv[1]):
    o, d, q, a, b = (int(x) for x in line.split())
    n += 1
    ea, eb = m.inv_park(d, q, o)
    if (a, b) != (ea, eb):
        bad_exact += 1
        if bad_exact < 5: print("MODEL MISMATCH", o, d, q, (a, b), (ea, eb))
    # round trip: forward Park of the RTL inverse-Park result must give back (d,q) up to the 23/32 error
    if abs(a) < 120 and abs(b) < 120:
        rd, rq = m.park(a, b, o)
        rt_max = max(rt_max, abs(rd - d), abs(rq - q))
    for got, ideal in ((a, m.ideal_inv_park(d, q, o)[0]), (b, m.ideal_inv_park(d, q, o)[1])):
        clipped = max(-128.0, min(127.0, ideal))
        err = abs(got - clipped)
        maxerr[o] = max(maxerr[o], err); maxerr_all = max(maxerr_all, err)
        if err > TOL:
            sys.exit(f"FLOAT MISMATCH oct={o} d={d} q={q} got={got} ideal={ideal:.2f}")
        if ideal >= 127 + TOL:
            sat_hi += 1
            if got != 127: sys.exit(f"SAT FAIL hi oct={o} d={d} q={q} got={got} ideal={ideal:.2f}")
        if ideal <= -128 - TOL:
            sat_lo += 1
            if got != -128: sys.exit(f"SAT FAIL lo oct={o} d={d} q={q} got={got} ideal={ideal:.2f}")
if n != 8 * 65536: sys.exit(f"only {n} vectors")
print(f"vectors={n} bit-exact-vs-model mismatches={bad_exact} max|err| vs float (LSB) per octant={[round(x,2) for x in maxerr]} "
      f"overall={maxerr_all:.2f} (limit {TOL}) hard-saturated high={sat_hi} low={sat_lo} "
      f"round-trip park(inv_park(x)) max|dx|={rt_max} (unsaturated points only)")
sys.exit(1 if bad_exact else 0)
