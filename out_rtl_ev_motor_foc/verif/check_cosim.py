"""Replays the tb_cosim log through the independent model and checks (1) bit-exact outputs, (2) safety properties.
Properties checked from the log alone (cycle sampled values):
  P1 en=0 -> gates 0 (same cycle, no clock delay)      P2 rst_n=0 -> gates 0
  P3 overcurrent/desat/blank/latched fault -> gates 0  P4 hi&lo==0 per phase
  P5 latch: fault stays set until clear_fault&&!en&&no trip at an edge; set when trip at an edge
  P6 dead time: >= DEAD both-off cycles between hi and lo of one phase
Usage: check_cosim.py LOG [DEAD]"""
import sys
import foc_model as m

def main(path, dead=2):
    t = m.Tile(dead)
    keys = ['n','rst_n','en','clear_fault','ia','ib','oct','id_ref','iq_ref','reset_int','pwm_cnt','i_max',
            'deadtime_blank','desat_trip_n','glitch','z0']
    okeys = ['i_alpha','i_beta','id','iq','vd','vq','da','db','dc','hi','lo','fault','z1','z2']
    last = [0, 0, 0]; off = [99, 99, 99]
    cnt = dict(cycles=0, faults_set=0, faults_cleared=0, en_low=0, dead_checks=0, glitch=0, resets=0, on_cycles=0)
    prev_fault = 0; prev_ok = None
    for line in open(path):
        v = [int(x) for x in line.split()]
        i = dict(zip(keys, v[:16])); o = dict(zip(okeys, v[16:]))
        if not i['rst_n']:
            t.reset(); cnt['resets'] += 1; last = [0,0,0]; off = [99,99,99]
        # reset is asynchronous: while rst_n is low the model is in reset state
        out, trip, kill, _ = t.outputs(i)
        exp = [out['i_alpha'], out['i_beta'], out['id'], out['iq'], out['vd'], out['vq'], *out['duty'],
               sum(b << p for p, b in enumerate(out['hi'])), sum(b << p for p, b in enumerate(out['lo'])), out['fault']]
        got = [o[k] for k in okeys[:12]]
        if exp != got:
            sys.exit(f"MISMATCH cycle {i['n']}: model {exp} rtl {got} inputs {i}")
        hi, lo = got[9], got[10]
        # P1..P4 independently of the model's kill expression
        if not i['en'] and (hi or lo): sys.exit(f"P1 FAIL cycle {i['n']}")
        if not i['rst_n'] and (hi or lo): sys.exit(f"P2 FAIL cycle {i['n']}")
        ocur = abs(i['ia']) > i['i_max'] or abs(i['ib']) > i['i_max'] or min(abs(i['ia'] + i['ib']), 255) > i['i_max']
        if (ocur or not i['desat_trip_n'] or i['deadtime_blank'] or o['fault']) and (hi or lo):
            sys.exit(f"P3 FAIL cycle {i['n']}")
        if hi & lo: sys.exit(f"P4 FAIL cycle {i['n']}")
        # P5 latch semantics against the previous cycle (next-state is observable in the following cycle)
        if prev_ok is not None and i['rst_n'] and prev_ok['rst_n']:
            p = prev_ok
            if p['trip'] and not o['fault']: sys.exit(f"P5 FAIL (trip not latched) cycle {i['n']}")
            if p['fault'] and not (p['clear_fault'] and not p['en'] and not p['trip']) and not o['fault']:
                sys.exit(f"P5 FAIL (fault dropped without legal clear) cycle {i['n']}")
            if p['fault'] and (p['clear_fault'] and not p['en'] and not p['trip']) and o['fault']:
                sys.exit(f"P5 FAIL (legal clear ignored) cycle {i['n']}")
            if not p['fault'] and not p['trip'] and o['fault']:
                sys.exit(f"P5 FAIL (fault from nothing) cycle {i['n']}")
        if not i['en']: cnt['en_low'] += 1
        if o['fault'] and not (prev_ok or {}).get('fault', 0): cnt['faults_set'] += 1
        if prev_ok and prev_ok['fault'] and not o['fault'] and i['rst_n']: cnt['faults_cleared'] += 1
        if i['glitch']: cnt['glitch'] += 1
        # P6 dead time, sampled per cycle
        for p in range(3):
            h, l = (hi >> p) & 1, (lo >> p) & 1
            if h or l:
                cnt['on_cycles'] += 1
                opp = 2 if h else 1
                if last[p] == opp:
                    cnt['dead_checks'] += 1
                    if off[p] < dead: sys.exit(f"P6 FAIL cycle {i['n']} phase {p}: only {off[p]} off cycles")
                last[p] = 1 if h else 2; off[p] = 0
            else:
                off[p] = min(off[p] + 1, 99)
        prev_ok = dict(rst_n=i['rst_n'], en=i['en'], clear_fault=i['clear_fault'], trip=(ocur or not i['desat_trip_n']), fault=o['fault'])
        t.step(i)
        cnt['cycles'] += 1
    print("OK", " ".join(f"{k}={v}" for k, v in cnt.items()))

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
