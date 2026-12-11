"""Independent software model of SiCore-EvMotorFocTile (written from the spec, not from the RTL text).

Two layers:
  * ideal_*   : floating point math with true cos/sin/sqrt(3), used to bound the approximation error
  * Tile      : bit-exact, cycle-accurate integer model (floor shifts, saturation, dead time FSM)
Used only by the checkers in this folder; it is simulation tooling, not part of any silicon flow.
"""
import math

def sat8(v):
    return 127 if v > 127 else (-128 if v < -128 else v)

def sneg8(v):
    return sat8(-v)

def k45(x):            # 23/32 = 1/2 + 1/4 - 1/32 with arithmetic (floor) shifts
    return (x >> 1) + (x >> 2) - (x >> 5)

# ---------------- ideal (float) -----------------
def ideal_inv_park(d, q, oct_):
    th = oct_ * math.pi / 4
    return (d * math.cos(th) - q * math.sin(th), d * math.sin(th) + q * math.cos(th))

def ideal_park(a, b, oct_):
    th = oct_ * math.pi / 4
    return (a * math.cos(th) + b * math.sin(th), -a * math.sin(th) + b * math.cos(th))

# ---------------- bit exact ---------------------
def inv_park(d, q, oct_):
    if oct_ & 4:
        d, q = sneg8(d), sneg8(q)
    if oct_ & 2:
        a, b = sneg8(q), d
    else:
        a, b = d, q
    if oct_ & 1:
        return sat8(k45(a - b)), sat8(k45(a + b))
    return a, b

def park(a, b, oct_):
    d, q = a, b
    if oct_ & 1:
        d, q = sat8(k45(a + b)), sat8(k45(b - a))
    if oct_ & 2:
        d, q = q, sneg8(d)
    if oct_ & 4:
        d, q = sneg8(d), sneg8(q)
    return d, q

def clarke_park(ia, ib, oct_):
    s = ia + 2 * ib
    ibeta = sat8((s >> 1) + (s >> 4) + (s >> 6))
    d, q = park(ia, ibeta, oct_)
    return ibeta, d, q

def pi_step(idin, iqin, idr, iqr, int_d, int_q, reset_int):
    ed, eq = idr - idin, iqr - iqin
    nd = 0 if reset_int else sat8(int_d + (ed >> 3))
    nq = 0 if reset_int else sat8(int_q + (eq >> 3))
    return nd, nq, sat8(ed + nd), sat8(eq + nq)

def sat_u8(v):
    return 0 if v < 0 else (255 if v > 255 else v)

def svpwm_duty(va, vb_in):
    t = (vb_in >> 1) + (vb_in >> 2) + (vb_in >> 3)
    vb = -(va >> 1) + t
    vc = -(va >> 1) - t
    voff = (min(va, vb, vc) + max(va, vb, vc)) >> 1
    return [sat_u8(128 + x - voff) for x in (va, vb, vc)]

def overcurrent(ia, ib, i_max, desat_trip_n):
    ic = abs(ia + ib)
    return abs(ia) > i_max or abs(ib) > i_max or min(ic, 255) > i_max or not desat_trip_n

class Tile:
    def __init__(self, dead=2):
        self.dead = dead
        self.reset()

    def reset(self):
        self.i_alpha = self.i_beta = self.id = self.iq = 0
        self.int_d = self.int_q = self.vd = self.vq = 0
        self.duty = [0, 0, 0]
        self.hi = [0, 0, 0]; self.lo = [0, 0, 0]
        self.cnt = [self.dead - 1] * 3
        self.fault = 0

    def outputs(self, i):
        """combinational view for inputs dict i in the current state"""
        trip = overcurrent(i['ia'], i['ib'], i['i_max'], i['desat_trip_n'])
        kill = (not i['rst_n']) or (not i['en']) or self.fault or trip or i['deadtime_blank']
        va, vb = inv_park(self.vd, self.vq, i['oct'])
        hi = [0, 0, 0] if kill else list(self.hi)
        lo = [0, 0, 0] if kill else list(self.lo)
        return dict(i_alpha=self.i_alpha, i_beta=self.i_beta, id=self.id, iq=self.iq, vd=self.vd, vq=self.vq,
                    duty=list(self.duty), hi=hi, lo=lo, fault=self.fault), trip, kill, (va, vb)

    def step(self, i):
        """one clock edge with inputs i; returns nothing, mutates state"""
        if not i['rst_n']:
            self.reset(); return
        out, trip, kill, (va, vb) = self.outputs(i)
        en = i['en']
        new = dict(vars(self))
        nf = self.fault
        if trip: nf = 1
        elif i['clear_fault'] and not en: nf = 0
        duty = list(self.duty)
        want = [d > i['pwm_cnt'] for d in svpwm_duty(va, vb)]
        if en:
            duty = svpwm_duty(va, vb)
        hi, lo, cnt = list(self.hi), list(self.lo), list(self.cnt)
        for p in range(3):
            if kill:
                hi[p] = lo[p] = 0; cnt[p] = self.dead - 1
            elif hi[p] and not want[p]:
                hi[p] = 0; cnt[p] = self.dead - 1
            elif lo[p] and want[p]:
                lo[p] = 0; cnt[p] = self.dead - 1
            elif not hi[p] and not lo[p]:
                if cnt[p]: cnt[p] -= 1
                else: hi[p] = int(want[p]); lo[p] = int(not want[p])
        if en:
            ibeta, d, q = clarke_park(i['ia'], i['ib'], i['oct'])
            nd, nq, vd, vq = pi_step(self.id, self.iq, i['id_ref'], i['iq_ref'], self.int_d, self.int_q, i['reset_int'] or self.fault)
            self.i_alpha, self.i_beta, self.id, self.iq = i['ia'], ibeta, d, q
            self.int_d, self.int_q, self.vd, self.vq = nd, nq, vd, vq
        self.fault, self.duty, self.hi, self.lo, self.cnt = nf, duty, hi, lo, cnt
