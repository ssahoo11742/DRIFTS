# orbital mechanics - brouwer secular rates, gauss VOP, mean elements
# the key insight here is working in mean element space the whole time
# so our output TLEs are in the same space as real SGP4 TLEs

import math
import numpy as np
from dataclasses import dataclass
from constants import MU, RE_EQ, J2, J4, R_EARTH, MU_MOON, MU_SUN, P_SRP, AU


@dataclass
class MeanElements:
    a:    float   # semi major axis, meters
    ecc:  float   # eccentricity
    inc:  float   # inclination radians
    raan: float   # right ascension of ascending node, radians
    argp: float   # argument of perigee, radians
    M:    float   # mean anomaly, radians

    def mean_motion(self):
        return math.sqrt(MU / max(self.a, 1e6)**3)   # rad/s

    def alt_m(self):
        # mean altitude, circular approx
        return self.a - R_EARTH

    def copy(self):
        return MeanElements(self.a, self.ecc, self.inc,
                            self.raan, self.argp, self.M)


def brouwer_rates(a, ecc, inc):
    # secular drift rates from J2/J4 zonal harmonics [Brouwer 1959 eq 57-62]
    # returns dict of rates in rad/s
    n   = math.sqrt(MU / a**3)
    p   = a * (1.0 - ecc**2)
    eta = math.sqrt(1.0 - ecc**2)

    g2  = -J2 / 2.0 * (RE_EQ / p)**2
    g4  = -3.0 / 8.0 * J4 * (RE_EQ / p)**4

    ci   = math.cos(inc)
    ci2  = ci * ci
    si2  = 1.0 - ci2

    # RAAN precession rate [Brouwer eq 60]
    d_raan = (n * g2 * (-3.0 * ci)
              + n * g4 * (5.0 / 4.0) * ci * (3.0 * si2 - 4.0))

    # argp drift rate [Brouwer eq 61]
    d_argp = (n * g2 * (3.0 - 5.0 * ci2) / eta
              + n * g4 * (35.0 / 8.0) * (1.0 - 11.0/5.0*ci2 - 8.0/7.0*ci2**2) / eta)

    # J2 correction to mean motion
    dn_j2 = n * g2 * (3.0 / 2.0) * (1.0 - 1.5 * si2) / eta**3

    return {
        "n":      n,
        "d_raan": d_raan,
        "d_argp": d_argp,
        "dn_j2":  dn_j2,
    }


def drag_rates(a, ecc, Cd, area, mass, rho_atm):
    # secular da/dt and de/dt from atmospheric drag
    # King-Hele 1987 eq 2.16/2.17
    v_circ = math.sqrt(MU / a)
    beta   = Cd * area / mass   # ballistic coeff inverse, m^2/kg

    da_dt = -2.0 * a * beta * rho_atm * v_circ   # negative, orbit shrinks
    de_dt = -beta * rho_atm * v_circ * ecc / 2.0

    return da_dt, de_dt


def srp_ecc_rate(a, area, mass, r_sun_vec):
    # orbit averaged SRP eccentricity pumping rate [Montenbruck & Gill eq 3.80]
    rs = float(np.linalg.norm(r_sun_vec))
    if rs < 1e6:
        return 0.0

    n     = math.sqrt(MU / a**3)
    cr    = 1.3   # mean reflectivity [Moe & Moe 2005]
    a_srp = P_SRP * cr * area / mass * (AU / rs)**2

    # simplified orbit plane projection
    sun_xy_frac = float(np.linalg.norm(r_sun_vec[:2])) / rs
    return (3.0 / 2.0) * a_srp / (n * a) * sun_xy_frac


def third_body_rates(a, ecc, inc, r_moon, r_sun):
    # kozai type orbit averaged third body rates [Montenbruck & Gill eq 3.91-3.93]
    # moon and sun effects on inclination and eccentricity
    n = math.sqrt(MU / a**3)

    total_di = 0.0
    total_de = 0.0

    for mu_body, r_body in [(MU_MOON, r_moon), (MU_SUN, r_sun)]:
        rb = float(np.linalg.norm(r_body))
        if rb < 1e6:
            continue

        n_body = math.sqrt(mu_body / rb**3)
        alpha  = (a / rb)**3   # (a/r)^3

        di = (15.0 / 8.0) * (n_body**2 / n) * alpha * ecc * math.sin(2.0 * inc)
        de = (15.0 / 16.0) * (n_body**2 / n) * alpha * math.sqrt(1.0 - ecc**2) * math.sin(2.0 * inc)

        total_di += di
        total_de += de

    return total_di, total_de


def gauss_vop(a, ecc, inc, argp, nu, dv_rsw):
    # gauss variation of parameters - converts RSW velocity kick to element changes
    # [Montenbruck & Gill eq 2.38-2.42]
    # RSW = radial, along-track, cross-track
    p  = a * (1.0 - ecc**2)
    r  = p / (1.0 + ecc * math.cos(nu))
    h  = math.sqrt(MU * p)

    cn = math.cos(nu)
    sn = math.sin(nu)

    dv_R = float(dv_rsw[0])
    dv_S = float(dv_rsw[1])
    dv_W = float(dv_rsw[2])

    da   = 2.0 * a**2 / h * (ecc * sn * dv_R + (p / r) * dv_S)
    de   = (p * sn * dv_R + ((p + r) * cn + r * ecc) * dv_S) / h
    di   = r * math.cos(argp + nu) / h * dv_W
    dOm  = r * math.sin(argp + nu) / (h * math.sin(inc + 1e-10)) * dv_W
    darg = ((-p * cn * dv_R + (p + r) * sn * dv_S) / (h * (ecc + 1e-20))
             - r * math.sin(argp + nu) * math.cos(inc) / (h * math.sin(inc + 1e-10)) * dv_W)

    return da, de, di, dOm, darg