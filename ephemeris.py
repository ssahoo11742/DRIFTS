# low precision sun and moon ephemeris
# good enough for SRP and third body perturbations, not for pointing
# errors: sun < 0.01 deg, moon < 0.3 deg [Meeus 1998]

import math
import numpy as np
from constants import AU, OBLIQUITY


def sun_pos_eci(t_s, epoch_jd):
    # sun position in ECI meters at t_s seconds after epoch
    # uses low precision series from Meeus 1998 ch 25
    # fixes the v4 bug where sun was stuck at +x axis all year
    jd = epoch_jd + t_s / 86400.0
    T  = (jd - 2451545.0) / 36525.0   # julian centuries from J2000

    # mean longitude and anomaly [Meeus eq 25.2/25.3]
    L0  = math.radians((280.46646 + 36000.76983 * T) % 360.0)
    M   = math.radians((357.52911 + 35999.05029 * T) % 360.0)

    # equation of centre [Meeus eq 25.4]
    C = math.radians(
        (1.914602 - 0.004817 * T) * math.sin(M) +
        0.019993 * math.sin(2 * M)
    )

    lon  = L0 + C
    r_au = (1.000001018 * (1.0 - 0.016708634**2)
            / (1.0 + 0.016708634 * math.cos(M + C)))
    r_m  = r_au * AU

    eps = OBLIQUITY
    return np.array([
        r_m * math.cos(lon),
        r_m * math.cos(eps) * math.sin(lon),
        r_m * math.sin(eps) * math.sin(lon),
    ])


def moon_pos_eci(t_s, epoch_jd):
    # moon position in ECI meters
    # uses dominant terms from Meeus 1998 ch 47, good enough for third body
    jd = epoch_jd + t_s / 86400.0
    T  = (jd - 2451545.0) / 36525.0

    # fundamental arguments
    Lp = math.radians((218.3164477 + 481267.88123421 * T) % 360.0)
    D  = math.radians((297.8501921 + 445267.1114034  * T) % 360.0)
    Ms = math.radians((357.5291092 +  35999.0502909  * T) % 360.0)
    Mm = math.radians((134.9633964 + 477198.8675055  * T) % 360.0)
    F  = math.radians(( 93.2720950 + 483202.0175233  * T) % 360.0)

    # longitude corrections, dominant 8 terms [Meeus table 47.A]
    dL = (6288774 * math.sin(Mm)
         + 1274027 * math.sin(2*D - Mm)
         +  658314 * math.sin(2*D)
         +  213618 * math.sin(2*Mm)
         -  185116 * math.sin(Ms)
         -  114332 * math.sin(2*F)
         +   58793 * math.sin(2*D - 2*Mm)
         +   57066 * math.sin(2*D - Ms - Mm)) * 1e-6   # degrees

    # latitude corrections [Meeus table 47.B]
    dB = (5128122 * math.sin(F)
        +  280602 * math.sin(Mm + F)
        +  277693 * math.sin(Mm - F)
        +  173237 * math.sin(2*D - F)
        +   55413 * math.sin(2*D - Mm + F)) * 1e-6

    # distance [Meeus table 47.C]
    dR = (-20905355 * math.cos(Mm)
          - 3699111 * math.cos(2*D - Mm)
          - 2955968 * math.cos(2*D)
          -  569925 * math.cos(2*Mm))   # meters

    lon_m  = math.radians((math.degrees(Lp) + dL) % 360.0)
    lat_m  = math.radians(dB)
    dist_m = 385000560.0 + dR

    eps    = OBLIQUITY
    cl     = math.cos(lat_m)
    xe     = dist_m * cl * math.cos(lon_m)
    ye     = dist_m * cl * math.sin(lon_m)
    ze     = dist_m * math.sin(lat_m)

    return np.array([
        xe,
        math.cos(eps) * ye - math.sin(eps) * ze,
        math.sin(eps) * ye + math.cos(eps) * ze,
    ])