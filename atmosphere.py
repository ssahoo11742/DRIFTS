# atmospheric density model and space weather time series
# density from NRLMSISE-00 piecewise fit [Vallado 2004 table 8-4]
# storm model calibrated to NOAA solar cycle 24 statistics

import math
import numpy as np
from constants import T_YEAR, T_CARRINGTON

# NRLMSISE-00 piecewise exponential fit
# (base altitude km, density kg/m^3, scale height km)
ATM_LAYERS = [
    (200, 2.789e-10, 37.11), (250, 7.248e-11, 45.45),
    (300, 2.418e-11, 53.63), (350, 9.158e-12, 53.09),
    (400, 3.725e-12, 58.51), (450, 1.585e-12, 60.63),
    (500, 6.967e-13, 63.09), (550, 1.585e-13, 95.88),
    (600, 5.158e-14, 109.0), (650, 2.070e-14, 147.0),
    (700, 3.614e-15, 168.0), (750, 1.170e-15, 190.0),
    (800, 5.245e-16, 212.0), (850, 3.019e-16, 220.0),
    (900, 8.474e-17, 229.0), (950, 2.410e-17, 238.0),
    (1000, 9.661e-18, 251.0),
]

# Kp index distribution from NOAA SWPC solar cycle 24 archive
_KP_DIST = [
    (0.0, 0.12), (0.3, 0.10), (0.7, 0.09), (1.0, 0.10),
    (1.3, 0.09), (1.7, 0.08), (2.0, 0.08), (2.3, 0.07),
    (2.7, 0.06), (3.0, 0.05), (3.3, 0.04), (3.7, 0.03),
    (4.0, 0.03), (4.3, 0.02), (4.7, 0.01), (5.0, 0.01),
    (5.3, 0.005), (5.7, 0.003), (6.0, 0.002), (7.0, 0.001),
    (8.0, 0.0005), (9.0, 0.0002),
]
_kp_vals = np.array([k for k, _ in _KP_DIST])
_kp_w    = np.array([w for _, w in _KP_DIST])
_kp_w   /= _kp_w.sum()
_kp_cdf  = np.cumsum(_kp_w)


def atm_density(alt_m, f107, kp):
    # atmospheric density kg/m^3
    # base density from table lookup + exponential interpolation
    # solar activity scaling log-linear in F10.7
    # storm scaling from Picone et al 2002 eq 3
    h = alt_m / 1e3   # convert to km for table lookup

    h0, rho0, H = ATM_LAYERS[0]
    for layer in ATM_LAYERS:
        if h >= layer[0]:
            h0, rho0, H = layer
        else:
            break

    rho = rho0 * math.exp(-(h - h0) / H)

    # f10.7 solar activity correction - higher sun activity = denser atmosphere
    f107_factor = math.exp((f107 - 150.0) / 100.0 * math.log(3.0))

    # geomagnetic storm correction [Picone et al 2002]
    kp_factor = math.exp(0.32 * float(np.clip(kp, 0, 9)))

    return rho * f107_factor * kp_factor


class SpaceWeather:
    # generates a realistic F10.7 and Kp time series for one simulation run
    # amplitudes from NOAA SC24 archive, storms as poisson process
    F107_AMP_ANNUAL = 20.0   # SFU, NOAA SC24
    F107_AMP_27DAY  = 15.0   # SFU
    STORM_RATE      = 40.0   # per year, NOAA SC24 average
    STORM_KP_MU     = 5.5
    STORM_KP_SIG    = 1.0
    STORM_DUR_MU    = 1.5 * 86400   # seconds
    STORM_DUR_SIG   = 0.5 * 86400

    def __init__(self, f_baseline, duration_s, rng):
        self.f_baseline = f_baseline
        self.phi1 = rng.uniform(0, 2 * math.pi)
        self.phi2 = rng.uniform(0, 2 * math.pi)

        # generate storm events - poisson number of storms
        n_storms = rng.poisson(self.STORM_RATE * duration_s / T_YEAR)

        self.storm_times = rng.uniform(0, duration_s, n_storms)
        self.storm_kp    = np.clip(rng.normal(self.STORM_KP_MU, self.STORM_KP_SIG, n_storms), 5, 9)
        self.storm_dur   = np.clip(
            rng.normal(self.STORM_DUR_MU, self.STORM_DUR_SIG, n_storms),
            0.5 * 86400, 4 * 86400
        )
        self.n_storms = int(n_storms)

    def get(self, t_s):
        # returns (f107, kp) at time t_s seconds into simulation
        f107 = float(np.clip(
            self.f_baseline
            + self.F107_AMP_ANNUAL * math.sin(2 * math.pi * t_s / T_YEAR + self.phi1)
            + self.F107_AMP_27DAY  * math.sin(2 * math.pi * t_s / T_CARRINGTON + self.phi2),
            65.0, 300.0
        ))

        # background kp varies with 27 day cycle
        bg_idx = np.searchsorted(_kp_cdf, min(0.9999,
                    0.5 + 0.45 * math.sin(2 * math.pi * t_s / T_CARRINGTON)))
        kp = float(_kp_vals[bg_idx])

        # add storm spikes
        for t0, kp_peak, dur in zip(self.storm_times, self.storm_kp, self.storm_dur):
            dt = t_s - t0
            if 0 <= dt <= dur:
                kp += kp_peak * math.exp(-dt / (dur / 3.0))

        return f107, float(np.clip(kp, 0, 9))

    def __call__(self, t_s):
        return self.get(t_s)