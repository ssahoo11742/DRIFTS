# debris impact model
# handles: fragment sampling (NSBM), impact direction (vMF), Cd random walk
# the direction model is the tricky part - see compute_impact_geometry

import math
import numpy as np
from constants import (DEBRIS_INC_POP, MU, R_EARTH,
                       CD_MEAN, CD_SIGMA, CD_MIN, CD_MAX,
                       CD_TAU_S, CD_DRIFT_FRAC)


def compute_impact_geometry(inc_deg, v_circ):
    # compute the 3D mean impact direction in RSW frame from first principles
    # this is derived from the actual debris population - no free parameters
    #
    # key insight: most debris is in near-retrograde (97-98 deg) sun-sync orbits
    # when these hit a prograde satellite the relative velocity has a big
    # cross-track (W) component, not just along-track (S)
    # W kicks change inclination, which drag never erases - thats the signal
    #
    # process: for each debris inc in Klinkrad table, average the relative
    # velocity vector over all possible debris RAAN values (36 samples)
    # then flux-weight (fraction * v_rel) and find the mean direction

    i_sat = math.radians(inc_deg)

    # RSW frame unit vectors at ascending node, RAAN=0
    S_hat = np.array([0.0, math.cos(i_sat), math.sin(i_sat)])
    W_hat = np.array([0.0, -math.sin(i_sat), math.cos(i_sat)])
    v_sat = S_hat * v_circ

    wR = 0.0
    wS = 0.0
    wW = 0.0
    wtot = 0.0
    vr_vals = []
    vr_wts  = []

    for inc2_deg, frac in DEBRIS_INC_POP:
        i_d = math.radians(inc2_deg)

        # average over 36 RAAN values for the debris orbit
        rs_sum = 0.0
        ss_sum = 0.0
        ws_sum = 0.0
        vr_sum = 0.0
        count  = 0

        for phi in np.linspace(0, 2 * math.pi, 36, endpoint=False):
            v_deb = v_circ * np.array([
                -math.sin(phi) * math.cos(i_d),
                 math.cos(phi) * math.cos(i_d),
                 math.sin(i_d)
            ])
            v_rel = v_deb - v_sat
            vr    = float(np.linalg.norm(v_rel))
            if vr < 100.0:
                continue

            vh      = v_rel / vr
            rs_sum += float(vh[0])
            ss_sum += float(np.dot(vh, S_hat))
            ws_sum += float(np.dot(vh, W_hat))
            vr_sum += vr
            count  += 1

        if count < 1:
            continue

        vr_mean = vr_sum / count
        fw      = frac * vr_mean

        wR   += fw * rs_sum / count
        wS   += fw * ss_sum / count
        wW   += fw * ws_sum / count
        wtot += fw
        vr_vals.append(vr_mean)
        vr_wts.append(fw)

    if wtot < 1e-10:
        return {
            "mu_rsw":    np.array([0.0, -1.0, 0.0]),
            "kappa":     1.0,
            "mean_vrel": v_circ,
            "std_vrel":  1000.0,
        }

    mu_raw = np.array([wR, wS, wW]) / wtot
    mu_mag = float(np.linalg.norm(mu_raw))
    mu_hat = mu_raw / max(mu_mag, 1e-10)

    # invert langevin function to get vMF kappa
    # L(k) = coth(k) - 1/k = mu_mag
    mean_cos = float(np.clip(mu_mag, 0.01, 0.999))

    def langevin(k):
        if k < 1e-6:
            return k / 3.0
        return 1.0 / math.tanh(k) - 1.0 / k

    lo = 0.001
    hi = 200.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if langevin(mid) < mean_cos:
            lo = mid
        else:
            hi = mid
    kappa = (lo + hi) / 2.0

    # flux weighted v_rel stats
    wa  = np.array(vr_wts)
    wa /= wa.sum()
    vra = np.array(vr_vals)
    mean_vr = float(np.dot(vra, wa))
    std_vr  = float(math.sqrt(np.dot(wa, (vra - mean_vr)**2)))

    return {
        "mu_rsw":    mu_hat,
        "kappa":     kappa,
        "mean_vrel": mean_vr,
        "std_vrel":  std_vr,
    }


def sample_vmf(mu, kappa, rng):
    # sample unit vector from von Mises-Fisher distribution
    # Wood 1994 acceptance-rejection method
    for _ in range(10000):
        xi   = rng.standard_normal(3)
        norm = float(np.linalg.norm(xi))
        if norm < 1e-12:
            continue
        xi /= norm
        if rng.random() < math.exp(kappa * (float(np.dot(xi, mu)) - 1.0)):
            return xi
    return mu.copy()


def nsbm_fragment(rng, sat_mass_kg, L_min_m=0.01):
    # sample one debris fragment from NASA Standard Breakup Model [Johnson et al 2001]
    # power law size distribution, characteristic length -> mass via A/M relation
    # returns (Lc_m, mass_kg, area_m2)
    alpha = 1.71
    L_max = min(sat_mass_kg**(1.0/3.0) * 2.0, 10.0)

    Lc = L_min_m  # fallback
    for _ in range(1000):
        u  = rng.uniform()
        Lc = L_min_m * (1.0 - u)**(-1.0 / alpha)
        if Lc <= L_max:
            break

    # A/M ratio from size [JOH01 table 2]
    if Lc < 0.00167:
        log_am = -0.3 * math.log10(Lc) - 1.4
    else:
        log_am = 0.97 * math.log10(Lc) + 1.149

    am   = 10.0**log_am
    area = math.pi * (Lc / 2.0)**2
    mass = area / am if am > 1e-20 else 1e-9

    return float(Lc), float(mass), float(area)


def make_cd_series(base_cd, n_steps, dt, rng):
    # Ornstein-Uhlenbeck random walk for drag coefficient over time
    # models tumbling dead satellite slowly changing cross section
    # params from Vallado & Cefola 2012
    sigma = base_cd * CD_DRIFT_FRAC * math.sqrt(2 * dt / CD_TAU_S)

    cd    = np.empty(n_steps)
    cd[0] = base_cd

    for i in range(1, n_steps):
        drift    = (dt / CD_TAU_S) * (base_cd - cd[i-1])
        diffuse  = sigma * rng.normal()
        cd[i]    = cd[i-1] + drift + diffuse

    return np.clip(cd, CD_MIN, CD_MAX)