# propagator and ensemble runner
# propagate() is the main physics loop - runs one clean or debris trajectory
# run_ensemble() pairs clean + debris runs for one TLE and density value

import math
import numpy as np
from constants import (MU, R_EARTH, REENTRY_ALT,
                       CD_MEAN, CD_SIGMA, CD_MIN, CD_MAX,
                       DETECTION_FLOOR)
from orbital import (MeanElements, brouwer_rates, drag_rates,
                     srp_ecc_rate, third_body_rates, gauss_vop)
from atmosphere import SpaceWeather, atm_density
from ephemeris import sun_pos_eci, moon_pos_eci
from impacts import compute_impact_geometry, sample_vmf, nsbm_fragment, make_cd_series
from tle_io import (parse_tle, tle_to_elements, elements_to_tle,
                    inject_tle_noise, load_tles_from_file)


def propagate(el0, debris_density, sat_mass, cd_series,
              area, weather, epoch_jd, dt, duration, rec_interval,
              rng_noise, rng_impacts, add_noise=True):
    # propagate mean elements forward using Brouwer secular rates
    # returns (snapshots, final_elements, reentered, n_impacts, total_dv)
    #
    # cd_series is pre-computed and shared between clean and debris runs
    # so drag differences exactly cancel in the delta - only impacts remain
    # rng_noise is same seed for both runs - measurement noise also cancels
    # rng_impacts is the only difference between clean and debris runs

    n_steps   = int(duration / dt)
    rec_every = max(1, int(rec_interval / dt))

    # precompute impact geometry for this inclination - doesnt change during run
    v_circ = math.sqrt(MU / el0.a)
    geom   = compute_impact_geometry(math.degrees(el0.inc), v_circ)
    kappa   = geom["kappa"]
    mean_vr = geom["mean_vrel"]
    std_vr  = geom["std_vrel"]
    mu_rsw  = geom["mu_rsw"]

    el        = el0.copy()
    snapshots = []
    reentered = False
    n_impacts = 0
    total_dv  = 0.0

    for step in range(n_steps):
        t   = float(step * dt)
        alt = el.alt_m()

        if alt < REENTRY_ALT:
            reentered = True
            break

        f107, kp  = weather(t)
        rho       = atm_density(alt, f107, kp)
        Cd        = float(cd_series[step])

        r_sun  = sun_pos_eci(t, epoch_jd)
        r_moon = moon_pos_eci(t, epoch_jd)

        # compute all secular rates for this timestep
        sec           = brouwer_rates(el.a, el.ecc, el.inc)
        da_d, de_d    = drag_rates(el.a, el.ecc, Cd, area, sat_mass, rho)
        de_srp        = srp_ecc_rate(el.a, area, sat_mass, r_sun)
        di_3b, de_3b  = third_body_rates(el.a, el.ecc, el.inc, r_moon, r_sun)

        # step all elements forward
        el.a    = max(el.a + da_d * dt, R_EARTH + 80e3)
        el.ecc  = float(np.clip(el.ecc + (de_d + de_srp + de_3b) * dt, 0.0, 0.99))
        el.inc  += di_3b * dt
        el.raan  = (el.raan + sec["d_raan"] * dt) % (2 * math.pi)
        el.argp  = (el.argp + sec["d_argp"] * dt) % (2 * math.pi)
        el.M     = (el.M    + (sec["n"] + sec["dn_j2"]) * dt) % (2 * math.pi)

        # debris impacts - poisson sampling, correct 3D RSW direction
        # using poisson not bernoulli so multiple impacts per step work correctly
        if debris_density > 0 and rng_impacts is not None:
            vri  = float(np.clip(rng_impacts.normal(mean_vr, std_vr), 500, 15000))
            lam  = debris_density * area * vri * dt
            hits = int(rng_impacts.poisson(lam))

            for _ in range(hits):
                _, frag_mass, _ = nsbm_fragment(rng_impacts, sat_mass)
                dv_mag  = frag_mass * vri / sat_mass
                dir_rsw = sample_vmf(mu_rsw, kappa, rng_impacts)
                dv_rsw  = dir_rsw * dv_mag

                # apply kick via gauss VOP - nu ~ M for near circular orbits
                da, de, di, dOm, darg = gauss_vop(
                    el.a, el.ecc, el.inc, el.argp, el.M, dv_rsw)

                el.a    = max(el.a + da, R_EARTH + 80e3)
                el.ecc  = float(np.clip(el.ecc + de, 0.0, 0.99))
                el.inc  += di
                el.raan  = (el.raan + dOm)  % (2 * math.pi)
                el.argp  = (el.argp + darg) % (2 * math.pi)

                n_impacts += 1
                total_dv  += dv_mag

                if el.alt_m() < REENTRY_ALT:
                    reentered = True
                    break

            if reentered:
                break

        # record snapshot
        if step % rec_every == 0:
            er = el.copy()
            if add_noise:
                er.a, er.ecc, er.inc, er.raan, er.argp, er.M = inject_tle_noise(
                    er.a, er.ecc, er.inc, er.raan, er.argp, er.M, rng_noise)

            snapshots.append({
                "t_days":   t / 86400.0,
                "a_m":      er.a,
                "ecc":      er.ecc,
                "inc_deg":  math.degrees(er.inc),
                "raan_deg": math.degrees(er.raan),
                "argp_deg": math.degrees(er.argp),
                "M_deg":    math.degrees(er.M),
                "alt_km":   er.alt_m() / 1e3,
                "n_revday": er.mean_motion() * 86400 / (2 * math.pi),
                "f107":     f107,
                "kp":       kp,
            })

    return snapshots, el, reentered, n_impacts, total_dv


def extract_features(snaps_clean, snaps_debris,
                     bstar_clean, bstar_debris,
                     duration_days, alt_km, inc_deg):
    # compute ML features from two orbit time series
    # all features are computable from real TLE archives - no sim internals needed
    # slope features capture rate of divergence, more robust than endpoint only

    n = min(len(snaps_clean), len(snaps_debris))
    zeros = {k: 0.0 for k in ["slope_dn", "mean_dn", "slope_dinc",
                                "mean_dinc", "mean_decc", "mean_dsma_km",
                                "bstar_ratio", "alt_km", "inc_deg",
                                "duration_days", "n_snaps"]}
    if n < 2:
        return zeros

    rc = snaps_clean[:n]
    rd = snaps_debris[:n]

    t   = np.array([s["t_days"]  for s in rc])
    nc  = np.array([s["n_revday"] for s in rc])
    nd  = np.array([s["n_revday"] for s in rd])
    ac  = np.array([s["a_m"]     for s in rc])
    ad  = np.array([s["a_m"]     for s in rd])
    ec  = np.array([s["ecc"]     for s in rc])
    ed  = np.array([s["ecc"]     for s in rd])
    ic  = np.array([s["inc_deg"] for s in rc])
    id_ = np.array([s["inc_deg"] for s in rd])

    dn   = nd - nc
    da   = (ad - ac) / 1e3   # km
    decc = ed - ec
    dinc = id_ - ic

    def linslope(y):
        if len(y) < 2:
            return 0.0
        t0 = t - t[0]
        A  = np.zeros((len(t0), 2))
        for k in range(len(t0)):
            A[k, 0] = t0[k]
            A[k, 1] = 1.0
        try:
            result = np.linalg.lstsq(A, y, rcond=None)
            return float(result[0][0])
        except Exception:
            return 0.0

    br = bstar_debris / bstar_clean if abs(bstar_clean) > 1e-15 else 1.0

    return {
        "slope_dn":      linslope(dn),
        "mean_dn":       float(np.mean(dn)),
        "slope_dinc":    linslope(dinc),   # primary signal - drag cant change inc
        "mean_dinc":     float(np.mean(dinc)),
        "mean_decc":     float(np.mean(decc)),
        "mean_dsma_km":  float(np.mean(da)),
        "bstar_ratio":   float(br),
        "alt_km":        float(alt_km),
        "inc_deg":       float(inc_deg),
        "duration_days": float(duration_days),
        "n_snaps":       int(n),
    }


def run_ensemble(tle_name, tle_line1, tle_line2,
                 debris_density=None,
                 sat_mass=None,
                 sat_area=None,
                 f107_baseline=None,
                 n_runs=8,
                 dt=3600.0,
                 rec_interval=86400.0,
                 duration=365.25 * 86400,
                 add_noise=True,
                 seed=None):
    # run n_runs paired (clean, debris) simulations for one TLE and density value
    # returns one training record per run, not ensemble stats
    # ensemble stats are stored separately for UQ but NOT used as training features
    # because at inference time you only have one real TLE pair, not 8 runs

    rng = np.random.default_rng(seed)
    tle = parse_tle(tle_name, tle_line1, tle_line2)
    el0 = tle_to_elements(tle)

    if debris_density is None:
        debris_density = float(10 ** rng.uniform(-12, -8))
    if f107_baseline is None:
        f107_baseline = float(rng.uniform(70, 250))
    if sat_mass is None:
        sat_mass = float(rng.uniform(100, 3000))
    if sat_area is None:
        sat_area = float(rng.uniform(1, 50))

    base_cd = float(np.clip(rng.normal(CD_MEAN, CD_SIGMA), CD_MIN, CD_MAX))
    weather  = SpaceWeather(f107_baseline, duration, rng)
    dur_days = duration / 86400.0
    n_steps  = int(duration / dt)

    # detection floor scales with sqrt of duration (signal linear, noise sqrt)
    snr_scale    = math.sqrt(dur_days / 365.25)
    below_detect = debris_density < (DETECTION_FLOOR / snr_scale)

    training_records = []
    ens_feats        = []

    for i in range(n_runs):
        rs = int(rng.integers(1 << 31))

        # shared Cd series - same physical object in both runs
        # this makes drag exactly cancel in the delta, leaving only impact signal
        shared_cd = make_cd_series(base_cd, n_steps, dt, np.random.default_rng(rs))

        # same noise seed for both runs - measurement noise also cancels
        rng_nc = np.random.default_rng(rs + 200_000)
        rng_nd = np.random.default_rng(rs + 200_000)

        # only the impact seed differs between runs
        rng_imp = np.random.default_rng(rs + 100_000)

        snaps_c, el_cf, c_re, _, _ = propagate(
            el0, 0.0, sat_mass, shared_cd, sat_area,
            weather, tle["epoch_jd"], dt, duration, rec_interval,
            rng_nc, None, add_noise)

        snaps_d, el_df, d_re, n_imp, tot_dv = propagate(
            el0, debris_density, sat_mass, shared_cd, sat_area,
            weather, tle["epoch_jd"], dt, duration, rec_interval,
            rng_nd, rng_imp, add_noise)

        # estimate effective B* from SMA decay ratio
        # only reliable if clean run decayed enough (>100m)
        da_c = el_cf.a - el0.a
        da_d = el_df.a - el0.a
        bs0  = tle["bstar"] if abs(tle["bstar"]) > 1e-15 else 1e-5
        bs_d = bs0 * (da_d / da_c) if abs(da_c) > 100.0 else bs0

        feats = extract_features(snaps_c, snaps_d, bs0, bs_d,
                                  dur_days, el0.alt_m() / 1e3,
                                  math.degrees(el0.inc))

        _, cl1, cl2 = elements_to_tle(el_cf, tle, duration)
        _, dl1, dl2 = elements_to_tle(el_df, tle, duration)

        training_records.append({
            "features":          feats,
            "log10_density":     math.log10(debris_density),
            "debris_density":    debris_density,
            "below_detection":   below_detect,
            "run_idx":           i,
            "n_impacts":         n_imp,
            "total_dv_ms":       tot_dv,
            "reentered_clean":   c_re,
            "reentered_debris":  d_re,
            "clean_final_tle":   {"line1": cl1, "line2": cl2},
            "debris_final_tle":  {"line1": dl1, "line2": dl2},
        })
        ens_feats.append(feats)

    # ensemble stats for UQ only - do NOT use as training features
    fkeys    = list(ens_feats[0].keys()) if ens_feats else []
    ens_meta = {}
    for k in fkeys:
        vals = [f[k] for f in ens_feats]
        ens_meta[f"mean_{k}"] = float(np.mean(vals))
        ens_meta[f"std_{k}"]  = float(np.std(vals))

    return {
        "tle_name":          tle["name"],
        "norad_id":          tle["norad_id"],
        "tle_epoch":         tle["epoch_str"],
        "input_tle":         {"line1": tle_line1, "line2": tle_line2},
        "initial_alt_km":    el0.alt_m() / 1e3,
        "initial_inc_deg":   math.degrees(el0.inc),
        "debris_density":    debris_density,
        "log10_density":     math.log10(debris_density),
        "below_detection":   below_detect,
        "f107_baseline":     f107_baseline,
        "sat_mass_kg":       sat_mass,
        "sat_area_m2":       sat_area,
        "base_cd":           base_cd,
        "duration_days":     dur_days,
        "n_runs":            n_runs,
        "n_storms":          weather.n_storms,
        "training_records":  training_records,
        "ensemble_metadata": ens_meta,
    }


def features_from_tle_pair(name_e, l1e, l2e, name_l, l1l, l2l):
    # extract ML features from two real TLEs of the same object
    # this is the inference interface - same features as training
    # endpoint only (2 snaps), use a time series for better SNR
    te = parse_tle(name_e, l1e, l2e)
    tl = parse_tle(name_l, l1l, l2l)
    dt = (tl["epoch_dt"] - te["epoch_dt"]).total_seconds() / 86400.0

    se = {"t_days": 0.0,  "n_revday": te["n_revday"], "a_m": te["a"],
          "ecc": te["ecc"], "inc_deg": math.degrees(te["inc"])}
    sl = {"t_days": dt,   "n_revday": tl["n_revday"], "a_m": tl["a"],
          "ecc": tl["ecc"], "inc_deg": math.degrees(tl["inc"])}

    return extract_features([se, sl], [se, sl],
                             te["bstar"], tl["bstar"],
                             dt, te["a"] / 1e3 - 6371.0,
                             math.degrees(te["inc"]))