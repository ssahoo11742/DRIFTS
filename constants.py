# physical constants used throughout DRIFTS
# all values from named sources, dont change these without checking the reference

import math

# earth gravity [WGS84]
MU = 3.986004418e14       # m^3/s^2
R_EARTH = 6.371e6         # mean radius, meters
RE_EQ = 6.378137e6        # equatorial radius [WGS84]
OMEGA_EARTH = 7.2921150e-5  # rad/s [WGS84]

# moon and sun gravity params [Montenbruck & Gill 2000]
MU_MOON = 4.902800066e12
MU_SUN  = 1.327124400e20

# gravity harmonics [EGM96]
J2 =  1.08263e-3
J3 = -2.53265e-6
J4 = -1.61962e-6

# time constants [IAU]
T_YEAR       = 365.25  * 86400
T_SIDEREAL   = 365.25636 * 86400   # sidereal year
T_CARRINGTON = 27.2753 * 86400     # synodic carrington rotation

# solar/atmospheric
P_SRP     = 4.56e-6    # solar radiation pressure at 1 AU, N/m^2 [IAU]
AU        = 1.496e11   # meters [IAU]
OBLIQUITY = 23.43929111 * math.pi / 180.0  # J2000 ecliptic obliquity [IAU]

# reentry threshold
REENTRY_ALT = 100e3   # karman line, meters

# TLE noise sigmas in mean element space
# derived from Vallado et al 2006 table 3, propagated through Gauss VOP
# at representative 600km 60deg orbit
SIGMA_A_M  = 541.0    # meters, semi major axis
SIGMA_ECC  = 1.2e-5
SIGMA_INC  = 1.5e-5   # radians
SIGMA_RAAN = 2.0e-4   # radians
SIGMA_ARGP = 3.0e-4   # radians
SIGMA_M    = 8.5e-4   # radians

# drag coefficient params [Moe & Moe 2005]
CD_MEAN  = 2.2
CD_SIGMA = 0.2
CD_MIN   = 1.8
CD_MAX   = 2.8

# B* OU drift params [Vallado & Cefola 2012]
CD_TAU_S      = 5.0 * 86400   # 5 day correlation timescale
CD_DRIFT_FRAC = 0.20           # 20% sigma per update

# detection floor - below this SNR<1 at 1 year, 500-700km
# empirical from signal analysis
DETECTION_FLOOR = 1e-11   # frags/m^3

# debris population inclination distribution [Klinkrad 2006 Table 2.1]
_DEBRIS_INC_RAW = [
    (0,   0.02), (10,  0.02), (20,  0.03), (28,  0.05),
    (40,  0.05), (51,  0.08), (65,  0.07), (74,  0.05),
    (82,  0.06), (90,  0.05), (97,  0.15), (98,  0.15),
    (100, 0.05), (110, 0.04), (120, 0.03), (150, 0.03),
    (180, 0.07),
]
_tot = sum(f for _, f in _DEBRIS_INC_RAW)
DEBRIS_INC_POP = [(inc, frac / _tot) for inc, frac in _DEBRIS_INC_RAW]

# sample TLEs used as fallback when no real tle file provided
SAMPLE_TLES = [
    ("ISS (ZARYA)",
     "1 25544U 98067A   24001.50000000  .00001793  00000-0  40702-4 0  9990",
     "2 25544  51.6400 120.0000 0001234  45.0000 315.0000 15.49560000440000"),
    ("SENTINEL-2A",
     "1 40697U 15028A   24001.50000000  .00000100  00000-0  55000-5 0  9990",
     "2 40697  98.5700 100.0000 0001100  90.0000 270.0000 14.30818200450000"),
    ("STARLINK-1",
     "1 44235U 19029D   24001.50000000  .00002500  00000-0  17500-3 0  9990",
     "2 44235  53.0000  80.0000 0001500  60.0000 300.0000 15.06390000440000"),
    ("SL-8 DEB",
     "1 14820U 84020B   24001.50000000  .00000500  00000-0  90000-4 0  9990",
     "2 14820  82.9300 200.0000 0050000 270.0000  90.0000 13.82050000440000"),
    ("COSMOS 2251 DEB",
     "1 33791U 09005B   24001.50000000  .00000300  00000-0  50000-4 0  9990",
     "2 33791  74.0000 150.0000 0070000 200.0000 160.0000 14.10000000440000"),
]