import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# NOT USED ANYMORE. FRAGMENTATION ENGINE AND VOXEL BINNING TO DETERMINE DENSITY.
# -------------------------
# Constants
# -------------------------

G        = 6.674e-11        # [m^3 kg^-1 s^-2]
MU_EARTH = 3.986e14         # [m^3 s^-2]
R_EARTH  = 6378e3           # [m]
J2       = 1.08263e-3       # [dimensionless]

# -------------------------
# Collision Physics
# -------------------------

def relative_velocity(v1, v2):
    return np.linalg.norm(v1 - v2)       # [m/s]


def reduced_mass(m1, m2):
    return (m1 * m2) / (m1 + m2)         # [kg]


def impact_energy(m1, m2, v_rel):
    mu = reduced_mass(m1, m2)             # [kg]
    return 0.5 * mu * v_rel**2            # [J]


def catastrophic_breakup(E, target_mass, Q_star=40000):   # Q_star [J/kg]
    Q = E / target_mass                                    # [J/kg]
    return Q > Q_star


# -------------------------
# Fragment Physics
# -------------------------

def fragment_mass(L, density):
    r = L / 2                                   # [m]
    return (4/3) * np.pi * r**3 * density       # [kg]


def fragment_count(M, L):
    """
    Empirical fragment count model
    M [kg], L [m]
    """
    return int(0.1 * (M**0.75) * (L**-1.71))   # [dimensionless]


def sample_fragment_size(L_min, q, L_max=10.0):
    """
    Power-law sampling, clamped to [L_min, L_max]
    """
    U = np.random.random()                              # [dimensionless]
    L = L_min * (max(U, 1e-10) ** (-1/q))              # [m]
    return float(np.clip(L, L_min, L_max))             # [m]


def ejection_velocity(L, v0=20, L0=0.1, v_max=200):   # v0 [m/s], L0 [m], v_max [m/s]
    """
    Smaller fragments move faster, capped at v_max to prevent escape trajectories
    """
    return min(v0 * (L / L0)**(-0.5), v_max)          # [m/s]


# -------------------------
# Random Geometry
# -------------------------

def random_direction():
    phi   = 2 * np.pi * np.random.random()          # [rad]
    theta = np.arccos(1 - 2*np.random.random())     # [rad]
    x = np.sin(theta) * np.cos(phi)                 # [dimensionless]
    y = np.sin(theta) * np.sin(phi)                 # [dimensionless]
    z = np.cos(theta)                               # [dimensionless]
    return np.array([x, y, z])                      # [dimensionless]


# -------------------------
# Fragmentation Engine
# -------------------------

def fragmentation_engine(
    m1, m2,              # [kg]
    v1, v2,              # [m/s]
    collision_position,  # [m]
    density=2700,        # [kg/m^3]
    L_min=0.01,          # [m]
    q=1.8,               # [dimensionless]
    max_fragments=5000   # [dimensionless]
):
    v_rel = relative_velocity(v1, v2)    # [m/s]
    E     = impact_energy(m1, m2, v_rel) # [J]

    if not catastrophic_breakup(E, m1):
        print("No catastrophic breakup.")
        return []

    total_mass = m1 + m2                 # [kg]
    N = fragment_count(total_mass, L_min)
    N = min(N, max_fragments)            # [dimensionless]

    # use circular velocity at collision point so fragments stay in orbit
    r_mag = np.linalg.norm(collision_position)              # [m]
    v_circ = np.sqrt(MU_EARTH / r_mag)                      # [m/s]
    # tangential direction = cross(r_hat, z_hat) normalised
    r_hat = collision_position / r_mag                      # [dimensionless]
    t_hat = np.cross(r_hat, np.array([0, 0, 1]))
    t_hat = t_hat / np.linalg.norm(t_hat)                   # [dimensionless]
    parent_velocity = v_circ * t_hat                        # [m/s]

    fragments = []
    for _ in range(N):
        L  = sample_fragment_size(L_min, q)                                    # [m]
        m  = fragment_mass(L, density)                                         # [kg]
        ve = ejection_velocity(L)                                              # [m/s]
        direction = random_direction()                                         # [dimensionless]

        velocity = parent_velocity + ve * direction                            # [m/s]
        position = collision_position + random_direction() * np.random.uniform(0, 5)  # [m]

        fragments.append({
            "size":     L,        # [m]
            "mass":     m,        # [kg]
            "position": position, # [m]
            "velocity": velocity  # [m/s]
        })

    return fragments


# -------------------------
# Orbital Dynamics
# -------------------------

def acceleration_vectorized(positions):
    """
    J2-perturbed gravitational acceleration for N positions.
    positions: [N, 3] [m]
    returns:   [N, 3] [m/s^2]
    """
    r_mag  = np.linalg.norm(positions, axis=1, keepdims=True)          # [N,1] [m]
    zx     = positions[:, 2:3] / r_mag                                 # [dimensionless]
    factor = 1.5 * J2 * MU_EARTH * R_EARTH**2 / (r_mag**5)            # [s^-2]

    a              = -MU_EARTH * positions / r_mag**3                  # [m/s^2]
    a             +=  factor * positions * (5 * zx**2 - 1)            # [m/s^2]
    a[:, 2:3]     -= 2 * factor * positions[:, 2:3]                   # z J2 correction [m/s^2]

    return a                                                            # [m/s^2]


def propagate_fragments(fragments, dt, steps):
    """
    Vectorized RK4 propagation over all fragments simultaneously.
    dt    [s]
    steps [dimensionless]
    """
    pos = np.array([f["position"] for f in fragments], dtype=float)   # [N,3] [m]
    vel = np.array([f["velocity"] for f in fragments], dtype=float)   # [N,3] [m/s]

    for step in range(steps):
        # RK4 — correct formulation
        # k_p are position derivatives (= velocity)
        # k_v are velocity derivatives (= acceleration)
        k1_p = vel                                                     # [m/s]
        k1_v = acceleration_vectorized(pos)                            # [m/s^2]

        k2_p = vel + 0.5 * dt * k1_v                                  # [m/s]
        k2_v = acceleration_vectorized(pos + 0.5 * dt * k1_p)         # [m/s^2]

        k3_p = vel + 0.5 * dt * k2_v                                  # [m/s]
        k3_v = acceleration_vectorized(pos + 0.5 * dt * k2_p)         # [m/s^2]

        k4_p = vel + dt * k3_v                                        # [m/s]
        k4_v = acceleration_vectorized(pos + dt * k3_p)               # [m/s^2]

        pos += (dt / 6) * (k1_p + 2*k2_p + 2*k3_p + k4_p)           # [m]
        vel += (dt / 6) * (k1_v + 2*k2_v + 2*k3_v + k4_v)           # [m/s]

        # progress report every 10% of steps
        if (step + 1) % max(1, steps // 10) == 0:
            r    = np.linalg.norm(pos, axis=1)                        # [m]
            alive = ((r > R_EARTH) & (r < R_EARTH + 50000e3)).sum()
            print(f"  Step {step+1}/{steps} — fragments in valid range: {alive}")

    # write back
    for i, frag in enumerate(fragments):
        frag["position"] = pos[i]   # [m]
        frag["velocity"] = vel[i]   # [m/s]


# -------------------------------------------------------
# Density Voxels
# -------------------------------------------------------

def create_voxels(alt_min=200e3, alt_max=2000e3, voxel_size=100e3):
    """
    alt_min, alt_max, voxel_size all [m]
    returns [V, 3] array of voxel center coordinates [m]
    """
    cube_size = R_EARTH + alt_max                                              # [m]
    ax = np.arange(-cube_size, cube_size, voxel_size)                         # [m]
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing='ij')
    coords = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)           # [m]

    r    = np.linalg.norm(coords, axis=1)                                     # [m]
    mask = (r >= R_EARTH + alt_min) & (r <= R_EARTH + alt_max)
    return coords[mask]                                                        # [m]


def bin_fragments(fragments, voxels, voxel_size=100e3):
    """
    Bin fragment properties into voxels using batched nearest-neighbor.
    voxel_size [m]
    """
    voxel_volume = voxel_size ** 3                                             # [m^3]

    voxel_counts = np.zeros(len(voxels), dtype=int)                           # [fragment count]
    voxel_mass   = np.zeros(len(voxels))                                      # [kg]
    voxel_area   = np.zeros(len(voxels))                                      # [m^2]

    positions = np.array([f["position"]          for f in fragments])         # [m]
    masses    = np.array([f["mass"]              for f in fragments])         # [kg]
    areas     = np.array([np.pi*(f["size"]/2)**2 for f in fragments])         # [m^2]

    # filter fragments outside valid shell
    r    = np.linalg.norm(positions, axis=1)                                  # [m]
    mask = (r >= R_EARTH + 200e3) & (r <= R_EARTH + 2000e3)
    print(f"Fragments in valid shell: {mask.sum()} / {len(fragments)}")

    positions = positions[mask]
    masses    = masses[mask]
    areas     = areas[mask]

    # nearest-voxel via direct grid index lookup — O(1) per fragment
    # snap each fragment position to the nearest voxel using floor division
    voxel_index = {}
    for i, v in enumerate(voxels):
        key = tuple(np.round(v / 100e3).astype(int))
        voxel_index[key] = i

    missed = 0
    for j in range(len(positions)):
        key = tuple(np.round(positions[j] / 100e3).astype(int))
        if key in voxel_index:
            idx = voxel_index[key]
            voxel_counts[idx] += 1
            voxel_mass[idx]   += masses[j]                                   # [kg]
            voxel_area[idx]   += areas[j]                                    # [m^2]
        else:
            missed += 1
    print(f"  Fragments binned: {len(positions)-missed} / {len(positions)}")

    return {
        "count_density": voxel_counts / voxel_volume,   # [fragments/m^3]
        "mass_density":  voxel_mass   / voxel_volume,   # [kg/m^3]
        "cross_density": voxel_area   / voxel_volume,   # [m^-1]
    }


# -------------------------------------------------------
# Plotting
# -------------------------------------------------------

def plot_altitude_density(voxels, density):
    r        = np.linalg.norm(voxels, axis=1)                              # [m]
    altitude = (r - R_EARTH) / 1e3                                         # [km]
    theta    = np.degrees(np.arctan2(voxels[:, 1], voxels[:, 0]))          # [deg]

    datasets = [
        ("count_density", "Count Density [fragments/m³]", "Reds"),
        ("mass_density",  "Mass Density [kg/m³]",          "Blues"),
        ("cross_density", "Cross-Section Density [m⁻¹]",   "Greens"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle("Orbital Debris Density Around Earth", fontsize=14)

    for ax, (key, label, cmap) in zip(axes, datasets):
        mask = density[key] > 0
        if not np.any(mask):
            ax.set_title(label)
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        val = density[key][mask]

        sc = ax.scatter(
            theta[mask],
            altitude[mask],
            c=val,
            cmap=cmap,
            norm=mcolors.LogNorm(vmin=val.min(), vmax=val.max()),
            s=6,
            alpha=0.9
        )

        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label(label, fontsize=9)

        ax.set_xlabel("Equatorial Angle [deg]")
        ax.set_ylabel("Altitude [km]")
        ax.set_title(label, fontsize=10)
        ax.set_xlim(-180, 180)
        ax.set_ylim(0, 2000)

        for alt_ref, name in [(408, "ISS"), (1200, "LEO max")]:
            ax.axhline(alt_ref, color="gray", linewidth=0.7, linestyle="--", alpha=0.5)
            ax.text(-175, alt_ref + 20, name, fontsize=7, color="gray")

    plt.tight_layout()
    plt.show()


# -------------------------
# Multi-Collision Scenario
# -------------------------
# Realistic LEO collision scenarios at various altitudes and orbital planes.
# Altitudes chosen to match real debris-dense shells: 400-1000 km.
# Each collision has randomised azimuthal position and slight inclination offset.

np.random.seed(42)

collision_scenarios = [
    # (alt_km, mass1_kg, mass2_kg, dv_cross_ms)
    # --- original 8 ---
    (400,   500,  300,  200),   # low LEO — ISS-like shell
    (500,   800,  600,  300),   # mid LEO
    (600,  1200,  900,  250),   # Iridium-like shell
    (700,   400,  200,  400),   # high LEO
    (800,   700,  500,  350),   # debris-dense band
    (850,   300,  150,  200),   # nearby band
    (950,  1000,  800,  300),   # upper LEO
    (1000,  600,  400,  450),   # top of dense zone
    # --- 20 additional ---
    (410,   250,  180,  150),   # ISS shell neighbour
    (450,   900,  700,  280),   # mid-low LEO
    (480,   350,  250,  320),   # mid-low LEO
    (520,   600,  400,  260),   # mid LEO
    (550,   800,  550,  310),   # mid LEO
    (580,   450,  300,  290),   # mid LEO
    (620,  1100,  850,  270),   # Iridium band
    (650,   700,  500,  330),   # Iridium band
    (680,   500,  350,  380),   # upper Iridium
    (720,   300,  200,  420),   # high LEO
    (750,   900,  650,  360),   # high LEO
    (780,   400,  280,  300),   # high LEO
    (820,   600,  450,  240),   # debris band
    (880,   750,  550,  280),   # debris band
    (900,   500,  350,  320),   # upper debris band
    (920,   850,  600,  350),   # upper debris band
    (960,   400,  300,  290),   # upper LEO
    (975,   700,  500,  410),   # upper LEO
    (990,   550,  400,  370),   # near top
    (1050,  800,  600,  300),   # above dense zone
    (1100,  450,  300,  260),   # extended LEO
    (1200,  600,  400,  340),   # LEO boundary
    (1300,  500,  350,  280),   # above LEO
    (1500,  700,  500,  300),   # medium orbit fringe
    (1800,  400,  250,  250),   # high fringe
    (2000,  300,  200,  200),   # top of voxel grid
    (350,   600,  400,  180),   # very low LEO
    (380,   400,  250,  160),   # very low LEO
    # --- 100 additional random LEO collisions ---
    ( 1442,  1962,  595,  260),
    ( 1129,  1779,  395,  131),
    ( 1703,  1251,  246,  250),
    (  353,  1347,  604,  287),
    ( 1673,  1191,  895,  519),
    ( 1261,  1327,  335,  551),
    (  805,   222,  894,  154),
    (  379,  1024,  170,  549),
    ( 1984,  1322,  890,  500),
    (  311,   939,  288,  509),
    ( 1608,  1176,  302,  230),
    ( 1569,   397,   64,  360),
    (  941,  1981,  581,  424),
    ( 1140,   454,  575,  465),
    ( 1879,  1771,  609,  119),
    (  972,  1949,   71,  167),
    ( 1955,  1273,  476,  560),
    ( 1191,   617,  445,  528),
    (  459,  1538,  199,  411),
    ( 1682,   805,  920,  495),
    (  659,   121,  651,  587),
    ( 1242,  1364,  952,  403),
    (  796,  1222,  397,  577),
    ( 1687,   139,  787,  112),
    ( 1707,   544,  346,  586),
    (  676,  1764,  474,  485),
    ( 1396,  1194,  118,  548),
    (  461,   374,  148,  489),
    (  999,   364,  916,  391),
    (  464,  1658,  600,  360),
    (  544,   831,   51,  411),
    (  660,  1000,  578,  376),
    ( 1110,  1238,  504,  532),
    (  431,  1753,  690,  430),
    (  699,  1331,  775,  588),
    (  311,  1860,  493,  152),
    ( 1827,  1125,  798,  490),
    ( 1238,  1787,  243,  540),
    (  584,   948,  373,  312),
    ( 1879,  1977,  529,  575),
    ( 1221,   239,  375,  575),
    (  370,  1703,  251,  351),
    ( 1192,  1049,  166,  247),
    ( 1388,   605,  876,  138),
    ( 1661,  1372,  147,  166),
    ( 1719,   386,  396,  139),
    (  729,   439,  649,  192),
    ( 1946,  1285,  291,  480),
    ( 1092,   558,  454,  348),
    (  748,  1906,  106,  195),
    ( 1233,   865,  794,  421),
    (  941,   131,  671,  365),
    (  646,  1257,  220,  179),
    ( 1856,   513,  542,  463),
    ( 1896,   942,  255,  284),
    ( 1723,  1908,  140,  158),
    ( 1035,  1428,  496,  451),
    ( 1517,  1787,  536,  223),
    ( 1747,   411,  510,  403),
    (  434,  1380,  123,  392),
    (  996,  1451,  672,  259),
    ( 1390,  1275,  639,  123),
    ( 1959,   584,  178,  111),
    ( 1498,  1555,  845,  552),
    ( 1382,  1556,  195,  371),
    (  649,   461,  296,  169),
    (  798,   765,  702,  408),
    (  572,  1074,   81,  397),
    (  816,  1532,  674,  499),
    ( 1521,  1654,  160,  279),
    ( 1928,  1444,  765,  410),
    (  326,   621,  844,  334),
    (  831,   850,  341,  464),
    (  383,  1701,  456,  382),
    ( 1787,   752,  986,  284),
    ( 1479,  1596,  438,  493),
    ( 1705,  1628,  126,  220),
    ( 1861,  1755,  429,  264),
    (  560,   195,  663,  336),
    ( 1099,   459,  923,  338),
    ( 1228,  1033,  942,  514),
    ( 1177,   758,  209,  360),
    ( 1524,   166,  919,  393),
    ( 1698,   343,  984,  311),
    (  699,  1282,  305,  145),
    (  479,  1140,  132,  570),
    ( 1343,  1946,   89,  221),
    (  714,  1089,  583,  124),
    ( 1705,  1414,  888,  575),
    ( 1091,   758,  711,  133),
    ( 1474,  1257,  861,  256),
    (  903,   997,   74,  221),
    (  475,  1554,  805,  441),
    (  808,  1609,  799,  196),
    (  577,  1536,  493,  257),
    (  695,   298,  932,  168),
    ( 1225,  1769,  793,  393),
    (  903,  1064,  156,  588),
    ( 1565,   839,  510,  142),
    ( 1401,   350,  147,  185),
]

all_fragments = []

for i, (alt_km, mass1, mass2, dv) in enumerate(collision_scenarios):
    alt = alt_km * 1e3                                           # [m]
    r   = R_EARTH + alt                                          # [m]

    # randomise azimuthal position around the orbit
    phi = np.random.uniform(0, 2 * np.pi)                        # [rad]
    # randomise inclination offset (LEO orbits: 0-98 deg, most ~28-98)
    inc = np.random.uniform(np.radians(28), np.radians(98))      # [rad]

    # collision position on the orbital shell
    pos = np.array([
        r * np.cos(phi) * np.cos(inc),
        r * np.sin(phi),
        r * np.cos(phi) * np.sin(inc),
    ])                                                           # [m]

    # circular velocity at this altitude
    v_circ = np.sqrt(MU_EARTH / r)                               # [m/s]

    # tangential (along-track) direction
    r_hat = pos / np.linalg.norm(pos)
    z_hat = np.array([0, 0, 1])
    t_hat = np.cross(r_hat, z_hat)
    if np.linalg.norm(t_hat) < 1e-10:
        t_hat = np.array([0, 1, 0])
    t_hat = t_hat / np.linalg.norm(t_hat)                        # [dimensionless]

    # cross-track direction for relative velocity
    c_hat = np.cross(t_hat, r_hat)
    c_hat = c_hat / np.linalg.norm(c_hat)                        # [dimensionless]

    # both objects at circular velocity, offset by cross-track dv
    v1 = v_circ * t_hat + dv * c_hat                             # [m/s]
    v2 = v_circ * t_hat - dv * c_hat                             # [m/s]

    frags = fragmentation_engine(mass1, mass2, v1, v2, pos, max_fragments=5000)
    all_fragments.extend(frags)
    print(f"Collision {i+1}: alt={alt_km} km, {len(frags)} fragments")

print(f"Total fragments: {len(all_fragments)}")

propagate_fragments(all_fragments, dt=60, steps=1440)            # dt=60s, 1 day
print("Propagation complete.")

voxels = create_voxels()
print(f"Voxels created: {len(voxels)}")

density = bin_fragments(all_fragments, voxels)

i = np.argmax(density["count_density"])
print(f"Hottest voxel position: {voxels[i]} m")
print(f"Count density:  {density['count_density'][i]:.4e} fragments/m^3")
print(f"Mass density:   {density['mass_density'][i]:.4e} kg/m^3")
print(f"Cross density:  {density['cross_density'][i]:.4e} m^-1")

plot_altitude_density(voxels, density)