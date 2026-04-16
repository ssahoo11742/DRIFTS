# DRIFTS
## Debris Residual Inference via Flight Trajectory Simulation

*An orbital debris density inference system using decommissioned satellites as passive environmental sensors.*

---

## The Problem We Are Trying to Solve

There are approximately 27,000 tracked objects in Earth orbit right now, and an estimated 500,000 to 1,000,000 untracked fragments larger than 1cm , each one capable of destroying a satellite on impact. The US Space Surveillance Network can track objects down to roughly 10cm in diameter from the ground. Everything smaller is invisible to radar but still dangerous. We have no direct way to measure how dense this invisible debris field is in any given region of space.

This project asks: **can we use the satellites already up there as passive sensors to measure the debris density around them?**

The core observation is this. A satellite in low Earth orbit (LEO) is being continuously bombarded by tiny debris particles , paint flecks, frozen propellant droplets, fragments from old explosions , at relative speeds of 5–14 km/s. Each impact delivers a tiny kick to the satellite. Individually these kicks are unmeasurably small. But over months and years, thousands of them accumulate into a net orbital perturbation that is, in principle, detectable. If we can separate this accumulated signal from all the other forces acting on the satellite , primarily atmospheric drag , we can work backwards to estimate how dense the debris field must have been to produce that signal.

The satellites we want to study are **decommissioned, non-maneuvering objects** , dead satellites, rocket bodies, old debris. These are ideal probes because they have no thrusters firing, no attitude control systems making corrections. Their orbit evolves purely in response to the environment. Any deviation from the expected atmospheric decay trajectory must come from an environmental perturbation , including debris impacts.

---

## What a TLE Is and Why It Matters

Before going further, we need to understand the data format this project is built around: the **Two-Line Element set**, or TLE.

Every tracked object in Earth orbit is periodically observed by the Space Surveillance Network , a global array of radar and optical sensors. Each observation gives a noisy measurement of where the object is. Every few days, these observations are fed into a fitting algorithm that finds the best set of orbital parameters to describe the object's recent trajectory. The output of this fit is compressed into 69 characters of text per line, two lines total , the TLE.

A TLE encodes six numbers that completely describe an orbit: inclination (the tilt of the orbital plane relative to Earth's equator), right ascension of the ascending node (where the orbital plane crosses the equator going northward), eccentricity (how elliptical vs circular the orbit is), argument of perigee (where the closest approach point is within the orbit), mean anomaly (where the satellite currently is within its orbit), and mean motion (how many revolutions per day). There is also a drag term called B* that captures how much the orbit is decaying due to atmospheric drag.

The TLE is not a perfect description of the satellite's state. It is a least-squares fit to noisy radar data, and the fit has residuals. A freshly-updated TLE for a well-tracked LEO satellite has position uncertainty of roughly 71m in the radial direction, 541m along the direction of travel (along-track), and 80m perpendicular to the orbital plane (cross-track). These numbers come from a landmark 2006 study by Vallado et al. who systematically measured SGP4 fit residuals across thousands of real observations. The along-track direction dominates by about 7.6 times , this is expected, because that is the direction where uncertainty in the drag force accumulates into position error over time.

The Space Surveillance Network publishes TLEs for every tracked object for free at space-track.org. This project pulls real TLEs from that catalogue as the starting point for simulations.

---

## The Strategy: Two Trajectories, One Signal

The fundamental technique of this project is a **differential measurement**. For each satellite TLE we pull from Space-Track, we run two simulations starting from the exact same initial state:

**Run 1 , the clean baseline:** Propagate the satellite forward in time with zero debris. The only forces acting on it are gravity, atmospheric drag, and solar radiation pressure. At the end we have what the orbit *would* look like if there were no debris.

**Run 2 , the debris run:** Propagate the same satellite from the same initial state, but now with a randomly assigned debris density `ρ`. Throughout the propagation, at each timestep, debris impacts occur stochastically. Each impact delivers a small velocity impulse to the satellite. At the end we have what the orbit *actually* looks like in that debris environment.

The difference between these two final states , encoded as a pair of TLEs , is our debris signal. By construction it contains no atmospheric drag (identical in both runs), no solar pressure (identical), no gravity harmonics (identical). It contains only the accumulated effect of debris impacts. The ground truth label `ρ` is known exactly because we assigned it. This gives us a supervised learning dataset: thousands of (orbit difference, debris density) pairs.

The ML model's job is then to invert this relationship , given an observed orbit difference between two real TLEs of the same object taken months apart, what debris density would explain it?

---

## From TLE to Initial State: The Orbital Mechanics

Before we can propagate anything, we need to convert the TLE's orbital elements into a Cartesian position and velocity vector that our physics integrator can work with. This conversion involves a chain of steps.

The TLE gives us mean motion `n` (revolutions per day), from which we derive the semi-major axis `a` , the average orbital radius:

```
n_rad = n × 2π / 86400    [rad/s]
a = (μ / n_rad²)^(1/3)    [m]
```

where `μ = 3.986004418×10¹⁴ m³/s²` is Earth's gravitational parameter from WGS84. For a typical ISS orbit with n ≈ 15.5 rev/day, this gives a ≈ 6796 km , about 425 km above Earth's surface.

Next we solve **Kepler's equation** to find where in its orbit the satellite currently sits. The TLE gives mean anomaly `M` (a uniform angle that increases at constant rate), but we need eccentric anomaly `E` (related to the actual geometry of the ellipse). These are connected by:

```
M = E - e·sin(E)
```

This transcendental equation has no closed form solution. We solve it iteratively using Newton's method, which converges in typically 3–5 iterations to machine precision:

```
Eₙ₊₁ = Eₙ + (M - Eₙ + e·sin(Eₙ)) / (1 - e·cos(Eₙ))
```

From `E` we get true anomaly `ν` (the actual geometric angle of the satellite from perigee):

```
ν = 2·atan2(√(1+e)·sin(E/2),  √(1-e)·cos(E/2))
```

With `ν` in hand, we can write the position and velocity in the **perifocal frame** , a coordinate system aligned with the orbit itself, where x points toward perigee and y is 90° ahead in the direction of motion:

```
r_pf = (p / (1 + e·cos ν)) · [cos ν,  sin ν,  0]ᵀ
v_pf = √(μ/p) · [-sin ν,  e + cos ν,  0]ᵀ
p = a(1 - e²)   (semi-latus rectum)
```

Finally we rotate from the perifocal frame to ECI using three successive rotations by the argument of perigee `ω`, inclination `i`, and right ascension of ascending node `Ω`:

```
R = R₃(-Ω) · R₁(-i) · R₃(-ω)
(r_ECI, v_ECI) = R · (r_pf, v_pf)
```

This gives us a precise Cartesian position (metres) and velocity (m/s) in Earth-Centred Inertial coordinates , the starting point for numerical integration.

---

## The Physics of Propagation

We propagate the state vector `(r, v)` forward in time using a standard 4th-order Runge-Kutta integrator with a fixed 60-second timestep. Over one year this means 525,960 integration steps. At each step we compute the total acceleration acting on the satellite from all relevant forces.

### Gravity: J2, J3, J4

A perfect sphere would produce pure `1/r²` gravity. Earth is not a perfect sphere , it bulges at the equator (oblateness) and has other shape irregularities. These deviations from spherical symmetry produce perturbations to the gravitational acceleration that are captured by the EGM96 spherical harmonic gravity model. We include the J2, J3, and J4 zonal harmonics.

**J2** is by far the largest, roughly 1000 times stronger than J3 or J4. It arises from Earth's equatorial bulge. Its effects are visible on timescales of days: it causes the orbital plane to precess (RAAN drifts at up to 7°/day for low-altitude prograde orbits) and the argument of perigee to rotate. Its acceleration is:

```
a_J2 = (3/2)·J2·μ·Rₑ² / r⁵  ·  [(5z²/r² - 1)·x,  (5z²/r² - 1)·y,  (5z²/r² - 3)·z]ᵀ
J2 = 1.08263×10⁻³   [EGM96]
```

**J3** captures the slight north-south asymmetry of Earth's shape (the planet is very slightly pear-shaped). It introduces a slow eccentricity variation that depends on inclination. Its coefficient is:

```
J3 = -2.53265×10⁻⁶   [EGM96]
```

**J4** is the next even zonal harmonic and affects the long-period evolution of eccentricity and inclination. At the ~10⁻³ level relative to J2:

```
J4 = -1.61962×10⁻⁶   [EGM96]
```

Including J3 and J4 matters for year-long simulations where small systematic errors accumulate, though they are negligible for any individual orbit.

### Atmospheric Drag

For satellites below about 1000 km, atmospheric drag is the dominant perturbation , typically 100 to 10,000 times larger than any other non-gravitational force. The drag deceleration is:

```
a_drag = -½ · Cd · (A/m) · ρ_atm · |v_rel|² · v̂_rel
```

Here `Cd` is the drag coefficient, `A/m` is the area-to-mass ratio, `ρ_atm` is the local atmospheric density, and `v_rel` is the velocity of the satellite **relative to the atmosphere** , not relative to the ground.

This last point is subtle but important. The atmosphere co-rotates with Earth. At the equator at 550km altitude, the atmosphere is moving eastward at about 504 m/s. A satellite in a 550km prograde orbit moves at about 7.6 km/s, so the relative velocity is about 7.1 km/s rather than 7.6 km/s. Since drag force scales as v², this is a 13% correction that cannot be ignored. We compute:

```
v_atm = ω_E × r = ωₑ · [-y, x, 0]ᵀ      ωₑ = 7.2921150×10⁻⁵ rad/s  [WGS84]
v_rel = v_inertial - v_atm
```

**Atmospheric density** is computed from a piecewise exponential model fitted to the NRLMSISE-00 atmospheric model (the standard reference model used in astrodynamics):

```
ρ_base(h) = ρ₀ · exp(-(h - h₀) / H)
```

where `h₀`, `ρ₀`, and scale height `H` are tabulated for each 50km altitude band from 200km to 1000km. On top of this base density, two corrections are applied.

The first is solar activity. The sun drives extreme ultraviolet radiation that heats and expands the upper atmosphere. The primary proxy for solar UV output is the F10.7 solar flux index, measured daily by radio astronomers. Higher F10.7 means denser upper atmosphere and more drag. The density response is approximately log-linear:

```
ρ_solar(F10.7) = ρ_base · exp((F10.7 - 150) / 100 · ln 3)
```

This gives roughly 3× density variation between solar minimum (F10.7 ≈ 70) and solar maximum (F10.7 ≈ 250). F10.7 varies on two timescales: the 27.27-day Carrington rotation (active regions rotate into and out of view of Earth) and an annual cycle. Both are modelled as sinusoids with amplitudes from NOAA solar cycle 24 measurements:

```
F10.7(t) = F_base + 20·sin(2πt/T_year + φ₁) + 15·sin(2πt/T_carr + φ₂)
```

The second correction is geomagnetic activity. When the sun fires energetic particles toward Earth, the interaction with Earth's magnetic field heats the upper atmosphere dramatically , a process measured by the Kp index. A severe geomagnetic storm (Kp=8) can increase atmospheric density by 10–15× at 400km altitude within hours. Picone et al. (2002) give the parameterisation:

```
ρ_storm(Kp) = ρ · exp(0.32 · Kp)
```

We model storm events as a Poisson process with rate 40 storms/year, peak Kp drawn from N(5.5, 1²), and duration N(1.5, 0.5²) days , all calibrated to NOAA SWPC solar cycle 24 statistics.

**Drag coefficient Cd** is not a fixed constant. It depends on satellite shape, material, and attitude, and for a tumbling decommissioned satellite it changes continuously as the object rotates. The measured range for spacecraft in LEO is approximately 1.8 to 2.8 (Moe & Moe 2005), centred near 2.2 for typical shapes. We sample a base Cd per simulation:

```
Cd_base ~ N(2.2, 0.2²),  clipped to [1.8, 2.8]
```

and then let it drift over the simulation via an Ornstein-Uhlenbeck process , a mean-reverting random walk that captures the slow, continuous attitude changes of a tumbling object:

```
dCd = (1/τ)(Cd₀ - Cd)·dt + σ√(2dt/τ)·dW
τ = 5 days,   σ = 0.20·Cd₀
```

The parameters τ and σ come from Vallado & Cefola (2012), who measured B* variation statistics between consecutive TLE updates for catalogued debris objects.

### Solar Radiation Pressure

Above about 500km, where atmospheric drag becomes very small, the pressure of sunlight becomes a non-negligible force , particularly for objects with high area-to-mass ratios like flat dead satellites. A photon carries momentum, and when it hits a surface it imparts a tiny push:

```
a_SRP = (P_SRP · cr · A/m) · r̂_sun
P_SRP = 4.56×10⁻⁶ N/m²  at 1 AU  [IAU]
cr = 1.3  (mean reflectivity, Moe & Moe 2005)
```

For a 1000kg satellite with 10m² cross-section this gives an acceleration of about 4.6×10⁻⁸ m/s² , small but non-zero over a year.

---

## The Debris Impact Model

Now the core of what makes this simulation novel. On top of all the deterministic forces above, debris impacts happen randomly. The simulation models these statistically.

### How Often Does an Impact Occur?

The probability of at least one impact in timestep `dt` is given by the standard kinetic collision flux formula:

```
P = ρ · A_sat · v_rel · dt
```

where `ρ` is the debris number density in fragments/m³ , this is the quantity we ultimately want to infer. At a density of 10⁻¹⁰ fragments/m³ with `A_sat = 10 m²` and `v_rel ≈ 10,000 m/s` and `dt = 60s`, this gives P ≈ 6×10⁻⁴ per step, or roughly one impact every 1,700 minutes. Over a year that accumulates to several hundred impacts for a typical object.

### What Happens When an Impact Occurs?

We need to know the size and mass of the impacting fragment. Rather than track a specific debris population, we sample fragment properties from the **NASA Standard Breakup Model** (Johnson et al. 2001), the standard tool used by NASA and ESA to characterise debris populations from collision and explosion events.

The NSBM gives the cumulative fragment count as a power law in characteristic length `Lc`:

```
N(Lc > L) = 0.1 · M_total^0.75 · L^-1.71
```

This means most fragments are small , there are vastly more millimetre-scale chips than centimetre-scale chunks. We sample from this distribution using inverse CDF sampling:

```
F(L) = 1 - (L / L_min)^-1.71
L = L_min · (1 - u)^(-1/1.71),    u ~ U(0,1)
```

Once we have `Lc`, the NSBM gives area-to-mass ratio through a three-regime piecewise power law (Table 2 of Johnson et al. 2001):

```
log₁₀(A/M) = { -0.3·log₁₀(Lc) - 1.4     if Lc < 1.67mm
              {  0.97·log₁₀(Lc) + 1.149   if 1.67mm ≤ Lc < 96mm
              {  0.97·log₁₀(Lc) + 1.149   if Lc ≥ 96mm
```

From area-to-mass ratio and characteristic length we derive fragment area `A = π(Lc/2)²` and mass `m = A / (A/M)`. The velocity impulse delivered to the satellite is then simple momentum transfer:

```
Δv = (m_frag · v_rel_impact) / m_sat
```

### In What Direction Does the Impact Kick the Satellite?

This is where a naive model goes badly wrong. If you assume debris comes from all directions equally (isotropic), the kicks cancel out statistically over time and you get almost no net orbital perturbation , the signal you're trying to detect essentially vanishes.

In reality, the debris flux is highly anisotropic. Most catalogued debris is in prograde LEO orbits, moving in roughly the same direction as our target satellite but at different inclinations. The dominant collision geometry is therefore head-on , debris coming from the direction the satellite is flying toward (anti-velocity direction). This produces primarily along-track impulses, which is exactly the direction that accumulates into a detectable orbital perturbation over time.

We model the impact direction distribution as a **von Mises-Fisher** (vMF) distribution , the spherical analogue of a Gaussian , centred on the anti-velocity direction:

```
p(d | μ, κ) ∝ exp(κ · μᵀd),    |d| = |μ| = 1,    μ = -v̂_sat
```

The concentration parameter κ controls how tightly the distribution is clustered around the anti-velocity direction. Rather than guessing κ, we derive it analytically from first principles using the actual LEO debris population.

The debris population's inclination distribution is known from the catalogued object database (Klinkrad 2006, Table 2.1). For each debris inclination `i₂` in that population, we can compute the relative velocity vector geometry analytically for circular co-altitude orbits:

```
v_rel = 2 · v_circ · sin(Δi/2)                    magnitude
θ = atan2(v_circ·sin(Δi),  v_circ·(1 - cos(Δi)))  angle from anti-velocity
```

The flux-weighted mean cosine of the impact angle is then:

```
⟨cos θ⟩ = Σᵢ [fᵢ · v_rel,i · cos θᵢ] / Σᵢ [fᵢ · v_rel,i]
```

where the weighting `fᵢ · v_rel,i` captures the fact that both more debris (higher `fᵢ`) and higher relative velocity (higher `v_rel,i`) mean more flux and more impact momentum. We then recover κ by inverting the Langevin function, which gives the expected cosine of a vMF distribution:

```
L(κ) = coth(κ) - 1/κ = ⟨cos θ⟩
```

This inversion is done numerically via binary search. The results depend on the satellite's inclination:

| Satellite inclination | κ |
|---|---|
| 0° (equatorial) | 3.62 , very concentrated head-on |
| 28° | 2.42 |
| 51.6° (ISS) | 1.74 |
| 97° (sun-synchronous) | 1.73 |

Per-impact relative velocity `v_rel_impact` is also sampled from the inclination-dependent distribution rather than a single value , using the same population data.

---

## Making the Simulation Match Real TLE Data

There is one more critical step before this simulation is useful for training a machine learning model: the training data needs to statistically resemble what you would actually observe in real TLE data.

Real TLEs are not exact. Each TLE is a least-squares fit, and the fit has residuals. When you extract a position from a TLE, that position has measurement uncertainty , primarily along the satellite's direction of travel (along-track), where drag uncertainty dominates. If we train our model on perfect, noiseless state vectors and then apply it to real TLE-derived trajectories, the model will fail because the noise structure it expects is completely wrong.

We inject TLE-realistic noise at every recorded timestep, applied in the **RSW frame** (Radial, Along-track/S, Cross-track/W) where the measurement error statistics are physically meaningful:

```
δr ~ N(0, diag(71², 541², 80²))    [m²]     [VAL06]
δv ~ N(0, diag(0.08², 0.54², 0.09²))  [m²/s²]  [VAL06]
```

These exact values come from Vallado et al. (2006) Table 3, which measured residuals across thousands of real SGP4 fits. The noise is then rotated from RSW to ECI before being added to the state vector. The 7.6× ratio of along-track to radial noise is a fundamental feature of LEO orbital mechanics , any model that does not reproduce this ratio will learn the wrong noise structure.

---

## The Ensemble: Why One Run Per Density Is Not Enough

Consider two simulations at the same debris density. They start from the same initial state, they see the same atmosphere, the same sun. But impact events are stochastic , random in timing and in fragment mass. One run might have an unusually large fragment hit early in the year; another might have only small fragments. The resulting orbital states will be different even though the underlying density is the same.

This is a fundamental problem for supervised learning. If you train on individual trajectories, the model sees (trajectory A → density D) and (trajectory B → density D) where A and B look quite different from each other. The model cannot distinguish "this is what density D looks like" from "this is just random noise." It will overfit to specific impact histories rather than learning the density-dependent statistical signature.

The solution is **ensemble training**. For each density value we run `n=8` independent simulations with different random seeds. We then compute statistics across the ensemble:

```
ML features: mean(Δsma), std(Δsma), mean(Δecc), std(Δecc)  across 8 runs
ML label:    log₁₀(ρ)
```

The mean converges toward the deterministic signal that scales with `ρ`. The standard deviation characterises how variable the impact process is , which is itself informative about impact rate and therefore density. Both quantities are reproducible functions of `ρ`, which is what supervised learning requires.

---

## The Output: Recomputed TLEs

After each propagation run, the final ECI state `(r_final, v_final)` is converted back into orbital elements and then formatted as a TLE. This involves the inverse of the initial state conversion , computing inclination, RAAN, eccentricity, argument of perigee, and mean anomaly from the state vector , and then encoding them in the standard TLE format with an updated epoch.

For each simulation we produce four TLEs: the input TLE (initial state), and the clean/debris final TLEs from both propagation runs. The differences between the clean and debris final TLEs encode the debris signal in the standard format that the ML model, and future users, will work with.

---

## The Full Data Pipeline

Putting it all together:

```
Space-Track.org
      ↓ fetch_tles.py , pulls ~300 passive LEO objects
      ↓
Real TLE file (real_tles.tle)
      ↓ debris_simulator.py
      ↓
For each TLE:
  1. Parse TLE → initial ECI state (r₀, v₀)
  2. Sample: ρ_debris, F10.7_baseline, satellite_mass, satellite_area, Cd_base
  3. Build F10.7(t) + Kp(t) time series with storms
  4. Run 8 × [clean propagation + debris propagation] with RSW noise
  5. Recompute TLEs from all final states
  6. Compute ensemble statistics: mean/std of (Δsma, Δecc)
  7. Write JSONL record with all of the above
      ↓
debris_dataset.jsonl , one record per satellite per density sample
      ↓ ML model (not in this repo yet)
      ↓
Trained model: orbit_difference → log₁₀(ρ)
      ↓
Apply to real historical TLE archives
      ↓
Debris density map: ρ(altitude, time)
```

---

## Detection Limits

Not all debris densities are detectable. The signal must be large enough to rise above both TLE measurement noise and stochastic impact variance. Empirical testing with Sentinel-2A parameters (800km orbit, 500kg, 5m²) over 30 days gives:

| Density (frags/m³) | Mean ΔSMA | Stochastic std | SNR |
|---|---|---|---|
| 10⁻⁹ | ~9 km | ~2.7 km | ~3.3 |
| 10⁻¹⁰ | ~0.9 km | ~0.4 km | ~2.2 |
| 10⁻¹¹ | ~0.12 km | ~0.16 km | ~0.75 |
| 10⁻¹² | ~0.01 km | ~0.15 km | ~0.07 |

Over a full year (vs 30 days), the signal accumulates linearly with time while the stochastic noise grows as √(time). This improves SNR by roughly √12 ≈ 3.5× at 1 year. The practical detection floor is approximately 10⁻¹¹ fragments/m³ at one year of observations for a satellite with these parameters. The density range 10⁻¹² to 10⁻¹⁰ should be treated as "below detection threshold" by the model and reported as an upper bound rather than a measurement.

---

## Known Limitations and Open Problems

### Uniform density along the orbit
This is the most significant conceptual limitation. The simulation assigns one debris density value that applies everywhere along the orbit for the entire year. A real satellite in LEO crosses the Fengyun-1C debris cloud (centred at ~820km) and the Iridium-Cosmos collision band (~780km) fourteen times every day. The actual debris density field has sharp peaks at specific altitudes and, to a lesser extent, specific longitudes. The current model learns an orbit-averaged density, not a spatially resolved density. To fix this properly would require assigning density as a function of position along the orbit.

### Constant debris density over time
Debris density changes when new fragmentation events occur. A collision or explosion can double the local fragment count overnight. The model currently assumes steady-state density throughout the simulation. A historical archive approach would need to account for step changes in density at known event times.

### Isotropic noise covariance
TLE noise is applied with the correct per-axis sigmas from Vallado (2006), but the covariance matrix is diagonal , the three axes are treated as independent. Real TLE error covariance has off-diagonal correlations because errors in the along-track position and the along-track velocity are related. This is a second-order issue for training data quality but would matter for a precise uncertainty analysis.

### Same satellite parameters for both runs
The clean and debris runs use the same Cd time series and the same area. In practice, B* (the TLE drag parameter) will be re-estimated between observations and will change due to attitude changes, atmospheric model mismatches, and outgassing. This means the real clean-debris delta is noisier than what the simulation produces. The Cd OU drift partially addresses this but the two runs always start from the same base Cd.

### Simplified solar radiation pressure
The sun direction is fixed at the +x axis rather than precessing along the ecliptic at 1°/day. Over a year this introduces a growing phase error in the SRP acceleration direction. For low-altitude objects where drag dominates SRP this is acceptable, but it will introduce systematic errors in eccentricity evolution for objects above ~700km.

### No lunisolar gravity
Third-body perturbations from the Moon and Sun are omitted. For LEO below 1000km these are at most 1% of J2, but over a year they contribute to long-period inclination and eccentricity oscillations that could be confused with other signals.

### Training data covers only 5 orbital configurations without real TLEs
Without running `fetch_tles.py` to get real Space-Track data, the simulator cycles through 5 hardcoded TLEs at specific inclinations and altitudes. A model trained on this data will not generalise well to arbitrary orbital configurations. Real production runs must use the fetch script.

### The sim-to-real gap
All the above limitations contribute to a gap between what the simulation produces and what real TLE data looks like. The model trained on simulated data will be applied to real data , how well it transfers depends on how well the simulation captures the true noise structure. The RSW noise injection is the main tool for bridging this gap, but it is not a complete solution.

---

## File Reference

| File | Role |
|---|---|
| `debris_simulator.py` | Core simulator: TLE parsing, orbit propagation, impact model, dataset generation |
| `fetch_tles.py` | Pulls passive LEO TLEs from Space-Track.org (run locally) |
| `plot_orbits.py` | Visualises clean vs debris trajectories from JSONL dataset |
| `debris_dataset.jsonl` | Training dataset output , one JSON record per simulation ensemble |

---

## Usage

```bash
# Step 1: fetch real TLEs (run on your local machine, requires Space-Track account)
python fetch_tles.py your@email.com yourpassword real_tles.tle

# Step 2: generate training dataset
# Arguments: n_simulations  output_file  tle_file  n_runs_per_sim  duration_days
python debris_simulator.py generate 10000 debris_dataset.jsonl real_tles.tle 8 365.25

# Step 3: visualise
python plot_orbits.py debris_dataset.jsonl --n 5

# Quick sanity test (uses built-in sample TLEs, 3 runs, 7 days)
python debris_simulator.py
```

---

## References

| Tag | Full citation |
|---|---|
| [VAL06] | Vallado, D., Crawford, P., Hujsak, R., Kelso, T.S. (2006). *Revisiting Spacetrack Report #3*. AIAA 2006-6753. , RSW noise sigmas, TLE fit residuals |
| [JOH01] | Johnson, N.L., Krisko, P.H., Liou, J.C., Anz-Meador, P.D. (2001). *NASA's New Breakup Model of EVOLVE 4.0*. Advances in Space Research 28(9). , NSBM fragment distribution |
| [MOE05] | Moe, K., Moe, M.M. (2005). *Gas-surface interactions and satellite drag coefficients*. Planetary and Space Science 53(8). , Cd measurements, SRP reflectivity |
| [PIC02] | Picone, J.M., Hedin, A.E., Drob, D.P., Aikin, A.C. (2002). *NRLMSISE-00 empirical model of the atmosphere*. JGR 107(A12). , Kp density scaling |
| [KLI06] | Klinkrad, H. (2006). *Space Debris: Models and Risk Analysis*. Springer. Table 2.1 , LEO debris population inclination distribution |
| [VC12] | Vallado, D., Cefola, P. (2012). *Two-line element sets , practice and use*. IAC-12-C1.8.1. , B* drift statistics |
| [EGM96] | Lemoine, F.G. et al. (1998). *The Development of the Joint NASA GSFC and NIMA Geopotential Model EGM96*. NASA/TP-1998-206861. , J2/J3/J4 |
| [WGS84] | National Geospatial-Intelligence Agency (2014). *World Geodetic System 1984*. NGA.STND.0036. , μ, Rₑ, ωₑ |
| [IAU] | IAU 2012 System of Astronomical Constants. , AU, P_SRP, Carrington period |