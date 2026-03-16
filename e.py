"""
Debris Dataset Orbit Visualizer — TLE Edition
Plots clean vs debris-perturbed orbits from debris_dataset.jsonl

Usage:
    python plot_orbits.py debris_dataset.jsonl              # first sim
    python plot_orbits.py debris_dataset.jsonl --sim 0 2 4  # specific sims
    python plot_orbits.py debris_dataset.jsonl --n 5        # first N
    python plot_orbits.py debris_dataset.jsonl --all        # all sims
"""

import json, argparse, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

R_EARTH = 6.371e6   # m

# ─── Palette ──────────────────────────────────────────────────────────────────
BG      = "#0a0e1a"
GRID    = "#1a2035"
CYAN    = "#00d4ff"   # clean orbit
GOLD    = "#ffd166"   # debris orbit
RED     = "#ff4d6d"   # impacts / decay
GREEN   = "#06d6a0"   # altitude
PURPLE  = "#a78bfa"   # eccentricity
TEXT    = "#e2e8f0"
SUB     = "#64748b"
EARTH_C = "#1a3a5c"
EARTH_E = "#2563eb"

# ─── Helpers ──────────────────────────────────────────────────────────────────

def load_simulations(path, indices=None):
    sims = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line: continue
            if indices is None or i in indices:
                sims.append((i, json.loads(line)))
    return sims


def extract(ts):
    """Extract arrays from a time_series list."""
    return {
        "days": np.array([r["time"]     for r in ts]) / 86400,
        "x":    np.array([r["x"]        for r in ts]) / 1e3,
        "y":    np.array([r["y"]        for r in ts]) / 1e3,
        "z":    np.array([r["z"]        for r in ts]) / 1e3,
        "vx":   np.array([r["vx"]       for r in ts]),
        "vy":   np.array([r["vy"]       for r in ts]),
        "vz":   np.array([r["vz"]       for r in ts]),
        "sma":  np.array([r["sma"]      for r in ts]) / 1e3,
        "ecc":  np.array([r["ecc"]      for r in ts]),
        "inc":  np.array([r["inc"]      for r in ts]),
        "alt":  np.array([r["altitude"] for r in ts]) / 1e3,
        "imp":  np.array([r["impact_occurred"] for r in ts]),
    }


def style(ax, xl="", yl="", title=""):
    ax.set_facecolor(BG)
    ax.tick_params(colors=SUB, labelsize=8)
    ax.xaxis.label.set_color(SUB); ax.yaxis.label.set_color(SUB)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.7)
    if xl:    ax.set_xlabel(xl, color=SUB, fontsize=8)
    if yl:    ax.set_ylabel(yl, color=SUB, fontsize=8)
    if title: ax.set_title(title, color=TEXT, fontsize=9, pad=6)


def earth_sphere(ax, n=36):
    u = np.linspace(0, 2*np.pi, n); v = np.linspace(0, np.pi, n)
    r = R_EARTH/1e3
    ax.plot_surface(r*np.outer(np.cos(u),np.sin(v)),
                    r*np.outer(np.sin(u),np.sin(v)),
                    r*np.outer(np.ones(n),np.cos(v)),
                    color=EARTH_C, alpha=0.55, linewidth=0)
    th = np.linspace(0,2*np.pi,200)
    ax.plot(r*np.cos(th),r*np.sin(th),np.zeros(200),
            color=EARTH_E, lw=0.6, alpha=0.5)


MU_VIZ = 3.986004418e14

def _acc(r):
    return -MU_VIZ / np.linalg.norm(r)**3 * r

def keplerian_arc(r0, v0, dt_total=3600.0, n_steps=60):
    """Dense RK4 arc between two hourly snapshots for smooth 3D curves."""
    dt = dt_total / n_steps
    pts = [r0.copy()]
    rc, vc = r0.copy(), v0.copy()
    for _ in range(n_steps - 1):
        k1r=vc;              k1v=_acc(rc)
        k2r=vc+.5*dt*k1v;   k2v=_acc(rc+.5*dt*k1r)
        k3r=vc+.5*dt*k2v;   k3v=_acc(rc+.5*dt*k2r)
        k4r=vc+   dt*k3v;   k4v=_acc(rc+   dt*k3r)
        rc = rc + dt/6*(k1r+2*k2r+2*k3r+k4r)
        vc = vc + dt/6*(k1v+2*k2v+2*k3v+k4v)
        pts.append(rc.copy())
    return np.array(pts)


def dense_orbit_segment(d, i0, i1):
    """Build dense x/y/z arrays by interpolating between hourly snapshots."""
    xs,ys,zs = [],[],[]
    for k in range(i0, i1-1):
        r0 = np.array([d["x"][k],d["y"][k],d["z"][k]])*1e3
        v0 = np.array([d["vx"][k],d["vy"][k],d["vz"][k]])
        arc = keplerian_arc(r0, v0)
        xs.extend(arc[:,0]/1e3); ys.extend(arc[:,1]/1e3); zs.extend(arc[:,2]/1e3)
    return xs, ys, zs


def three_windows(d):
    """Return (i0,i1) for start/mid/end windows covering ~3 orbits each."""
    sma0_m = d["sma"][0]*1e3
    period_h = 2*math.pi*math.sqrt(sma0_m**3/MU_VIZ)/3600
    w = max(4, int(period_h)*3)
    n = len(d["x"])
    return [
        (0,                         min(w,n)),
        (max(0,n//2-w//2),          min(n,n//2+w//2)),
        (max(0,n-w),                n),
    ]


# ─── Per-simulation figure ────────────────────────────────────────────────────

def plot_simulation(sim_idx, sim, output_dir):
    c = extract(sim["clean_time_series"])
    d = extract(sim["debris_time_series"])

    fig = plt.figure(figsize=(20, 12), facecolor=BG)
    fig.patch.set_facecolor(BG)

    title = (f"#{sim_idx}  {sim['tle_name']}  |  "
             f"alt={sim['initial_alt_km']:.0f}km  |  "
             f"ρ={sim['debris_density']:.2e} frags/m³  |  "
             f"impacts={sim['n_debris_impacts']}  |  "
             f"ΔV={sim['total_delta_v_ms']*1e3:.2f}mm/s  |  "
             f"ΔSMA={sim['delta_sma_km']:+.4f}km  |  "
             f"F10.7={sim['f107']:.0f}")
    fig.suptitle(title, color=TEXT, fontsize=9, fontfamily="monospace", y=0.99)

    gs = gridspec.GridSpec(3, 4, figure=fig,
                           left=0.05, right=0.97, top=0.95, bottom=0.06,
                           hspace=0.45, wspace=0.35)

    ax3d   = fig.add_subplot(gs[0:2, 0:2], projection="3d")
    ax_sma = fig.add_subplot(gs[0, 2])
    ax_alt = fig.add_subplot(gs[1, 2])
    ax_ecc = fig.add_subplot(gs[2, 0])
    ax_inc = fig.add_subplot(gs[2, 1])
    ax_imp = fig.add_subplot(gs[2, 2])
    ax_tle = fig.add_subplot(gs[0:2, 3])   # TLE comparison panel

    # ── 3D orbit — clean (cyan) vs debris (gold), start/mid/end windows ───────
    for ax_attr in ("xaxis","yaxis","zaxis"):
        pane = getattr(ax3d, ax_attr).pane
        pane.fill = False; pane.set_edgecolor(GRID)
    ax3d.set_facecolor(BG)
    ax3d.tick_params(colors=SUB, labelsize=5)
    ax3d.set_xlabel("X (km)",color=SUB,fontsize=6,labelpad=1)
    ax3d.set_ylabel("Y (km)",color=SUB,fontsize=6,labelpad=1)
    ax3d.set_zlabel("Z (km)",color=SUB,fontsize=6,labelpad=1)
    ax3d.set_title("Clean (cyan) vs Debris (gold)  —  start/mid/end",
                   color=TEXT, fontsize=8, pad=3)
    earth_sphere(ax3d)

    labels3d = ["start","mid","end"]
    alphas   = [0.95, 0.6, 0.85]
    for (i0,i1), lbl, alpha in zip(three_windows(c), labels3d, alphas):
        cx,cy,cz = dense_orbit_segment(c,i0,i1)
        dx,dy,dz = dense_orbit_segment(d,i0,i1)
        ax3d.plot(cx,cy,cz, color=CYAN, lw=0.9, alpha=alpha,
                  label=f"clean {lbl}" if lbl=="start" else "_")
        ax3d.plot(dx,dy,dz, color=GOLD, lw=0.9, alpha=alpha,
                  label=f"debris {lbl}" if lbl=="start" else "_")

    ax3d.legend(fontsize=6, framealpha=0.2, labelcolor=TEXT, facecolor=BG)

    # ── SMA decay — both runs overlaid ────────────────────────────────────────
    ax_sma.plot(c["days"], c["sma"], color=CYAN, lw=0.9, alpha=0.9, label="clean")
    ax_sma.plot(d["days"], d["sma"], color=GOLD, lw=0.9, alpha=0.9, label="debris")
    style(ax_sma, "Days", "SMA (km)", "Semi-Major Axis Decay")
    ax_sma.legend(fontsize=7, framealpha=0.2, labelcolor=TEXT, facecolor=BG)
    dc = c["sma"][-1]-c["sma"][0]; dd = d["sma"][-1]-d["sma"][0]
    ax_sma.annotate(f"Δclean={dc:.2f}km", xy=(c["days"][-1],c["sma"][-1]),
                    xytext=(-70,8), textcoords="offset points",
                    color=CYAN, fontsize=6,
                    arrowprops=dict(arrowstyle="->",color=CYAN,lw=0.6))
    ax_sma.annotate(f"Δdebris={dd:.2f}km", xy=(d["days"][-1],d["sma"][-1]),
                    xytext=(-70,-14), textcoords="offset points",
                    color=GOLD, fontsize=6,
                    arrowprops=dict(arrowstyle="->",color=GOLD,lw=0.6))

    # ── Altitude ──────────────────────────────────────────────────────────────
    ax_alt.plot(c["days"], c["alt"], color=CYAN, lw=0.7, alpha=0.85, label="clean")
    ax_alt.plot(d["days"], d["alt"], color=GOLD, lw=0.7, alpha=0.85, label="debris")
    ax_alt.axhline(100, color=RED, lw=0.5, ls="--", alpha=0.4)
    style(ax_alt, "Days", "Altitude (km)", "Orbital Altitude")
    ax_alt.legend(fontsize=7, framealpha=0.2, labelcolor=TEXT, facecolor=BG)

    # ── Eccentricity ──────────────────────────────────────────────────────────
    ax_ecc.plot(c["days"], c["ecc"], color=CYAN, lw=0.7, alpha=0.9, label="clean")
    ax_ecc.plot(d["days"], d["ecc"], color=GOLD, lw=0.7, alpha=0.9, label="debris")
    style(ax_ecc, "Days", "Eccentricity", "Eccentricity Evolution")
    ax_ecc.legend(fontsize=7, framealpha=0.2, labelcolor=TEXT, facecolor=BG)

    # ── Inclination ───────────────────────────────────────────────────────────
    ax_inc.plot(c["days"], c["inc"], color=CYAN, lw=0.7, alpha=0.9, label="clean")
    ax_inc.plot(d["days"], d["inc"], color=GOLD, lw=0.7, alpha=0.9, label="debris")
    style(ax_inc, "Days", "Inclination (°)", "Inclination")
    ax_inc.legend(fontsize=7, framealpha=0.2, labelcolor=TEXT, facecolor=BG)

    # ── Impact rate histogram ─────────────────────────────────────────────────
    if d["imp"].any():
        imp_days = d["days"][d["imp"]]
        n_bins   = max(1, int(d["days"][-1]/30))
        counts,edges = np.histogram(imp_days, bins=n_bins,
                                    range=(d["days"][0],d["days"][-1]))
        centers = 0.5*(edges[:-1]+edges[1:])
        ax_imp.bar(centers, counts, width=(edges[1]-edges[0])*0.85,
                   color=RED, alpha=0.75, linewidth=0)
    style(ax_imp, "Days", "Impacts/bin", "Impact Rate (debris run)")
    ax_imp.set_xlim(d["days"][0], d["days"][-1])

    # ── TLE comparison panel ──────────────────────────────────────────────────
    ax_tle.set_facecolor(BG)
    ax_tle.axis("off")
    ax_tle.set_title("TLE Comparison", color=TEXT, fontsize=9, pad=6)

    inp  = sim["input_tle"]
    clf  = sim["clean_final_tle"]
    dbf  = sim["debris_final_tle"]

    lines = [
        ("INPUT TLE", CYAN),
        (inp["line1"], SUB),
        (inp["line2"], SUB),
        ("", TEXT),
        ("CLEAN FINAL TLE", CYAN),
        (clf["line1"], CYAN),
        (clf["line2"], CYAN),
        ("", TEXT),
        ("DEBRIS FINAL TLE", GOLD),
        (dbf["line1"], GOLD),
        (dbf["line2"], GOLD),
        ("", TEXT),
        (f"Δ SMA  : {sim['delta_sma_km']:+.4f} km", TEXT),
        (f"Δ ecc  : {sim['delta_ecc']:+.2e}", TEXT),
        (f"impacts: {sim['n_debris_impacts']}", TEXT),
        (f"ΔV tot : {sim['total_delta_v_ms']*1e3:.3f} mm/s", TEXT),
    ]
    for row, (txt, col) in enumerate(lines):
        ax_tle.text(0.02, 0.97 - row*0.058, txt,
                    transform=ax_tle.transAxes,
                    color=col, fontsize=5.5, fontfamily="monospace",
                    va="top", wrap=False)

    # ── Save ──────────────────────────────────────────────────────────────────
    out = output_dir / f"orbit_sim_{sim_idx:04d}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG, edgecolor="none")
    plt.close(fig)
    return out


# ─── Summary figure ───────────────────────────────────────────────────────────

def plot_summary(sims, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=BG)
    fig.patch.set_facecolor(BG)
    fig.suptitle(f"Summary — {len(sims)} sims  |  cyan=clean  gold=debris",
                 color=TEXT, fontsize=10, fontfamily="monospace")

    densities = np.array([s["debris_density"] for _,s in sims])
    log_d     = np.log10(densities)
    norm      = plt.Normalize(log_d.min(), log_d.max())
    cmap      = plt.cm.plasma

    ax_sma, ax_alt, ax_ecc = axes
    for _,sim in sims:
        c   = extract(sim["clean_time_series"])
        d   = extract(sim["debris_time_series"])
        col = cmap(norm(math.log10(sim["debris_density"])))
        st  = max(1, len(c["days"])//400)
        ax_sma.plot(c["days"][::st], c["sma"][::st], color=CYAN, lw=0.4, alpha=0.4)
        ax_sma.plot(d["days"][::st], d["sma"][::st], color=col,  lw=0.6, alpha=0.7)
        ax_alt.plot(c["days"][::st], c["alt"][::st], color=CYAN, lw=0.4, alpha=0.4)
        ax_alt.plot(d["days"][::st], d["alt"][::st], color=col,  lw=0.6, alpha=0.7)
        ax_ecc.plot(c["days"][::st], c["ecc"][::st], color=CYAN, lw=0.4, alpha=0.4)
        ax_ecc.plot(d["days"][::st], d["ecc"][::st], color=col,  lw=0.6, alpha=0.7)

    for ax,yl,ttl in [(ax_sma,"SMA (km)","SMA Decay"),
                      (ax_alt,"Altitude (km)","Altitude"),
                      (ax_ecc,"Eccentricity","Eccentricity")]:
        style(ax,"Days",yl,ttl)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes.tolist(), shrink=0.7, pad=0.02)
    cb.set_label("log₁₀(debris density)", color=SUB, fontsize=8)
    cb.ax.tick_params(colors=SUB, labelsize=7)

    out = output_dir / "orbit_summary.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG, edgecolor="none")
    plt.close(fig)
    return out


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Plot TLE-based debris simulations")
    p.add_argument("dataset")
    p.add_argument("--sim",  nargs="+", type=int)
    p.add_argument("--n",    type=int)
    p.add_argument("--all",  action="store_true")
    p.add_argument("--output", default="orbit_plots")
    p.add_argument("--no-summary", action="store_true")
    args = p.parse_args()

    dp = Path(args.dataset)
    if not dp.exists():
        print(f"Not found: {dp}", file=sys.stderr); sys.exit(1)

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    if   args.all:           indices = None
    elif args.sim is not None: indices = set(args.sim)
    elif args.n   is not None: indices = set(range(args.n))
    else:                    indices = {0}

    print(f"Loading {dp}...")
    sims = load_simulations(str(dp), indices)
    print(f"Loaded {len(sims)} sim(s)")

    generated = []
    for si, sim in sims:
        print(f"  Plotting #{si} {sim['tle_name']} "
              f"alt={sim['initial_alt_km']:.0f}km "
              f"ρ={sim['debris_density']:.2e} "
              f"impacts={sim['n_debris_impacts']}...")
        path = plot_simulation(si, sim, out)
        generated.append(path)
        print(f"    → {path}")

    if not args.no_summary and len(sims) > 1:
        print("  Generating summary...")
        path = plot_summary(sims, out)
        generated.append(path)
        print(f"    → {path}")

    print(f"\nDone. {len(generated)} plots saved to {out}/")

if __name__ == "__main__":
    main()