# dataset generation and CLI
# run this directly to generate training data
# usage: python dataset.py generate 10000 debris_dataset.jsonl real_tles.tle 8 365.25

import json
import math
import os
import sys
import numpy as np

from constants import SAMPLE_TLES
from tle_io import load_tles_from_file, parse_tle, tle_to_elements
from simulation import run_ensemble, features_from_tle_pair


def generate_dataset(n, output_path, tle_file=None,
                     n_runs=8, duration_days=365.25, resume=False):
    # generate n simulation ensembles and write to JSONL
    # each line is one complete ensemble (one density, n_runs paired runs)
    # the training_records list inside each line has the actual ML samples
    #
    # resume=True picks up from where a previous interrupted run left off
    # seeds are deterministic (seed=i) so resuming gives same results as uninterrupted

    if tle_file:
        tles = load_tles_from_file(tle_file)
        print(f"loaded {len(tles)} TLEs from {tle_file}")
    else:
        tles = SAMPLE_TLES
        print(f"using {len(tles)} built-in sample TLEs")

    # figure out where to start
    start_i = 0
    if resume and os.path.exists(output_path):
        with open(output_path, "r") as f:
            completed = sum(1 for line in f if line.strip())

        if completed >= n:
            print(f"already complete: {completed} lines found, nothing to do")
            return output_path

        start_i = completed
        print(f"resuming from sim {start_i + 1} ({completed} done, {n - completed} remaining)")
    elif resume:
        print(f"no existing file at {output_path}, starting fresh")

    # safety check - dont silently overwrite a big file
    if not resume and os.path.exists(output_path):
        existing = sum(1 for l in open(output_path) if l.strip())
        if existing > 100:
            ans = input(f"  {output_path} already has {existing} lines. overwrite? (yes/no): ")
            if ans.strip().lower() != "yes":
                print("aborted. use --resume to continue, or rename the output file")
                return output_path

    duration_s = duration_days * 86400
    remaining  = n - start_i

    print(f"generating {remaining} ensembles x {n_runs} runs = {remaining * n_runs} training records")
    print(f"  output={output_path}  duration={duration_days:.1f}d  dt=3600s")
    print("-" * 70)

    mode = "a" if (resume and start_i > 0) else "w"

    with open(output_path, mode) as f:
        for i in range(start_i, n):
            nm, l1, l2 = tles[i % len(tles)]

            res = run_ensemble(nm, l1, l2,
                               seed=i,
                               n_runs=n_runs,
                               duration=duration_s)

            f.write(json.dumps(res) + "\n")
            f.flush()   # flush every line - if we crash we lose at most 1 sim

            local_i = i - start_i + 1
            if local_i % 25 == 0 or local_i == 1:
                em = res["ensemble_metadata"]
                bd = "BELOW_DETECT" if res["below_detection"] else ""
                print(f"  [{i+1:5d}/{n}]  {res['tle_name'][:18]:<18}  "
                      f"alt={res['initial_alt_km']:.0f}km  "
                      f"rho={res['debris_density']:.1e}  "
                      f"sdi={em.get('mean_slope_dinc', 0):+.2e}  {bd}")

    print("-" * 70)
    print(f"done -> {output_path}  ({n} lines total)")
    return output_path


def run_quick_test():
    # sanity check - runs a small ensemble and checks basic outputs
    from constants import SAMPLE_TLES
    print("=" * 70)
    print("DRIFTS - quick sanity test")
    print("=" * 70)

    name, l1, l2 = SAMPLE_TLES[2]   # starlink ~550km 53deg
    res = run_ensemble(name, l1, l2,
                       duration       = 90 * 86400,
                       debris_density = 1e-10,
                       sat_mass       = 250.0,
                       sat_area       = 5.0,
                       f107_baseline  = 150.0,
                       n_runs         = 3,
                       add_noise      = True,
                       seed           = 42)

    print(f"\nobject : {res['tle_name']}")
    print(f"alt    : {res['initial_alt_km']:.1f} km")
    print(f"inc    : {res['initial_inc_deg']:.2f} deg")
    print(f"rho    : {res['debris_density']:.2e}")
    print(f"below_detection: {res['below_detection']}")
    print(f"storms : {res['n_storms']}")
    print()

    print(f"{'run':<4} {'impacts':<8} {'slope_dn':>12} {'mean_dinc':>12} {'slope_dinc':>14}")
    print("-" * 54)
    for rec in res["training_records"]:
        ft = rec["features"]
        print(f"  {rec['run_idx']:<3} {rec['n_impacts']:<8} "
              f"{ft['slope_dn']:>+12.3e} "
              f"{ft['mean_dinc']:>+12.6f} "
              f"{ft['slope_dinc']:>+14.3e}")

    em = res["ensemble_metadata"]
    print()
    print(f"ensemble slope_dn  : {em['mean_slope_dn']:+.3e} +/- {em['std_slope_dn']:.3e}")
    print(f"ensemble slope_dinc: {em['mean_slope_dinc']:+.3e} +/- {em['std_slope_dinc']:.3e}")

    assert len(res["training_records"]) == 3
    assert not res["training_records"][0]["reentered_clean"]
    print("\nall checks passed")
    print("=" * 70)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "generate":
        n      = int(sys.argv[2])   if len(sys.argv) > 2 else 100
        path   = sys.argv[3]        if len(sys.argv) > 3 else "debris_dataset.jsonl"
        tf_raw = sys.argv[4]        if len(sys.argv) > 4 else None
        tf     = None if tf_raw in (None, "none", "None") else tf_raw
        nruns  = int(sys.argv[5])   if len(sys.argv) > 5 else 8
        dur    = float(sys.argv[6]) if len(sys.argv) > 6 else 365.25
        resume = "--resume" in sys.argv

        print(f"n={n} output={path} tle_file={tf} n_runs={nruns} duration={dur}d resume={resume}")
        generate_dataset(n, path, tle_file=tf, n_runs=nruns,
                         duration_days=dur, resume=resume)
    else:
        run_quick_test()