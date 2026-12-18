"""T10: mixed traffic. The honest test is mixed traffic: random traffic with a V2V share of 0%, 30%, 60% and
100% shows how the controllers behave as adoption grows.

Share of followers with V2V: 0 %, 30 %, 60 %, 100 %. The leader always broadcasts. Scenario: leader emergency
brake (-5 m/s^2 from t = 4 s, 15 s run) with 3 % radar ghosts, paired seeds so every controller sees the same
traffic mix and disturbances at each share. C2 (ACC, no V2V) is included as the reference that the share
cannot change.

    PYTHONPATH=src/python .venv/bin/python -m experiments.t10_mixed_traffic [n_seeds]
Writes results/tables/t10_mixed_traffic.csv (summary) and results/tables/t10_mixed_traffic_raw.csv (per run).
"""

import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

from platoon.params import SIM
from platoon.sim import PlatoonSimulator, v2v_equipped_mask

WORKERS = int(os.environ.get('WORKERS', '4'))   # keep low on a laptop
CONTROLLERS = ['C2_LEADLAG', 'C3_CACC', 'C5_LOSS_ADAPTIVE', 'C6_CASHR', 'C7_CAIMS']
SHARES = [0.0, 0.3, 0.6, 1.0]
N_FOLLOWERS = 5
T_TOTAL, T_BRAKE, BRAKE_ACCEL = 15.0, 4.0, -5.0
SEED0 = 8000


def run_one(args) -> dict:
    ctype, share, seed = args
    cmd = np.zeros(int(T_TOTAL / SIM.dt))
    cmd[int(T_BRAKE / SIM.dt):] = BRAKE_ACCEL
    equipped = v2v_equipped_mask(share, N_FOLLOWERS, seed)
    df = PlatoonSimulator(ctype, seed=seed, outlier_prob=0.03, v2v_equipped=equipped).run_scenario(cmd)
    fol = df[df['vehicle_id'] > 0]
    err_col = 'spacing_error_true' if 'spacing_error_true' in fol.columns else 'spacing_error'
    return dict(controller=ctype, v2v_share=share, seed=seed, n_equipped=int(sum(equipped)),
                min_gap=float(fol['gap'].min()),
                max_abs_error=float(np.abs(fol[err_col]).max()))


def run_with_progress(pool, jobs, label):
    import time
    t0, out, step = time.time(), [], max(1, len(jobs) // 20)
    for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4), start=1):
        out.append(r)
        if i % step == 0 or i == len(jobs):
            el = time.time() - t0
            print(f"[{label}] {i}/{len(jobs)} done, elapsed {el / 60:.1f} min, "
                  f"ETA {el / i * (len(jobs) - i) / 60:.1f} min", flush=True)
    return out


def main(n_seeds: int = 50):
    os.makedirs("results/tables", exist_ok=True)
    jobs = [(c, s, SEED0 + k) for c in CONTROLLERS for s in SHARES for k in range(n_seeds)]
    with Pool(WORKERS) as pool:
        raw = pd.DataFrame(run_with_progress(pool, jobs, 'T10'))
    raw.to_csv("results/tables/t10_mixed_traffic_raw.csv", index=False)
    summary = raw.groupby(['v2v_share', 'controller'], sort=False).agg(
        runs=('min_gap', 'count'),
        collisions=('min_gap', lambda x: int((x <= 0).sum())),
        worst_min_gap=('min_gap', 'min'),
        p05_min_gap=('min_gap', lambda x: np.percentile(x, 5)),
        median_min_gap=('min_gap', 'median'),
        p95_max_abs_error=('max_abs_error', lambda x: np.percentile(x, 95)),
    ).reset_index()
    summary.to_csv("results/tables/t10_mixed_traffic.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
