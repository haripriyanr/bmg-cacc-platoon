"""Comparative Evaluation of Candidates on Benchmark T9 (Joint Failure Stress).

Compares C6_CASHR, C5_LOSS_ADAPTIVE, C7_AIG, and C7_SAFE under
joint radar dropouts (50%, 80%, 90%) and 4.0s V2V blackout with 5% ghost outliers.
Writes results/tables/candidate_t9_comparison.csv.
"""

import os
import sys
import numpy as np
import pandas as pd
from platoon.params import SIM
from multiprocessing import Pool
from platoon.sim import PlatoonSimulator

CONTROLLERS = ['C5_LOSS_ADAPTIVE', 'C6_CASHR', 'C7_AIG', 'C7_SAFE', 'C8_FCISS', 'C7_CAIMS']
DROPOUTS = [0.5, 0.8, 0.9]
BLACKOUT = 4.0
T_TOTAL, T_BRAKE = 15.0, 4.0
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
# 8000+ were used while designing C7; 9000+ are held out
SEED_BASE = int(os.environ.get('SEED_BASE', '8000'))
WORKERS = int(os.environ.get('WORKERS', '4'))


def _job(a):
    return run_one(*a)


def run_one(ctype, dropout, blackout, seed) -> dict:
    cmd = np.zeros(int(T_TOTAL / SIM.dt))
    cmd[int(T_BRAKE / SIM.dt):] = -5.5
    df = PlatoonSimulator(ctype, seed=seed, radar_dropout_prob=dropout, outlier_prob=0.05,
                          v2v_blackouts=[(T_BRAKE - 1.0, T_BRAKE - 1.0 + blackout)] if blackout else None
                          ).run_scenario(cmd)
    fol = df[df['vehicle_id'] > 0]
    return dict(controller=ctype, radar_dropout=dropout, blackout_s=blackout, seed=seed,
                min_gap=fol['gap'].min(),
                cruise_headway=fol[fol['time'] < T_BRAKE]['headway'].mean())


def main():
    os.makedirs("results/tables", exist_ok=True)
    records = []
    print(f"Running T9 evaluation over {N_SEEDS} seeds across {len(CONTROLLERS)} controllers...")
    jobs = [(c, d, BLACKOUT, SEED_BASE + s) for d in DROPOUTS for c in CONTROLLERS for s in range(N_SEEDS)]
    with Pool(WORKERS) as pool:
        records = pool.map(_job, jobs, chunksize=4)

    raw = pd.DataFrame(records)
    summary = raw.groupby(['radar_dropout', 'controller'], sort=False).agg(
        runs=('min_gap', 'count'),
        collisions=('min_gap', lambda x: int((x <= 0).sum())),
        worst_min_gap=('min_gap', 'min'),
        p05_min_gap=('min_gap', lambda x: np.percentile(x, 5)),
        mean_min_gap=('min_gap', 'mean'),
        cruise_headway=('cruise_headway', 'mean'),
    ).reset_index()

    raw.to_csv(os.environ.get('T9_RAW', 'results/tables/t9_raw.csv'), index=False)
    out_path = os.environ.get('T9_OUT', 'results/tables/candidate_t9_comparison.csv')
    summary.to_csv(out_path, index=False)
    print("\n=== T9 COMPARATIVE RESULTS ===")
    print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
