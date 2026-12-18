"""Extended comparison: every controller in every test, standard manoeuvre filters, and a scenario sweep.

Adds to the BMG study (same scenarios and seeds):
  t9     joint-fault test T9 for C1-C4 (incl. the base paper's CKO-LQR), the IMM and the adaptive-noise filter,
         seeds 9000-9199; observer controllers also report gate counts
  mc     Monte Carlo emergency braking for HG, IMM and AQ, seeds 5000-5199
  t10    mixed traffic for C1, C4, HG, IMM and AQ, seeds 8000-8199
  sweep  T11: brake deceleration {3, 4.5, 6} m/s^2 x blackout start {1.0, 0.2} s before the brake, 90 % radar
         dropout, 5 % ghosts, 4 s blackout, seeds 10000-10099 (never used before)

    PYTHONPATH=src/python python -m experiments.extended_study [n_seeds] [parts...]
Writes results/tables/ext_<part>_raw.csv (and ext_mc_summary.csv).
"""

import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

from platoon.params import SIM
from platoon.sim import PlatoonSimulator
from experiments import monte_carlo as mc
from experiments import test_candidates_t9 as t9
from experiments import t10_mixed_traffic as t10

WORKERS = int(os.environ.get('WORKERS', '4'))
T9_NEW = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C9_IMM', 'C10_AQ']
MC_NEW = ['C7_AIG', 'C9_IMM', 'C10_AQ']
T10_NEW = ['C1_PID', 'C4_CKOLQR', 'C7_AIG', 'C9_IMM', 'C10_AQ']
SWEEP_CTRL = ['C4_CKOLQR', 'C5_MATCHED', 'C6_CASHR', 'C7_AIG', 'C8_BMG', 'C9_IMM', 'C10_AQ']
SWEEP_DECEL = [3.0, 4.5, 6.0]
SWEEP_LEAD = [1.0, 0.2]          # blackout starts this many seconds before the brake
SWEEP_DROPOUT, SWEEP_SEED0, SWEEP_SEEDS = 0.9, 10000, 100
T9_SEED0 = 9000


def run_case(ctype, dropout, decel, lead, seed):
    """One joint-fault run: 4 s blackout starting `lead` s before a leader brake at `decel`; returns outcome and gate counts."""
    cmd = np.zeros(int(t9.T_TOTAL / SIM.dt))
    cmd[int(t9.T_BRAKE / SIM.dt):] = -decel
    df = PlatoonSimulator(ctype, seed=seed, radar_dropout_prob=dropout, outlier_prob=0.05,
                          v2v_blackouts=[(t9.T_BRAKE - lead, t9.T_BRAKE - lead + t9.BLACKOUT)]).run_scenario(cmd)
    for col in ('radar_fresh', 'radar_outlier', 'gated'):
        df[col] = df[col].astype(bool)
    fol = df[df.vehicle_id > 0]
    f = fol[fol.radar_fresh]
    gen, gho = f[~f.radar_outlier], f[f.radar_outlier]
    return dict(controller=ctype, radar_dropout=dropout, decel=decel, blackout_lead=lead, seed=seed,
                min_gap=float(fol.gap.min()), cruise_headway=float(fol[fol.time < t9.T_BRAKE].headway.mean()),
                genuine=len(gen), genuine_rejected=int(gen.gated.sum()),
                ghosts=len(gho), ghosts_rejected=int(gho.gated.sum()))


def _case(a):
    return run_case(*a)


def main(n_seeds=200, parts=('t9', 'mc', 't10', 'sweep')):
    os.makedirs('results/tables', exist_ok=True)
    with Pool(WORKERS) as pool:
        if 't9' in parts:
            jobs = [(c, d, 5.5, 1.0, T9_SEED0 + s) for d in t9.DROPOUTS for c in T9_NEW for s in range(n_seeds)]
            pd.DataFrame(pool.map(_case, jobs, chunksize=4)).to_csv('results/tables/ext_t9_raw.csv', index=False)
            print('t9 done', flush=True)
        if 'mc' in parts:
            jobs = [(c, mc.SEED_BASE + s) for c in MC_NEW for s in range(n_seeds)]
            raw = pd.DataFrame(pool.map(mc.run_one, jobs, chunksize=4))
            raw.to_csv('results/tables/ext_mc_raw.csv', index=False)
            mc.summarise(raw).to_csv('results/tables/ext_mc_summary.csv', index=False)
            print('mc done', flush=True)
        if 't10' in parts:
            jobs = [(c, s, t10.SEED0 + k) for c in T10_NEW for s in t10.SHARES for k in range(n_seeds)]
            pd.DataFrame(pool.map(t10.run_one, jobs, chunksize=4)).to_csv('results/tables/ext_t10_raw.csv', index=False)
            print('t10 done', flush=True)
        if 'sweep' in parts:
            ns = min(n_seeds, SWEEP_SEEDS)
            jobs = [(c, SWEEP_DROPOUT, a, l, SWEEP_SEED0 + s) for a in SWEEP_DECEL for l in SWEEP_LEAD
                    for c in SWEEP_CTRL for s in range(ns)]
            pd.DataFrame(pool.map(_case, jobs, chunksize=4)).to_csv('results/tables/ext_sweep_raw.csv', index=False)
            print('sweep done', flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    main(n, tuple(sys.argv[2:]) or ('t9', 'mc', 't10', 'sweep'))
