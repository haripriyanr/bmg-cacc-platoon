"""Study of the bounded-manoeuvre gate (C8_BMG) against the baselines, on the same scenarios and seeds.

Parts (each writes results/tables/bmg_<part>*.csv):
  mc     Monte Carlo emergency braking, seeds 5000-5199 (same scenarios as experiments.monte_carlo)
  t9     joint radar dropout + V2V blackout, held-out seeds 9000-9199 (same as test_candidates_t9)
  gate   gate diagnostics in T9: share of genuine (non-ghost) radar samples rejected, per controller
  t3     sinusoidal leader, string-stability ratio (same scenario as run_all_benchmarks T3)
  t10    mixed traffic, seeds 8000-8199 (same as t10_mixed_traffic)

    PYTHONPATH=src/python python -m experiments.bmg_study [n_seeds] [parts...]
"""

import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

from platoon.params import SIM
from platoon.sim import PlatoonSimulator, v2v_equipped_mask
from experiments import monte_carlo as mc
from experiments import test_candidates_t9 as t9
from experiments import t10_mixed_traffic as t10

WORKERS = int(os.environ.get('WORKERS', '4'))
NEW = ['C8_BMG', 'C5_MATCHED']
GATE_CTRL = ['C6_CASHR', 'C7_AIG', 'C8_BMG']
T9_SEED0 = 9000


def _t9(args):
    return t9.run_one(*args)


def _gate(args):
    ctype, dropout, seed = args
    cmd = np.zeros(int(t9.T_TOTAL / SIM.dt))
    cmd[int(t9.T_BRAKE / SIM.dt):] = -5.5
    df = PlatoonSimulator(ctype, seed=seed, radar_dropout_prob=dropout, outlier_prob=0.05,
                          v2v_blackouts=[(t9.T_BRAKE - 1.0, t9.T_BRAKE - 1.0 + t9.BLACKOUT)]).run_scenario(cmd)
    for col in ('radar_fresh', 'radar_outlier', 'gated'):
        df[col] = df[col].astype(bool)
    f = df[(df.vehicle_id > 0) & df.radar_fresh]
    true = f[~f.radar_outlier]
    ghost = f[f.radar_outlier]
    return dict(controller=ctype, radar_dropout=dropout, seed=seed,
                genuine=len(true), genuine_rejected=int(true.gated.sum()),
                ghosts=len(ghost), ghosts_rejected=int(ghost.gated.sum()),
                min_gap=float(df[df.vehicle_id > 0].gap.min()))


def _t3(ctype):
    t_total = 25.0
    n = int(t_total / SIM.dt)
    cmd = 1.2 * np.sin(np.linspace(0, t_total, n))
    df = PlatoonSimulator(controller_type=ctype, dt=SIM.dt, seed=103).run_scenario(cmd)
    # same metric as run_all_benchmarks.T3: velocity deviation from 20 m/s after t = 5 s
    ss = df[df.time > 5.0]
    v_l2 = [np.linalg.norm(ss[ss.vehicle_id == i].vel - SIM.v_lead_init) for i in range(0, 6)]
    return dict(controller=ctype, max_pairwise_v_ratio=max(v_l2[i] / max(v_l2[i - 1], 1e-4) for i in range(1, 6)))


def main(n_seeds=200, parts=('mc', 't9', 'gate', 't3', 't10')):
    os.makedirs('results/tables', exist_ok=True)
    with Pool(WORKERS) as pool:
        if 'mc' in parts:
            jobs = [(c, mc.SEED_BASE + s) for c in NEW for s in range(n_seeds)]
            raw = pd.DataFrame(pool.map(mc.run_one, jobs, chunksize=4))
            raw.to_csv('results/tables/bmg_mc_raw.csv', index=False)
            mc.summarise(raw).to_csv('results/tables/bmg_mc_summary.csv', index=False)
            print('mc done', flush=True)
        if 't9' in parts:
            jobs = [(c, d, t9.BLACKOUT, T9_SEED0 + s) for d in t9.DROPOUTS for c in NEW for s in range(n_seeds)]
            raw = pd.DataFrame(pool.map(_t9, jobs, chunksize=4))
            raw.to_csv('results/tables/bmg_t9_raw.csv', index=False)
            print('t9 done', flush=True)
        if 'gate' in parts:
            jobs = [(c, d, T9_SEED0 + s) for d in t9.DROPOUTS for c in GATE_CTRL for s in range(n_seeds)]
            raw = pd.DataFrame(pool.map(_gate, jobs, chunksize=4))
            raw.to_csv('results/tables/bmg_gate_raw.csv', index=False)
            g = raw.groupby(['radar_dropout', 'controller'], sort=False).sum(numeric_only=True)
            g['genuine_rejected_pct'] = 100 * g.genuine_rejected / g.genuine
            g['ghosts_rejected_pct'] = 100 * g.ghosts_rejected / g.ghosts
            g[['genuine', 'genuine_rejected', 'genuine_rejected_pct', 'ghosts', 'ghosts_rejected',
               'ghosts_rejected_pct']].reset_index().to_csv('results/tables/bmg_gate_summary.csv', index=False)
            print('gate done', flush=True)
        if 't3' in parts:
            ctrls = ['C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C5_LOSS_ADAPTIVE', 'C5_MATCHED', 'C6_CASHR', 'C8_BMG']
            pd.DataFrame(pool.map(_t3, ctrls)).to_csv('results/tables/bmg_t3.csv', index=False)
            print('t3 done', flush=True)
        if 't10' in parts:
            jobs = [(c, s, t10.SEED0 + k) for c in NEW for s in t10.SHARES for k in range(n_seeds)]
            raw = pd.DataFrame(pool.map(t10.run_one, jobs, chunksize=4))
            raw.to_csv('results/tables/bmg_t10_raw.csv', index=False)
            print('t10 done', flush=True)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    main(n, tuple(sys.argv[2:]) or ('mc', 't9', 'gate', 't3', 't10'))
