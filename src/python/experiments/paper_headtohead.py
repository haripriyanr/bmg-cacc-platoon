"""Head-to-head with the base paper: PID and LQR (Table 4), then LQR vs CKO-LQR over packet-received fractions
(Table 5). Paper-faithful environment in src/python/paper_replication; defaults in params.py.

    PYTHONPATH=src/python .venv/bin/python -m experiments.paper_headtohead [n_seeds]

Writes results/paper_headtohead/*.csv and one error plot per controller.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from multiprocessing import Pool

from paper_replication import params as P
from paper_replication.model import simulate
from paper_replication.metrics import windows, peak_error, decay_time, rise_time, overshoot_pct

OUT_ROOT = 'results/paper_headtohead'
DIST_POINTS = ['measured_error', 'leader_offset']
WORKERS = int(os.environ.get('WORKERS', '4'))
FRACTIONS = [0.1, 0.2, 0.3, 0.4, 0.5]


def run_one(args):
    ctrl, E, seed, dist_point = args
    r = simulate(ctrl, E=E, seed=seed, dist_point=dist_point)
    t = r['t']
    row = dict(controller=ctrl, E=E, seed=seed, dist_point=dist_point)
    for d, (amp, t_on, t_off, t_end) in enumerate(windows(), start=1):
        row[f'peak_car6_D{d}'] = peak_error(t, r['e'][:, 4], t_on, t_off)
        row[f'decay_car6_D{d}'] = decay_time(t, r['e'][:, 4], amp, t_off, t_end)
        row[f'peak_car1_D{d}'] = peak_error(t, r['e'][:, 0], t_on, t_off)
        row[f'decay_car1_D{d}'] = decay_time(t, r['e'][:, 0], amp, t_off, t_end)
        row[f'rise_car1_D{d}'] = rise_time(t, r['e'][:, 0], amp, t_on, t_end)
        row[f'overshoot_car1_D{d}_pct'] = overshoot_pct(t, r['e'][:, 0], amp, t_on, t_end)
    return row, (t, r['e'])


def table4(pool, dist_point, OUT):
    """PID vs LQR with every packet received (E = 1). Single run, as in the paper."""
    res = pool.map(run_one, [('PID', 1.0, 0, dist_point), ('LQR', 1.0, 0, dist_point)])
    rows = []
    for row, (t, e) in res:
        rows.append(row)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for i in range(5):
            ax.plot(t, e[:, i], label=f'Car {i + 1}')
        for amp, t_on, t_off in P.DISTURBANCES:
            ax.axvspan(t_on, t_off, color='grey', alpha=0.1)
        ax.set_xlabel('Time (s)'); ax.set_ylabel('Spacing error (m)')
        ax.set_title(f'{row["controller"]}: spacing error of followers (replica of paper Figs. 6-7)')
        ax.legend(ncol=5, fontsize=8); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(f'{OUT}/error_{row["controller"]}.png', dpi=150)
        plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/table4_raw.csv', index=False)
    return df


def table5(pool, n_seeds, dist_point, OUT):
    """LQR vs CKO-LQR at each packet-received fraction. Mean and spread over n_seeds random loss patterns."""
    jobs = [(c, E, s, dist_point) for c in ('LQR', 'CKO') for E in FRACTIONS for s in range(n_seeds)]
    raw = pd.DataFrame([row for row, _ in pool.map(run_one, jobs)])
    raw.to_csv(f'{OUT}/table5_raw.csv', index=False)
    summ = raw.groupby(['controller', 'E']).agg(
        runs=('decay_car6_D1', 'count'),
        peak_D1_mean=('peak_car6_D1', 'mean'), decay_D1_mean=('decay_car6_D1', 'mean'),
        decay_D1_p05=('decay_car6_D1', lambda x: np.percentile(x, 5)),
        decay_D1_p95=('decay_car6_D1', lambda x: np.percentile(x, 95)),
        peak_D2_mean=('peak_car6_D2', 'mean'), decay_D2_mean=('decay_car6_D2', 'mean'),
        decay_D2_p05=('decay_car6_D2', lambda x: np.percentile(x, 5)),
        decay_D2_p95=('decay_car6_D2', lambda x: np.percentile(x, 95)),
    ).reset_index()
    summ.to_csv(f'{OUT}/table5_summary.csv', index=False)
    return summ


def main(n_seeds: int = 10):
    with Pool(WORKERS) as pool:
        for dp in DIST_POINTS:
            OUT = os.path.join(OUT_ROOT, dp)
            os.makedirs(OUT, exist_ok=True)
            t4 = table4(pool, dp, OUT)
            t5 = table5(pool, n_seeds, dp, OUT)
            print(f'\n=== disturbance point: {dp} ===')
            print('Table 4 replica (car 1 metrics, E = 1):')
            print(t4[['controller', 'peak_car1_D1', 'decay_car1_D1', 'overshoot_car1_D1_pct']].round(3).to_string(index=False))
            print('Table 5 replica (car 6, after disturbance end):')
            print(t5.round(1).to_string(index=False))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
