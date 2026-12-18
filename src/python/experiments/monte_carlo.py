"""Monte Carlo verification: 200 seeds per controller on the truth model.

Every seed draws one emergency-braking scenario, and all controllers see the same scenario
(paired comparison):
  - leader brakes at t_b ~ U(3, 6) s with deceleration ~ U(3, 5.5) m/s^2
  - radar ghost-target probability ~ U(0, 10 %)
  - with probability 0.7, a V2V blackout starting U(0, 2) s before the brake, lasting U(0.5, 4) s
  - per-vehicle mass, lag and drag spread of +/- 15 %, plus Gilbert-Elliott background loss

Outputs results/tables/monte_carlo_raw.csv, monte_carlo_summary.csv, monte_carlo_significance.csv
and results/figures/monte_carlo_tradeoff.png.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from multiprocessing import Pool

# Worker processes; keep low on a laptop (each holds a full simulation history in memory)
WORKERS = int(os.environ.get('WORKERS', '4'))


def run_with_progress(pool, fn, jobs, label):
    """pool.map with a progress line (done/total, elapsed, ETA) every ~5 %."""
    import time
    t0, out, step = time.time(), [], max(1, len(jobs) // 20)
    for i, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=4), start=1):
        out.append(r)
        if i % step == 0 or i == len(jobs):
            el = time.time() - t0
            print(f"[{label}] {i}/{len(jobs)} done, elapsed {el / 60:.1f} min, ETA {el / i * (len(jobs) - i) / 60:.1f} min",
                  flush=True)
    return out
from scipy.stats import wilcoxon

from platoon.params import SIM
from platoon.sim import PlatoonSimulator

CONTROLLERS = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C5_LOSS_ADAPTIVE', 'C6_CASHR',
               'C7_CAIMS', 'C6_CASHH', 'C6_NO_GATING', 'C6_NO_DELTA', 'C6_NO_HSCHED', 'C6_LOSS_HSCHED',
               'C6_CASHR_LQR']
T_TOTAL = 15.0
# Fresh seeds: 1000-1199 were used while diagnosing CASH-R failures, so they are not held out
SEED_BASE = 5000


def scenario(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    t_brake = rng.uniform(3.0, 6.0)
    sc = dict(seed=seed, t_brake=t_brake, decel=rng.uniform(3.0, 5.5),
              outlier_prob=rng.uniform(0.0, 0.10), blackout=None)
    if rng.random() < 0.7:
        start = t_brake - rng.uniform(0.0, 2.0)
        sc['blackout'] = (start, start + rng.uniform(0.5, 4.0))
    return sc


def run_one(args) -> dict:
    ctype, seed = args
    sc = scenario(seed)
    dt = SIM.dt
    n_steps = int(T_TOTAL / dt)
    lead_cmd = np.zeros(n_steps)
    lead_cmd[int(sc['t_brake'] / dt):] = -sc['decel']

    sim = PlatoonSimulator(controller_type=ctype, dt=dt, seed=seed, heterogeneous=True,
                           outlier_prob=sc['outlier_prob'],
                           v2v_blackouts=[sc['blackout']] if sc['blackout'] else None)
    df = sim.run_scenario(lead_cmd)
    fol = df[df['vehicle_id'] > 0]
    jerk = fol.groupby('vehicle_id')['u_cmd'].apply(lambda u: np.sqrt(np.mean((np.diff(u) / dt) ** 2)))
    min_gap = fol['gap'].min()
    return {
        'controller': ctype, 'seed': seed,
        'min_gap': min_gap,
        'collision': int(min_gap <= 0.0),
        'mean_headway': fol['headway'].mean(),
        'cruise_headway': fol[fol['time'] < sc['t_brake']]['headway'].mean(),
        'peak_error': np.abs(fol['spacing_error_true']).max(),
        'rms_jerk': jerk.mean(),
        'control_effort': (fol['u_cmd'] ** 2).sum() * dt / sim.n_followers,
        'outlier_prob': sc['outlier_prob'], 'decel': sc['decel'],
        'blackout': sc['blackout'] is not None,
    }


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.groupby('controller', sort=False).agg(
        runs=('min_gap', 'count'),
        collisions=('collision', 'sum'),
        worst_min_gap=('min_gap', 'min'),
        p01_min_gap=('min_gap', lambda x: np.percentile(x, 1)),
        mean_min_gap=('min_gap', 'mean'),
        mean_headway=('mean_headway', 'mean'),
        cruise_headway=('cruise_headway', 'mean'),
        mean_peak_error=('peak_error', 'mean'),
        p95_peak_error=('peak_error', lambda x: np.percentile(x, 95)),
        worst_peak_error=('peak_error', 'max'),
        mean_rms_jerk=('rms_jerk', 'mean'),
    ).reset_index()


def significance(raw: pd.DataFrame, ours: str = 'C6_CASHR') -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests of C6 against each other controller (same seeds)."""
    piv = {m: raw.pivot(index='seed', columns='controller', values=m) for m in ('min_gap', 'cruise_headway')}
    rows = []
    for other in raw['controller'].unique():
        if other == ours:
            continue
        row = {'comparison': f'{ours} vs {other}'}
        for m, p in piv.items():
            d = p[ours] - p[other]
            row[f'median_diff_{m}'] = d.median()
            row[f'p_{m}'] = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def plot_tradeoff(summary: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(9.5, 6))
    markers = 'osD^vP*hX<>p'
    for i, (_, r) in enumerate(summary.iterrows()):
        coll = int(r['collisions'])
        ax.scatter(r['cruise_headway'], max(r['p01_min_gap'], -4.5), s=110, marker=markers[i % len(markers)],
                   edgecolors='k' if coll == 0 else 'red', linewidths=1.5 if coll else 0.6,
                   label=f"{r['controller']} ({coll} collisions)")
    ax.axhline(1.0, color='red', linestyle='--', linewidth=1, label='d_safe = 1 m')
    ax.axhline(0.0, color='darkred', linewidth=1)
    ax.set_ylim(-5, 3.5)
    ax.set_xlabel('Mean cruise time headway before the brake (s)  [lower = more road capacity]')
    ax.set_ylabel('1st-percentile minimum gap (m), clipped at -4.5  [higher = safer]')
    ax.set_title(f'Capacity vs risk, {int(summary["runs"].iloc[0])} Monte Carlo seeds per controller')
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_monte_carlo(n_runs: int = 200, workers: int = None):
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    jobs = [(c, SEED_BASE + s) for c in CONTROLLERS for s in range(n_runs)]
    print(f"=== Monte Carlo: {n_runs} seeds x {len(CONTROLLERS)} controllers = {len(jobs)} runs ===")
    with Pool(workers or WORKERS) as pool:
        rows = run_with_progress(pool, run_one, jobs, 'MC')
    raw = pd.DataFrame(rows)
    raw.to_csv("results/tables/monte_carlo_raw.csv", index=False)

    summary = summarise(raw)
    summary.to_csv("results/tables/monte_carlo_summary.csv", index=False)
    sig = significance(raw)
    sig.to_csv("results/tables/monte_carlo_significance.csv", index=False)
    print(summary.to_string(index=False))
    print(sig.to_string(index=False))
    plot_tradeoff(summary, "results/figures/monte_carlo_tradeoff.png")


if __name__ == '__main__':
    run_monte_carlo(n_runs=int(sys.argv[1]) if len(sys.argv) > 1 else 200)
