"""Figures for the journal paper that are not produced by the experiment scripts.

Reads files in results/ and src/matlab/results/ (and re-runs two T9 seeds for the mechanism trace)
and writes results/figures/paper_*.png.

    PYTHONPATH=src/python python -m report.paper_figures
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.titlesize': 8,
                     'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'figure.dpi': 300})
W1 = 3.5   # one IEEE column, inches
OUT = 'results/figures/'
T = 'results/tables/'
LAB = {'C1_PID': 'C1', 'C2_LEADLAG': 'C2', 'C3_CACC': 'C3', 'C4_CKOLQR': 'C4',
       'C5_LOSS_ADAPTIVE': 'C5', 'C5_MATCHED': 'C5-M', 'C6_CASHR': 'FG', 'C7_AIG': 'HG',
       'C8_BMG': 'BMG', 'C9_IMM': 'IMM', 'C10_AQ': 'AQ'}
TRACE_SEED, TRACE_DROPOUT = 9003, 0.9


def t9_all():
    """Held-out T9 raw runs of every controller (baseline batch + BMG study), one row per run."""
    parts = [pd.read_csv(T + f) for f in ('t9_heldout_200_raw.csv', 'bmg_t9_raw.csv', 'ext_t9_raw.csv')
             if os.path.exists(T + f)]
    raw = pd.concat(parts, ignore_index=True)
    return raw[raw.controller.isin(LAB)].drop_duplicates(['controller', 'radar_dropout', 'seed'], keep='last')


def gate_summary():
    """Genuine / ghost rejection counts per gate and dropout (FG, HG, BMG from the BMG study; IMM, AQ from the
    extended study)."""
    g = pd.read_csv(T + 'bmg_gate_summary.csv')
    if os.path.exists(T + 'ext_t9_raw.csv'):
        e = pd.read_csv(T + 'ext_t9_raw.csv')
        e = e[e.controller.isin(['C9_IMM', 'C10_AQ'])].groupby(['radar_dropout', 'controller'])[
            ['genuine', 'genuine_rejected', 'ghosts', 'ghosts_rejected']].sum().reset_index()
        e['genuine_rejected_pct'] = 100 * e.genuine_rejected / e.genuine
        e['ghosts_rejected_pct'] = 100 * e.ghosts_rejected / e.ghosts
        g = pd.concat([g, e], ignore_index=True)
    return g


def fig_hmin():
    j = pd.read_csv(T + 'design_check_comparison.csv')
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for name, mk, lab in [('hmin_nominal', 'o', r'$\tau$ = 0.25 s'), ('hmin_robust', 's', r'$\tau$ = 0.2875 s')]:
        d = j[j.quantity == name].sort_values('theta')
        ax.plot(d.theta, d.value_python, '-', lw=1, label=f'Python, {lab}')
        ax.plot(d.theta, d.value_matlab, mk, ms=3, mfc='none', label=f'MATLAB, {lab}')
    ax.set_xlabel(r'V2V delay $\theta$ (s)')
    ax.set_ylabel(r'$h_{\min}$ (s)')
    ax.grid(alpha=0.3)
    ax.legend(ncol=1, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_hmin_crosscheck.png', bbox_inches='tight')
    plt.close(fig)


def fig_simulink():
    fig, axes = plt.subplots(1, 2, figsize=(W1, 1.9), sharey=False)
    for ax, (name, title) in zip(axes, [('c2_acc', 'C2, h = 1.2 s'), ('c3_cacc', r'C3, h = 0.5 s, $\theta$ = 0.1 s')]):
        ml = pd.read_csv(f'src/matlab/results/simulink_{name}.csv')
        py = pd.read_csv(f'{T}simulink_check_python_{name}.csv')
        ax.plot(ml.time, ml.spacing_error, '-', lw=1.6, color='0.7', label='Simulink')
        ax.plot(py.time, py.spacing_error, '--', lw=0.9, color='k', label='Python')
        ax.set_title(title)
        ax.set_xlabel('Time (s)')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Spacing error (m)')
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_simulink_crosscheck.png', bbox_inches='tight')
    plt.close(fig)


def fig_t9():
    raw = t9_all()
    order = [c for c in ['C4_CKOLQR', 'C5_MATCHED', 'C6_CASHR', 'C7_AIG', 'C9_IMM', 'C10_AQ', 'C8_BMG']
             if c in set(raw.controller)]
    drops = sorted(raw.radar_dropout.unique())
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    w = 0.8 / len(order)
    shades = ['0.0', '0.3', '0.9', '0.65', '0.5', '0.8', 'white']
    hatches = ['', '', '', '', '\\\\\\\\', '....', '////']
    for i, c in enumerate(order):
        d = raw[raw.controller == c]
        rate = [100 * (d[d.radar_dropout == x].min_gap <= 0).mean() for x in drops]
        ax.bar(np.arange(len(drops)) + (i - (len(order) - 1) / 2) * w, rate, w, label=LAB[c], color=shades[i],
               hatch=hatches[i], edgecolor='k', lw=0.4)
    ax.set_xticks(np.arange(len(drops)))
    ax.set_xticklabels([f'{int(100 * x)} %' for x in drops])
    ax.set_xlabel('Radar dropout probability')
    ax.set_ylabel('Runs with collision (%)')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(frameon=False, ncol=4, loc='upper left', columnspacing=0.8, handlelength=1.2, fontsize=6)
    ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_t9_collisions.png', bbox_inches='tight')
    plt.close(fig)


def fig_gate():
    g = gate_summary()
    order = [c for c in ['C6_CASHR', 'C7_AIG', 'C9_IMM', 'C10_AQ', 'C8_BMG'] if c in set(g.controller)]
    drops = sorted(g.radar_dropout.unique())
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.0))
    w = 0.8 / len(order)
    shade = {'C6_CASHR': '0.9', 'C7_AIG': '0.6', 'C9_IMM': '0.45', 'C10_AQ': '0.8', 'C8_BMG': 'white'}
    hatch = {'C9_IMM': '\\\\\\\\', 'C10_AQ': '....', 'C8_BMG': '////'}
    for ax, col, title in [(axes[0], 'genuine_rejected_pct', 'Genuine samples rejected'),
                           (axes[1], 'ghosts_rejected_pct', 'Ghost samples rejected')]:
        for i, c in enumerate(order):
            d = g[g.controller == c].set_index('radar_dropout').reindex(drops)
            ax.bar(np.arange(len(drops)) + (i - (len(order) - 1) / 2) * w, d[col], w, label=LAB[c],
                   color=shade[c], hatch=hatch.get(c, ''), edgecolor='k', lw=0.4)
        ax.set_xticks(np.arange(len(drops)))
        ax.set_xticklabels([f'{int(100 * x)} %' for x in drops])
        ax.set_xlabel('Radar dropout')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('Share (%)')
    axes[1].set_ylim(0, 100)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_gate_diagnostics.png', bbox_inches='tight')
    plt.close(fig)


def fig_envelope():
    e = pd.read_csv(T + 'gate_envelope.csv')
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    ax.plot(e.t, e.half_fixed, '-', color='k', lw=1.2, label=r'fixed gate $\sqrt{\gamma S_{dd}}$')
    ax.plot(e.t, e.half_fixed + e.b_close, '--', color='k', lw=1.0, label=r'BMG, closing side $+\,b_{close}$')
    ax.plot(e.t, e['err_brake_5.5'], ':', color='0.3', lw=1.2,
            label=r'gap error, unseen brake 5.5 m/s$^2$')
    ax.plot(e.t, e.err_brake_3, '-.', color='0.5', lw=1.0, label=r'gap error, unseen brake 3 m/s$^2$')
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 6)
    ax.set_xlabel('Time since last V2V packet (s)')
    ax.set_ylabel('Gap innovation (m)')
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_gate_envelope.png', bbox_inches='tight')
    plt.close(fig)


def trace_runs():
    """Re-runs one held-out T9 seed with the fixed gate and with the BMG; returns both histories."""
    from platoon.params import SIM
    from platoon.sim import PlatoonSimulator
    from experiments import test_candidates_t9 as t9
    cmd = np.zeros(int(t9.T_TOTAL / SIM.dt))
    cmd[int(t9.T_BRAKE / SIM.dt):] = -5.5
    out = {}
    for c in ['C6_CASHR', 'C8_BMG']:
        df = PlatoonSimulator(c, seed=TRACE_SEED, radar_dropout_prob=TRACE_DROPOUT, outlier_prob=0.05,
                              v2v_blackouts=[(t9.T_BRAKE - 1.0, t9.T_BRAKE - 1.0 + t9.BLACKOUT)]).run_scenario(cmd)
        for col in ('radar_fresh', 'radar_outlier', 'gated'):
            df[col] = df[col].astype(bool)
        out[c] = df
    return out, t9.T_BRAKE, t9.BLACKOUT


def fig_trace():
    runs, t_brake, blackout = trace_runs()
    fg = runs['C6_CASHR']
    f = fg[fg.vehicle_id > 0]
    veh = int(f.loc[f.gap.idxmin(), 'vehicle_id'])     # follower with the smallest gap under the fixed gate
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    for c, ls in [('C6_CASHR', '-'), ('C8_BMG', '--')]:
        d = runs[c][runs[c].vehicle_id == veh]
        ax.plot(d.time, d.gap, ls, color='k', lw=1, label=f'{LAB[c]}: true gap')
        if c == 'C8_BMG':
            acc = d[d.radar_fresh & ~d.radar_outlier & ~d.gated]
            ax.plot(acc.time, acc.gap, 'o', color='0.5', ms=2.5, mfc='none', mew=0.6,
                    label='BMG: genuine sample accepted')
        rej = d[d.radar_fresh & ~d.radar_outlier & d.gated]
        ax.plot(rej.time, rej.gap, 'x' if c == 'C6_CASHR' else '+', color='k', ms=4, mew=0.8,
                label=f'{LAB[c]}: genuine sample rejected')
    ax.axvspan(t_brake - 1.0, t_brake - 1.0 + blackout, color='0.9', zorder=0, label='V2V blackout')
    ax.axhline(0, color='0.4', lw=0.6, ls=':')
    ax.set_xlim(t_brake - 1.5, t_brake + 5.5)
    ax.set_ylim(-2, 20)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(f'Gap of follower {veh} (m)')
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_gate_trace.png', bbox_inches='tight')
    plt.close(fig)
    rows = []
    for c, df in runs.items():
        d = df[df.vehicle_id == veh]
        contact = d[d.gap <= 0].time.min() if (d.gap <= 0).any() else np.inf
        gen = d[d.radar_fresh & ~d.radar_outlier & (d.time < contact)]
        rows.append(dict(controller=c, seed=TRACE_SEED, radar_dropout=TRACE_DROPOUT, vehicle=veh,
                         min_gap=float(d.gap.min()), contact_time=contact,
                         genuine_before_contact=len(gen), genuine_rejected_before_contact=int(gen.gated.sum()),
                         rejected_times=' '.join(f'{x:.2f}' for x in gen[gen.gated].time),
                         blackout_start=t_brake - 1.0, blackout_end=t_brake - 1.0 + blackout, t_brake=t_brake))
    pd.DataFrame(rows).to_csv(T + 'bmg_trace_summary.csv', index=False)


def fig_tradeoff():
    files = [T + 'monte_carlo_summary.csv', T + 'bmg_mc_summary.csv', T + 'ext_mc_summary.csv']
    s = pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)])
    keep = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C5_LOSS_ADAPTIVE', 'C5_MATCHED', 'C6_CASHR',
            'C7_AIG', 'C9_IMM', 'C10_AQ', 'C8_BMG']
    s = s[s.controller.isin(keep)].drop_duplicates('controller', keep='last')
    s['key'] = list(zip(s.cruise_headway.round(2), s.p01_min_gap.round(1), s.collisions > 0))
    pts = []
    for key, g in s.groupby('key', sort=False):
        names = [LAB[c] for c in keep if c in set(g.controller)]
        cols = sorted(set(int(v) for v in g.collisions))
        pts.append((g.cruise_headway.mean(), g.p01_min_gap.mean(), (g.collisions == 0).all(),
                    ', '.join(names) + f" ({'/'.join(map(str, cols))})"))
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    # labels in the crowded 0.55-0.8 s band are stacked by gap so they never overlap
    crowd = sorted([p for p in pts if 0.55 < p[0] < 0.8], key=lambda p: -p[1])
    for x, y, safe, text in pts:
        ax.plot(x, y, 'o' if safe else 'x', color='k', ms=4, mfc='k' if safe else 'none')
        if (x, y, safe, text) in crowd:
            k = crowd.index((x, y, safe, text))
            xy_text = (0.88, 3.9 - 1.0 * k)
            ax.annotate(text, (x, y), xytext=xy_text, textcoords='data', fontsize=6.3, va='center', ha='left',
                        arrowprops=dict(arrowstyle='-', lw=0.4, color='0.45', shrinkA=0, shrinkB=2))
        else:
            below = x < 0.55 and y > 0          # C4 sits left of the crowded band: label it underneath
            ax.annotate(text, (x, y), textcoords='offset points', xytext=(0, -8) if below else (6, 5),
                        fontsize=6.3, va='top' if below else 'bottom', ha='center' if below else 'left',
                        bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), zorder=5)
    ax.axhline(0, color='0.5', lw=0.6, ls='--')
    ax.set_xlim(0.42, 1.55)
    ax.set_ylim(min(p[1] for p in pts) - 1.2, 5.0)
    ax.set_xlabel('Mean cruise time gap before braking (s)')
    ax.set_ylabel('1st percentile of minimum gap (m)')
    ax.text(0.02, 0.04, 'filled: no collision; x: collisions (count in brackets)', transform=ax.transAxes,
            ha='left', fontsize=5.8, color='0.3')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_tradeoff.png', bbox_inches='tight')
    plt.close(fig)


def fig_t3():
    t = pd.read_csv(T + 't3_metrics.csv').rename(columns={'Controller': 'controller',
                                                         'Max pairwise v L2 ratio': 'ratio'})
    order = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C5_LOSS_ADAPTIVE', 'C5_MATCHED', 'C6_CASHR', 'C8_BMG']
    t = t.set_index('controller').reindex(order)
    fig, ax = plt.subplots(figsize=(W1, 1.8))
    bars = ax.bar([LAB[c] for c in order], t.ratio, color='0.6', edgecolor='k', lw=0.4)
    for b, v in zip(bars, t.ratio):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f'{v:.2f}', ha='center', va='bottom', fontsize=6,
                zorder=4, bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'))
    ax.axhline(1.0, color='k', lw=0.7, ls='--', zorder=3)
    ax.set_ylim(0.8, max(1.4, t.ratio.max() + 0.05))
    ax.set_ylabel(r'max$_i\ \|v_i\|_2/\|v_{i-1}\|_2$')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT + 'paper_t3_ratio.png', bbox_inches='tight')
    plt.close(fig)


def main():
    fig_t3()
    fig_hmin()
    fig_simulink()
    fig_t9()
    fig_envelope()
    fig_gate()
    fig_trace()
    fig_tradeoff()
    print('wrote paper_*.png')


if __name__ == '__main__':
    main()
