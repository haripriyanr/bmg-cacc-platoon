"""Python re-run of the Simulink follower model (src/matlab/analysis/build_cacc_simulink.m).

Same equations, same fixed-step RK4 at 1 ms, same predecessor profile. Compares the follower gap
and spacing error with the Simulink CSVs and writes results/tables/simulink_check.csv.

    PYTHONPATH=src/python python -m analysis.simulink_check
"""

import numpy as np
import pandas as pd
from scipy.signal import tf2ss

from platoon.params import VEHICLE, SPACING, SIM

DT, T_END = 1e-3, 20.0
CASES = [('c2_acc', SPACING.h_autonomous, 0.0, 0.0), ('c3_cacc', SPACING.h_connected, 1.0, 0.1)]


def a_pred(t):
    tt = np.arange(0, T_END + DT / 2, DT)
    a = np.where((tt >= 2) & (tt < 5), -4.0, 0.0)
    return np.interp(t, tt, a)


def simulate(h, g_ff, theta):
    lead = tf2ss(10 * np.array([1, 1.5]), [1, 7.5])
    lag = tf2ss([1, 0.1], [1, 0.02])
    F = tf2ss([1], [h, 1])
    v0, rL, tau = SIM.v_lead_init, SPACING.standstill_gap + VEHICLE.length, VEHICLE.tau_act

    # x = [p_pred, v_pred, xF, x_lead, x_lag, a_ego, v_ego, p_ego]
    def f(t, x):
        p_p, v_p, xf, xl, xg, a_i, v_i, p_i = x
        e = p_p - p_i - rL - h * v_i
        y_lead = lead[2][0, 0] * xl + lead[3][0, 0] * e
        y_lag = lag[2][0, 0] * xg + lag[3][0, 0] * y_lead
        ad = a_pred(t - theta)
        y_f = F[2][0, 0] * xf + F[3][0, 0] * ad
        u = np.clip(y_lag + g_ff * y_f, VEHICLE.a_min, VEHICLE.a_max)
        return np.array([v_p, a_pred(t), F[0][0, 0] * xf + F[1][0, 0] * ad,
                         lead[0][0, 0] * xl + lead[1][0, 0] * e,
                         lag[0][0, 0] * xg + lag[1][0, 0] * y_lead,
                         (u - a_i) / tau, a_i, v_i]), e

    x = np.array([rL + h * v0, v0, 0, 0, 0, 0, v0, 0.0])
    # start the compensator states at equilibrium (zero error -> zero state for these realisations)
    n = int(round(T_END / DT))
    out = np.zeros((n + 1, 4))
    for k in range(n + 1):
        t = k * DT
        dx1, e = f(t, x)
        out[k] = [t, x[0] - x[7] - VEHICLE.length, e, x[6]]
        if k == n:
            break
        dx2, _ = f(t + DT / 2, x + DT / 2 * dx1)
        dx3, _ = f(t + DT / 2, x + DT / 2 * dx2)
        dx4, _ = f(t + DT, x + DT * dx3)
        x = x + DT / 6 * (dx1 + 2 * dx2 + 2 * dx3 + dx4)
    return pd.DataFrame(out[::10], columns=['time', 'gap', 'spacing_error', 'v_ego'])


def main():
    rows = []
    for name, h, g_ff, theta in CASES:
        py = simulate(h, g_ff, theta)
        ml = pd.read_csv(f'src/matlab/results/simulink_{name}.csv')
        n = min(len(py), len(ml))
        rows.append(dict(case=name, h=h, theta=theta,
                         min_gap_python=py.gap.min(), min_gap_simulink=ml.gap.min(),
                         peak_err_python=py.spacing_error.abs().max(),
                         peak_err_simulink=ml.spacing_error.abs().max(),
                         max_abs_gap_diff=np.abs(py.gap.values[:n] - ml.gap.values[:n]).max(),
                         max_abs_err_diff=np.abs(py.spacing_error.values[:n] - ml.spacing_error.values[:n]).max()))
        py.to_csv(f'results/tables/simulink_check_python_{name}.csv', index=False)
    df = pd.DataFrame(rows)
    df.to_csv('results/tables/simulink_check.csv', index=False)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
