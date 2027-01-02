"""Fixed chi-square gate half-width against the gap error of an unseen predecessor brake.

The observer covariance does not depend on the measured values, so it can be computed without a
simulation. The filter is run to steady state with radar at 20 Hz and V2V at 10 Hz; at a V2V update
instant every measurement stops (V2V blackout and radar dropout together) and the covariance is
propagated open loop. At each time t after the last packet the script records

  half_fixed  sqrt(gamma S_dd)                    half-width of the fixed gate
  b_close     0.5 (max(a0,0) - a_min) (t+theta)^2  BMG widening towards smaller gaps (a0 = 0)
  b_open      0.5 (a_max - min(a0,0)) (t+theta)^2  BMG widening towards larger gaps
  err_brake   0.5 |a_b| (t+theta)^2                gap error of a predecessor braking at a_b from the
                                                   packet time, while the observer predicts cruising

Writes results/tables/gate_envelope.csv and gate_envelope_summary.csv.

    PYTHONPATH=src/python python -m analysis.gate_envelope
"""

import numpy as np
import pandas as pd

from platoon.params import SIM, VEHICLE, CASH, SENSORS, COMMS
from platoon.observer import CoordinatedKalmanObserver

A_BRAKE = (-3.0, -5.5)         # T9 uses -5.5 m/s^2; -3 m/s^2 is a moderate brake
T_OPEN = 3.0


def steady_state_P(obs, t_conv=30.0):
    """Covariance just after a V2V update, with radar every 0.05 s and V2V every 0.1 s."""
    H_r = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    H_v = np.array([[0, 1.0, 0], [0, 0, 1.0]])
    n_r = int(round(1 / (SENSORS.radar_rate_hz * SIM.dt)))
    n_v = int(round(1 / (COMMS.v2v_rate_hz * SIM.dt)))
    P = obs.P.copy()
    steps = int(t_conv / SIM.dt)
    steps -= steps % n_v
    for k in range(1, steps + 1):
        P = obs.Ad @ P @ obs.Ad.T + obs.Q_d
        for take, H, R in [(k % n_r == 0, H_r, obs.R_radar), (k % n_v == 0, H_v, obs.R_v2v)]:
            if take:
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)
                I_KH = np.eye(3) - K @ H
                P = I_KH @ P @ I_KH.T + K @ R @ K.T
    return P


def main():
    obs = CoordinatedKalmanObserver(dt=SIM.dt)
    P = steady_state_P(obs)
    theta = COMMS.nominal_delay
    g = CASH.chi2_gamma
    rows = []
    for k in range(int(T_OPEN / SIM.dt) + 1):
        t = k * SIM.dt
        s = t + theta
        S_dd = P[0, 0] + SENSORS.radar_sigma ** 2
        row = dict(t=t, half_fixed=np.sqrt(g * S_dd),
                   b_close=0.5 * (0.0 - VEHICLE.a_min) * s * s,
                   b_open=0.5 * (VEHICLE.a_max - 0.0) * s * s)
        for a in A_BRAKE:
            row[f'err_brake_{abs(a):g}'] = 0.5 * abs(a) * s * s
        rows.append(row)
        P = obs.Ad @ P @ obs.Ad.T + obs.Q_d
    df = pd.DataFrame(rows)
    df.to_csv('results/tables/gate_envelope.csv', index=False)

    summ = []
    for a in A_BRAKE:
        col = f'err_brake_{abs(a):g}'
        over = df[df[col] > df.half_fixed]
        summ.append(dict(a_brake=a, t_lockout=float(over.t.iloc[0]) if len(over) else np.nan,
                         half_fixed_at_1s=float(df.loc[(df.t - 1.0).abs().idxmin(), 'half_fixed']),
                         err_at_1s=float(df.loc[(df.t - 1.0).abs().idxmin(), col])))
    s0 = df.iloc[0]
    summ = pd.DataFrame(summ)
    summ['half_fixed_at_0'] = float(s0.half_fixed)
    summ['sigma_ap_stationary'] = float(np.sqrt(obs.Q_d[2, 2] / SIM.dt * SENSORS.pred_accel_tau / 2))
    summ.to_csv('results/tables/gate_envelope_summary.csv', index=False)
    print(summ.to_string(index=False))


if __name__ == '__main__':
    main()
