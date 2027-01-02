"""Python side of the MATLAB cross-check (src/matlab/analysis/verify_design.m).

Computes the same quantities as the MATLAB script with numpy/scipy/python-control and writes
results/tables/design_check_python.csv. compare_design_check.py joins the two files.

    PYTHONPATH=src/python python -m analysis.design_check
"""

import numpy as np
import pandas as pd
import control as ct

from platoon.params import VEHICLE
from platoon.controllers.modern import compute_lqr_gain
from platoon.models import LinearDesignModel
from platoon import string_stability as ss


def main():
    tau = VEHICLE.tau_act
    s = ct.tf('s')
    K = 10 * (s + 1.5) / (s + 7.5) * (s + 0.1) / (s + 0.02)
    rows = []

    for h in [0.5, 0.7, 1.2]:
        G = 1 / (s ** 2 * (tau * s + 1))
        L = K * (1 + h * s) * G
        gm, pm, _, _, wgc, _ = ct.stability_margins(L)
        rows += [('c2_gm_db', h, np.nan, 20 * np.log10(gm) if np.isfinite(gm) else np.inf),
                 ('c2_pm_deg', h, np.nan, pm), ('c2_wgc', h, np.nan, wgc),
                 ('c2_max_real_pole', h, np.nan, ct.poles(ct.feedback(L, 1)).real.max())]

    for h in [0.5, 1.2]:
        k = compute_lqr_gain(h)
        rows += [(f'lqr_k{i + 1}', h, np.nan, k[i]) for i in range(3)]
        A, B, _, _, _ = LinearDesignModel(tau=tau, h=h).get_error_state_matrices(h)
        C = np.array([[1.0, 0, 0]])
        rows += [('rank_ctrb', h, np.nan, np.linalg.matrix_rank(ct.ctrb(A, B))),
                 ('rank_obsv', h, np.nan, np.linalg.matrix_rank(ct.obsv(A, C)))]

    for name, t in [('nominal', tau), ('robust', ss.TAU_ROBUST)]:
        for h in [0.5, 1.0, 1.2]:
            for th in [0.0, 0.1, 0.3]:
                rows.append((f'gamma_peak_{name}', h, th, ss.gamma_cacc_peak(h, th, 1.0, t)))
        for th, hm in zip(ss.THETA_GRID, ss.ploeg_hmin_table(1.0, t)):
            rows.append((f'hmin_{name}', np.nan, th, hm))

    df = pd.DataFrame(rows, columns=['quantity', 'h', 'theta', 'value'])
    df.to_csv('results/tables/design_check_python.csv', index=False)
    print(f'wrote results/tables/design_check_python.csv ({len(df)} rows)')


if __name__ == '__main__':
    main()
