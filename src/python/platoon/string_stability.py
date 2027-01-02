"""String-stability analysis of the observer-LQR loop and the h_min(theta) table.

For the error-state LQR law used by C4/C5/C6 (ideal state knowledge):

    u_i = -k1 e - k2 dv - k3 a_i + g_ff * D(s) * a_{i-1},   D(s) = exp(-theta s)

with e = p_{i-1} - p_i - h v_i, dv = v_{i-1} - v_i and a_i = u_i / (tau s + 1), the
predecessor-to-follower transfer function is

    Gamma(s) = A_i / A_{i-1}
             = (-k1 - k2 s + g_ff D(s) s^2) / (tau s^3 + (1 + k3) s^2 + (-k2 - k1 h) s - k1)

h_min(theta) is the smallest h on the grid with max_w |Gamma(jw)| <= 1.

For the Ploeg CACC loop used by C3 and C6 (lead-lag feedback K(s) on the spacing error,
feedforward F(s) = 1/H(s) on the delayed predecessor acceleration, H(s) = 1 + h s):

    Gamma_CACC(s) = (G K + F D s^2 G) / (1 + H G K),   G(s) = 1 / (s^2 (tau s + 1))
"""

from functools import lru_cache
import numpy as np
from platoon.params import VEHICLE

H_GRID = np.round(np.arange(0.10, 2.001, 0.02), 2)
THETA_GRID = np.round(np.arange(0.0, 1.001, 0.05), 2)
_W = np.logspace(-3, 2, 3000)
_TOL = 1e-3
TAU_ROBUST = 1.15 * VEHICLE.tau_act   # slowest actuator lag in the +/- 15 % truth-model spread


def gamma_peak(K: np.ndarray, h: float, theta: float, g_ff: float = 1.0,
               tau: float = VEHICLE.tau_act) -> float:
    """max_w |Gamma(jw)| for LQR gain K = [k1, k2, k3] at headway h and V2V delay theta."""
    k1, k2, k3 = K
    s = 1j * _W
    num = -k1 - k2 * s + g_ff * np.exp(-theta * s) * s ** 2
    den = tau * s ** 3 + (1 + k3) * s ** 2 + (-k2 - k1 * h) * s - k1
    return float(np.abs(num / den).max())


@lru_cache(maxsize=None)
def hmin_table(g_ff: float = 1.0) -> np.ndarray:
    """h_min for each theta in THETA_GRID (np.inf where no h on the grid is string stable)."""
    from platoon.controllers.modern import compute_lqr_gain
    gains = [compute_lqr_gain(h) for h in H_GRID]
    table = []
    for theta in THETA_GRID:
        ok = [h for h, K in zip(H_GRID, gains) if gamma_peak(K, h, theta, g_ff) <= 1 + _TOL]
        table.append(ok[0] if ok else np.inf)
    return np.array(table)


def h_min(theta_eff: float, g_ff: float = 1.0) -> float:
    """Interpolated string-stability headway floor (LQR loop) for an effective delay theta_eff."""
    table = hmin_table(g_ff)
    return float(np.interp(theta_eff, THETA_GRID, table))


def leadlag_K(s):
    """C2 lead-lag compensator K(s), shared by C2, C3 and C6."""
    return 10 * (s + 1.5) / (s + 7.5) * (s + 0.1) / (s + 0.02)


def gamma_cacc_peak(h: float, theta: float, g_ff: float = 1.0, tau: float = VEHICLE.tau_act) -> float:
    """max_w |Gamma_CACC(jw)| for the Ploeg loop (g_ff = 0 gives the ACC fallback)."""
    s = 1j * _W
    G = 1 / (s ** 2 * (tau * s + 1))
    K = leadlag_K(s)
    H = 1 + h * s
    return float(np.abs((G * K + g_ff * np.exp(-theta * s) / H * s ** 2 * G) / (1 + H * G * K)).max())


@lru_cache(maxsize=None)
def ploeg_hmin_table(g_ff: float = 1.0, tau: float = TAU_ROBUST) -> np.ndarray:
    """h_min of the Ploeg CACC loop for each theta in THETA_GRID.

    Evaluated at the slowest lag in the vehicle spread by default: a slower actuator needs
    more headway, so the table is valid for every vehicle in the platoon.
    """
    table = []
    for theta in THETA_GRID:
        ok = [h for h in H_GRID if gamma_cacc_peak(h, theta, g_ff, tau) <= 1 + _TOL]
        table.append(ok[0] if ok else np.inf)
    return np.array(table)


def ploeg_h_min(theta_eff: float) -> float:
    """Interpolated string-stability headway floor of the Ploeg CACC loop."""
    return float(np.interp(theta_eff, THETA_GRID, ploeg_hmin_table(1.0)))
