"""Standard manoeuvring-target filters, used as baselines for the bounded-manoeuvre gate.

Both keep the fixed chi-square gate of the observer CACC (FG) and change only how the filter models a
possible predecessor manoeuvre, so any difference against FG and BMG comes from that model:

IMM  Interacting multiple model filter (Blom and Bar-Shalom) with two modes: the nominal cruise model of the
     observer (tau_p, q_acc) and a Singer manoeuvre model with maximum acceleration |a_min|. The gate uses the
     moment-matched combined prediction, so it widens as the manoeuvre mode gains probability or covariance.

AQ   Adjustable-level process noise with a fading-memory innovation detector (Bar-Shalom, Li and Kirubarajan,
     ch. 11): when the fading sum of normalised innovations exceeds a chi-square threshold, the filter switches
     to the Singer manoeuvre model; it switches back when the sum falls below a lower quantile. Rejected samples
     still feed the detector, because they are exactly the evidence of an unseen manoeuvre.

Both filters can only notice a manoeuvre from radar data. BMG does not wait for that evidence: it widens the
gate from the packet age alone.
"""

import numpy as np
from scipy.stats import chi2

from platoon.params import SIM, CASH, SENSORS, VEHICLE, MANOEUVRE
from platoon.observer import CoordinatedKalmanObserver
from platoon.controllers.modern import CASHRController

H_RADAR = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
H_V2V = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def singer_q(tau_m=MANOEUVRE.tau_m):
    """White-noise density of the Singer manoeuvre model, q = 2 sigma_m^2 / tau_m."""
    a_max = abs(VEHICLE.a_min)
    sigma2 = a_max ** 2 / 3.0 * (1.0 + 4.0 * MANOEUVRE.p_max - MANOEUVRE.p_zero)
    return 2.0 * sigma2 / tau_m


def _model_matrices(dt, tau, q_acc):
    """Discrete transition and process-noise matrices of the observer model (same form as the base observer)."""
    Ad = np.array([[1.0, dt, 0.5 * dt ** 2], [0.0, 1.0, dt], [0.0, 0.0, np.exp(-dt / tau)]])
    Qd = np.diag([0.01, 0.05, q_acc]) * dt
    return Ad, Qd


def _kf_update(x, P, y, H, R):
    nu = y - H @ x
    S = H @ P @ H.T + R
    Si = np.linalg.inv(S)
    K = P @ H.T @ Si
    I_KH = np.eye(3) - K @ H
    x = x + K @ nu
    P = I_KH @ P @ I_KH.T + K @ R @ K.T
    loglik = -0.5 * (nu @ Si @ nu + np.log(np.linalg.det(2 * np.pi * S)))
    return x, P, loglik


class IMMObserver(CoordinatedKalmanObserver):
    """Two-mode IMM (cruise / Singer manoeuvre) with the fixed chi-square radar gate on the combined estimate."""

    def __init__(self, dt=SIM.dt, tau_p=SENSORS.pred_accel_tau, chi2_gamma=CASH.chi2_gamma):
        super().__init__(dt=dt, tau_p=tau_p, chi2_gamma=chi2_gamma)
        self.models = [(self.Ad, self.Q_d), _model_matrices(dt, MANOEUVRE.tau_m, singer_q())]
        p00 = 1.0 - dt / MANOEUVRE.sojourn_cruise
        p11 = 1.0 - dt / MANOEUVRE.sojourn_manoeuvre
        self.Pi = np.array([[p00, 1.0 - p00], [1.0 - p11, p11]])
        self._reset_modes()

    def _reset_modes(self):
        self.mu = np.array([1.0 - MANOEUVRE.mu_manoeuvre_init, MANOEUVRE.mu_manoeuvre_init])
        self.xs = [self.z.copy(), self.z.copy()]
        self.Ps = [self.P.copy(), self.P.copy()]

    def initialize(self, initial_gap, initial_vp):
        super().initialize(initial_gap, initial_vp)
        self._reset_modes()

    def _combine(self):
        self.z = self.mu[0] * self.xs[0] + self.mu[1] * self.xs[1]
        P = np.zeros((3, 3))
        for j in range(2):
            dx = self.xs[j] - self.z
            P += self.mu[j] * (self.Ps[j] + np.outer(dx, dx))
        self.P = P

    def predict(self, ego_vel):
        c = self.Pi.T @ self.mu
        w = (self.Pi * self.mu[:, None]) / np.maximum(c[None, :], 1e-300)    # w[i, j] = p_ij mu_i / c_j
        xs, Ps = [], []
        for j, (Ad, Qd) in enumerate(self.models):
            x0 = w[0, j] * self.xs[0] + w[1, j] * self.xs[1]
            P0 = np.zeros((3, 3))
            for i in range(2):
                dx = self.xs[i] - x0
                P0 += w[i, j] * (self.Ps[i] + np.outer(dx, dx))
            xs.append(Ad @ x0 + self.Bd.flatten() * ego_vel)
            Ps.append(Ad @ P0 @ Ad.T + Qd)
        self.xs, self.Ps, self.mu = xs, Ps, c
        self._combine()
        self.packet_age += self.dt

    def _imm_update(self, y, H, R):
        logl = np.zeros(2)
        for j in range(2):
            self.xs[j], self.Ps[j], logl[j] = _kf_update(self.xs[j], self.Ps[j], y, H, R)
        lw = np.log(np.maximum(self.mu, 1e-300)) + logl
        lw -= lw.max()
        mu = np.exp(lw)
        self.mu = mu / mu.sum()
        self._combine()

    def update_radar(self, d_meas, dv_meas, ego_vel):
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        nu = y - H_RADAR @ self.z
        S = H_RADAR @ self.P @ H_RADAR.T + self.R_radar
        if nu[0] ** 2 / S[0, 0] > self.chi2_gamma and self.consecutive_rejects < self.max_consecutive_rejects:
            self.gated_outlier = True
            self.consecutive_rejects += 1
            return False
        self.gated_outlier = False
        self.consecutive_rejects = 0
        self._imm_update(y, H_RADAR, self.R_radar)
        return True

    def update_v2v(self, v_p_pkt, a_p_pkt, delay):
        y = np.array([v_p_pkt + a_p_pkt * delay, a_p_pkt], dtype=float)
        self._imm_update(y, H_V2V, self.R_v2v)
        self.packet_age = 0.0
        self.last_v2v_delay = delay


class AdaptiveNoiseObserver(CoordinatedKalmanObserver):
    """Fixed chi-square gate plus process-noise switching driven by a fading-memory innovation detector."""

    def __init__(self, dt=SIM.dt, tau_p=SENSORS.pred_accel_tau, chi2_gamma=CASH.chi2_gamma):
        super().__init__(dt=dt, tau_p=tau_p, chi2_gamma=chi2_gamma)
        self.cruise = (self.Ad.copy(), self.Q_d.copy())
        self.manoeuvre = _model_matrices(dt, MANOEUVRE.tau_m, singer_q())
        dof = 1.0 / (1.0 - MANOEUVRE.fading_rho)
        self.detect = chi2.ppf(MANOEUVRE.detect_quantile, dof)
        self.release = chi2.ppf(MANOEUVRE.release_quantile, dof)
        self.clip = MANOEUVRE.nis_clip_factor * chi2_gamma
        self.nis_sum = 0.0
        self.manoeuvring = False

    def initialize(self, initial_gap, initial_vp):
        super().initialize(initial_gap, initial_vp)
        self.nis_sum = 0.0
        self._set_mode(False)

    def _set_mode(self, on):
        self.manoeuvring = on
        self.Ad, self.Q_d = (self.manoeuvre if on else self.cruise)
        self._q_horizon_key = None       # covariance-ahead cache depends on the model

    def update_radar(self, d_meas, dv_meas, ego_vel):
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        nu = y - H_RADAR @ self.z
        S = H_RADAR @ self.P @ H_RADAR.T + self.R_radar
        eps = min(nu[0] ** 2 / S[0, 0], self.clip)
        self.nis_sum = MANOEUVRE.fading_rho * self.nis_sum + eps
        if not self.manoeuvring and self.nis_sum > self.detect:
            self._set_mode(True)
        elif self.manoeuvring and self.nis_sum < self.release:
            self._set_mode(False)
        return super().update_radar(d_meas, dv_meas, ego_vel)


class IMMController(CASHRController):
    """FG supervisor with the observer replaced by the two-mode IMM."""

    def __init__(self, dt=SIM.dt, **kw):
        super().__init__(dt=dt, **kw)
        self.observer = IMMObserver(dt=dt)


class AdaptiveNoiseController(CASHRController):
    """FG supervisor with the observer replaced by the adaptive process-noise filter."""

    def __init__(self, dt=SIM.dt, **kw):
        super().__init__(dt=dt, **kw)
        self.observer = AdaptiveNoiseObserver(dt=dt)
