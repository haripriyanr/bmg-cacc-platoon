"""Multi-rate Discrete Kalman Observer with Chi-Square Innovation Gating.

Estimates predecessor states z = [d, v_p, a_p]^T:
  d: Inter-vehicle gap (m)
  v_p: Predecessor absolute velocity (m/s)
  a_p: Predecessor acceleration (m/s^2)

Continuous-time process model:
  d_dot = v_p - v_i   (v_i is ego speed, treated as known control input)
  v_p_dot = a_p
  a_p_dot = -a_p / tau_p + w_a

Discrete Kalman cycle:
  1. Predict: propagates state and covariance using ego velocity v_i.
  2. Multi-rate updates:
     - Radar update (20 Hz): [d, dv] with chi-square gating: nu^T S^-1 nu <= gamma
     - V2V update (10 Hz): [v_p, a_p] from received telemetry
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from platoon.params import CASH, SENSORS, VEHICLE, SIM


@dataclass
class ObserverState:
    z: np.ndarray      # State vector [d, v_p, a_p]^T
    P: np.ndarray      # Error covariance matrix (3x3)
    packet_age: float  # Seconds elapsed since last valid V2V packet
    last_v2v_delay: float  # Measured latency of the last packet
    gated_outlier: bool    # True if radar innovation was rejected by chi-square gate


class CoordinatedKalmanObserver:
    max_consecutive_rejects = 3   # P(3 ghosts in a row) < 1e-3 at 10 % outlier rate

    def __init__(self, dt: float = SIM.dt, tau_p: float = SENSORS.pred_accel_tau,
                 chi2_gamma: float = CASH.chi2_gamma):
        self.dt = dt
        self.tau_p = tau_p
        self.chi2_gamma = chi2_gamma

        # Discretized state transition matrix Ad (3x3)
        # z = [d, v_p, a_p]^T
        # d[k+1] = d[k] + dt * v_p[k] - dt * v_i[k]
        # v_p[k+1] = v_p[k] + dt * a_p[k]
        # a_p[k+1] = (1 - dt/tau_p) * a_p[k]
        self.Ad = np.array([
            [1.0, dt, 0.5 * (dt ** 2)],
            [0.0, 1.0, dt],
            [0.0, 0.0, np.exp(-dt / tau_p)]
        ], dtype=float)

        # Input matrix for known ego speed v_i: delta_d = -dt * v_i
        self.Bd = np.array([
            [-dt],
            [0.0],
            [0.0]
        ], dtype=float)

        # Process noise covariance Q_d
        q_pos = 0.01
        q_vel = 0.05
        q_acc = 1.0
        self.Q_d = np.diag([q_pos, q_vel, q_acc]) * dt

        # Measurement noise covariances
        self.R_radar = np.diag([SENSORS.radar_sigma ** 2, SENSORS.radar_v_sigma ** 2])
        self.R_v2v = np.diag([0.05 ** 2, 0.20 ** 2])  # V2V noise for [v_p, a_p]

        # Initialize internal state
        self.z = np.zeros(3, dtype=float)
        self.P = np.diag([1.0, 1.0, 5.0])
        self.packet_age = 0.0
        self.last_v2v_delay = 0.05
        self.gated_outlier = False
        self.consecutive_rejects = 0

    def initialize(self, initial_gap: float, initial_vp: float):
        self.z = np.array([initial_gap, initial_vp, 0.0], dtype=float)
        self.P = np.diag([0.1, 0.1, 1.0])
        self.packet_age = 0.0
        self.consecutive_rejects = 0

    def predict(self, ego_vel: float):
        """Time update: propagate state and covariance over dt."""
        self.z = self.Ad @ self.z + (self.Bd.flatten() * ego_vel)
        self.P = self.Ad @ self.P @ self.Ad.T + self.Q_d
        self.packet_age += self.dt

    def update_radar(self, d_meas: float, dv_meas: float, ego_vel: float) -> bool:
        """Measurement update from Radar: y = [d, v_p - v_i]^T.

        Applies Chi-Square innovation gating:
          nu = y - H * z_pred
          S = H * P * H^T + R
          If nu[0]^2 / S[0,0] > gamma, gate out (outlier rejected).
        """
        # Measurement matrix H_radar: y = [d, v_p - v_i] -> [d, v_p]
        # We adjust measurement by adding ego_vel: y_adj = [d_meas, dv_meas + ego_vel]
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=float)

        nu = y - (H @ self.z)
        S = H @ self.P @ H.T + self.R_radar

        # 1-DOF Chi-square test on distance innovation
        chi2_dist = (nu[0] ** 2) / S[0, 0]

        if chi2_dist > self.chi2_gamma and self.consecutive_rejects < self.max_consecutive_rejects:
            # Gated out! Reject outlier, do not update z, let P grow
            self.gated_outlier = True
            self.consecutive_rejects += 1
            return False

        # Re-acquisition: ghost targets are independent per sample, so a run of rejections
        # means the estimate has drifted, not the radar. Fuse it.
        self.gated_outlier = False
        self.consecutive_rejects = 0
        # Kalman gain
        K = self.P @ H.T @ np.linalg.inv(S)
        self.z = self.z + K @ nu
        # Joseph form or standard update
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_radar @ K.T
        return True

    def update_v2v(self, v_p_pkt: float, a_p_pkt: float, delay: float):
        """Measurement update from V2V packet: y = [v_p, a_p]^T.

        The packet is `delay` seconds old; its speed is propagated to now with the
        reported acceleration before fusion.
        """
        y = np.array([v_p_pkt + a_p_pkt * delay, a_p_pkt], dtype=float)
        H = np.array([
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=float)

        nu = y - (H @ self.z)
        S = H @ self.P @ H.T + self.R_v2v

        K = self.P @ H.T @ np.linalg.inv(S)
        self.z = self.z + K @ nu
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_v2v @ K.T

        self.packet_age = 0.0
        self.last_v2v_delay = delay

    def get_predicted_covariance_ahead(self, t_horizon: float = CASH.t_horizon) -> np.ndarray:
        """Propagates covariance forward over the braking horizon T_h.

        Sigma_pred = Phi(T_h) * P * Phi(T_h)^T + Q_ahead
        """
        # Continuous system matrix A_c for observer
        # d_dot = v_p - v_i, v_p_dot = a_p, a_p_dot = -a_p / tau_p
        # Discrete Phi over t_horizon
        steps = int(np.round(t_horizon / self.dt))
        Phi_horizon = None if getattr(self, '_q_horizon_key', None) == steps else np.linalg.matrix_power(self.Ad, steps)
        # Process noise accumulated over the horizon: sum_k Ad^k Q_d Ad^k^T (cached per horizon)
        if getattr(self, '_q_horizon_key', None) != steps:
            Q_acc = np.zeros((3, 3))
            Ak = np.eye(3)
            for _ in range(steps):
                Q_acc += Ak @ self.Q_d @ Ak.T
                Ak = self.Ad @ Ak
            self._q_horizon, self._phi_horizon, self._q_horizon_key = Q_acc, Phi_horizon, steps
        Sigma_pred = self._phi_horizon @ self.P @ self._phi_horizon.T + self._q_horizon
        return Sigma_pred

    def get_state(self) -> ObserverState:
        return ObserverState(
            z=self.z.copy(),
            P=self.P.copy(),
            packet_age=self.packet_age,
            last_v2v_delay=self.last_v2v_delay,
            gated_outlier=self.gated_outlier
        )
