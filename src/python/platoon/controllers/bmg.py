"""Bounded-manoeuvre radar gate (BMG) for the observer-CACC loop.

A fixed chi-square gate rejects a radar gap sample when |nu| > sqrt(gamma S). During a V2V outage the
observer no longer knows the predecessor's acceleration and predicts with its last estimate, so a real
brake makes the measured gap fall faster than predicted and true samples are rejected as ghosts.

The BMG widens the gate by the largest gap error that any admissible predecessor acceleration
a_p in [a_min, a_max] can cause during the silence. If the observer's acceleration estimate at the start
of the outage is a0 and the model lets it decay towards zero, the predicted acceleration stays between
min(a0, 0) and max(a0, 0). With t = time since the last packet was sent (age + delay), the true gap can
therefore be at most

    b_close(t) = 0.5 * (max(a0, 0) - a_min) * t^2     smaller than predicted, and
    b_open(t)  = 0.5 * (a_max - min(a0, 0)) * t^2     larger than predicted,

beyond the stochastic spread already in S. A sample is accepted when

    -sqrt(gamma S) - b_close(t) <= nu <= sqrt(gamma S) + b_open(t).

The only inputs are the actuator limits, so there is nothing to tune. With fresh V2V (t < 0.1 s) the
widening is below 3 cm and the gate behaves like the fixed one. The widening is used only for the
accept/reject test; the Kalman update itself is unchanged.
"""

import numpy as np

from platoon.params import VEHICLE, SIM, CASH, SENSORS
from platoon.observer import CoordinatedKalmanObserver
from platoon.controllers.modern import CASHRController


class BoundedManeuverObserver(CoordinatedKalmanObserver):
    """Kalman observer whose radar gate is widened by the bounded-manoeuvre envelope."""

    def __init__(self, dt: float = SIM.dt, tau_p: float = SENSORS.pred_accel_tau,
                 chi2_gamma: float = CASH.chi2_gamma,
                 a_min: float = VEHICLE.a_min, a_max: float = VEHICLE.a_max):
        super().__init__(dt=dt, tau_p=tau_p, chi2_gamma=chi2_gamma)
        self.a_min, self.a_max = a_min, a_max
        self.a_at_loss = 0.0          # acceleration estimate when the last packet arrived

    def update_v2v(self, v_p_pkt: float, a_p_pkt: float, delay: float):
        out = super().update_v2v(v_p_pkt, a_p_pkt, delay)
        self.a_at_loss = float(self.z[2])
        return out

    def envelope(self):
        # the packet's acceleration was valid when it was sent, so the silence includes its delay
        t = self.packet_age + self.last_v2v_delay
        b_close = 0.5 * (max(self.a_at_loss, 0.0) - self.a_min) * t * t
        b_open = 0.5 * (self.a_max - min(self.a_at_loss, 0.0)) * t * t
        return b_close, b_open

    def update_radar(self, d_meas: float, dv_meas: float, ego_vel: float) -> bool:
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        nu = y - H @ self.z
        S = H @ self.P @ H.T + self.R_radar
        half = np.sqrt(self.chi2_gamma * S[0, 0])
        b_close, b_open = self.envelope()
        inside = -half - b_close <= nu[0] <= half + b_open

        if not inside and self.consecutive_rejects < self.max_consecutive_rejects:
            self.gated_outlier = True
            self.consecutive_rejects += 1
            return False

        self.gated_outlier = False
        self.consecutive_rejects = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.z = self.z + K @ nu
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_radar @ K.T
        return True


class BMGController(CASHRController):
    """CASH-R with the fixed gate replaced by the bounded-manoeuvre gate; everything else unchanged."""

    def __init__(self, dt: float = SIM.dt, **kw):
        super().__init__(dt=dt, **kw)
        self.observer = BoundedManeuverObserver(dt=dt)
