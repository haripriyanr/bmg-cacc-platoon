"""Modern State-Space and Proposed Controllers: C4, C5, C6 (CASH-R) and C6-H (CASH-H).

All four share one structure: a multi-rate Kalman observer for the predecessor states
z = [d, v_p, a_p] and an error-state LQR law

    u = -K(h) [e, dv, a_i]^T + g_ff * a_p_hat

where a_i is the ego acceleration from the on-board IMU. They differ only in how h,
g_ff, the margin delta and the radar gate are chosen.

C4: Fixed-Headway Coordinated Kalman Observer LQR (Base Paper: Murugan et al., 2025)
    - Fixed headway h = h_C, no innovation gating, feedforward always on

C5: Loss-Adaptive Headway on Observer-LQR (Alsuhaim et al., 2021 style)
    - Headway driven by the consecutive packet-loss count only
    - No innovation gating, no uncertainty-based risk margin

C6: CASH-R (Confidence-Adaptive Spacing with Risk bound - Ours), on the Ploeg CACC loop
    - Same observer (gated radar, delay-compensated V2V)
    - Feedback: C2 lead-lag on the observer spacing error; feedforward F = 1/H(h) on the held
      V2V predecessor acceleration (same loop as C3, so C3 is CASH-R with every component off)
    - Effective delay theta_eff = theta_meas + packet_age
    - Headway h_target = max(h_C, h_min_CACC(theta_eff)) from the |Gamma_CACC(jw)| <= 1 table,
      fallback to h_A (feedforward off) when the packet age exceeds T_ff_off
    - Chance-constrained margin delta = z_eps * (sigma_gap - sigma_nom)
    - Emergency braking override
    - Ablation switches: use_gating, use_delta, h_schedule ('theta_eff' | 'fixed' | 'loss_count')

C6-H: CASH-H (heuristic confidence blend, ablation of the CASH-R steps 4-5), same loop

C6-LQR: the earlier CASH-R on the observer-LQR loop. Kept to show why the loop was changed:
    with the base-paper LQR weights h_min(theta) is flat (results/tables/hmin_table.csv).
"""

import numpy as np
import scipy.linalg as la
from typing import Any
from platoon.params import VEHICLE, SPACING, SIM, CASH, LQR, COMMS, SENSORS
from platoon.models import LinearDesignModel
from platoon.observer import CoordinatedKalmanObserver
from platoon.controllers.classical import ControllerOutput, LeadLagController, FeedforwardFilter
from platoon import string_stability


def compute_lqr_gain(h_val: float, tau: float = VEHICLE.tau_act) -> np.ndarray:
    """Computes continuous LQR gain K for error-state model at given headway h.

    x = [e, dv, a_i]^T
    min J = integral( x^T Q x + R u^2 ) dt
    """
    model = LinearDesignModel(tau=tau, h=h_val)
    A, B, _, _, _ = model.get_error_state_matrices(h_val)

    Q = np.diag([LQR.q_spacing, LQR.q_velocity, LQR.q_accel])
    R = np.array([[LQR.r_effort]])

    # Solve continuous Algebraic Riccati Equation: A^T P + P A - P B R^-1 B^T P + Q = 0
    P_care = la.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P_care
    return K.flatten()


def headway_rise_rate(ego_vel: float) -> float:
    """Headway rise limit (s/s). Besides the h_rise_rate cap, the reference gap may open no faster
    than gap_open_rate (h_dot * v), otherwise a fallback to h_A demands a braking pulse the car
    cannot follow without saturating."""
    return min(CASH.h_rise_rate, CASH.gap_open_rate / max(ego_vel, 1.0))


class _ObserverLQRBase:
    """Shared observer cycle and LQR law. Subclasses choose h, g_ff and delta."""
    use_gating = False

    def __init__(self, dt: float = SIM.dt):
        self.dt = dt
        gamma = CASH.chi2_gamma if self.use_gating else np.inf
        self.observer = CoordinatedKalmanObserver(dt=dt, chi2_gamma=gamma)
        self.h_grid = np.linspace(0.4, 2.0, 17)
        self.k_table = np.array([compute_lqr_gain(h_i) for h_i in self.h_grid])

    def reset(self, init_gap: float, init_vel: float):
        self.observer.initialize(init_gap, init_vel)

    def gain(self, h: float) -> np.ndarray:
        return np.array([np.interp(h, self.h_grid, self.k_table[:, i]) for i in range(3)])

    def observe(self, meas_gap, meas_dv, ego_vel, v2v_pkt):
        self.observer.predict(ego_vel)
        if meas_gap is not None:
            self.observer.update_radar(meas_gap, meas_dv, ego_vel)
        if v2v_pkt is not None:
            delay = v2v_pkt.delivery_time - v2v_pkt.send_time
            self.observer.update_v2v(v2v_pkt.vel, v2v_pkt.accel, delay)
        return self.observer.get_state()

    def lqr_command(self, obs, ego_vel, ego_accel, h, delta, g_ff):
        d_ref = SPACING.standstill_gap + h * ego_vel + delta
        e_hat = obs.z[0] - d_ref
        x_hat = np.array([e_hat, obs.z[1] - ego_vel, ego_accel], dtype=float)
        u = -self.gain(h) @ x_hat + g_ff * obs.z[2]
        return float(np.clip(u, VEHICLE.a_min, VEHICLE.a_max)), e_hat


class CKOLQRController(_ObserverLQRBase):
    """C4: Base Paper Reimplementation (Fixed Kalman Observer + LQR, no gating)."""

    def __init__(self, h: float = SPACING.h_connected, dt: float = SIM.dt):
        super().__init__(dt)
        self.h = h

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)
        u_cmd, e_hat = self.lqr_command(obs, ego_vel, ego_accel, self.h, 0.0, 1.0)
        return ControllerOutput(u_cmd=u_cmd, e_spacing=e_hat, headway=self.h, risk_margin=0.0,
                                info={'d_hat': obs.z[0], 'a_p_hat': obs.z[2]})


class LossAdaptiveLQRController(_ObserverLQRBase):
    """C5: Loss-Adaptive Headway on Observer-LQR (Alsuhaim et al., 2021 style)."""

    def __init__(self, dt: float = SIM.dt, h_c: float = SPACING.h_connected):
        super().__init__(dt)
        self.h_c = h_c                 # raised above h_C only for the headway-matched comparison
        self.current_h = h_c
        self.consecutive_drops = 0
        self.ticks_since_tx = 0

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.current_h = self.h_c
        self.consecutive_drops = 0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # Count missed broadcast slots (one slot per V2V period), reset on any arrival
        if v2v_pkt is not None:
            self.consecutive_drops = 0
            self.ticks_since_tx = 0
        else:
            self.ticks_since_tx += 1
            if self.ticks_since_tx * self.dt >= 1.0 / COMMS.v2v_rate_hz - 1e-9:
                self.consecutive_drops += 1
                self.ticks_since_tx = 0

        # Loss-adaptation heuristic: h grows with the burst length, saturating after 5 lost packets
        loss_fraction = np.clip(self.consecutive_drops / 5.0, 0.0, 1.0)
        h_target = self.h_c + loss_fraction * (SPACING.h_autonomous - self.h_c)
        self.current_h += np.clip(h_target - self.current_h,
                                  CASH.h_fall_rate * self.dt, CASH.h_rise_rate * self.dt)

        u_cmd, e_hat = self.lqr_command(obs, ego_vel, ego_accel, self.current_h, 0.0,
                                        1.0 - loss_fraction)
        return ControllerOutput(u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=0.0,
                                info={'loss_fraction': loss_fraction})


class CASHRLQRController(_ObserverLQRBase):
    """C6-LQR: CASH-R steps on the observer-LQR loop (superseded, see module docstring)."""

    def __init__(self, dt: float = SIM.dt, use_gating: bool = True,
                 use_delta: bool = True, use_h_schedule: bool = True):
        self.use_gating = use_gating
        super().__init__(dt)
        self.use_delta = use_delta
        self.use_h_schedule = use_h_schedule
        self.current_h = SPACING.h_connected
        self.current_delta = 0.0
        self.emergency_active = False

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.current_h = self._target_headway(0.0, COMMS.nominal_delay)[0]
        self.current_delta = 0.0
        self.emergency_active = False

    def _target_headway(self, packet_age: float, theta_meas: float):
        """Step 4: effective delay -> (h_target, g_ff)."""
        if not self.use_h_schedule:
            return SPACING.h_connected, 1.0
        if packet_age > COMMS.t_ff_timeout:
            return SPACING.h_autonomous, 0.0
        theta_eff = theta_meas + packet_age
        return max(SPACING.h_connected, string_stability.h_min(theta_eff)), 1.0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        # Steps 1-3: predict, gated radar update, V2V update
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # Step 4: effective delay and rate-limited headway
        h_target, g_ff = self._target_headway(obs.packet_age, obs.last_v2v_delay)
        self.current_h += np.clip(h_target - self.current_h,
                                  CASH.h_fall_rate * self.dt, CASH.h_rise_rate * self.dt)

        # Step 5: chance-constrained risk margin from the covariance predicted over T_h
        sigma_pred = self.observer.get_predicted_covariance_ahead(CASH.t_horizon)
        sigma_gap = float(np.sqrt(max(1e-6, sigma_pred[0, 0])))
        delta_raw = max(0.0, CASH.z_epsilon * (sigma_gap - CASH.sigma_nom)) if self.use_delta else 0.0
        self.current_delta += np.clip(delta_raw - self.current_delta,
                                      CASH.delta_fall_rate * self.dt, CASH.delta_rise_rate * self.dt)

        # Step 6: reference and gain-scheduled LQR
        u_cmd, e_hat = self.lqr_command(obs, ego_vel, ego_accel, self.current_h,
                                        self.current_delta, g_ff)

        # Step 7: emergency override on the lower confidence bound of the gap
        self.emergency_active = obs.z[0] - CASH.z_epsilon * sigma_gap < SPACING.d_stop
        if self.emergency_active:
            u_cmd = VEHICLE.a_min

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=self.current_delta,
            info={'d_hat': obs.z[0], 'sigma_gap': sigma_gap,
                  'theta_eff': obs.last_v2v_delay + obs.packet_age,
                  'gated_outlier': obs.gated_outlier, 'emergency': self.emergency_active})


class _ObserverCACCBase:
    """Ploeg CACC loop on observer estimates: u = K(s) e_hat + g_ff F_h(s) a_p,held."""
    use_gating = True

    def __init__(self, dt: float = SIM.dt):
        self.dt = dt
        gamma = CASH.chi2_gamma if self.use_gating else np.inf
        self.observer = CoordinatedKalmanObserver(dt=dt, chi2_gamma=gamma)
        self.feedback = LeadLagController(dt=dt)
        self.ff = FeedforwardFilter(dt)
        self.held_accel = 0.0

    def reset(self, init_gap: float, init_vel: float):
        self.observer.initialize(init_gap, init_vel)
        self.feedback.reset()
        self.ff.reset()
        self.held_accel = 0.0

    def observe(self, meas_gap, meas_dv, ego_vel, v2v_pkt):
        self.observer.predict(ego_vel)
        if meas_gap is not None:
            self.observer.update_radar(meas_gap, meas_dv, ego_vel)
        if v2v_pkt is not None:
            delay = v2v_pkt.delivery_time - v2v_pkt.send_time
            self.observer.update_v2v(v2v_pkt.vel, v2v_pkt.accel, delay)
            self.held_accel = v2v_pkt.accel
        return self.observer.get_state()

    @staticmethod
    def headway_fall_rate(obs) -> float:
        """Headway may shrink only while the predecessor is not braking: shrinking h closes the
        reference gap, which would make the follower accelerate during an emergency stop."""
        return CASH.h_fall_rate if obs.z[2] > CASH.h_fall_min_accel else 0.0

    def cacc_command(self, obs, ego_vel, h, delta, g_ff, a_ff=None):
        """a_ff overrides the feedforward input (default: last V2V acceleration)."""
        e_hat = obs.z[0] - (SPACING.standstill_gap + h * ego_vel + delta)
        a_in = self.held_accel if a_ff is None else a_ff
        u_ff = self.ff.step(g_ff * a_in, h)
        u_fb = self.feedback.output(e_hat)
        u_raw = u_fb + u_ff
        u = float(np.clip(u_raw, VEHICLE.a_min, VEHICLE.a_max))
        self.feedback.advance(e_hat, u_raw, u)
        return u, e_hat


class CASHRController(_ObserverCACCBase):
    """C6: Proposed CASH-R on the Ploeg CACC loop."""

    def __init__(self, dt: float = SIM.dt, use_gating: bool = True, use_delta: bool = True,
                 h_schedule: str = 'theta_eff', ff_mode: str = 'switch'):
        self.use_gating = use_gating
        super().__init__(dt)
        self.use_delta = use_delta
        self.h_schedule = h_schedule
        self.ff_mode = ff_mode
        self.ff_gain = 1.0
        self.current_h = SPACING.h_connected
        self.current_delta = 0.0
        self.emergency_active = False
        self.consecutive_drops = 0
        self.ticks_since_tx = 0

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.current_h = self._target_headway(0.0, COMMS.nominal_delay)[0]
        self.current_delta = 0.0
        self.emergency_active = False
        self.consecutive_drops = 0
        self.ticks_since_tx = 0
        self.ff_gain = 1.0

    def _target_headway(self, packet_age: float, theta_meas: float):
        """Step 4: (h_target, g_ff). Feedforward is dropped once the packet is stale (W3)."""
        if packet_age > COMMS.t_ff_timeout:
            return SPACING.h_autonomous, 0.0
        if self.h_schedule == 'fixed':
            return SPACING.h_connected, 1.0
        if self.h_schedule == 'loss_count':
            # Alsuhaim-style: grow h with the number of consecutive missed packets
            frac = np.clip(self.consecutive_drops / 5.0, 0.0, 1.0)
            return SPACING.h_connected + frac * (SPACING.h_autonomous - SPACING.h_connected), 1.0
        return max(SPACING.h_connected, string_stability.ploeg_h_min(theta_meas + packet_age)), 1.0

    def _count_drops(self, v2v_pkt):
        if v2v_pkt is not None:
            self.consecutive_drops, self.ticks_since_tx = 0, 0
        else:
            self.ticks_since_tx += 1
            if self.ticks_since_tx * self.dt >= 1.0 / COMMS.v2v_rate_hz - 1e-9:
                self.consecutive_drops += 1
                self.ticks_since_tx = 0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        # Steps 1-3: predict, gated radar update, V2V update
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)
        self._count_drops(v2v_pkt)

        # Step 4: effective delay and rate-limited headway
        h_target, g_ff = self._target_headway(obs.packet_age, obs.last_v2v_delay)
        self.current_h += np.clip(h_target - self.current_h,
                                  self.headway_fall_rate(obs) * self.dt, headway_rise_rate(ego_vel) * self.dt)

        # Step 5: chance-constrained risk margin from the covariance predicted over T_h
        sigma_pred = self.observer.get_predicted_covariance_ahead(CASH.t_horizon)
        sigma_gap = float(np.sqrt(max(1e-6, sigma_pred[0, 0])))
        delta_raw = max(0.0, CASH.z_epsilon * (sigma_gap - CASH.sigma_nom)) if self.use_delta else 0.0
        self.current_delta += np.clip(delta_raw - self.current_delta,
                                      CASH.delta_fall_rate * self.dt, CASH.delta_rise_rate * self.dt)

        # Step 6: reference and CACC law
        a_ff = None
        if self.ff_mode == 'fade':
            # Ramp the feedforward gain instead of switching it (rate 1/s each way)
            self.ff_gain += np.clip(g_ff - self.ff_gain, -self.dt, self.dt)
            g_ff = self.ff_gain
        elif self.ff_mode == 'estimate' and g_ff == 0.0:
            # Stale V2V: feed forward the observer's estimate of the predecessor acceleration
            g_ff, a_ff = 1.0, obs.z[2]
        u_cmd, e_hat = self.cacc_command(obs, ego_vel, self.current_h, self.current_delta, g_ff, a_ff)

        # Step 7: emergency override on the lower confidence bound of the gap
        self.emergency_active = obs.z[0] - CASH.z_epsilon * sigma_gap < SPACING.d_stop
        if self.emergency_active:
            u_cmd = VEHICLE.a_min

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=self.current_delta,
            info={'d_hat': obs.z[0], 'sigma_gap': sigma_gap,
                  'theta_eff': obs.last_v2v_delay + obs.packet_age,
                  'gated_outlier': obs.gated_outlier, 'emergency': self.emergency_active})


class CASHHController(_ObserverCACCBase):
    """C6-H: CASH-H heuristic confidence blend (replaces CASH-R steps 4-5), Ploeg loop."""
    T_AGE = 0.3            # Packet-age time constant for confidence decay (s)
    P11_MAX = 1.0          # Gap variance at which radar confidence reaches zero (m^2)

    def __init__(self, dt: float = SIM.dt):
        super().__init__(dt)
        self.current_h = SPACING.h_connected
        self.p11_nom = CASH.sigma_nom ** 2

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.current_h = SPACING.h_connected

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)
        c = np.exp(-obs.packet_age / self.T_AGE) * np.clip(
            1.0 - (obs.P[0, 0] - self.p11_nom) / (self.P11_MAX - self.p11_nom), 0.0, 1.0)
        h_target = SPACING.h_connected + (1.0 - c) * (SPACING.h_autonomous - SPACING.h_connected)
        self.current_h += np.clip(h_target - self.current_h,
                                  self.headway_fall_rate(obs) * self.dt, headway_rise_rate(ego_vel) * self.dt)
        u_cmd, e_hat = self.cacc_command(obs, ego_vel, self.current_h, 0.0, c)
        return ControllerOutput(u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=0.0,
                                info={'confidence': c, 'gated_outlier': obs.gated_outlier})


class ManeuverAwareKalmanObserver(CoordinatedKalmanObserver):
    """Observer with adaptive innovation gating for predecessor maneuver uncertainty.

    When V2V packets are delayed or lost (packet_age > 0), the predecessor may execute
    an unmeasured braking maneuver up to a_min (-6 m/s^2). The innovation gating covariance
    is inflated by sigma_d_man^2 = 0.25 * sigma_man^2 * age^4 to prevent false rejection
    of valid radar returns during emergency deceleration.
    """

    def __init__(self, dt: float = SIM.dt, tau_p: float = SENSORS.pred_accel_tau,
                 chi2_gamma: float = CASH.chi2_gamma,
                 sigma_man_accel: float = 6.0):
        super().__init__(dt=dt, tau_p=tau_p, chi2_gamma=chi2_gamma)
        self.sigma_man_accel = sigma_man_accel

    def update_radar(self, d_meas: float, dv_meas: float, ego_vel: float) -> bool:
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=float)

        nu = y - (H @ self.z)
        S = H @ self.P @ H.T + self.R_radar

        # Maneuver uncertainty variance accumulated over V2V packet silence
        # (Inflates only the gating check, leaving the filter update covariance P uncorrupted)
        sigma_d_man2 = 0.25 * (self.sigma_man_accel ** 2) * (self.packet_age ** 4)
        S_gate_dist = S[0, 0] + sigma_d_man2

        # 1-DOF Chi-square test on distance innovation
        chi2_dist = (nu[0] ** 2) / S_gate_dist

        # Asymmetric gating threshold: expand threshold if obstacle is closer than predicted (nu[0] < 0)
        if nu[0] < 0.0:
            gamma_eff = self.chi2_gamma * ((1.0 + 2.0 * self.packet_age) ** 2)
        else:
            gamma_eff = self.chi2_gamma

        if chi2_dist > gamma_eff and self.consecutive_rejects < self.max_consecutive_rejects:
            # Gated out as an outlier
            self.gated_outlier = True
            self.consecutive_rejects += 1
            return False

        # Accepted measurement: fuse via standard Kalman gain
        self.gated_outlier = False
        self.consecutive_rejects = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.z = self.z + K @ nu
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_radar @ K.T
        return True


class CAIMSController(_ObserverCACCBase):
    """C7: C-AIMS (Cooperative Adaptive Invariant Maneuver-Aware Spacing).

    Components:
    1. Maneuver-Aware Gating Envelope (MAGE):
       - Eliminates false radar outlier rejection during joint V2V blackout + emergency braking.
    2. Kinematic Stopping Distance Override (K-SDO):
       - Forces full braking when the gap lower bound reaches the stopping distance (fewer, not zero, T9 collisions).
    3. QoS Asymmetric Delay Filtering & Robust Headway Floor:
       - Suppresses 10 Hz packet sawtooth chatter in the headway schedule, which drives string amplification.
    4. Smooth Feedforward Graceful Degradation:
       - Linearly ramps feedforward gain during network degradation.
    """

    def __init__(self, dt: float = SIM.dt, h_floor: float = 0.85):
        super().__init__(dt)
        self.observer = ManeuverAwareKalmanObserver(dt=dt, chi2_gamma=CASH.chi2_gamma, sigma_man_accel=6.0)
        self.h_floor = h_floor
        self.filtered_theta = COMMS.nominal_delay + 0.05
        self.current_h = h_floor
        self.current_delta = 0.0
        self.emergency_active = False

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.filtered_theta = COMMS.nominal_delay + 0.05
        self.current_h = self.h_floor
        self.current_delta = 0.0
        self.emergency_active = False

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # 1. Asymmetric Delay Filtering (filters out 10 Hz packet arrival sawtooth)
        raw_theta = obs.last_v2v_delay + 0.05 + max(0.0, obs.packet_age - 0.10)
        tau_filter = 0.15 if raw_theta > self.filtered_theta else 1.0
        self.filtered_theta += (raw_theta - self.filtered_theta) * (self.dt / tau_filter)

        # 2. Target Headway with Robust Floor & Smooth Feedforward Fade
        if obs.packet_age > COMMS.t_ff_timeout:
            h_target = SPACING.h_autonomous
            g_ff = 0.0
        else:
            h_target = max(self.h_floor, string_stability.ploeg_h_min(self.filtered_theta))
            if obs.packet_age <= 0.25:
                g_ff = 1.0
            else:
                g_ff = max(0.0, 1.0 - (obs.packet_age - 0.25) / 0.25)

        h_rise = min(CASH.h_rise_rate, CASH.gap_open_rate / max(ego_vel, 1.0))
        h_fall = self.headway_fall_rate(obs)
        self.current_h += np.clip(h_target - self.current_h, h_fall * self.dt, h_rise * self.dt)

        # 3. Dynamic Margin delta(t)
        sigma_pred = self.observer.get_predicted_covariance_ahead(CASH.t_horizon)
        sigma_gap = float(np.sqrt(max(1e-6, sigma_pred[0, 0])))
        if obs.packet_age <= 0.15 and not obs.gated_outlier:
            delta_target = 0.0
        else:
            delta_target = max(0.0, CASH.z_epsilon * (sigma_gap - CASH.sigma_nom))
        self.current_delta += np.clip(delta_target - self.current_delta,
                                      CASH.delta_fall_rate * self.dt, CASH.delta_rise_rate * self.dt)

        # 4. Spacing Error and Control Command
        d_ref = SPACING.standstill_gap + self.current_h * ego_vel + self.current_delta
        e_hat = obs.z[0] - d_ref

        u_ff = self.ff.step(g_ff * self.held_accel, self.current_h)
        u_fb = self.feedback.output(e_hat)
        u_nom = u_fb + u_ff

        # 5. Kinematic Stopping Distance Override (K-SDO)
        v_p_hat = obs.z[1]
        d_crit = (SPACING.d_stop + ego_vel * (VEHICLE.tau_act + 0.10)
                  + max(0.0, ego_vel ** 2 - max(0.0, v_p_hat) ** 2) / (2.0 * abs(VEHICLE.a_min)))
        d_lower_bound = obs.z[0] - CASH.z_epsilon * sigma_gap
        self.emergency_active = (d_lower_bound <= d_crit)

        if self.emergency_active:
            u_cmd = VEHICLE.a_min
        else:
            u_cmd = float(np.clip(u_nom, VEHICLE.a_min, VEHICLE.a_max))

        self.feedback.advance(e_hat, u_nom, u_cmd)

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=self.current_delta,
            info={'d_hat': obs.z[0], 'sigma_gap': sigma_gap, 'd_lower': d_lower_bound,
                  'd_crit': d_crit, 'gated_outlier': obs.gated_outlier,
                  'emergency': self.emergency_active})

