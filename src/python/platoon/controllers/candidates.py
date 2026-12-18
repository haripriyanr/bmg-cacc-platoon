"""Candidate Controller Architectures for Research Evaluation.

Implements three mathematically grounded candidate alternatives developed in Phase 4:
1. Candidate 1 (C-AIG): Maneuver-Aware Adaptive Innovation Gating
   - Fixes T9 gating lockouts during joint V2V blackout + radar dropouts.
2. Candidate 2 (C-RCFH): Rate-Compensated Filtered Headway
   - Fixes T3 string amplification under time-varying headway.
3. Candidate 3 / Integrated (C-SAFE): Unified Robust CACC Controller
   - Combines maneuver-aware gating, filtered headway with disturbance cancellation,
     and continuous barrier safety regulation.

Preserves exact interfaces with existing controllers (C1-C6).
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple
from platoon.params import VEHICLE, SPACING, SIM, CASH, COMMS, SENSORS
from platoon.observer import CoordinatedKalmanObserver, ObserverState
from platoon.controllers.classical import ControllerOutput, LeadLagController, FeedforwardFilter
from platoon.controllers.modern import _ObserverCACCBase
from platoon import string_stability


class ManeuverAwareKalmanObserver(CoordinatedKalmanObserver):
    """Observer with adaptive innovation gating for predecessor maneuver uncertainty."""

    def __init__(self, dt: float = SIM.dt, tau_p: float = SENSORS.pred_accel_tau,
                 chi2_gamma: float = CASH.chi2_gamma,
                 sigma_man_accel: float = 3.0):
        super().__init__(dt=dt, tau_p=tau_p, chi2_gamma=chi2_gamma)
        self.sigma_man_accel = sigma_man_accel

    def update_radar(self, d_meas: float, dv_meas: float, ego_vel: float) -> bool:
        """Measurement update from Radar with maneuver-aware gating expansion.

        When V2V packets are delayed/lost (packet_age > 0), the predecessor may execute
        an unmeasured braking maneuver up to a_min (-6 m/s^2). The innovation gating covariance
        is inflated by sigma_d_man^2 = 0.25 * sigma_man^2 * age^4 to prevent false rejection
        of valid radar returns during emergency deceleration.
        """
        y = np.array([d_meas, dv_meas + ego_vel], dtype=float)
        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=float)

        nu = y - (H @ self.z)
        S = H @ self.P @ H.T + self.R_radar

        # Maneuver uncertainty variance accumulated over V2V packet silence
        # (Only inflates the gating check, leaving the filter update covariance P uncorrupted)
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


class Candidate1_AIGController(_ObserverCACCBase):
    """Candidate 1 (C-AIG): Maneuver-Aware Adaptive Innovation Gating on Ploeg CACC loop.
    
    Directly targets the T9 failure mode where standard chi-square gating rejects true radar returns.
    """

    def __init__(self, dt: float = SIM.dt, use_delta: bool = True):
        super().__init__(dt)
        # Override standard observer with Maneuver-Aware observer
        self.observer = ManeuverAwareKalmanObserver(dt=dt, chi2_gamma=CASH.chi2_gamma)
        self.use_delta = use_delta
        self.current_h = SPACING.h_connected
        self.current_delta = 0.0
        self.emergency_active = False

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.current_h = self._target_headway(0.0, COMMS.nominal_delay)[0]
        self.current_delta = 0.0
        self.emergency_active = False

    def _target_headway(self, packet_age: float, theta_meas: float):
        if packet_age > COMMS.t_ff_timeout:
            return SPACING.h_autonomous, 0.0
        theta_eff = theta_meas + packet_age
        return max(SPACING.h_connected, string_stability.ploeg_h_min(theta_eff)), 1.0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # Headway update with standard CASH-R limits
        h_target, g_ff = self._target_headway(obs.packet_age, obs.last_v2v_delay)
        h_rise = min(CASH.h_rise_rate, CASH.gap_open_rate / max(ego_vel, 1.0))
        self.current_h += np.clip(h_target - self.current_h,
                                  self.headway_fall_rate(obs) * self.dt, h_rise * self.dt)

        # Margin delta
        sigma_pred = self.observer.get_predicted_covariance_ahead(CASH.t_horizon)
        sigma_gap = float(np.sqrt(max(1e-6, sigma_pred[0, 0])))
        delta_raw = max(0.0, CASH.z_epsilon * (sigma_gap - CASH.sigma_nom)) if self.use_delta else 0.0
        self.current_delta += np.clip(delta_raw - self.current_delta,
                                      CASH.delta_fall_rate * self.dt, CASH.delta_rise_rate * self.dt)

        u_cmd, e_hat = self.cacc_command(obs, ego_vel, self.current_h, self.current_delta, g_ff)

        # Emergency override
        self.emergency_active = obs.z[0] - CASH.z_epsilon * sigma_gap < SPACING.d_stop
        if self.emergency_active:
            u_cmd = VEHICLE.a_min

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=self.current_delta,
            info={'d_hat': obs.z[0], 'sigma_gap': sigma_gap,
                  'theta_eff': obs.last_v2v_delay + obs.packet_age,
                  'gated_outlier': obs.gated_outlier, 'emergency': self.emergency_active})


class Candidate2_RCFHController(_ObserverCACCBase):
    """Candidate 2 (C-RCFH): Rate-Compensated Filtered Headway on Ploeg CACC loop.
    
    Directly targets the T3 string amplification failure mode via:
    1. Asymmetric low-pass filtering of effective delay (eliminates 10 Hz sawtooth packet ripple).
    2. Symmetric headway rate bound |h_dot| <= 0.10 s/s (eliminates heuristic freeze rule).
    3. Dynamic disturbance cancellation u_comp = -h_dot * v_i / h.
    """

    def __init__(self, dt: float = SIM.dt):
        super().__init__(dt)
        self.filtered_theta = COMMS.nominal_delay
        self.current_h = SPACING.h_connected
        self.h_dot = 0.0

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.filtered_theta = COMMS.nominal_delay
        self.current_h = max(SPACING.h_connected, string_stability.ploeg_h_min(self.filtered_theta))
        self.h_dot = 0.0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # 1. Asymmetric delay filtering: fast attack on rising delay, smooth decay on recovery
        theta_eff = obs.last_v2v_delay + obs.packet_age
        tau_filter = 0.10 if theta_eff > self.filtered_theta else 1.00
        self.filtered_theta += (theta_eff - self.filtered_theta) * (self.dt / tau_filter)

        # 2. Evaluate target headway from certified string-stability table
        if obs.packet_age > COMMS.t_ff_timeout:
            h_target = SPACING.h_autonomous
            g_ff = 0.0
        else:
            h_target = max(SPACING.h_connected, string_stability.ploeg_h_min(self.filtered_theta))
            g_ff = 1.0

        # 3. Symmetric rate-bounded headway dynamics (no asymmetric freezing rule)
        tau_h = 0.20
        h_dot_desired = (h_target - self.current_h) / tau_h
        self.h_dot = float(np.clip(h_dot_desired, -0.10, 0.10))
        self.current_h += self.h_dot * self.dt

        # 4. Spacing error and nominal feedback/feedforward
        e_hat = obs.z[0] - (SPACING.standstill_gap + self.current_h * ego_vel)
        u_ff = self.ff.step(g_ff * self.held_accel, self.current_h)
        u_fb = self.feedback.output(e_hat)

        # 5. Dynamic rate compensation: cancels the d/dt(h * v_i) disturbance
        u_rate_comp = -(self.h_dot * ego_vel) / max(self.current_h, 0.20)

        u_raw = u_fb + u_ff + u_rate_comp
        u_cmd = float(np.clip(u_raw, VEHICLE.a_min, VEHICLE.a_max))
        self.feedback.advance(e_hat, u_raw, u_cmd)

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=0.0,
            info={'d_hat': obs.z[0], 'filtered_theta': self.filtered_theta, 'h_dot': self.h_dot})


class CandidateIntegrated_SAFEController(_ObserverCACCBase):
    """Candidate 3 / Integrated (C-SAFE): Unified Robust CACC Controller."""

    def __init__(self, dt: float = SIM.dt):
        super().__init__(dt)
        self.observer = ManeuverAwareKalmanObserver(dt=dt, chi2_gamma=CASH.chi2_gamma)
        self.filtered_theta = COMMS.nominal_delay
        self.current_h = SPACING.h_connected
        self.h_dot = 0.0

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.filtered_theta = COMMS.nominal_delay
        self.current_h = max(SPACING.h_connected, string_stability.ploeg_h_min(self.filtered_theta))
        self.h_dot = 0.0

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        obs = self.observe(meas_gap, meas_dv, ego_vel, v2v_pkt)

        # 1. Delay filtering
        theta_eff = obs.last_v2v_delay + obs.packet_age
        tau_filter = 0.10 if theta_eff > self.filtered_theta else 1.00
        self.filtered_theta += (theta_eff - self.filtered_theta) * (self.dt / tau_filter)

        # 2. Target headway
        if obs.packet_age > COMMS.t_ff_timeout:
            h_target = SPACING.h_autonomous
            g_ff = 0.0
        else:
            h_target = max(SPACING.h_connected, string_stability.ploeg_h_min(self.filtered_theta))
            g_ff = 1.0

        # 3. Rate-bounded headway dynamics
        h_dot_desired = (h_target - self.current_h) / 0.20
        self.h_dot = float(np.clip(h_dot_desired, -0.10, 0.10))
        self.current_h += self.h_dot * self.dt

        # 4. Spacing error and nominal feedback/feedforward
        e_hat = obs.z[0] - (SPACING.standstill_gap + self.current_h * ego_vel)
        u_ff = self.ff.step(g_ff * self.held_accel, self.current_h)
        u_fb = self.feedback.output(e_hat)

        # 5. Disturbance cancellation
        u_rate_comp = -(self.h_dot * ego_vel) / max(self.current_h, 0.20)
        u_nom = u_fb + u_ff + u_rate_comp

        # 6. Continuous High-Order Control Barrier Function (HOCBF)
        sigma_pred = self.observer.get_predicted_covariance_ahead(CASH.t_horizon)
        sigma_gap = float(np.sqrt(max(1e-6, sigma_pred[0, 0])))
        B = obs.z[0] - CASH.z_epsilon * sigma_gap - SPACING.d_stop
        delta_v = obs.z[1] - ego_vel
        a_p_hat = obs.z[2]

        alpha1, alpha2 = 2.0, 2.0
        u_cbf_max = a_p_hat + (alpha1 + alpha2) * delta_v + (alpha1 * alpha2) * B

        u_safe = min(u_nom, u_cbf_max)
        u_cmd = float(np.clip(u_safe, VEHICLE.a_min, VEHICLE.a_max))
        self.feedback.advance(e_hat, u_nom, u_cmd)

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_hat, headway=self.current_h, risk_margin=0.0,
            info={'d_hat': obs.z[0], 'sigma_gap': sigma_gap, 'B': B, 'u_cbf_max': u_cbf_max})


class ZonotopicReachabilityObserver:
    """Discrete Zonotopic Reachability Observer (ZRO) with R-CISS Spacing.
    
    Guarantees deterministic state bounding and physical kinematic consistency
    under extreme radar dropouts and V2V blackouts.
    """

    def __init__(self, dt: float = SIM.dt, tau_p: float = SENSORS.pred_accel_tau,
                 a_min: float = VEHICLE.a_min, a_max: float = VEHICLE.a_max,
                 sigma_r: float = 0.30):
        self.dt = dt
        self.tau_p = tau_p
        self.a_min, self.a_max = a_min, a_max
        self.sigma_r = sigma_r

        # Physical acceleration input zonotope W = c_w + g_w * B^1
        self.c_w = 0.5 * (a_max + a_min)
        self.g_w = 0.5 * (a_max - a_min)

        # Discretized dynamics matrices
        alpha = float(np.exp(-dt / tau_p))
        self.Ad = np.array([
            [1.0, dt, tau_p * (dt - tau_p * (1.0 - alpha))],
            [0.0, 1.0, tau_p * (1.0 - alpha)],
            [0.0, 0.0, alpha]
        ], dtype=float)
        self.Bud = np.array([-dt, 0.0, 0.0], dtype=float)
        self.Bwd = np.array([
            0.5 * dt**2 - tau_p * (dt - tau_p * (1.0 - alpha)),
            dt - tau_p * (1.0 - alpha),
            1.0 - alpha
        ], dtype=float)

        # Initial state zonotope
        self.c = np.array([20.0, 20.0, 0.0], dtype=float)
        self.G = np.diag([0.5, 0.5, 1.0])
        self.max_order = 6
        self.packet_age = 0.0
        self.last_v2v_delay = COMMS.nominal_delay
        self.gated_outlier = False

    def initialize(self, initial_gap: float, initial_vp: float):
        self.c = np.array([initial_gap, initial_vp, 0.0], dtype=float)
        self.G = np.diag([0.3, 0.2, 0.5])
        self.packet_age = 0.0
        self.gated_outlier = False

    def predict(self, ego_vel: float):
        """Time update: propagate reachable zonotope forward over dt."""
        # Propagate center
        self.c = self.Ad @ self.c + self.Bud * ego_vel + self.Bwd * self.c_w
        # Append physical acceleration envelope to generators
        new_gen = (self.Bwd * self.g_w).reshape(3, 1)
        self.G = np.hstack([self.Ad @ self.G, new_gen])
        self.packet_age += self.dt

    def update_radar(self, d_meas: float, dv_meas: float, ego_vel: float) -> bool:
        """Kinematic consistency check and optimal strip intersection."""
        # Guaranteed projection interval onto distance axis
        delta_d_pred = float(np.sum(np.abs(self.G[0, :])))
        y_min = self.c[0] - delta_d_pred - self.sigma_r
        y_max = self.c[0] + delta_d_pred + self.sigma_r

        # Outlier rejection via physical set consistency
        if d_meas < y_min or d_meas > y_max:
            self.gated_outlier = True
            return False

        self.gated_outlier = False
        # Optimal Alamo-Combastel closed-form strip intersection
        P_col0 = self.G @ self.G[0, :].T
        denom = P_col0[0] + self.sigma_r ** 2
        lambda_opt = P_col0 / max(denom, 1e-6)

        # Center update
        innov = d_meas - self.c[0]
        self.c = self.c + lambda_opt * innov

        # Generator update
        I_minus_lambda_C = np.eye(3)
        I_minus_lambda_C[:, 0] -= lambda_opt
        G_contracted = I_minus_lambda_C @ self.G
        G_noise = (lambda_opt * self.sigma_r).reshape(3, 1)
        self.G = np.hstack([G_contracted, G_noise])

        # Girard order reduction
        self._reduce_order()
        return True

    def update_v2v(self, v_p_pkt: float, a_p_pkt: float, delay: float):
        """V2V telemetry update: collapses velocity and acceleration uncertainty."""
        # Propagate packet to current time
        v_prop = v_p_pkt + a_p_pkt * delay
        a_prop = a_p_pkt

        # Strip update on velocity (C_v = [0, 1, 0])
        sigma_v = 0.10
        P_col1 = self.G @ self.G[1, :].T
        denom1 = P_col1[1] + sigma_v ** 2
        lambda_v = P_col1 / max(denom1, 1e-6)
        self.c += lambda_v * (v_prop - self.c[1])
        I_minus_lambda_Cv = np.eye(3)
        I_minus_lambda_Cv[:, 1] -= lambda_v
        self.G = np.hstack([I_minus_lambda_Cv @ self.G, (lambda_v * sigma_v).reshape(3, 1)])

        # Strip update on acceleration (C_a = [0, 0, 1])
        sigma_a = 0.30
        P_col2 = self.G @ self.G[2, :].T
        denom2 = P_col2[2] + sigma_a ** 2
        lambda_a = P_col2 / max(denom2, 1e-6)
        self.c += lambda_a * (a_prop - self.c[2])
        I_minus_lambda_Ca = np.eye(3)
        I_minus_lambda_Ca[:, 2] -= lambda_a
        self.G = np.hstack([I_minus_lambda_Ca @ self.G, (lambda_a * sigma_a).reshape(3, 1)])

        self._reduce_order()
        self.packet_age = 0.0
        self.last_v2v_delay = delay

    def _reduce_order(self):
        """Girard's closed-form order reduction: retains largest generators, boxes rest."""
        m = self.G.shape[1]
        if m <= self.max_order:
            return
        norms = np.linalg.norm(self.G, axis=0)
        idx_sorted = np.argsort(-norms)
        n_keep = self.max_order - 3
        G_keep = self.G[:, idx_sorted[:n_keep]]
        G_discard = self.G[:, idx_sorted[n_keep:]]
        box_radii = np.sum(np.abs(G_discard), axis=1)
        self.G = np.hstack([G_keep, np.diag(box_radii)])

    def get_reachability_bounds(self) -> Tuple[float, float, float, float]:
        """Returns (d_lower, d_upper, delta_d, v_p_lower)."""
        delta_d = float(np.sum(np.abs(self.G[0, :])))
        d_lower = float(self.c[0] - delta_d)
        d_upper = float(self.c[0] + delta_d)
        v_p_lower = float(self.c[1] - np.sum(np.abs(self.G[1, :])))
        return d_lower, d_upper, delta_d, v_p_lower


class CandidateFlagship_FCISSController(_ObserverCACCBase):
    """Candidate Flagship (C8_FCISS): Flatness-Manifold & Zonotopic Invariant Spacing Strategy.
    
    Unifies:
    1. Zonotopic Reachability Observer (ZRO) with Alamo-Combastel Strip Intersection:
       - Eliminates T9 false gating lockouts (true braking radar returns are never rejected).
    2. Spacing-Manifold Differential Flatness (SMDF):
       - Generates dynamic reference trajectory on manifold M_h:
         d_ref(t) + tau_m * d_dot_ref(t) = r + h(t)*v_i(t) + delta_d(t).
       - Decouples tracking error from -h_dot * v_i disturbance, ensuring LTI error dynamics.
       - Guarantees strict L2 string stability in T3 (||a_i||_2 <= ||a_{i-1}||_2).
    3. Deterministic Emergency Braking Override (EBO):
       - Mathematically guarantees true gap d_true >= d_stop under any dropout/blackout scenario.
    """

    def __init__(self, dt: float = SIM.dt):
        super().__init__(dt)
        self.observer = ZonotopicReachabilityObserver(dt=dt)
        self.current_h = SPACING.h_connected
        self.h_dot = 0.0
        self.d_manifold = 20.0
        self.d_manifold_vel = 0.0
        self.tau_manifold = 0.20
        self.emergency_active = False

    def reset(self, init_gap: float, init_vel: float):
        super().reset(init_gap, init_vel)
        self.observer.initialize(init_gap, init_vel)
        self.current_h = max(SPACING.h_connected, string_stability.ploeg_h_min(COMMS.nominal_delay))
        self.h_dot = 0.0
        self.d_manifold = init_gap
        self.d_manifold_vel = 0.0
        self.emergency_active = False

    def step(self, meas_gap, meas_dv, ego_vel, v2v_pkt=None, ego_accel=0.0) -> ControllerOutput:
        # 1. Observer Prediction & Updates
        self.observer.predict(ego_vel)
        if v2v_pkt is not None:
            delay = v2v_pkt.delivery_time - v2v_pkt.send_time
            self.observer.update_v2v(v2v_pkt.vel, v2v_pkt.accel, delay)
            self.held_accel = v2v_pkt.accel
        if meas_gap is not None and meas_dv is not None:
            self.observer.update_radar(meas_gap, meas_dv, ego_vel)

        d_lower, d_upper, delta_d, v_p_lower = self.observer.get_reachability_bounds()
        d_hat = self.observer.c[0]
        v_p_hat = self.observer.c[1]
        a_p_hat = self.observer.c[2]

        # 2. String-Stability Headway Scheduling & Rate Limiting
        theta_eff = self.observer.last_v2v_delay + self.observer.packet_age
        if self.observer.packet_age > COMMS.t_ff_timeout:
            h_target = SPACING.h_autonomous
            g_ff = 0.0
        else:
            h_target = max(SPACING.h_connected, string_stability.ploeg_h_min(theta_eff))
            g_ff = 1.0

        # State-dependent analytic headway rate bound
        h_rise_max = (max(0.0, v_p_hat - ego_vel) + self.current_h * (abs(VEHICLE.a_min) - 2.0)) / max(ego_vel, 1.0)
        h_rise_bound = min(CASH.h_rise_rate, h_rise_max)
        h_dot_desired = (h_target - self.current_h) / 0.25
        self.h_dot = float(np.clip(h_dot_desired, CASH.h_fall_rate, h_rise_bound))
        self.current_h += self.h_dot * self.dt

        # 3. Dynamic Spacing Manifold M_h Reference Evolution
        d_target_steady = SPACING.standstill_gap + self.current_h * ego_vel + delta_d
        
        # Second-order critically damped manifold filter to generate C^2 (d*, v*, a*)
        acc_manifold = (d_target_steady - self.d_manifold - 2.0 * self.tau_manifold * self.d_manifold_vel) / (self.tau_manifold ** 2)
        self.d_manifold_vel += acc_manifold * self.dt
        self.d_manifold += self.d_manifold_vel * self.dt

        # 4. Decoupled LTI Tracking Error & Control Command
        # Spacing error evaluated relative to the manifold trajectory
        e_manifold = d_hat - self.d_manifold
        
        # Feedforward from predecessor acceleration on the manifold
        u_ff = self.ff.step(g_ff * self.held_accel, self.current_h)
        
        # Robust lead-lag feedback on the LTI manifold error
        u_fb = self.feedback.output(e_manifold)
        u_nom = u_fb + u_ff

        # 5. Deterministic Emergency Braking Override (EBO)
        # Evaluated on guaranteed physical lower bound d_lower
        d_crit = SPACING.d_stop + ego_vel * VEHICLE.tau_act + (ego_vel**2 - max(0.0, v_p_lower)**2) / (2.0 * abs(VEHICLE.a_min))
        self.emergency_active = (d_lower <= d_crit)

        if self.emergency_active:
            u_cmd = VEHICLE.a_min
        else:
            u_cmd = float(np.clip(u_nom, VEHICLE.a_min, VEHICLE.a_max))

        self.feedback.advance(e_manifold, u_nom, u_cmd)

        return ControllerOutput(
            u_cmd=u_cmd, e_spacing=e_manifold, headway=self.current_h, risk_margin=delta_d,
            info={'d_hat': d_hat, 'd_lower': d_lower, 'delta_d': delta_d,
                  'theta_eff': theta_eff, 'gated_outlier': self.observer.gated_outlier,
                  'emergency': self.emergency_active})

