"""Baseline Controllers C1, C2, and C3.

C1: Spacing Error PID Controller (ACC, Classical, no V2V)
    Transfer function / difference equation with derivative filtering and anti-windup.
    Gains designed on our plant G(s) = 1/(s^2 (tau s + 1)) with H(s) = 1 + h_A s:
    Kp = 1.5, Ki = 0.1, Kd = 1.0, N = 20 -> PM ~93 deg, all closed-loop poles in the LHP,
    max |Gamma_ACC(jw)| <= 1. (The base paper's PID gains, Kp = 0.1342, Ki = 0.001578,
    Kd = 1.9203, N = 195.4, were tuned for its own plant; on this plant they give
    closed-loop poles at -0.015 and -0.057 rad/s and the platoon collides in T2.)

C2: Lead-Lag Compensator on Spacing Error (ACC, Classical, no V2V)
    Designed via Root Locus / Bode to satisfy Phase Margin >= 60 deg and |Gamma_ACC| <= 1 at h_A.
    K(s) = 10 * [(s + 1.5)/(s + 7.5)] * [(s + 0.1)/(s + 0.02)]   -> PM ~71 deg, w_gc ~4.4 rad/s

C3: Cooperative ACC (CACC, Classical, uses V2V)
    C2 Lead-Lag feedback + Feedforward filter F(s) = 1 / (1 + h*s) operating on predecessor acceleration.
"""

import numpy as np
import control as ct
from dataclasses import dataclass
from typing import Tuple, Dict, Any
from platoon.params import VEHICLE, SPACING, SIM, COMMS


@dataclass
class ControllerOutput:
    u_cmd: float
    e_spacing: float
    headway: float
    risk_margin: float
    info: Dict[str, Any]


class PIDController:
    """C1: Classical Spacing Error PID Controller for ACC."""
    def __init__(self, kp: float = 1.5, ki: float = 0.1,
                 kd: float = 1.0, N: float = 20.0,
                 h: float = SPACING.h_autonomous,
                 dt: float = SIM.dt):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.N = N
        self.h = h
        self.dt = dt

        # State memory for discrete Tustin / Euler integration & derivative filter
        self.integrator = 0.0
        self.d_filter_state = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integrator = 0.0
        self.d_filter_state = 0.0
        self.prev_error = 0.0

    def step(self, meas_gap: float, ego_vel: float, pred_accel: float = 0.0) -> ControllerOutput:
        # Spacing policy: d_des = r + h * v_i
        d_des = SPACING.standstill_gap + self.h * ego_vel
        e = meas_gap - d_des

        # Proportional term
        P = self.kp * e

        # Integral term with trapezoidal rule
        self.integrator += 0.5 * self.ki * self.dt * (e + self.prev_error)

        # Derivative term with first-order lowpass noise filter
        # D(s) = Kd * s / (1 + s / N) -> differential equation:
        # d_state_dot = N * (e - d_state), D = Kd * N * (e - d_state)
        self.d_filter_state += self.dt * self.N * (e - self.d_filter_state)
        D = self.kd * self.N * (e - self.d_filter_state)

        u_raw = P + self.integrator + D
        u_cmd = float(np.clip(u_raw, VEHICLE.a_min, VEHICLE.a_max))
        # Back-calculation anti-windup (tracking time constant T_t = 1 s)
        self.integrator += self.dt * (u_cmd - u_raw) / 1.0
        self.prev_error = e

        return ControllerOutput(
            u_cmd=u_cmd,
            e_spacing=e,
            headway=self.h,
            risk_margin=0.0,
            info={'P': P, 'I': self.integrator, 'D': D}
        )


class LeadLagController:
    """C2: Frequency-Domain Lead-Lag Series Compensator for ACC.

    Lead network raises phase margin; lag network boosts low-frequency gain for steady-state tracking.
    Also used as the feedback part of C3 (CACC) and C6 (CASH-R).
    """
    def __init__(self, h: float = SPACING.h_autonomous, dt: float = SIM.dt):
        self.h = h
        # Canonical state-space realization of Lead-Lag compensator
        self.Kc = 10.0
        num_lead = [1.0, 1.5]
        den_lead = [1.0, 7.5]
        num_lag = [1.0, 0.1]
        den_lag = [1.0, 0.02]

        tf_c = self.Kc * ct.TransferFunction(num_lead, den_lead) * ct.TransferFunction(num_lag, den_lag)
        ss_c = ct.tf2ss(tf_c)
        ss_d = ct.c2d(ss_c, dt, method='zoh')

        self.Ad = np.array(ss_d.A, dtype=float)
        self.Bd = np.array(ss_d.B, dtype=float)
        self.Cd = np.array(ss_d.C, dtype=float)
        self.Dd = np.array(ss_d.D, dtype=float)

        self.x = np.zeros((self.Ad.shape[0], 1), dtype=float)

    def reset(self):
        self.x.fill(0.0)

    def output(self, e: float) -> float:
        """Compensator output for spacing error e (no state change)."""
        return float((self.Cd @ self.x + self.Dd * e)[0, 0])

    def advance(self, e: float, u_unsat: float, u_applied: float):
        """State update with conditional-integration anti-windup: while the command is saturated,
        skip the update if the error would drive it further into saturation."""
        if u_applied != u_unsat and np.sign(e) == np.sign(u_unsat - u_applied):
            return
        self.x = self.Ad @ self.x + self.Bd * e

    def step(self, meas_gap: float, ego_vel: float, pred_accel: float = 0.0) -> ControllerOutput:
        d_des = SPACING.standstill_gap + self.h * ego_vel
        e = meas_gap - d_des
        y = self.output(e)
        u_cmd = float(np.clip(y, VEHICLE.a_min, VEHICLE.a_max))
        self.advance(e, y, u_cmd)
        return ControllerOutput(u_cmd=u_cmd, e_spacing=e, headway=self.h, risk_margin=0.0, info={'e': e})


class FeedforwardFilter:
    """Ploeg feedforward F(s) = 1 / (1 + h s) on the predecessor acceleration (forward Euler)."""
    def __init__(self, dt: float = SIM.dt):
        self.dt = dt
        self.y = 0.0

    def reset(self):
        self.y = 0.0

    def step(self, a_in: float, h: float) -> float:
        self.y += (self.dt / max(self.dt, h)) * (a_in - self.y)
        return self.y


class CACCController:
    """C3: Standard Cooperative ACC (Ploeg-style CACC).

    Lead-lag feedback on the raw radar gap plus V2V feedforward F(s) = 1 / (1 + h_C s) on the
    predecessor acceleration. The last packet is held until it is older than T_ff_off, after
    which the feedforward input is zero (the filter then decays).
    """
    def __init__(self, h: float = SPACING.h_connected, dt: float = SIM.dt):
        self.h = h
        self.dt = dt
        self.feedback = LeadLagController(h=h, dt=dt)
        self.ff = FeedforwardFilter(dt)
        self.held_accel = 0.0
        self.packet_age = np.inf

    def reset(self):
        self.feedback.reset()
        self.ff.reset()
        self.held_accel = 0.0
        self.packet_age = 0.0

    def step(self, meas_gap: float, ego_vel: float, v2v_accel: float = 0.0,
             v2v_valid: bool = True) -> ControllerOutput:
        if v2v_valid:
            self.held_accel = v2v_accel
            self.packet_age = 0.0
        else:
            self.packet_age += self.dt
        a_in = self.held_accel if self.packet_age <= COMMS.t_ff_timeout else 0.0
        u_ff = self.ff.step(a_in, self.h)

        e = meas_gap - (SPACING.standstill_gap + self.h * ego_vel)
        u_fb = self.feedback.output(e)
        u_raw = u_fb + u_ff
        u_total = float(np.clip(u_raw, VEHICLE.a_min, VEHICLE.a_max))
        self.feedback.advance(e, u_raw, u_total)

        return ControllerOutput(u_cmd=u_total, e_spacing=e, headway=self.h, risk_margin=0.0,
                                info={'u_fb': u_fb, 'u_ff': u_ff})
