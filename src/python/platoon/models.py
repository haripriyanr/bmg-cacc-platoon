"""Mathematical models for the vehicle and platoon.

Provides:
1. Linear Design Model: Third-order transfer function and error-state state-space model,
   used for analytical control design (M2, M4, M5, M7).
2. Nonlinear Truth Model: Simulates realistic longitudinal dynamics with aerodynamic drag,
   rolling resistance, actuator saturation, first-order powertrain lag, and road slope.
"""

import numpy as np
import control as ct
from dataclasses import dataclass
from platoon.params import VEHICLE, SPACING, SIM, VehicleParams


@dataclass
class LinearDesignModel:
    """Linear design model for analytical derivations and controller synthesis.

    Plant transfer function from commanded acceleration u to position p:
        G(s) = 1 / ( s^2 * (tau * s + 1) )
    Error-state representation for vehicle i following predecessor i-1:
        x = [e, dv, a_i]^T
        e = (p_{i-1} - p_i - L) - (r + h * v_i)
        dv = v_{i-1} - v_i
    """
    tau: float = VEHICLE.tau_act
    h: float = SPACING.h_connected

    def get_plant_tf(self) -> ct.TransferFunction:
        """G(s) = 1 / (s^2 * (tau*s + 1))"""
        num = [1.0]
        den = [self.tau, 1.0, 0.0, 0.0]
        return ct.TransferFunction(num, den)

    def get_error_state_matrices(self, h_val: float = None):
        """Returns A, B, W for the continuous-time error-state model:

            x_dot = A * x + B * u_i + W * a_{i-1}

        where x = [e, dv, a_i]^T.
        """
        if h_val is None:
            h_val = self.h
        tau = self.tau

        A = np.array([
            [0.0, 1.0, -h_val],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0 / tau]
        ], dtype=float)

        B = np.array([
            [0.0],
            [0.0],
            [1.0 / tau]
        ], dtype=float)

        W = np.array([
            [0.0],
            [1.0],
            [0.0]
        ], dtype=float)

        C = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ], dtype=float)

        D = np.zeros((2, 1), dtype=float)

        return A, B, W, C, D

    def get_discrete_matrices(self, dt: float = SIM.dt, h_val: float = None):
        """Discretizes the error-state model with Zero-Order Hold (ZOH)."""
        A, B, _, _, _ = self.get_error_state_matrices(h_val)
        sys_c = ct.ss(A, B, np.eye(3), np.zeros((3, 1)))
        sys_d = ct.c2d(sys_c, dt, method='zoh')
        return np.array(sys_d.A), np.array(sys_d.B)


class VehicleTruthModel:
    """Nonlinear truth simulation model for an electric vehicle.

    Longitudinal forces:
        m * v_dot = F_drive - F_aero - F_roll - m * g * sin(alpha)
        F_aero = 0.5 * rho * Cd * A * v^2
        F_roll = Cr * m * g * cos(alpha)

    Includes actuator first-order lag:
        a_act_dot = (u_cmd - a_act) / tau
    """
    def __init__(self, vehicle_id: int, params: VehicleParams = VEHICLE,
                 init_pos: float = 0.0, init_vel: float = 20.0):
        self.id = vehicle_id
        self.p = params
        self.pos = float(init_pos)
        self.vel = float(init_vel)
        self.accel = 0.0
        self.u_cmd = 0.0

    def step(self, u_cmd: float, dt: float = SIM.dt, road_slope: float = 0.0):
        """Integrates vehicle states forward by dt using Runge-Kutta 4th-order (RK4)."""
        # Actuator saturation
        u_clamped = np.clip(u_cmd, self.p.a_min, self.p.a_max)
        self.u_cmd = u_clamped

        # Internal state vector: [pos, vel, accel]
        y = np.array([self.pos, self.vel, self.accel], dtype=float)

        def dynamics(state):
            p_val, v_val, a_val = state
            # Powertrain acceleration response with lag
            da = (u_clamped - a_val) / self.p.tau_act

            # Aerodynamic and rolling resistances
            f_aero = 0.5 * self.p.rho_air * self.p.Cd * self.p.frontal_area * (v_val ** 2) * np.sign(v_val)
            f_roll = self.p.Cr * self.p.mass * self.p.gravity * np.cos(road_slope)
            f_grav = self.p.mass * self.p.gravity * np.sin(road_slope)

            # Net acceleration taking resistances into account
            # (Note: lower-level controller provides F_drive to compensate, but small mismatch remains)
            a_res = (f_aero + f_roll + f_grav) / self.p.mass
            dv = a_val - 0.05 * a_res  # 95% resistance compensation by EV powertrain inner loop
            dp = v_val
            return np.array([dp, dv, da])

        # RK4 Integration
        k1 = dynamics(y)
        k2 = dynamics(y + 0.5 * dt * k1)
        k3 = dynamics(y + 0.5 * dt * k2)
        k4 = dynamics(y + dt * k3)
        y_next = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        self.pos = float(y_next[0])
        self.vel = max(0.0, float(y_next[1]))  # Cannot drive backwards
        self.accel = float(y_next[2])
        if self.vel == 0.0 and self.accel < 0.0:
            # Stopped: brakes hold the car, so the actual acceleration is zero
            self.accel = 0.0

        return self.pos, self.vel, self.accel
