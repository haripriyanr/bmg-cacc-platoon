"""Single source of truth for all simulation, vehicle, and controller parameters.

Parameters combine baseline values from:
Murugan & Mohamed Ismail (2025), "An Efficient Coordinated Observer LQR Control
in a Platoon of Vehicles for Faster Settling Under Disturbances", World Electr. Veh. J.
with realistic EV powertrain and sensor dynamics.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class VehicleParams:
    # Physical EV properties (matching paper baseline vehicle: Honda City / Compact EV)
    mass: float = 1049.0           # Vehicle mass (kg)
    wheel_radius: float = 0.33     # Wheel radius (m)
    inertia: float = 0.5 * 1049.0 * (0.33 ** 2)  # Rotational inertia (kg m^2)
    rho_air: float = 1.225         # Air density (kg/m^3)
    Cd: float = 0.30               # Aerodynamic drag coefficient
    frontal_area: float = 2.15     # Frontal area A (m^2)
    Cr: float = 0.015              # Rolling resistance coefficient
    gravity: float = 9.81          # Gravitational acceleration (m/s^2)
    length: float = 4.4            # Vehicle bumper-to-bumper length L (m)

    # Actuator & Lower-Level Powertrain Dynamics
    tau_act: float = 0.25          # Powertrain / brake lag time constant (s)
    a_min: float = -6.0            # Maximum deceleration limit (m/s^2)
    a_max: float = 3.0             # Maximum acceleration limit (m/s^2)
    jerk_max: float = 10.0         # Actuator slew / jerk limit (m/s^3)


@dataclass(frozen=True)
class SpacingPolicyParams:
    standstill_gap: float = 3.0    # Standstill distance r (m)
    h_connected: float = 0.5       # Nominal CACC time headway h_C (s)
    h_autonomous: float = 1.2      # Fallback ACC time headway h_A (s)
    d_safe: float = 1.0            # Minimum physical collision boundary (m)
    d_stop: float = 1.0            # Emergency braking distance threshold (m)
    h_c_matched: float = 0.586     # C5 base headway for the headway-matched comparison (cruise gap ~0.69 s, like CASH-R)


@dataclass(frozen=True)
class CommsParams:
    v2v_rate_hz: float = 10.0      # V2V broadcast frequency (Hz)
    nominal_delay: float = 0.05    # Nominal packet latency (s) (50 ms)
    delay_jitter: float = 0.02     # Delay jitter std dev (s) (20 ms)
    t_ff_timeout: float = 0.5      # Time without packet before dropping feedforward (s)
    p_loss_bernoulli: float = 0.05 # Baseline random packet loss probability


@dataclass(frozen=True)
class SensorParams:
    radar_rate_hz: float = 20.0    # Radar update frequency (Hz)
    radar_sigma: float = 0.10      # Radar distance measurement noise std dev (m)
    radar_v_sigma: float = 0.05    # Radar relative velocity noise std dev (m/s)
    speedo_rate_hz: float = 100.0  # Wheel speed sensor update frequency (Hz)
    speedo_sigma: float = 0.02     # Speedometer noise std dev (m/s)
    quant_speed: float = 0.01      # Speed quantization step (m/s)
    outlier_prob: float = 0.03     # Probability of ghost target outlier
    outlier_scale: float = 3.0     # Multiplier / shift for outlier readings (m)
    dropout_prob: float = 0.0      # Probability that a radar sample is missing
    accel_sigma: float = 0.05      # Ego accelerometer (IMU) noise std dev (m/s^2)
    pred_accel_tau: float = 0.25   # Observer: predecessor acceleration correlation time (s); longer values helped T9 but caused Monte Carlo collisions


@dataclass(frozen=True)
class CASHParams:
    # Chance-constraint risk margin parameters
    epsilon: float = 1e-3          # Risk tolerance (Pr(gap < d_safe) <= epsilon)
    z_epsilon: float = 3.09        # Standard normal inverse quantile for 1 - 1e-3
    t_horizon: float = 1.0         # Braking prediction horizon T_h (s)
    sigma_nom: float = 0.22        # sigma_gap under nominal sensing (95th pct, T2 seed 102); delta = 0 when nominal
    chi2_gamma: float = 6.63       # Chi-square gate threshold for 1 DOF (99% confidence)
    
    # Headway adaptation limits
    h_rise_rate: float = 0.5       # Max rate of headway expansion (+0.5 s/s)
    gap_open_rate: float = 2.0     # Max rate the reference gap opens from a headway rise, h_dot * v (m/s)
    h_fall_rate: float = -0.1      # Max rate of headway reduction (-0.1 s/s)
    h_fall_min_accel: float = -0.5 # Headway may only shrink while predecessor accel > this (m/s^2)
    delta_rise_rate: float = 2.0   # Max margin expansion rate (m/s); faster rates helped T9 but caused collisions in the Monte Carlo study
    delta_fall_rate: float = -0.5  # Max margin contraction rate (m/s)


@dataclass(frozen=True)
class LQRWeights:
    # Cost matrices matching base paper baseline: Q = 100 * I_3, R = 0.5
    # States: [spacing_error e, relative_velocity dv, ego_acceleration a_i]
    q_spacing: float = 100.0
    q_velocity: float = 100.0
    q_accel: float = 100.0
    r_effort: float = 0.5


@dataclass(frozen=True)
class SimulationParams:
    dt: float = 0.01               # Simulation integration step (100 Hz, 10 ms)
    t_total: float = 30.0          # Total simulation run duration (s)
    n_vehicles: int = 6            # 1 Leader + 5 Followers
    v_lead_init: float = 20.0      # Initial cruise speed (m/s) ~ 72 km/h
    seed: int = 42                 # Default reproducible seed


# Instantiate singleton global parameter objects
@dataclass(frozen=True)
class ManoeuvreFilterParams:
    """Standard manoeuvring-target filters used as baselines for the radar gate (IMM and adaptive process noise).

    Manoeuvre model: Singer model with maximum acceleration A_max = |a_min|, P_max = 0.1, P_0 = 0.5,
    sigma_m^2 = A_max^2 / 3 (1 + 4 P_max - P_0), correlation time tau_m; white-noise density q = 2 sigma_m^2 / tau_m.
    """
    tau_m: float = 1.0                 # s, correlation time of a braking manoeuvre
    p_max: float = 0.1                 # Singer: probability of maximum acceleration
    p_zero: float = 0.5                # Singer: probability of zero acceleration
    sojourn_cruise: float = 10.0       # s, IMM mean time in the cruise mode
    sojourn_manoeuvre: float = 2.0     # s, IMM mean time in the manoeuvre mode
    mu_manoeuvre_init: float = 0.05    # IMM initial manoeuvre-mode probability
    fading_rho: float = 0.8            # adaptive-noise detector: fading-memory factor (window 1/(1-rho) = 5 samples)
    nis_clip_factor: float = 2.0       # each normalised innovation is clipped at factor * gamma (one ghost cannot trip)
    detect_quantile: float = 0.99      # detector threshold: chi-square quantile with 1/(1-rho) degrees of freedom
    release_quantile: float = 0.50     # back to the cruise model below this quantile


VEHICLE = VehicleParams()
SPACING = SpacingPolicyParams()
COMMS = CommsParams()
SENSORS = SensorParams()
CASH = CASHParams()
LQR = LQRWeights()
SIM = SimulationParams()
MANOEUVRE = ManoeuvreFilterParams()
