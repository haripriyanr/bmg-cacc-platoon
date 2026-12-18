"""Sensors and Communication Channels modeling realism in platoon operation.

Includes:
1. Radar sensor (20 Hz) with measurement noise, ghost target outliers, and dropouts.
2. Speedometer (100 Hz) with quantization and Gaussian noise.
3. V2V Communication channel (10 Hz) with propagation delay, jitter, and Bernoulli/Gilbert-Elliott burst packet loss.
"""

import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
from platoon.params import SENSORS, COMMS, SensorParams, CommsParams


class RadarSensor:
    """Millimeter-wave radar measuring true inter-vehicle gap and relative speed."""
    def __init__(self, params: SensorParams = SENSORS, rng: np.random.Generator = None):
        self.p = params
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.dt_sample = 1.0 / self.p.radar_rate_hz
        self.time_since_sample = 0.0
        self.last_meas_d: Optional[float] = None
        self.last_meas_dv: Optional[float] = None
        self.last_was_outlier = False

    def update(self, true_d: float, true_dv: float, dt: float) -> Tuple[bool, Optional[float], Optional[float]]:
        """Updates radar timer and returns (has_new_sample, measured_d, measured_dv)."""
        self.time_since_sample += dt
        if self.time_since_sample >= self.dt_sample - 1e-6:
            self.time_since_sample = 0.0

            # Missed detection: no new sample this period
            if self.rng.random() < self.p.dropout_prob:
                return False, self.last_meas_d, self.last_meas_dv

            # Check for ghost target / outlier
            self.last_was_outlier = self.rng.random() < self.p.outlier_prob
            if self.last_was_outlier:
                # Corrupted reflection: large false offset
                noise_d = self.rng.choice([-1.0, 1.0]) * self.p.outlier_scale + self.rng.normal(0, self.p.radar_sigma)
            else:
                noise_d = self.rng.normal(0, self.p.radar_sigma)

            noise_dv = self.rng.normal(0, self.p.radar_v_sigma)

            self.last_meas_d = max(0.1, true_d + noise_d)
            self.last_meas_dv = true_dv + noise_dv
            return True, self.last_meas_d, self.last_meas_dv

        return False, self.last_meas_d, self.last_meas_dv


class Speedometer:
    """On-board wheel speed sensor with quantization and white noise."""
    def __init__(self, params: SensorParams = SENSORS, rng: np.random.Generator = None):
        self.p = params
        self.rng = rng if rng is not None else np.random.default_rng(42)

    def measure(self, true_v: float) -> float:
        noise = self.rng.normal(0, self.p.speedo_sigma)
        v_noisy = true_v + noise
        # Quantize
        q = self.p.quant_speed
        return float(np.round(v_noisy / q) * q)

    def measure_accel(self, true_a: float) -> float:
        """On-board IMU longitudinal acceleration with white noise."""
        return float(true_a + self.rng.normal(0, self.p.accel_sigma))


@dataclass
class V2VPacket:
    send_time: float
    delivery_time: float
    vehicle_id: int
    pos: float
    vel: float
    accel: float


class V2VChannel:
    """Wireless V2V communication channel with latency, jitter, and burst loss.

    Supports Gilbert-Elliott 2-state Markov chain for realistic burst loss:
      State 0: GOOD channel (low loss probability)
      State 1: BAD channel (high loss probability)
    """
    def __init__(self, params: CommsParams = COMMS, rng: np.random.Generator = None):
        self.p = params
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.dt_broadcast = 1.0 / self.p.v2v_rate_hz
        self.time_since_tx = 0.0
        self.in_flight_buffer = deque()

        # Gilbert-Elliott parameters
        self.ge_state = 0  # 0: Good, 1: Bad
        self.p_good_to_bad = 0.05
        self.p_bad_to_good = 0.40
        self.loss_rate_good = 0.01
        self.loss_rate_bad = 0.85

        # Forced blackout windows [(t_start, t_end), ...] where every packet is lost (T8)
        self.blackouts = []

    def step(self, current_time: float, dt: float, tx_data: Optional[dict] = None) -> Optional[V2VPacket]:
        """Manages message queuing, transmission schedules, and delivery."""
        # Check if new packet is transmitted
        self.time_since_tx += dt
        if tx_data is not None and self.time_since_tx >= self.dt_broadcast - 1e-6:
            self.time_since_tx = 0.0

            # State transition for Markov burst loss
            if self.ge_state == 0:
                if self.rng.random() < self.p_good_to_bad:
                    self.ge_state = 1
            else:
                if self.rng.random() < self.p_bad_to_good:
                    self.ge_state = 0

            loss_prob = self.loss_rate_bad if self.ge_state == 1 else self.loss_rate_good

            if any(t0 <= current_time < t1 for t0, t1 in self.blackouts):
                loss_prob = 1.0

            # Packet transmitted if not dropped
            if self.rng.random() >= loss_prob:
                delay = max(0.005, self.p.nominal_delay + self.rng.normal(0, self.p.delay_jitter))
                pkt = V2VPacket(
                    send_time=current_time,
                    delivery_time=current_time + delay,
                    vehicle_id=tx_data['id'],
                    pos=tx_data['pos'],
                    vel=tx_data['vel'],
                    accel=tx_data['accel']
                )
                self.in_flight_buffer.append(pkt)

        # Check for delivered packets
        delivered = None
        while self.in_flight_buffer and self.in_flight_buffer[0].delivery_time <= current_time:
            delivered = self.in_flight_buffer.popleft()

        return delivered
