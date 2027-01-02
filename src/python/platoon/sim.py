"""Full Platoon Simulation Engine.

Simulates a multi-vehicle platoon (1 Leader + N Followers) over time.
Supports:
- Heterogeneous vehicle parameters in truth model (mass variation, tau variation)
- Platoon communication network (predecessor-following topology)
- Radar sensing with noise, ghost reflections, and dropouts
- Controller execution and metric logging
- Export to UE5 Replay CSV format
"""

import dataclasses
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from platoon.params import VEHICLE, SPACING, SIM, SENSORS, COMMS, VehicleParams
from platoon.models import VehicleTruthModel
from platoon.sensors import RadarSensor, Speedometer, V2VChannel, V2VPacket
from platoon.controllers.classical import PIDController, LeadLagController, CACCController
from platoon.controllers.modern import (CKOLQRController, LossAdaptiveLQRController,
                                        CASHRController, CASHHController, CASHRLQRController,
                                        CAIMSController)
from platoon.controllers.candidates import (Candidate1_AIGController, Candidate2_RCFHController,
                                           CandidateIntegrated_SAFEController, CandidateFlagship_FCISSController)
from platoon.controllers.bmg import BMGController
from platoon.controllers.manoeuvre_filters import IMMController, AdaptiveNoiseController

# Ablations of C6: each switches off or replaces one CASH-R component
CASHR_ABLATIONS = {
    'C6_NO_GATING': dict(use_gating=False),
    'C6_NO_DELTA': dict(use_delta=False),
    'C6_NO_HSCHED': dict(h_schedule='fixed'),
    'C6_LOSS_HSCHED': dict(h_schedule='loss_count'),
    'C6_FF_FADE': dict(ff_mode='fade'),
    'C6_FF_EST': dict(ff_mode='estimate'),
}


def create_controller(controller_type: str, dt: float = SIM.dt):
    ctype = controller_type.upper()
    if ctype in CASHR_ABLATIONS:
        return CASHRController(dt=dt, **CASHR_ABLATIONS[ctype])
    if ctype == 'C6_CASHH':
        return CASHHController(dt=dt)
    if ctype == 'C6_CASHR_LQR':
        return CASHRLQRController(dt=dt)
    if ctype == 'C1_PID':
        return PIDController(dt=dt)
    elif ctype == 'C2_LEADLAG':
        return LeadLagController(dt=dt)
    elif ctype == 'C3_CACC':
        return CACCController(dt=dt)
    elif ctype == 'C4_CKOLQR':
        return CKOLQRController(dt=dt)
    elif ctype == 'C5_LOSS_ADAPTIVE':
        return LossAdaptiveLQRController(dt=dt)
    elif ctype == 'C6_CASHR':
        return CASHRController(dt=dt)
    elif ctype in ('C7_CAIMS', 'CAIMS', 'C_AIMS'):
        return CAIMSController(dt=dt)
    elif ctype == 'C8_BMG':
        return BMGController(dt=dt)
    elif ctype == 'C9_IMM':
        return IMMController(dt=dt)
    elif ctype == 'C10_AQ':
        return AdaptiveNoiseController(dt=dt)
    elif ctype == 'C5_MATCHED':
        # C5 with h_C raised so that its cruise time gap matches CASH-R / BMG (0.69 s)
        return LossAdaptiveLQRController(dt=dt, h_c=SPACING.h_c_matched)
    elif ctype == 'C7_AIG':
        return Candidate1_AIGController(dt=dt)
    elif ctype == 'C7_RCFH':
        return Candidate2_RCFHController(dt=dt)
    elif ctype == 'C7_SAFE':
        return CandidateIntegrated_SAFEController(dt=dt)
    elif ctype in ('C8_FCISS', 'C8_FLAGSHIP_FCISS'):
        return CandidateFlagship_FCISSController(dt=dt)
    else:
        raise ValueError(f"Unknown controller type: {controller_type}")


class PlatoonSimulator:
    def __init__(self, controller_type: str = 'C6_CASHR',
                 n_followers: int = 5,
                 dt: float = SIM.dt,
                 seed: int = 42,
                 heterogeneous: bool = True,
                 param_spread: float = 0.15,
                 outlier_prob: Optional[float] = None,
                 radar_dropout_prob: Optional[float] = None,
                 v2v_blackouts: Optional[list] = None,
                 v2v_delay: Optional[float] = None,
                 v2v_equipped: Optional[List[bool]] = None):
        self.dt = dt
        self.n_followers = n_followers
        self.n_total = n_followers + 1
        self.controller_type = controller_type
        self.rng = np.random.default_rng(seed)

        # Leader trajectory profile generator
        self.t_current = 0.0

        # Create vehicles
        self.vehicles: List[VehicleTruthModel] = []
        # Leader: vehicle 0
        self.vehicles.append(VehicleTruthModel(0, VEHICLE, init_pos=0.0, init_vel=SIM.v_lead_init))

        # Controllers first: each platoon starts at the equilibrium spacing of its own policy
        self.controllers = [create_controller(controller_type, dt=dt) for _ in range(n_followers)]
        placeholder_gap = SPACING.standstill_gap + SPACING.h_connected * SIM.v_lead_init
        for ctrl in self.controllers:
            if hasattr(ctrl, 'observer'):
                ctrl.reset(init_gap=placeholder_gap, init_vel=SIM.v_lead_init)
            else:
                ctrl.reset()
        h0 = getattr(self.controllers[0], 'h', None) or self.controllers[0].current_h
        nominal_gap = SPACING.standstill_gap + h0 * SIM.v_lead_init
        for ctrl in self.controllers:
            if hasattr(ctrl, 'observer'):
                ctrl.reset(init_gap=nominal_gap, init_vel=SIM.v_lead_init)

        # Followers: 1 to n_followers
        init_gap = nominal_gap + VEHICLE.length
        pos_cursor = 0.0

        for i in range(1, self.n_total):
            pos_cursor -= init_gap
            if heterogeneous:
                # Random mass, lag and drag variation (+/- param_spread) for truth simulation
                lo, hi = 1.0 - param_spread, 1.0 + param_spread
                mass_var = VEHICLE.mass * self.rng.uniform(lo, hi)
                tau_var = VEHICLE.tau_act * self.rng.uniform(lo, hi)
                cd_var = VEHICLE.Cd * self.rng.uniform(lo, hi)
                v_params = VehicleParams(mass=mass_var, tau_act=tau_var, Cd=cd_var)
            else:
                v_params = VEHICLE

            self.vehicles.append(VehicleTruthModel(i, v_params, init_pos=pos_cursor, init_vel=SIM.v_lead_init))

        # Sensors, Comms, and Controllers per follower
        sensor_overrides = {}
        if outlier_prob is not None:
            sensor_overrides['outlier_prob'] = outlier_prob
        if radar_dropout_prob is not None:
            sensor_overrides['dropout_prob'] = radar_dropout_prob
        sensor_params = dataclasses.replace(SENSORS, **sensor_overrides)
        comms_params = COMMS if v2v_delay is None else dataclasses.replace(COMMS, nominal_delay=v2v_delay)

        self.radars: List[RadarSensor] = [RadarSensor(sensor_params, rng=self.rng) for _ in range(n_followers)]
        self.speedos: List[Speedometer] = [Speedometer(sensor_params, rng=self.rng) for _ in range(self.n_total)]
        self.comms_channels: List[V2VChannel] = [V2VChannel(comms_params, rng=self.rng) for _ in range(n_followers)]
        # Mixed traffic: follower f receives V2V only if it is equipped AND its predecessor is equipped
        # (the leader always broadcasts). Inactive links still run the channel, so the random draws match the
        # all-equipped run exactly (paired seeds); their packets are dropped in step().
        if v2v_equipped is None:
            v2v_equipped = [True] * n_followers
        if len(v2v_equipped) != n_followers:
            raise ValueError('v2v_equipped needs one flag per follower')
        self.v2v_equipped = list(v2v_equipped)
        self.link_active = [self.v2v_equipped[f] and (f == 0 or self.v2v_equipped[f - 1])
                            for f in range(n_followers)]
        for ch in self.comms_channels:
            ch.blackouts = list(v2v_blackouts or [])

        # Telemetry history for analysis and replay
        self.history: List[Dict[str, Any]] = []

    def step(self, lead_accel_cmd: float):
        """Advances entire platoon simulation by one time step dt."""
        # Step Leader
        p_lead, v_lead, a_lead = self.vehicles[0].step(lead_accel_cmd, dt=self.dt)
        v_lead_meas = self.speedos[0].measure(v_lead)

        # Log leader state
        self.history.append({
            'time': self.t_current,
            'vehicle_id': 0,
            'pos': p_lead,
            'vel': v_lead,
            'accel': a_lead,
            'gap': 0.0,
            'spacing_error': 0.0,
            'headway': 0.0,
            'risk_margin': 0.0,
            'u_cmd': lead_accel_cmd,
            'v2v_loss': False
        })

        # Step Followers sequentially
        for f_idx in range(self.n_followers):
            ego_veh = self.vehicles[f_idx + 1]
            pred_veh = self.vehicles[f_idx]
            ctrl = self.controllers[f_idx]

            # True physical states
            true_gap = pred_veh.pos - ego_veh.pos - VEHICLE.length
            true_dv = pred_veh.vel - ego_veh.vel
            ego_v_meas = self.speedos[f_idx + 1].measure(ego_veh.vel)
            ego_a_meas = self.speedos[f_idx + 1].measure_accel(ego_veh.accel)

            # Radar measurement update
            has_radar, d_meas, dv_meas = self.radars[f_idx].update(true_gap, true_dv, self.dt)

            # V2V message transmission from predecessor
            tx_data = {
                'id': pred_veh.id,
                'pos': pred_veh.pos,
                'vel': pred_veh.vel,
                'accel': pred_veh.accel
            }
            v2v_pkt = self.comms_channels[f_idx].step(self.t_current, self.dt, tx_data)
            if not self.link_active[f_idx]:
                v2v_pkt = None   # mixed traffic: no usable link to this predecessor

            # Controller step based on controller family
            if self.controller_type in ['C1_PID', 'C2_LEADLAG']:
                # ACC controllers (no V2V)
                meas_input = d_meas if d_meas is not None else true_gap
                out = ctrl.step(meas_gap=meas_input, ego_vel=ego_v_meas)
            elif self.controller_type == 'C3_CACC':
                meas_input = d_meas if d_meas is not None else true_gap
                v2v_a = v2v_pkt.accel if v2v_pkt is not None else 0.0
                out = ctrl.step(meas_gap=meas_input, ego_vel=ego_v_meas,
                                v2v_accel=v2v_a, v2v_valid=(v2v_pkt is not None))
            else:
                # Modern state-space controllers (C4, C5, C6 and ablations).
                # The observer fuses only fresh radar samples; held values are not re-used.
                out = ctrl.step(meas_gap=d_meas if has_radar else None,
                                meas_dv=dv_meas if has_radar else None,
                                ego_vel=ego_v_meas, v2v_pkt=v2v_pkt, ego_accel=ego_a_meas)

            # Execute commanded acceleration on vehicle physics
            ego_p, ego_v, ego_a = ego_veh.step(out.u_cmd, dt=self.dt)

            info = out.info
            self.history.append({
                'gated': bool(info.get('gated_outlier', False)) and has_radar,
                'emergency': bool(info.get('emergency', False)),
                'radar_outlier': bool(self.radars[f_idx].last_was_outlier) and has_radar,
                'radar_fresh': bool(has_radar),
                'time': self.t_current,
                'vehicle_id': ego_veh.id,
                'pos': ego_p,
                'vel': ego_v,
                'accel': ego_a,
                'gap': true_gap,
                'spacing_error': out.e_spacing,
                'spacing_error_true': true_gap - (SPACING.standstill_gap + out.headway * ego_veh.vel
                                                  + out.risk_margin),
                'headway': out.headway,
                'risk_margin': out.risk_margin,
                'u_cmd': out.u_cmd,
                'v2v_loss': (v2v_pkt is None)
            })

        self.t_current += self.dt

    def run_scenario(self, lead_accel_profile: np.ndarray) -> pd.DataFrame:
        """Runs the entire scenario defined by lead_accel_profile."""
        for u_lead in lead_accel_profile:
            self.step(float(u_lead))

        df = pd.DataFrame(self.history)
        return df

    def export_ue5_replay(self, filepath: str):
        """Exports the simulation trajectory formatted for Unreal Engine 5 Blueprint ingestion."""
        df = pd.DataFrame(self.history)
        # Columns: t, vehicle_id, x, v, a, h, delta, gap
        export_df = df[['time', 'vehicle_id', 'pos', 'vel', 'accel', 'headway', 'risk_margin', 'gap']].copy()
        export_df.rename(columns={
            'time': 't',
            'pos': 'x',
            'vel': 'v',
            'accel': 'a',
            'headway': 'h',
            'risk_margin': 'delta'
        }, inplace=True)
        export_df.to_csv(filepath, index=False)
        print(f"Replay data exported successfully for UE5 to: {filepath}")


def v2v_equipped_mask(share: float, n_followers: int, seed: int) -> List[bool]:
    """Which followers carry V2V for a given share of equipped cars.

    Exactly round(share * n_followers) followers are equipped, at random positions chosen from the seed, so
    paired seeds compare the same controller on the same traffic mix. The leader always broadcasts.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError('share must be in [0, 1]')
    n_on = int(round(share * n_followers))
    rng = np.random.default_rng(seed + 9001)
    on = set(rng.choice(n_followers, size=n_on, replace=False).tolist()) if n_on else set()
    return [i in on for i in range(n_followers)]
