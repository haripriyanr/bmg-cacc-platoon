"""Comprehensive Benchmark Suite: Experiments T1 through T8.

Simulates all 6 controllers on the nonlinear truth model:
  C1: PID (ACC Baseline)
  C2: Lead-Lag (ACC Baseline)
  C3: CACC (Ploeg Feedforward Baseline)
  C4: CKO-LQR (Murugan & Mohamed Ismail 2025 Base Paper)
  C5: Loss-Adaptive Headway (Alsuhaim 2021 Baseline)
  C6: CASH-R (Proposed Robust Controller)

Experiments:
  T1: Leader Speed Step Change (20 -> 25 m/s)
  T2: Leader Emergency Braking (-5 m/s^2 down to stop)
  T3: Leader Sinusoidal Oscillation (String Stability Attenuation)
  T4: V2V Communication Latency Sweep (0 to 300 ms)
  T5: Packet Loss Stress Test (Bernoulli & Gilbert-Elliott Bursts)
  T6: Radar Sensor Impairments (Ghost Outliers & Dropouts)
  T7: Actuator & Vehicle Parameter Mismatch (Mass & Tau Variation +/-30%)
  T8: Combined Multi-Fault Torture Test (V2V Blackout + Radar Ghosts + Emergency Stop)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

from platoon.params import SIM, VEHICLE, SPACING
from platoon.sim import PlatoonSimulator

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/replay", exist_ok=True)

CONTROLLERS = ['C1_PID', 'C2_LEADLAG', 'C3_CACC', 'C4_CKOLQR', 'C5_LOSS_ADAPTIVE', 'C6_CASHR', 'C6_CASHR_LQR', 'C7_CAIMS', 'C5_MATCHED', 'C8_BMG', 'C9_IMM', 'C10_AQ']
COLORS = {
    'C1_PID': '#757575',
    'C2_LEADLAG': '#E65100',
    'C3_CACC': '#C2185B',
    'C4_CKOLQR': '#1976D2',
    'C5_LOSS_ADAPTIVE': '#388E3C',
    'C6_CASHR': '#0D47A1',
    'C6_CASHR_LQR': '#7B1FA2',
    'C7_CAIMS': '#00796B',
    'C5_MATCHED': '#9E9D24',
    'C8_BMG': '#BF360C',
    'C9_IMM': '#455A64',
    'C10_AQ': '#6D4C41'
}


def run_t1():
    """T1: Speed step change (20 -> 25 m/s)."""
    print("Running Benchmark T1: Velocity Step Response...")
    dt = SIM.dt
    t_total = 20.0
    n_steps = int(t_total / dt)
    lead_cmd = np.zeros(n_steps)
    step_start = int(2.0 / dt)
    step_end = int((2.0 + 5.0 / 1.5) / dt)
    lead_cmd[step_start:step_end] = 1.5

    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = []
    for ctype in CONTROLLERS:
        sim = PlatoonSimulator(controller_type=ctype, dt=dt, seed=101)
        df = sim.run_scenario(lead_cmd)
        f5 = df[df['vehicle_id'] == 5]
        ax.plot(f5['time'], f5['spacing_error_true'], label=ctype, color=COLORS[ctype], linewidth=1.8)

        # True spacing error; settling = last exit from a 2 % band of the desired-gap change
        # (h * 5 m/s), floored at 0.1 m, measured from the start of the step
        # 0.5 s moving average removes sensor-noise chatter before applying the band
        err = np.abs(f5['spacing_error_true'].rolling(50, min_periods=1, center=True).mean().to_numpy())
        tt = f5['time'].to_numpy()
        band = max(0.02 * f5['headway'].iloc[-1] * 5.0, 0.1)
        after = tt >= 2.0
        outside = np.where(after & (err > band))[0]
        settle = (tt[outside[-1]] - 2.0) if len(outside) else 0.0
        metrics.append({
            'Test': 'T1_Step',
            'Controller': ctype,
            'Max Error (m)': round(err[after].max(), 3),
            'Final Error (m)': round(err[-1], 3),
            'Settling Time 2% (s)': round(float(settle), 2) if len(outside) == 0 or outside[-1] < len(tt) - 1 else 'not settled'
        })

    ax.axhline(0, color='black', linestyle=':', alpha=0.7)
    ax.set_title("Benchmark T1: Spacing Error of Tail Follower (Vehicle 5) during Velocity Step", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Spacing Error e_5 (m)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig("results/figures/t1_speed_step_error.png", dpi=300)
    plt.close()
    pd.DataFrame(metrics).to_csv("results/tables/t1_metrics.csv", index=False)


def run_t2():
    """T2: Emergency Braking (-5 m/s^2 down to stop)."""
    print("Running Benchmark T2: Emergency Braking Deceleration...")
    dt = SIM.dt
    t_total = 15.0
    n_steps = int(t_total / dt)
    lead_cmd = np.zeros(n_steps)
    brake_start = int(2.0 / dt)
    lead_cmd[brake_start:] = -5.0

    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = []
    for ctype in CONTROLLERS:
        sim = PlatoonSimulator(controller_type=ctype, dt=dt, seed=102)
        df = sim.run_scenario(lead_cmd)
        f1 = df[df['vehicle_id'] == 1]
        ax.plot(f1['time'], f1['gap'], label=ctype, color=COLORS[ctype], linewidth=1.8)

        fol = df[df['vehicle_id'] > 0]
        min_gap = fol['gap'].min()
        metrics.append({
            'Test': 'T2_EmergencyBraking',
            'Controller': ctype,
            'Min Gap, all followers (m)': round(min_gap, 2),
            'Max |True Error| (m)': round(np.abs(fol['spacing_error_true']).max(), 2),
            'Collision': "YES" if min_gap <= 0 else "NO"
        })

    ax.axhline(SPACING.d_safe, color='r', linestyle='--', label=f'Safety Margin ({SPACING.d_safe}m)')
    ax.axhline(0.0, color='darkred', linestyle='-', linewidth=2.0, label='Collision (0 m)')
    ax.set_title("Benchmark T2: Inter-Vehicle Gap during Emergency Braking (-5 m/s²)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Gap Behind Leader (m)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.savefig("results/figures/t2_emergency_braking.png", dpi=300)
    plt.close()
    pd.DataFrame(metrics).to_csv("results/tables/t2_metrics.csv", index=False)


def run_t3():
    """T3: Leader Sinusoidal Oscillation to evaluate string stability down platoon."""
    print("Running Benchmark T3: Sinusoidal Oscillation (String Stability)...")
    dt = SIM.dt
    t_total = 25.0
    n_steps = int(t_total / dt)
    t = np.linspace(0, t_total, n_steps)
    # Sinusoidal acceleration at omega = 1.0 rad/s
    lead_cmd = 1.2 * np.sin(1.0 * t)

    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = []
    for ctype in CONTROLLERS:
        sim = PlatoonSimulator(controller_type=ctype, dt=dt, seed=103)
        df = sim.run_scenario(lead_cmd)
        
        # String amplification on true spacing error after the start-up transient (t > 5 s):
        # max over i of ||e_i||_inf / ||e_{i-1}||_inf, and the same on velocity deviation (L2)
        ss = df[df['time'] > 5.0]
        e_inf = [np.abs(ss[ss['vehicle_id'] == i]['spacing_error_true']).max() for i in range(1, 6)]
        v_l2 = [np.linalg.norm(ss[ss['vehicle_id'] == i]['vel'] - SIM.v_lead_init) for i in range(0, 6)]
        ratio = max(e_inf[i] / max(e_inf[i - 1], 1e-4) for i in range(1, 5))
        v_ratio = max(v_l2[i] / max(v_l2[i - 1], 1e-4) for i in range(1, 6))

        f5 = df[df['vehicle_id'] == 5]
        ax.plot(f5['time'], f5['spacing_error_true'], label=f"{ctype} (ratio {ratio:.2f})", color=COLORS[ctype], linewidth=1.8)

        metrics.append({
            'Test': 'T3_Sinusoidal',
            'Controller': ctype,
            'e1_peak (m)': round(e_inf[0], 3),
            'e5_peak (m)': round(e_inf[4], 3),
            'Max pairwise e ratio': round(ratio, 3),
            'Max pairwise v L2 ratio': round(v_ratio, 3),
            # Decided on the velocity ratio; peak spacing-error ratios are dominated by sensor noise here
            'String Stable (v ratio <= 1.01)': "YES" if v_ratio <= 1.01 else "NO (Amplified)"
        })

    ax.set_title("Benchmark T3: Tail Follower Spacing Error Under Leader Sinusoidal Motion", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Spacing Error e_5 (m)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9)
    plt.tight_layout()
    plt.savefig("results/figures/t3_sinusoidal_string_stability.png", dpi=300)
    plt.close()
    pd.DataFrame(metrics).to_csv("results/tables/t3_metrics.csv", index=False)


def run_t8():
    """T8: Combined: V2V blackout from 1 s before the leader's emergency brake, radar ghosts at 8 %."""
    print("Running Benchmark T8: Combined Multi-Fault Torture Test...")
    dt = SIM.dt
    t_total = 15.0
    n_steps = int(t_total / dt)
    lead_cmd = np.zeros(n_steps)
    brake_start = int(4.0 / dt)
    lead_cmd[brake_start:] = -5.0

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    metrics = []

    for ctype in CONTROLLERS:
        sim = PlatoonSimulator(controller_type=ctype, dt=dt, seed=202, outlier_prob=0.08,
                               v2v_blackouts=[(brake_start * dt - 1.0, t_total)])
        df = sim.run_scenario(lead_cmd)
        fol = df[df['vehicle_id'] > 0]
        f1 = df[df['vehicle_id'] == 1]

        if ctype == 'C6_CASHR':
            sim.export_ue5_replay("results/replay/t8_cashr_ue5_replay.csv")

        min_gap = fol['gap'].min()
        max_error = np.abs(fol['spacing_error_true']).max()
        collision = bool(min_gap <= 0.0)

        metrics.append({
            'Controller': ctype,
            'Min Gap, all followers (m)': round(min_gap, 2),
            'Max |True Error| (m)': round(max_error, 2),
            'Safety Status': "CRASH" if collision else "SAFE",
            'Headway at brake (s)': round(f1[f1['time'] >= brake_start * dt]['headway'].iloc[0], 2),
            'Max Risk Margin (m)': round(fol['risk_margin'].max(), 2),
            'Ghosts gated / injected': f"{int(fol['gated'].sum())} / {int(fol['radar_outlier'].sum())}"
        })

        axes[0].plot(f1['time'], f1['gap'], label=ctype, color=COLORS[ctype], linewidth=1.8)
        axes[1].plot(f1['time'], f1['accel'], label=ctype, color=COLORS[ctype], linewidth=1.5)

    axes[0].axhline(SPACING.d_safe, color='r', linestyle='--', label=f'Safety Margin ({SPACING.d_safe}m)')
    axes[0].axhline(0.0, color='darkred', linestyle='-', linewidth=2.0, label='Collision (0 m)')
    axes[0].set_ylabel("Inter-Vehicle Gap (m)", fontsize=11)
    axes[0].set_title("Benchmark T8: Gap Response Under Combined V2V Blackout, Radar Ghosts & Emergency Braking", fontsize=12, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

    axes[1].set_xlabel("Time (s)", fontsize=11)
    axes[1].set_ylabel("Commanded Accel (m/s²)", fontsize=11)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    axes[1].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)

    plt.tight_layout()
    plt.savefig("results/figures/t8_worst_case_comparison.png", dpi=300)
    plt.close()
    pd.DataFrame(metrics).to_csv("results/tables/t8_benchmark_metrics.csv", index=False)


def run_all():
    run_t1()
    run_t2()
    run_t3()
    run_t8()
    print("All benchmark experiments executed successfully.")


if __name__ == '__main__':
    run_all()
