"""Six-vehicle platoon of the base-paper replica: leader plus five followers, PID or LQR/CKO control.

Vehicle (PAPER Eq. 16, corrected input gain): a' = (u - a)/tau, v' = a, p' = v.
Spacing error (ASSUMED policy, paper Fig. 1b): e_i = (p_{i-1} - p_i) - (r + h v_i).
Controllers:
  PID      u = PID(e_i), acting on the gap error only (paper Fig. 3).
  LQR      u = -K x, x = [e, dv, a] with dv = v_hat_{i-1} - v_i. v_hat is the last received predecessor speed.
  CKO      as LQR, but v_hat is the scalar Kalman estimate of the predecessor speed (paper Eqs. 23-29).
Packets: each follower receives its predecessor's speed every SAMPLE_PERIOD with probability E (paper Eq. 30).
Disturbance: a smooth offset on the leader's position (paper: "disturbance created on the leader vehicle").
"""

import numpy as np
import scipy.linalg as sla

from paper_replication import params as P


def lqr_gain(h: float) -> np.ndarray:
    """Continuous LQR gain for the error state [e, dv, a] with weights Q = 100 I, R = 0.5 (PAPER Table 3)."""
    A = np.array([[0.0, 1.0, -h],
                  [0.0, 0.0, -1.0],
                  [0.0, 0.0, -1.0 / P.TAU]])
    B = np.array([[0.0], [0.0], [1.0 / P.TAU]])
    Q = P.LQR_Q * np.eye(3)
    R = np.array([[P.LQR_R]])
    X = sla.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ X)
    closed = A - B @ K
    if np.max(np.linalg.eigvals(closed).real) >= 0:
        raise RuntimeError('LQR closed loop is not stable for h = %.3f' % h)
    return K.ravel()


def disturbance_profile(t: np.ndarray):
    """Leader position offset g(t), its speed g' and acceleration g'' for all disturbances (smooth steps)."""
    g = np.zeros_like(t)
    g1 = np.zeros_like(t)
    g2 = np.zeros_like(t)
    Tr = P.RAMP
    for amp, t_on, t_off in P.DISTURBANCES:
        for sign, t0 in ((1.0, t_on), (-1.0, t_off)):
            x = t - t0
            up = np.zeros_like(t)
            up1 = np.zeros_like(t)
            up2 = np.zeros_like(t)
            ramp = (x >= 0) & (x < Tr)
            done = x >= Tr
            w = np.pi / Tr
            up[ramp] = 0.5 * (1 - np.cos(w * x[ramp]))
            up1[ramp] = 0.5 * w * np.sin(w * x[ramp])
            up2[ramp] = 0.5 * w * w * np.cos(w * x[ramp])
            up[done] = 1.0
            g += sign * amp * up
            g1 += sign * amp * up1
            g2 += sign * amp * up2
    return g, g1, g2


def simulate(controller: str, E: float = 1.0, seed: int = 0, T: float = P.T_END, dt: float = P.DT,
             h: float = P.TIME_HEADWAY, r: float = P.STANDSTILL_GAP, record_every: float = 0.1,
             dist_point: str = 'measured_error', kalman_R: float = P.KALMAN_R):
    """Runs one platoon. Returns a dict of arrays sampled every record_every seconds.

    controller: 'PID', 'LQR' (last received speed) or 'CKO' (Kalman estimate of the predecessor speed).
    E: fraction of wireless samples received (1.0 = no loss).
    dist_point: where the disturbance d(t) enters (ASSUMED reading of paper Fig. 3, option A).
      'measured_error': d(t) is added to the spacing error every follower measures and controls on, so the
                        plotted separation error is the measured one (paper Figs. 6-9 show it this way).
      'leader_offset':  d(t) shifts the leader's position (kept for comparison).
    """
    if dist_point not in ('measured_error', 'leader_offset'):
        raise ValueError(dist_point)
    if controller not in ('PID', 'LQR', 'CKO'):
        raise ValueError(controller)
    rng = np.random.default_rng(seed)
    n = P.N_VEHICLES
    K = lqr_gain(h)
    steps = int(round(T / dt))
    rec_stride = int(round(record_every / dt))
    sample_stride = int(round(P.SAMPLE_PERIOD / dt))

    # Initial state: steady platoon at V0, followers at the spacing policy
    p = np.array([-i * (r + h * P.V0) for i in range(n)], dtype=float)
    v = np.full(n, P.V0)
    a = np.zeros(n)

    # PID states for followers (index 1..n-1 map to 0..n-2)
    m = n - 1
    I_state = np.zeros(m)
    f_state = np.zeros(m)
    pid = P.PID

    # Observer states for followers
    v_hat = np.full(m, P.V0)      # last received / estimated predecessor speed
    Pk = np.full(m, P.KALMAN_P0)  # Kalman variance

    t_rec, e_rec, v_rec, a_rec, u_rec = [], [], [], [], []
    for k in range(steps + 1):
        t = k * dt
        g, g1, g2 = disturbance_profile(np.array([t]))
        if dist_point == 'leader_offset':
            p[0] = P.V0 * t + g[0]
            v[0] = P.V0 + g1[0]
            a[0] = g2[0]
        else:
            p[0] = P.V0 * t
            v[0] = P.V0
            a[0] = 0.0

        # Wireless samples: each follower gets its predecessor speed with probability E
        if controller != 'PID' and k % sample_stride == 0:
            for j in range(m):
                received = rng.random() < E
                Pk[j] += P.KALMAN_Q if controller == 'CKO' else 0.0
                if received:
                    z = v[j]                       # predecessor j has index j (follower j+1 sees car j)
                    if controller == 'CKO':
                        Kg = Pk[j] / (Pk[j] + kalman_R)
                        v_hat[j] += Kg * (z - v_hat[j])
                        Pk[j] *= (1.0 - Kg)
                    else:
                        v_hat[j] = z

        # Spacing errors and controls for followers
        gap = p[:-1] - p[1:]
        e = gap - (r + h * v[1:])
        if dist_point == 'measured_error':
            e = e + g[0]          # disturbance seen on the measured spacing error (option A)
        if controller == 'PID':
            f_state += (1.0 - np.exp(-pid['N'] * dt)) * (e - f_state)   # exact discrete form of the filter
            D = pid['Kd'] * pid['N'] * (e - f_state)
            u = pid['Kp'] * e + pid['Ki'] * I_state + D
            I_state += dt * e
        else:
            dv = v_hat - v[1:]
            x = np.vstack([e, dv, a[1:]])
            u = -(K @ x)

        # Vehicle dynamics (Euler step, dt small relative to tau)
        da = (u - a[1:]) / P.TAU
        p_dot = v
        v_dot = a
        # followers
        p[1:] += dt * p_dot[1:]
        v[1:] += dt * v_dot[1:]
        a[1:] += dt * da
        # leader already set analytically above; keep p[0] consistent with its profile

        if k % rec_stride == 0:
            t_rec.append(t)
            e_rec.append(e.copy())
            v_rec.append(v.copy())
            a_rec.append(a.copy())
            u_rec.append(u.copy() if controller == 'PID' else u.copy())
    return dict(t=np.array(t_rec), e=np.array(e_rec), v=np.array(v_rec), a=np.array(a_rec),
                u=np.array(u_rec), K=K)
