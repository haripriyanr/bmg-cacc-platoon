"""Parameters of the base-paper replica. Every value is tagged PAPER (given in the paper) or ASSUMED (not given).

The paper's own equations have errors; the choices we made are listed in PAPER_ERRATA.
"""

# Vehicle (PAPER, Table 1 and Eq. 16)
MASS = 1049.0                 # kg, Honda City (PAPER)
WHEEL_RADIUS = 0.33           # m (PAPER); kept for reference, the model is longitudinal only
TAU = 0.3                     # s, actuator/lower-level lag; PAPER Eq. 16 gives A(1,1) = -3.33 = -1/0.3
N_VEHICLES = 6                # PAPER: a platoon of six vehicles (leader plus five followers)
V0 = 20.8                     # m/s, PAPER: all vehicles at the same speed (one of 13.9 / 20.8 / 27.8)

# Spacing policy (ASSUMED: the paper says constant inter-gap but gives no value)
STANDSTILL_GAP = 3.0          # m, ASSUMED (not stated in the paper; our value)
TIME_HEADWAY = 0.5            # s, ASSUMED (not stated in the paper; our h_C); spacing policy is r + h v (paper Fig. 1b)

# PID (PAPER, Table 2): C(s) = Kp + Ki/s + Kd s/(1 + s/N), acting on spacing error (m), output in m/s^2
PID = dict(Kp=0.1342, Ki=0.0015782, Kd=1.9203, N=195.428)

# LQR (PAPER, Table 3): Q = 100*I, R = 0.5. The error state [e, dv, a] is our choice (ASSUMED), see model.py
LQR_Q = 100.0
LQR_R = 0.5

# Kalman observer for the predecessor speed (PAPER, Eqs. 23-29 and text: P0 = 0, Q = 1, R = 10)
KALMAN_P0 = 0.0
KALMAN_Q = 1.0
KALMAN_R = 10.0

# Communication (PAPER, Table 5 and Eq. 30): E = received samples / sent samples
# ASSUMED: wireless samples every 0.1 s (10 Hz, our draft rate); each sample is received with probability E
SAMPLE_PERIOD = 0.1

# Disturbances (PAPER: two steps on the leader, 2.5 m and 5 m; timing read from Figs. 6-7, ASSUMED)
# (amplitude m, onset s, end s). Smooth edges of RAMP seconds (ASSUMED, avoids an impulse in speed).
DISTURBANCES = [(2.5, 50.0, 350.0), (5.0, 750.0, 1080.0)]
RAMP = 5.0

# Simulation (ASSUMED step size; the paper gives no solver settings)
DT = 0.01
T_END = 1700.0

# Metric definitions (ASSUMED: the paper does not state its settling band)
SETTLE_BAND = 0.02            # settled when |e| stays below 2 % of the disturbance amplitude

# Paper's own numbers, used only for comparison in the report
PAPER_TABLE4 = dict(PID=dict(rise=0.753, settle=11.1, overshoot_pct=10.6),
                    LQR=dict(rise=2.9021, settle=4.8357, overshoot_pct=0.0511))
PAPER_TABLE5 = {  # error fraction: (LQR D-I, LQR D-II, CKO D-I, CKO D-II) settling time of the 6th car (s)
    0.5: (851, 1552, 728, 1469), 0.4: (843, 1550, 689, 1455), 0.3: (826, 1527, 675, 1453),
    0.2: (818, 1524, 656, 1421), 0.1: (797, 1506, 635, 1415)}

PAPER_ERRATA = [
    "Eq. 16 uses input gain B = 1, but A(1,1) = -3.33 = -1/tau, so the consistent input gain is 1/tau. "
    "We use 1/tau (the corrected form) and state it.",
    "Eq. 14-15: the rolling-resistance and gravity terms are typeset inconsistently (cos/sin, missing terms).",
    "Table 4 settling times (0.75 to 11 s) and Table 5 settling times (about 800 to 1500 s) use different "
    "measurements; the paper does not say which car or window Table 4 uses.",
    "The paper describes the observer as estimating the average speed of all preceding vehicles; the "
    "measurement model and the error-state LQR it feeds are not written out.",
]
