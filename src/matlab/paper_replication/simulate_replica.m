function R = simulate_replica(controller, P, varargin)
%SIMULATE_REPLICA Six-vehicle platoon of the base-paper replica (PAPER/ASSUMED values in paper_params.m).
%   R = simulate_replica('PID' | 'LQR', P) runs the deterministic case: every packet received (E = 1),
%   disturbance on the measured spacing error (dist_point 'measured_error'). Mirrors model.py in Python.
%   Options (name/value): 'T' (default P.T_END), 'dt' (default P.DT), 'h' (default P.TIME_HEADWAY),
%   'r' (default P.STANDSTILL_GAP), 'record_every' (default 0.1).
%   Returns struct with fields t, e (rows = records, cols = followers 1..5), v, a, u (all vehicles / followers).
%   Stochastic packet loss (E < 1) and the CKO observer are not in this stage yet.

opts = struct('T', P.T_END, 'dt', P.DT, 'h', P.TIME_HEADWAY, 'r', P.STANDSTILL_GAP, 'record_every', 0.1);
for k = 1:2:numel(varargin)
    opts.(varargin{k}) = varargin{k + 1};
end
if ~any(strcmp(controller, {'PID', 'LQR'}))
    error('simulate_replica:controller', 'only PID and LQR are in this stage, got %s', controller);
end

n = P.N_VEHICLES;
m = n - 1;
h = opts.h;
r = opts.r;
dt = opts.dt;
tau = P.TAU;
K = lqr_error_gain(h, P);
steps = round(opts.T / dt);
rec_stride = round(opts.record_every / dt);
sample_stride = round(P.SAMPLE_PERIOD / dt);

% Initial state: steady platoon at V0, followers at the spacing policy
p = zeros(n, 1);
for i = 0:n-1
    p(i+1) = -i * (r + h * P.V0);
end
v = P.V0 * ones(n, 1);
a = zeros(n, 1);

% PID states (followers) and observer state (last received predecessor speed)
I_state = zeros(m, 1);
f_state = zeros(m, 1);
v_hat = P.V0 * ones(m, 1);
pid = P.PID;
Nrec = floor(steps / rec_stride) + 1;
rec_t = zeros(Nrec, 1);
rec_e = zeros(Nrec, m);
rec_v = zeros(Nrec, n);
rec_a = zeros(Nrec, n);
rec_u = zeros(Nrec, m);
rec_i = 0;

for k = 0:steps
    t = k * dt;
    [g, g1, g2] = disturbance_profile(t, P);
    % measured_error: the leader keeps its own motion; the disturbance acts on the measured spacing error
    p(1) = P.V0 * t;
    v(1) = P.V0;
    a(1) = 0.0;

    % Wireless samples: with E = 1 every follower receives its predecessor's speed (ZOH in the LQR case)
    if ~strcmp(controller, 'PID') && mod(k, sample_stride) == 0
        v_hat = v(1:m);
    end

    % Spacing errors (followers 1..5 are indices 2..6)
    gap = p(1:n-1) - p(2:n);
    e = gap - (r + h * v(2:n));
    e = e + g;                      % disturbance on the measured spacing error

    if strcmp(controller, 'PID')
        f_state = f_state + (1 - exp(-pid.N * dt)) * (e - f_state);
        D = pid.Kd * pid.N * (e - f_state);
        u = pid.Kp * e + pid.Ki * I_state + D;
        I_state = I_state + dt * e;
    else
        dv = v_hat - v(2:n);
        x = [e, dv, a(2:n)]';       % 3 x m
        u = -(K * x)';              % m x 1
    end

    % Vehicle dynamics: explicit Euler, same update order as model.py
    da = (u - a(2:n)) / tau;
    p_old = p;
    v_old = v;
    a_old = a;
    p(2:n) = p_old(2:n) + dt * v_old(2:n);
    v(2:n) = v_old(2:n) + dt * a_old(2:n);
    a(2:n) = a_old(2:n) + dt * da;

    if mod(k, rec_stride) == 0
        rec_i = rec_i + 1;
        rec_t(rec_i) = t;
        rec_e(rec_i, :) = e';
        rec_v(rec_i, :) = v';
        rec_a(rec_i, :) = a';
        rec_u(rec_i, :) = u';
    end
end

R.t = rec_t(1:rec_i);
R.e = rec_e(1:rec_i, :);
R.v = rec_v(1:rec_i, :);
R.a = rec_a(1:rec_i, :);
R.u = rec_u(1:rec_i, :);
R.K = K;
end
