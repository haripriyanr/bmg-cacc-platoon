function P = paper_params()
%PAPER_PARAMS Base-paper replica parameters. Mirrors src/python/paper_replication/params.py.
%   PAPER = value given in the base paper. ASSUMED = our draft value (not in the paper).

P.TAU = 0.3;                 % s, PAPER (A(1,1) = -3.33 = -1/0.3)
P.N_VEHICLES = 6;            % PAPER
P.V0 = 20.8;                 % m/s, PAPER (one of 13.9 / 20.8 / 27.8)
P.STANDSTILL_GAP = 3.0;      % m, ASSUMED
P.TIME_HEADWAY = 0.5;        % s, ASSUMED
P.PID = struct('Kp', 0.1342, 'Ki', 0.0015782, 'Kd', 1.9203, 'N', 195.428);   % PAPER Table 2
P.LQR_Q = 100.0;             % PAPER Table 3
P.LQR_R = 0.5;               % PAPER Table 3
P.KALMAN_P0 = 0.0;           % PAPER
P.KALMAN_Q = 1.0;            % PAPER
P.KALMAN_R = 10.0;           % PAPER
P.SAMPLE_PERIOD = 0.1;       % s, ASSUMED
% Disturbances: [amplitude m, onset s, end s]. PAPER amplitudes; timing ASSUMED from Figs. 6-7.
P.DISTURBANCES = [2.5, 50.0, 350.0; 5.0, 750.0, 1080.0];
P.RAMP = 5.0;                % s, ASSUMED smooth edge
P.DT = 0.01;                 % s, ASSUMED
P.T_END = 1700.0;            % s, ASSUMED
P.SETTLE_BAND = 0.02;        % ASSUMED
end
