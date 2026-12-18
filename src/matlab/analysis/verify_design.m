function verify_design()
%VERIFY_DESIGN Independent MATLAB check of the linear design results.
%   Recomputes, with the Control System Toolbox, the quantities the Python code
%   (src/python/analysis/design_check.py) reports, and writes them to
%   src/matlab/results/design_check_matlab.csv:
%     - C2 loop L = K H G: gain margin, phase margin, crossover, closed-loop poles
%     - continuous LQR gain of the error-state model (base-paper weights)
%     - controllability / observability ranks
%     - peak |Gamma_CACC(jw)| on a (h, theta) grid and the h_min(theta) table
%   Parameters come from data/params.json (exported from Python).

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
P = load_params();
tau = P.VEHICLE.tau_act;
tau_rob = 1.15 * tau;

s = tf('s');
K = 10 * (s + 1.5) / (s + 7.5) * (s + 0.1) / (s + 0.02);   % C2 lead-lag
rows = {};

% --- C2 margins and closed-loop poles for several headways
for h = [0.5 0.7 1.2]
    G = 1 / (s^2 * (tau*s + 1));
    L = K * (1 + h*s) * G;
    [gm, pm, ~, wgc] = margin(L);
    rows(end+1, :) = {'c2_gm_db', h, NaN, 20*log10(gm)}; %#ok<AGROW>
    rows(end+1, :) = {'c2_pm_deg', h, NaN, pm}; %#ok<AGROW>
    rows(end+1, :) = {'c2_wgc', h, NaN, wgc}; %#ok<AGROW>
    p = pole(feedback(L, 1));
    rows(end+1, :) = {'c2_max_real_pole', h, NaN, max(real(p))}; %#ok<AGROW>
end

% --- LQR gain, error-state model x = [e, dv, a]
for h = [0.5 1.2]
    A = [0 1 -h; 0 0 -1; 0 0 -1/tau];
    B = [0; 0; 1/tau];
    Q = diag([P.LQR.q_spacing P.LQR.q_velocity P.LQR.q_accel]);
    R = P.LQR.r_effort;
    Klqr = lqr(A, B, Q, R);
    for k = 1:3
        rows(end+1, :) = {sprintf('lqr_k%d', k), h, NaN, Klqr(k)}; %#ok<AGROW>
    end
    rows(end+1, :) = {'rank_ctrb', h, NaN, rank(ctrb(A, B))}; %#ok<AGROW>
    C = [1 0 0];
    rows(end+1, :) = {'rank_obsv', h, NaN, rank(obsv(A, C))}; %#ok<AGROW>
end

% --- String stability of the Ploeg CACC loop
w = logspace(-3, 2, 3000);
hgrid = round(0.10:0.02:2.0, 2);
thgrid = round(0:0.05:1.0, 2);
for tcase = {'nominal', tau; 'robust', tau_rob}'
    name = tcase{1}; tt = tcase{2};
    G = 1 / (s^2 * (tt*s + 1));
    for th = thgrid
        hmin = NaN;
        for h = hgrid
            H = 1 + h*s;
            D = exp(-th*s);
            Gam = (G*K + D/H * s^2 * G) / (1 + H*G*K);
            pk = max(abs(squeeze(freqresp(Gam, w))));
            if any(abs(h - [0.5 1.0 1.2]) < 1e-9) && any(abs(th - [0 0.1 0.3]) < 1e-9)
                rows(end+1, :) = {['gamma_peak_' name], h, th, pk}; %#ok<AGROW>
            end
            if isnan(hmin) && pk <= 1 + 1e-3
                hmin = h;
            end
        end
        rows(end+1, :) = {['hmin_' name], NaN, th, hmin}; %#ok<AGROW>
    end
end

T = cell2table(rows, 'VariableNames', {'quantity', 'h', 'theta', 'value'});
out = fullfile(here, '..', 'results', 'design_check_matlab.csv');
if ~exist(fileparts(out), 'dir'); mkdir(fileparts(out)); end
writetable(T, out);
fprintf('Wrote %s (%d rows)\n', out, height(T));
end
