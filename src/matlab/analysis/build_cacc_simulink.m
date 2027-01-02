function build_cacc_simulink()
%BUILD_CACC_SIMULINK Builds and runs a Simulink model of one follower behind a braking car.
%   The model is the C2/C3 spacing loop of the report: lead-lag K(s) on the spacing error,
%   optional feedforward F(s) = 1/(1 + h s) on the V2V-delayed predecessor acceleration,
%   acceleration saturation [a_min, a_max] and the first-order powertrain lag 1/(tau s + 1).
%   Two cases are run (C2: h = h_A, no feedforward; C3: h = h_C, theta = 0.1 s) and the
%   follower trajectories are written to src/matlab/results/simulink_<case>.csv for comparison
%   with src/python/analysis/simulink_check.py. The model is saved as results/cacc_follower.slx.

here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..', 'common'));
P = load_params();
res = fullfile(here, '..', 'results');
if ~exist(res, 'dir'); mkdir(res); end

mdl = 'cacc_follower';
if bdIsLoaded(mdl); close_system(mdl, 0); end
new_system(mdl);
open_system(mdl);   % needed for arrangeSystem; harmless in -batch mode

add_block('simulink/Sources/From Workspace', [mdl '/a_pred'], 'VariableName', 'a_pred_ts');
add_block('simulink/Continuous/Integrator', [mdl '/v_pred'], 'InitialCondition', 'v0');
add_block('simulink/Continuous/Integrator', [mdl '/p_pred'], 'InitialCondition', 'p0_pred');
add_block('simulink/Continuous/Transport Delay', [mdl '/V2V delay'], 'DelayTime', 'theta_v2v');
add_block('simulink/Continuous/Transfer Fcn', [mdl '/F'], 'Numerator', '[1]', 'Denominator', '[h 1]');
add_block('simulink/Math Operations/Gain', [mdl '/g_ff'], 'Gain', 'g_ff');
add_block('simulink/Math Operations/Sum', [mdl '/gap'], 'Inputs', '+-');
add_block('simulink/Math Operations/Gain', [mdl '/h'], 'Gain', 'h');
add_block('simulink/Sources/Constant', [mdl '/r+L'], 'Value', 'r_plus_L');
add_block('simulink/Math Operations/Sum', [mdl '/err'], 'Inputs', '+--');
add_block('simulink/Continuous/Transfer Fcn', [mdl '/K lead'], 'Numerator', '10*[1 1.5]', 'Denominator', '[1 7.5]');
add_block('simulink/Continuous/Transfer Fcn', [mdl '/K lag'], 'Numerator', '[1 0.1]', 'Denominator', '[1 0.02]');
add_block('simulink/Math Operations/Sum', [mdl '/u'], 'Inputs', '++');
add_block('simulink/Discontinuities/Saturation', [mdl '/sat'], 'UpperLimit', 'a_max', 'LowerLimit', 'a_min');
add_block('simulink/Continuous/Transfer Fcn', [mdl '/powertrain'], 'Numerator', '[1]', 'Denominator', '[tau 1]');
add_block('simulink/Continuous/Integrator', [mdl '/v_ego'], 'InitialCondition', 'v0');
add_block('simulink/Continuous/Integrator', [mdl '/p_ego'], 'InitialCondition', '0');
add_block('simulink/Sinks/To Workspace', [mdl '/log_gap'], 'VariableName', 'gap_log', 'SaveFormat', 'Timeseries');
add_block('simulink/Sinks/To Workspace', [mdl '/log_err'], 'VariableName', 'err_log', 'SaveFormat', 'Timeseries');
add_block('simulink/Sinks/To Workspace', [mdl '/log_v'], 'VariableName', 'v_log', 'SaveFormat', 'Timeseries');

L = @(a, b) add_line(mdl, a, b, 'autorouting', 'on');
L('a_pred/1', 'v_pred/1');   L('v_pred/1', 'p_pred/1');
L('a_pred/1', 'V2V delay/1'); L('V2V delay/1', 'F/1'); L('F/1', 'g_ff/1');
L('p_pred/1', 'gap/1');      L('p_ego/1', 'gap/2');
L('gap/1', 'err/1');         L('r+L/1', 'err/2');   L('h/1', 'err/3');
L('err/1', 'K lead/1');      L('K lead/1', 'K lag/1');
L('K lag/1', 'u/1');         L('g_ff/1', 'u/2');
L('u/1', 'sat/1');           L('sat/1', 'powertrain/1');
L('powertrain/1', 'v_ego/1'); L('v_ego/1', 'p_ego/1'); L('v_ego/1', 'h/1');
L('gap/1', 'log_gap/1');     L('err/1', 'log_err/1'); L('v_ego/1', 'log_v/1');
Simulink.BlockDiagram.arrangeSystem(mdl);
set_param(mdl, 'StopTime', '20', 'Solver', 'ode4', 'FixedStep', '1e-3', 'SolverType', 'Fixed-step');
save_system(mdl, fullfile(res, [mdl '.slx']));

% Predecessor: cruise at 20 m/s, brakes at -4 m/s^2 from t = 2 s to t = 5 s, then holds 8 m/s
t = (0:1e-3:20)';
a = zeros(size(t)); a(t >= 2 & t < 5) = -4;
cases = {'c2_acc', P.SPACING.h_autonomous, 0, 0.0; ...
         'c3_cacc', P.SPACING.h_connected, 1, 0.1};
for k = 1:size(cases, 1)
    [name, h, g_ff, theta_v2v] = cases{k, :};
    v0 = P.SIM.v_lead_init;
    r_plus_L = P.SPACING.standstill_gap + P.VEHICLE.length;
    p0_pred = r_plus_L + h * v0;           % start at the equilibrium gap
    tau = P.VEHICLE.tau_act; a_min = P.VEHICLE.a_min; a_max = P.VEHICLE.a_max;
    a_pred_ts = [t a];
    in = Simulink.SimulationInput(mdl);
    vars = struct('a_pred_ts', a_pred_ts, 'v0', v0, 'p0_pred', p0_pred, 'theta_v2v', max(theta_v2v, 1e-6), ...
                  'h', h, 'g_ff', g_ff, 'r_plus_L', r_plus_L, 'tau', tau, 'a_min', a_min, 'a_max', a_max);
    fn = fieldnames(vars);
    for i = 1:numel(fn); in = in.setVariable(fn{i}, vars.(fn{i})); end
    out = sim(in);
    T = table(out.gap_log.Time, out.gap_log.Data - P.VEHICLE.length, out.err_log.Data, out.v_log.Data, ...
              'VariableNames', {'time', 'gap', 'spacing_error', 'v_ego'});
    T = T(1:10:end, :);   % 100 Hz output
    writetable(T, fullfile(res, ['simulink_' name '.csv']));
    fprintf('%s: min gap %.4f m, peak |e| %.4f m\n', name, min(T.gap), max(abs(T.spacing_error)));
end
close_system(mdl, 0);
end
