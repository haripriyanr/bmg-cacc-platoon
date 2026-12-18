%RUN_ALL MATLAB/Simulink part of the study. Run from the src/matlab folder:  run_all
%   1. verify_design        margins, LQR gains, ranks, |Gamma| peaks and the h_min table
%                           (Control System Toolbox), written to results/design_check_matlab.csv
%   2. build_cacc_simulink  builds results/cacc_follower.slx by script and simulates the C2 and C3 cases,
%                           written to results/simulink_<case>.csv
%   3. run_replica_parity   base-paper PID/LQR replica (no toolbox needed), written to results/parity/
%   Then, from the repository root:  python -m analysis.compare_design_check  and  python -m analysis.simulink_check

matlab_root = fileparts(mfilename('fullpath'));
addpath(genpath(matlab_root));
cd(matlab_root);
P = load_params();
fprintf('Loaded parameters: mass %.0f kg, tau %.2f s, h_C %.2f s, h_A %.2f s\n', ...
    P.VEHICLE.mass, P.VEHICLE.tau_act, P.SPACING.h_connected, P.SPACING.h_autonomous);

cd(fullfile(matlab_root, 'analysis'));
verify_design;
build_cacc_simulink;
cd(matlab_root);
run_replica_parity;
fprintf('MATLAB part done. Results are in src/matlab/results.\n');
