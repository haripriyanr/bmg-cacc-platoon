%RUN_REPLICA_PARITY Runs the deterministic replica (PID and LQR, every packet received) and writes the
%   trajectories to results/parity/. Compare these files with the Python run (see README.md).
%   Run from the src/matlab folder:  run_replica_parity

here = fileparts(mfilename('fullpath'));
addpath(here);
P = paper_params();
out_dir = fullfile(here, '..', 'results', 'parity');
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
controllers = {'PID', 'LQR'};
for c = 1:numel(controllers)
    name = controllers{c};
    R = simulate_replica(name, P);
    T = [R.t, R.e, R.u];
    fname = fullfile(out_dir, ['replica_' lower(name) '_E1.csv']);
    csvwrite(fname, T);
    fprintf('wrote %s (%d records)\n', fname, size(T, 1));
end
