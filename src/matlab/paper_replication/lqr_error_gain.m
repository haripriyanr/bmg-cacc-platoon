function K = lqr_error_gain(h, P)
%LQR_ERROR_GAIN Continuous LQR gain for the error state [e, dv, a] of the replica.
%   Solves the algebraic Riccati equation through the stable invariant subspace of the Hamiltonian matrix,
%   so it runs in MATLAB and in Octave without the Control System Toolbox.
%   Same answer as scipy.linalg.solve_continuous_are in src/python/paper_replication/model.py.

A = [0, 1, -h; 0, 0, -1; 0, 0, -1 / P.TAU];
B = [0; 0; 1 / P.TAU];
Q = P.LQR_Q * eye(3);
R = P.LQR_R;
n = size(A, 1);
Rinv = 1 / R;
H = [A, -B * Rinv * B'; -Q, -A'];
[V, D] = eig(H);
ev = diag(D);
stable = find(real(ev) < 0);
if numel(stable) ~= n
    error('lqr_error_gain:subspace', 'Hamiltonian has %d stable eigenvalues, expected %d', numel(stable), n);
end
U = V(:, stable);
U1 = U(1:n, :);
U2 = U(n+1:2*n, :);
X = real(U2 / U1);
X = (X + X') / 2;
K = real(Rinv * B' * X);
closed = A - B * K;
if max(real(eig(closed))) >= 0
    error('lqr_error_gain:unstable', 'closed loop unstable for h = %g', h);
end
end
