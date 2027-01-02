function [g, g1, g2] = disturbance_profile(t, P)
%DISTURBANCE_PROFILE Leader position offset g(t) and its first and second derivatives.
%   Sum of smooth steps (cosine ramps of length P.RAMP) for each row of P.DISTURBANCES.
g = zeros(size(t));
g1 = zeros(size(t));
g2 = zeros(size(t));
Tr = P.RAMP;
w = pi / Tr;
D = P.DISTURBANCES;
for k = 1:size(D, 1)
    amp = D(k, 1);
    t_on = D(k, 2);
    t_off = D(k, 3);
    for s = [1, -1]
        if s > 0
            t0 = t_on;
        else
            t0 = t_off;
        end
        x = t - t0;
        up = zeros(size(t));
        up1 = zeros(size(t));
        up2 = zeros(size(t));
        ramp = (x >= 0) & (x < Tr);
        done = x >= Tr;
        up(ramp) = 0.5 * (1 - cos(w * x(ramp)));
        up1(ramp) = 0.5 * w * sin(w * x(ramp));
        up2(ramp) = 0.5 * w * w * cos(w * x(ramp));
        up(done) = 1.0;
        g = g + s * amp * up;
        g1 = g1 + s * amp * up1;
        g2 = g2 + s * amp * up2;
    end
end
end
